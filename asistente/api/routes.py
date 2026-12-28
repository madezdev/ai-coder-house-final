"""Endpoints: chat, historial de un hilo y sondas de salud."""

import asyncio
import json
import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Path, Request
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from asistente.api.dependencias import Sistema, get_sistema
from asistente.api.errors import RESPONSES, ApiError
from asistente.api.schemas import (
    THREAD_ID_PATTERN,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    Estado,
    Historial,
    Mensaje,
    Paso,
)
from asistente.observabilidad import config_de_traza
from asistente.runner import Turn, config_for, run_turn
from asistente.supervisor.graph import limite_recursion

logger = logging.getLogger(__name__)

router = APIRouter()

# Un turno encadena hasta max_delegaciones+1 llamadas al modelo, cada una con su propio timeout.
TIMEOUT_FACTOR = 4
DETALLE_MAX = 400
ESCENARIO_MAX = 64
READY_TIMEOUT_S = 5


def _acortar(texto: str) -> str:
    return texto if len(texto) <= DETALLE_MAX else texto[: DETALLE_MAX - 1] + "…"


def _detalle(step: dict) -> tuple[str | None, str]:
    """La herramienta y el texto breve de un paso, según su tipo."""
    if step["tipo"] == "accion":
        llamadas = step["llamadas"]
        texto = "; ".join(
            f"{c['herramienta']}({json.dumps(c['args'], ensure_ascii=False)})" for c in llamadas
        )
        return llamadas[0]["herramienta"], texto
    if step["tipo"] == "observacion":
        return step["herramienta"], step["resultado"]
    return None, step["texto"]


def _pasos(turn: Turn) -> list[Paso]:
    pasos = []
    for step in turn.steps:
        herramienta, texto = _detalle(step)
        pasos.append(
            Paso(
                paso=step["paso"],
                tipo=step["tipo"],
                agente=step.get("agente", "supervisor"),
                herramienta=herramienta,
                detalle=_acortar(texto),
            )
        )
    return pasos


@router.post(
    "/v1/chat",
    response_model=ChatResponse,
    summary="Una pregunta al asistente de soporte",
    responses={code: RESPONSES[code] for code in (422, 503, 504)},
)
async def chat(
    body: ChatRequest,
    request: Request,
    sistema: Annotated[Sistema, Depends(get_sistema)],
    escenario: Annotated[
        str | None, Header(alias="X-Escenario", max_length=ESCENARIO_MAX, pattern=THREAD_ID_PATTERN)
    ] = None,
) -> ChatResponse:
    """Corre un turno: el supervisor delega en los agentes y responde. El hilo queda en el checkpointer."""
    thread_id = body.thread_id or str(uuid.uuid4())
    trace_id = request.state.trace_id
    config = config_de_traza(trace_id, thread_id, request.state.request_id, escenario)
    settings = sistema.settings
    async with asyncio.timeout(settings.request_timeout_s * TIMEOUT_FACTOR):
        turn = await run_turn(
            sistema.graph,
            body.mensaje,
            thread_id,
            recursion_limit=limite_recursion(settings),
            config_extra=config,
        )
    logger.info(
        "turno",
        extra={"datos": {"thread_id": thread_id, "agentes": turn.agents_used, "segundos": turn.seconds}},
    )
    return ChatResponse(
        thread_id=thread_id,
        respuesta=turn.answer,
        agentes_usados=turn.agents_used,
        pasos=_pasos(turn),
        cortado_por_limite=turn.stopped_by_limit,
        duracion_s=turn.seconds,
        trace_id=str(trace_id),
    )


def _visible(message: AnyMessage) -> Mensaje | None:
    """Usuario y respuestas finales: las llamadas a agentes y sus resultados son internos."""
    if isinstance(message, HumanMessage):
        rol = "usuario"
    elif isinstance(message, AIMessage) and not message.tool_calls and not message.invalid_tool_calls:
        rol = "asistente"
    else:
        return None
    return Mensaje(rol=rol, texto=message.text) if message.text else None


@router.get(
    "/v1/threads/{thread_id}/mensajes",
    response_model=Historial,
    summary="Historial de una conversación",
    responses={404: {"model": ErrorResponse, "description": "El hilo no existe."}, 422: RESPONSES[422]},
)
async def historial(
    thread_id: Annotated[str, Path(pattern=THREAD_ID_PATTERN)],
    sistema: Annotated[Sistema, Depends(get_sistema)],
) -> Historial:
    """Solo mensajes del usuario y respuestas finales del supervisor, no los pasos internos de los agentes."""
    state = await sistema.graph.aget_state(config_for(thread_id))
    mensajes = (state.values or {}).get("messages")
    if not mensajes:
        raise ApiError(404, "no_encontrado", "No hay una conversación con ese thread_id.")
    visibles = [m for message in mensajes if (m := _visible(message))]
    return Historial(thread_id=thread_id, mensajes=visibles)


@router.get("/health", response_model=Estado, summary="Liveness: el proceso responde")
async def health() -> Estado:
    return Estado(estado="vivo")


@router.get(
    "/ready",
    response_model=Estado,
    summary="Readiness: checkpointer y RAG listos",
    responses={503: RESPONSES[503]},
)
async def ready(sistema: Annotated[Sistema, Depends(get_sistema)]) -> Estado:
    try:
        async with asyncio.timeout(READY_TIMEOUT_S):
            await sistema.checkpointer.aget_tuple(config_for("__ready__"))
    except Exception as exc:
        logger.warning("Checkpointer sin respuesta: %s", type(exc).__name__)
        raise ApiError(503, "checkpointer_caido", "El checkpointer no responde.") from exc
    if sistema.fragmentos <= 0:
        raise ApiError(503, "rag_vacio", "El índice no tiene fragmentos; falta la ingesta.")
    return Estado(estado="listo", fragmentos=sistema.fragmentos)
