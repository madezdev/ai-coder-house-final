"""Sistema multi-agente: un supervisor que delega en dos agentes ReAct y arma la respuesta.

START -> supervisor --Command--> conocimiento | pedidos --Command--> supervisor ... -> END

Cada agente es un grafo ReAct compilado sin checkpointer propio (``checkpointer=False``): se
invoca dentro de su nodo con un estado nuevo y su propio recursion_limit, así que no hereda el
historial del hilo ni consume pasos del supervisor. Solo persiste el estado del supervisor.
"""

import logging
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from openai import OpenAIError
from pinecone.exceptions import PineconeException
from pydantic import ValidationError

from asistente.agentes.react import (
    CONTEXT_MAX_TOKENS,
    answer_malformed_calls,
    build_graph,
    context_window,
    storable_reply,
)
from asistente.conocimiento.prompt import SYSTEM_PROMPT as CONOCIMIENTO_PROMPT
from asistente.conocimiento.tools import crear_buscar_politicas
from asistente.herramientas import validation_message
from asistente.rag.system import RAGSystem
from asistente.settings import Settings, get_settings
from asistente.supervisor.handoff import (
    AGENTE_DE,
    CONOCIMIENTO,
    PEDIDOS,
    Delegacion,
    crear_handoffs,
    last_delegation,
)
from asistente.supervisor.prompt import system_prompt

logger = logging.getLogger(__name__)

SUPERVISOR = "supervisor"
SIN_RESPUESTA = "No pude completar la consulta con la información disponible."
Destino = Literal["conocimiento", "pedidos", "supervisor", "__end__"]
SERVICE_ERRORS = (OpenAIError, PineconeException, TimeoutError)


class SupervisorState(MessagesState):
    """Mensajes del hilo más los contadores del turno en curso.

    Los dos campos se reemplazan en cada actualización (no tienen reducer) y el supervisor
    los reinicia cuando ve un mensaje nuevo del usuario.
    """

    delegaciones: int
    agentes_usados: list[str]


def limite_recursion(settings: Settings) -> int:
    """Pasos del grafo de un turno: supervisor + (agente, supervisor) por delegación + margen."""
    return 2 * settings.max_delegaciones + 3


def _tool_error(text: str, call: dict) -> ToolMessage:
    return ToolMessage(text, tool_call_id=call["id"], name=call["name"], status="error")


def _extra_calls_errors(reply: AIMessage) -> list[ToolMessage]:
    """El modelo pidió varias delegaciones a la vez: solo se atiende la primera."""
    return [
        _tool_error("Error: delegá de a una por vez; repetí esta tarea después de la anterior.", call)
        for call in reply.tool_calls[1:]
    ]


def _check_delegation(call: dict) -> ToolMessage | None:
    """Un error para el modelo si la delegación no es de un agente conocido o su tarea no valida."""
    if call["name"] not in AGENTE_DE:
        return _tool_error(f"Error: {call['name']} no existe. Delegá con {', '.join(AGENTE_DE)}.", call)
    try:
        Delegacion.model_validate(call["args"])
    except ValidationError as exc:
        return _tool_error(validation_message(exc), call)
    return None


def _final_reply(reply: AIMessage, *, can_delegate: bool) -> AIMessage:
    """Sin delegaciones disponibles el supervisor responde, aunque el modelo siga pidiéndolas."""
    pide_delegar = bool(reply.tool_calls or reply.invalid_tool_calls)
    if can_delegate and pide_delegar:
        return reply
    if pide_delegar or not reply.text.strip():
        return AIMessage(reply.text.strip() or SIN_RESPUESTA)
    return reply


def _route(reply: AIMessage) -> tuple[list[AnyMessage], str]:
    """Los mensajes a guardar y el nodo que sigue: un agente, el propio supervisor o el fin."""
    messages = answer_malformed_calls(reply)
    if len(messages) > 1:  # argumentos que no son JSON: answer_malformed_calls ya trae los errores
        return messages, SUPERVISOR
    if not reply.tool_calls:
        return messages, END
    first = reply.tool_calls[0]
    extras = _extra_calls_errors(reply)
    if error := _check_delegation(first):
        return [*messages, error, *extras], SUPERVISOR
    return [*messages, *extras], AGENTE_DE[first["name"]]


def _supervisor_node(llm: BaseChatModel, settings: Settings, max_context_tokens: int):
    delegating = llm.bind_tools(crear_handoffs(), parallel_tool_calls=False)
    answering = llm.bind_tools(crear_handoffs(), parallel_tool_calls=False, tool_choice="none")

    async def supervisor(state: SupervisorState) -> Command[Destino]:
        # Un mensaje nuevo del usuario abre un turno: los contadores del anterior no cuentan.
        new_turn = isinstance(state["messages"][-1], HumanMessage)
        count = 0 if new_turn else state.get("delegaciones", 0)
        can_delegate = count < settings.max_delegaciones
        prompt = [
            SystemMessage(system_prompt(settings.fecha_referencia, can_delegate=can_delegate)),
            *context_window(state["messages"], max_context_tokens),
        ]
        reply = await (delegating if can_delegate else answering).ainvoke(prompt)
        messages, goto = _route(_final_reply(storable_reply(reply), can_delegate=can_delegate))
        update = {
            "messages": messages,
            "delegaciones": count + (goto != END),
            "agentes_usados": [] if new_turn else state.get("agentes_usados", []),
        }
        return Command(update=update, goto=goto)

    return supervisor


def _answer_of(result: dict) -> str:
    last = result["messages"][-1]
    return last.text if isinstance(last, AIMessage) else ""


async def _run_agent(
    agent: CompiledStateGraph, name: str, task: str, recursion_limit: int
) -> tuple[str, str]:
    """La respuesta del agente y el status del ToolMessage; sus fallas vuelven como observación."""
    try:
        result = await agent.ainvoke(
            {"messages": [HumanMessage(task)]}, {"recursion_limit": recursion_limit}
        )
    except GraphRecursionError:
        return (
            f"Error: el agente de {name} no terminó en {recursion_limit} pasos. Respondé con lo que "
            "tenés o pedile al usuario más datos.",
            "error",
        )
    except SERVICE_ERRORS as exc:
        logger.warning("Falló el agente de %s: %s", name, type(exc).__name__)
        return f"Error: el agente de {name} no está disponible ahora. No inventes su respuesta.", "error"
    answer = _answer_of(result)
    return (answer, "success") if answer else (f"Error: el agente de {name} no devolvió respuesta.", "error")


def _agent_node(name: str, agent: CompiledStateGraph, recursion_limit: int):
    async def node(state: SupervisorState) -> Command[Literal["supervisor"]]:
        call = last_delegation(state["messages"], name)
        text, status = await _run_agent(agent, name, call["args"]["tarea"], recursion_limit)
        used = state.get("agentes_usados", [])
        return Command(
            update={
                "messages": [ToolMessage(text, tool_call_id=call["id"], name=name, status=status)],
                "agentes_usados": used if name in used else [*used, name],
            },
            goto=SUPERVISOR,
        )

    return node


def build_sistema(
    llm: BaseChatModel,
    rag_system: RAGSystem,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    settings: Settings | None = None,
    max_context_tokens: int = CONTEXT_MAX_TOKENS,
) -> CompiledStateGraph:
    """El grafo completo; el checkpointer guarda el hilo del supervisor (los agentes no guardan)."""
    settings = settings or get_settings()
    agents = {
        PEDIDOS: build_graph(llm, checkpointer=False),
        CONOCIMIENTO: build_graph(
            llm, [crear_buscar_politicas(rag_system)], checkpointer=False, system_prompt=CONOCIMIENTO_PROMPT
        ),
    }
    builder = StateGraph(SupervisorState)
    builder.add_node(SUPERVISOR, _supervisor_node(llm, settings, max_context_tokens))
    for name, agent in agents.items():
        builder.add_node(name, _agent_node(name, agent, settings.recursion_limit))
    builder.add_edge(START, SUPERVISOR)
    return builder.compile(checkpointer=checkpointer)
