"""LangSmith: el SDK lee os.environ, no Settings, así que al arrancar se exportan las variables."""

import asyncio
import logging
import os
import uuid
from collections.abc import MutableMapping

from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.langchain import wait_for_all_tracers

from asistente.settings import Settings

logger = logging.getLogger(__name__)

RUN_NAME = "chat"
TAGS = ["api", "soporte"]


def exportar_langsmith(settings: Settings, environ: MutableMapping[str, str] = os.environ) -> bool:
    """Activa el trazado solo con LANGSMITH_TRACING=true y una clave; lo ya definido en el entorno gana."""
    if not (settings.langsmith_tracing and settings.langsmith_api_key):
        return False
    valores = {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": settings.langsmith_api_key.get_secret_value(),
        "LANGSMITH_PROJECT": settings.langsmith_project,
    }
    if settings.langsmith_endpoint:
        valores["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    for nombre, valor in valores.items():
        environ.setdefault(nombre, valor)
    return True


def config_de_traza(
    trace_id: uuid.UUID, thread_id: str, request_id: str, escenario: str | None = None
) -> RunnableConfig:
    """El run raíz de la request: su id es el trace_id que recibe el cliente."""
    metadata = {"thread_id": thread_id, "request_id": request_id}
    if escenario:
        metadata["escenario"] = escenario
    return {"run_name": RUN_NAME, "run_id": trace_id, "tags": list(TAGS), "metadata": metadata}


async def enviar_trazas() -> None:
    """El SDK envía en segundo plano: sin esto las últimas trazas se pierden al apagar."""
    try:
        await asyncio.to_thread(wait_for_all_tracers)
    except Exception:  # un fallo de red de LangSmith no debe impedir el cierre
        logger.warning("No se pudieron enviar todas las trazas a LangSmith", exc_info=True)
