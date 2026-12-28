"""Lo que comparten las requests y los tests reemplazan: el sistema ya armado."""

from dataclasses import dataclass

from fastapi import Request
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from asistente.api.errors import ApiError
from asistente.settings import Settings


@dataclass(frozen=True)
class Sistema:
    graph: CompiledStateGraph
    settings: Settings
    checkpointer: BaseCheckpointSaver
    fragmentos: int


def get_sistema(request: Request) -> Sistema:
    sistema = getattr(request.app.state, "sistema", None)
    if sistema is None:
        raise ApiError(503, "iniciando", "El sistema todavía está arrancando.")
    return sistema
