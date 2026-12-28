"""Handoffs del supervisor: las dos "tools" con las que delega una tarea a un agente.

Solo declaran el schema que ve el modelo; la llamada no se ejecuta como tool: el nodo del
agente la atiende y devuelve su respuesta como ToolMessage de ese mismo tool_call_id.
"""

from collections.abc import Sequence
from typing import Annotated

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, StringConstraints

CONOCIMIENTO = "conocimiento"
PEDIDOS = "pedidos"
# Nombre de la tool que ve el modelo -> nodo del agente que atiende la delegación.
AGENTE_DE = {"delegar_a_conocimiento": CONOCIMIENTO, "delegar_a_pedidos": PEDIDOS}

DESCRIPCIONES = {
    CONOCIMIENTO: "Delega al agente de políticas de la tienda: devoluciones, reembolsos, envíos, "
    "garantía, cancelaciones, medios de pago y estados del pedido. Responde solo con lo que dicen "
    "las políticas y cita la fuente.",
    PEDIDOS: "Delega al agente de pedidos: busca clientes y sus pedidos (fecha, total, estado). "
    "Es el único con acceso a datos de clientes y pedidos.",
}


class Delegacion(BaseModel):
    tarea: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)] = Field(
        description="La tarea completa y autocontenida para el agente, con todos los datos que "
        "necesita (número de cliente, pedido, fechas), porque no ve la conversación.",
    )


def _handoff(tool_name: str) -> BaseTool:
    return StructuredTool.from_function(
        func=lambda tarea: tarea,
        name=tool_name,
        description=DESCRIPCIONES[AGENTE_DE[tool_name]],
        args_schema=Delegacion,
    )


def crear_handoffs() -> list[BaseTool]:
    return [_handoff(name) for name in AGENTE_DE]


def last_delegation(messages: Sequence[AnyMessage], agente: str) -> dict:
    """La llamada del último mensaje del supervisor que delegó en ``agente``."""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.tool_calls:
            return next(call for call in message.tool_calls if AGENTE_DE.get(call["name"]) == agente)
    raise LookupError(f"No hay una delegación pendiente para {agente}")
