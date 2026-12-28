"""Schemas Pydantic de las tools de pedidos: lo que el modelo envía y lo que la tool devuelve."""

from datetime import date

from pydantic import BaseModel, Field


class BuscarClienteInput(BaseModel):
    cliente_id: int | None = Field(
        default=None,
        description="Número de cliente, un entero positivo (por ejemplo 102). Si el usuario lo dio, "
        "usalo antes que el nombre.",
    )
    nombre: str | None = Field(
        default=None,
        description="Nombre, apellido o parte del nombre completo. No distingue mayúsculas ni tildes.",
    )


class BuscarPedidosInput(BaseModel):
    cuenta: str = Field(
        description="Código de cuenta con formato CTA-XXXX (cuatro letras o números), tal como figura "
        "en la ficha del cliente. No acepta el número de cliente ni el nombre."
    )


class Cliente(BaseModel):
    id: int
    nombre: str
    ciudad: str
    cuenta: str


class Pedido(BaseModel):
    id: str
    fecha: date
    total: float
    estado: str


class ResumenPedidos(BaseModel):
    cuenta: str
    cantidad: int
    total: float
    moneda: str = "ARS"
    pedidos: list[Pedido]  # del más antiguo al más reciente
