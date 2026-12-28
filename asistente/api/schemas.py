"""Contratos de la API: modelos de entrada y salida, con ejemplos para el OpenAPI."""

import unicodedata
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

# Sin saltos de línea ni espacios: el id acaba en logs, trazas y la clave del checkpointer.
THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
ThreadId = Annotated[str, Field(pattern=THREAD_ID_PATTERN, examples=["cliente-102"])]
# Control, formato (ZWSP, BOM, word joiner) y separadores: no se ven, no son una pregunta.
INVISIBLES = {"Cc", "Cf", "Zs", "Zl", "Zp"}


def _con_caracter_visible(texto: str) -> str:
    if all(unicodedata.category(c) in INVISIBLES for c in texto):
        raise ValueError("El mensaje no tiene ningún carácter visible")
    return texto


Texto = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
    AfterValidator(_con_caracter_visible),
]


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"thread_id": "cliente-102", "mensaje": "¿Puede el cliente 102 devolver su último pedido?"},
                {"mensaje": "¿Cuál es el plazo de devolución?"},
            ]
        }
    )

    thread_id: ThreadId | None = Field(
        default=None, description="Conversación a continuar; si falta, se crea una nueva."
    )
    mensaje: Texto = Field(
        description="Pregunta del usuario: 1 a 1000 caracteres, sin contar los espacios de los bordes."
    )


class Paso(BaseModel):
    paso: int
    tipo: Literal["accion", "observacion", "respuesta"]
    agente: str = Field(description="Quién dio el paso: supervisor, pedidos o conocimiento.")
    herramienta: str | None = None
    detalle: str = Field(description="Llamada, resultado o texto del paso, acortado.")


class ChatResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "thread_id": "cliente-102",
                    "respuesta": "Sí, el pedido 1004 está dentro del plazo de 30 días.",
                    "agentes_usados": ["pedidos", "conocimiento"],
                    "pasos": [
                        {
                            "paso": 1,
                            "tipo": "accion",
                            "agente": "supervisor",
                            "herramienta": "pedidos",
                            "detalle": "pedidos({'tarea': 'Último pedido del cliente 102'})",
                        }
                    ],
                    "cortado_por_limite": False,
                    "duracion_s": 8.4,
                    "trace_id": "0b9f4c1e-5a56-4d0e-9a53-1b2f7c0f6a11",
                }
            ]
        }
    )

    thread_id: str
    respuesta: str
    agentes_usados: list[str]
    pasos: list[Paso]
    cortado_por_limite: bool
    duracion_s: float
    trace_id: str = Field(description="Id del run raíz en LangSmith; también viene en X-Trace-Id.")


class Mensaje(BaseModel):
    rol: Literal["usuario", "asistente"]
    texto: str


class Historial(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "thread_id": "cliente-102",
                    "mensajes": [
                        {"rol": "usuario", "texto": "¿Qué pedidos tiene el cliente 102?"},
                        {"rol": "asistente", "texto": "Tiene dos pedidos: el 1004 y el 1011."},
                    ],
                }
            ]
        }
    )

    thread_id: str
    mensajes: list[Mensaje]


class Estado(BaseModel):
    estado: Literal["vivo", "listo"]
    fragmentos: int | None = None


class ErrorResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"codigo": "servicio_no_disponible", "detalle": "OpenAI o Pinecone no responden."}]
        }
    )

    codigo: str = Field(description="Identificador estable del error, para que el cliente decida qué hacer.")
    detalle: str
