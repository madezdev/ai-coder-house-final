"""Schemas Pydantic de la tool de políticas."""

from pydantic import BaseModel, Field

from asistente.rag.system import MAX_QUERY_CHARS


class BuscarPoliticasInput(BaseModel):
    consulta: str = Field(
        min_length=1,
        max_length=MAX_QUERY_CHARS,
        description="Pregunta o tema a buscar en las políticas de la tienda, en español y con las "
        "palabras clave del caso (por ejemplo: 'plazo para devolver un producto').",
    )


class Fragmento(BaseModel):
    fuente: str
    titulo: str
    seccion: str
    texto: str
