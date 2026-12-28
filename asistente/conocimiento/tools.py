"""Tool que busca en las políticas de la tienda con el RAG híbrido (BM25 + vectores)."""

import logging

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from openai import OpenAIError
from pinecone.exceptions import PineconeException
from pydantic import TypeAdapter

from asistente.conocimiento.schemas import BuscarPoliticasInput, Fragmento
from asistente.herramientas import answer_errors
from asistente.rag.system import RAGSystem

logger = logging.getLogger(__name__)

DESCRIPTION = """Busca en las políticas de la tienda (devoluciones, reembolsos, envíos, garantía, \
cancelaciones, medios de pago, estados del pedido y atención al cliente).

Devuelve una lista JSON de fragmentos, cada uno con fuente, titulo, seccion y texto, del más al \
menos relevante. Una lista vacía significa que las políticas no dicen nada sobre la consulta.

Errores (el texto empieza con "Error:"): la consulta no es válida, o el servicio de búsqueda no \
está disponible. Reformulá la consulta o avisale al usuario que no pudiste consultar las políticas."""

_FRAGMENTOS = TypeAdapter(list[Fragmento])


def to_fragmento(document: Document) -> Fragmento:
    meta = document.metadata
    return Fragmento(
        fuente=str(meta.get("fuente", "")),
        titulo=str(meta.get("titulo", "")),
        seccion=str(meta.get("seccion", "")),
        texto=document.page_content,
    )


def crear_buscar_politicas(rag: RAGSystem) -> BaseTool:
    """La tool queda atada al RAGSystem recibido: nada global, cada sistema arma la suya."""

    async def buscar_politicas(consulta: str) -> str:
        try:
            documents = await rag.asearch(consulta)
        except (ValueError, TypeError) as exc:
            raise ToolException(f"Error: consulta inválida ({exc}). Reformulala.") from exc
        except (PineconeException, OpenAIError, TimeoutError, OSError) as exc:
            logger.warning("Falló la búsqueda de políticas: %s", type(exc).__name__)
            raise ToolException(
                "Error: el servicio de búsqueda de políticas no está disponible ahora. "
                "No inventes la política: avisá que no pudiste consultarla."
            ) from exc
        return _FRAGMENTOS.dump_json([to_fragmento(doc) for doc in documents]).decode()

    return answer_errors(
        StructuredTool.from_function(
            coroutine=buscar_politicas,
            name="buscar_politicas",
            description=DESCRIPTION,
            args_schema=BuscarPoliticasInput,
        )
    )
