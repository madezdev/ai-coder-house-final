"""Clientes de OpenAI y Pinecone armados desde Settings, y el logging de los scripts."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pinecone import AsyncIndex, AsyncPinecone

from asistente.settings import Settings


def chat_model_for(settings: Settings) -> ChatOpenAI:
    """temperature=0 mantiene estable la elección de herramientas; los modelos de razonamiento usan effort."""
    options = (
        {"reasoning_effort": settings.llm_reasoning_effort}
        if settings.llm_reasoning_effort
        else {"temperature": 0}
    )
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        timeout=settings.request_timeout_s,
        max_retries=2,
        **options,
    )


def embeddings_for(settings: Settings) -> OpenAIEmbeddings:
    """El único modelo para indexar y consultar, así ambos viven en el mismo espacio vectorial."""
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        timeout=settings.request_timeout_s,
        max_retries=2,
    )


def pinecone_client(settings: Settings) -> AsyncPinecone:
    """Se usa con ``async with`` para cerrar el pool de conexiones."""
    return AsyncPinecone(
        api_key=settings.pinecone_api_key.get_secret_value(), timeout=settings.request_timeout_s
    )


@asynccontextmanager
async def open_index(settings: Settings) -> AsyncIterator[AsyncIndex]:
    """El índice de datos ya existente, y cierra el cliente de control y el del índice al salir."""
    async with pinecone_client(settings) as pc:
        if not await pc.indexes.exists(settings.index_name):
            raise ValueError(
                f"No existe el índice {settings.index_name}; corre python -m asistente.rag.ingest"
            )
        # exists() ya hizo el describe y guardó el host, así que index() no repite la consulta.
        async with await pc.index(name=settings.index_name) as index:
            yield index


def configure_logging() -> None:
    """Muestra los pasos de los scripts; los SDK loguean cada llamada HTTP en INFO y los taparían."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S"
    )
    for sdk in ("httpx", "openai", "pinecone"):
        logging.getLogger(sdk).setLevel(logging.WARNING)
