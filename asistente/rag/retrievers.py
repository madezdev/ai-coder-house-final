"""Retriever vectorial sobre Pinecone y los helpers que leen los fragmentos guardados ahí."""

from collections.abc import AsyncIterator
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

# El texto del fragmento vive en la metadata, así una consulta no necesita otra base.
TEXT_KEY = "text"
# Ambos retrievers marcan cada fragmento con su id de Pinecone; el ensemble fusiona por él.
ID_KEY = "chunk_id"
FETCH_BATCH = 100


class PineconeRetriever(BaseRetriever):
    index: Any
    embeddings: Embeddings
    namespace: str
    k: int = Field(default=10, ge=1, le=100)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise NotImplementedError("El índice de Pinecone es async: usa ainvoke / asearch")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        vector = await self.embeddings.aembed_query(query)
        response = await self.index.query(
            vector=vector, top_k=self.k, namespace=self.namespace, include_metadata=True
        )
        return [
            record_to_document(match.id, match.metadata, score=match.score)
            for match in response.matches
        ]


def record_to_document(record_id: str, metadata: dict[str, Any] | None, **extra: Any) -> Document:
    fields = dict(metadata or {})
    text = fields.pop(TEXT_KEY, None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"El vector {record_id} no tiene el texto del fragmento en la metadata")
    return Document(id=record_id, page_content=text, metadata={**fields, ID_KEY: record_id, **extra})


async def list_ids(index: Any, namespace: str, prefix: str) -> AsyncIterator[str]:
    async for page in index.list(namespace=namespace, prefix=prefix):
        for item in page:
            if item.id:
                yield item.id


async def load_namespace_documents(index: Any, namespace: str, prefix: str) -> list[Document]:
    """Todos los fragmentos del namespace con ese prefijo, rearmados con el texto de la metadata."""
    ids = sorted([record_id async for record_id in list_ids(index, namespace, prefix)])
    documents = []
    for start in range(0, len(ids), FETCH_BATCH):
        response = await index.fetch(ids=ids[start : start + FETCH_BATCH], namespace=namespace)
        documents.extend(
            record_to_document(record_id, vector.metadata)
            for record_id, vector in sorted(response.vectors.items())
        )
    return documents
