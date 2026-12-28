"""RAGSystem: BM25 over the stored chunks plus Pinecone vector search, fused with RRF.

``python -m asistente.rag.system "pregunta"`` prints the top-5 chunks.
"""

import argparse
import asyncio
import logging
import re
from typing import Any

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from openai import OpenAIError
from pinecone.exceptions import PineconeException

from asistente.clientes import embeddings_for, open_index
from asistente.settings import Settings, get_settings

from .retrievers import ID_KEY, PineconeRetriever, load_namespace_documents

logger = logging.getLogger(__name__)

# Each retriever proposes more candidates than the final top-k, so the fusion can promote
# a chunk that only one of them ranks high.
CANDIDATES = 10
DEFAULT_WEIGHTS = (0.5, 0.5)
MAX_QUERY_CHARS = 1_000
# \w keeps snake_case names such as field_validator in a single token.
WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return WORD.findall(text.casefold())


class LexicalRetriever(BM25Retriever):
    """BM25 that leaves out chunks sharing no word with the query.

    The stock retriever always returns k chunks, even with score 0, and in the fusion
    those would push real vector matches out of the top-k.
    """

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scores = self.vectorizer.get_scores(self.preprocess_func(query))
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[: self.k] if scores[i] > 0]


class RAGSystem:
    def __init__(
        self,
        vector_retriever: BaseRetriever,
        documents: list[Document],
        *,
        k: int,
        candidates: int = CANDIDATES,
        weights: tuple[float, float] = DEFAULT_WEIGHTS,
    ) -> None:
        if not documents:
            raise ValueError("El namespace no tiene fragmentos; corre python -m asistente.rag.ingest")
        if not 1 <= k <= candidates:
            raise ValueError(f"k tiene que estar entre 1 y {candidates}")
        self.k = k
        self.bm25 = LexicalRetriever.from_documents(
            documents, k=candidates, preprocess_func=tokenize
        )
        self.vector = vector_retriever
        self.ensemble = EnsembleRetriever(
            retrievers=[self.bm25, self.vector], weights=list(weights), id_key=ID_KEY
        )

    @classmethod
    async def create(cls, settings: Settings, index: Any, **kwargs: Any) -> "RAGSystem":
        """Lee los fragmentos del namespace para armar BM25 y deja el retriever vectorial listo."""
        candidates = kwargs.setdefault("candidates", CANDIDATES)
        kwargs.setdefault("k", settings.top_k)
        vector = PineconeRetriever(
            index=index,
            embeddings=embeddings_for(settings),
            namespace=settings.pinecone_namespace,
            k=candidates,
        )
        documents = await load_namespace_documents(
            index, settings.pinecone_namespace, settings.id_prefix
        )
        logger.info("BM25 sobre %d fragmentos de %s", len(documents), settings.pinecone_namespace)
        return cls(vector, documents, **kwargs)

    async def asearch(self, query: str) -> list[Document]:
        """Top-k fragmentos de ``query``, combinando resultados léxicos y semánticos."""
        return (await self.ensemble.ainvoke(clean_query(query)))[: self.k]

    async def asearch_bm25(self, query: str) -> list[Document]:
        return (await self.bm25.ainvoke(clean_query(query)))[: self.k]

    async def asearch_vector(self, query: str) -> list[Document]:
        return (await self.vector.ainvoke(clean_query(query)))[: self.k]


def clean_query(query: str) -> str:
    if not isinstance(query, str):
        raise TypeError("La consulta debe ser un str")
    text = query.strip()
    if not tokenize(text):
        raise ValueError("La consulta está vacía")
    if len(text) > MAX_QUERY_CHARS:
        raise ValueError(f"La consulta supera los {MAX_QUERY_CHARS} caracteres")
    return text


async def run(question: str) -> list[Document]:
    settings = get_settings()
    async with open_index(settings) as index:
        system = await RAGSystem.create(settings, index)
        return await system.asearch(question)


def main() -> None:
    parser = argparse.ArgumentParser(description="Busca en el índice con BM25 + vectores.")
    parser.add_argument("pregunta")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    try:
        documents = asyncio.run(run(args.pregunta))
    except (ValueError, TypeError, PineconeException, OpenAIError) as exc:
        raise SystemExit(f"No se pudo buscar: {exc}") from exc
    for rank, doc in enumerate(documents, start=1):
        meta = doc.metadata
        print(f"{rank}. {meta[ID_KEY]}  [{meta['seccion']}]  {meta['pagina']}")


if __name__ == "__main__":
    main()
