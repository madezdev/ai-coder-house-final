"""Pinecone async y embeddings en memoria: ningún test llama a una API."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

from langchain_core.embeddings import Embeddings

from tests.settings_fixtures import SETTINGS

KEYWORDS = ("validator", "alias", "union", "strict", "schema", "serializ", "adapter", "dataclass")


class KeywordEmbeddings(Embeddings):
    """Cuenta unas palabras clave en las primeras dimensiones, así el ranking es predecible."""

    def __init__(self, dimension: int = SETTINGS.embedding_dimension) -> None:
        self.dimension = dimension
        self.embedded = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded += len(texts)
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        counts = [lowered.count(keyword) + 0.01 for keyword in KEYWORDS]
        return (counts + [0.0] * self.dimension)[: self.dimension]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


class FakeAsyncIndex:
    def __init__(self) -> None:
        self.namespaces: dict[str, dict[str, dict[str, Any]]] = {}
        self.upsert_sizes: list[int] = []
        self.fetch_sizes: list[int] = []
        self.closed = False

    async def __aenter__(self) -> FakeAsyncIndex:
        return self

    async def __aexit__(self, *args: Any) -> None:
        self.closed = True

    async def upsert(self, *, vectors: list[dict], namespace: str, show_progress: bool = True) -> None:
        for record in vectors:
            if any(value is None for value in record["metadata"].values()):
                raise ValueError("Pinecone no acepta null en la metadata")
        self.upsert_sizes.append(len(vectors))
        store = self.namespaces.setdefault(namespace, {})
        store.update({record["id"]: record for record in vectors})

    async def query(self, *, vector, top_k, namespace, include_metadata) -> SimpleNamespace:
        records = self.namespaces.get(namespace, {}).values()
        scored = sorted(
            ((cosine(vector, record["values"]), record) for record in records),
            key=lambda pair: (-pair[0], pair[1]["id"]),
        )
        return SimpleNamespace(
            matches=[
                SimpleNamespace(id=r["id"], score=score, metadata=dict(r["metadata"]))
                for score, r in scored[:top_k]
            ]
        )

    async def list(self, *, namespace: str, prefix: str | None = None):
        ids = sorted(i for i in self.namespaces.get(namespace, {}) if i.startswith(prefix or ""))
        for start in range(0, len(ids), 7):
            yield [SimpleNamespace(id=record_id) for record_id in ids[start : start + 7]]

    async def fetch(self, *, ids: list[str], namespace: str) -> SimpleNamespace:
        self.fetch_sizes.append(len(ids))
        store = self.namespaces.get(namespace, {})
        found = {i: SimpleNamespace(metadata=dict(store[i]["metadata"])) for i in ids if i in store}
        return SimpleNamespace(vectors=found)

    async def delete(self, *, ids: list[str], namespace: str) -> None:
        for record_id in ids:
            self.namespaces.get(namespace, {}).pop(record_id, None)

    async def describe_index_stats(self) -> SimpleNamespace:
        counts = {ns: SimpleNamespace(vector_count=len(v)) for ns, v in self.namespaces.items()}
        return SimpleNamespace(namespaces=counts)


class FakeIndexes:
    """Lo que el SDK expone en ``pc.indexes``."""

    def __init__(self, owner: FakePinecone) -> None:
        self.owner = owner

    async def exists(self, name: str) -> bool:
        return self.owner.dimension is not None

    async def create(self, **kwargs: Any) -> None:
        self.owner.created.append(kwargs)
        self.owner.dimension = kwargs["dimension"]
        self.owner.metric = kwargs["metric"]

    async def describe(self, name: str) -> SimpleNamespace:
        owner = self.owner
        ready = owner.ready_after <= 0
        owner.ready_after -= 1
        return SimpleNamespace(
            name=name,
            dimension=owner.dimension,
            metric=owner.metric,
            host="test.svc.pinecone.io",
            status=SimpleNamespace(ready=ready, state="Ready" if ready else "Initializing"),
        )


class FakePinecone:
    def __init__(self, *, dimension: int | None = None, ready_after: int = 0) -> None:
        self.data = FakeAsyncIndex()
        self.dimension = dimension
        self.metric = "cosine"
        self.ready_after = ready_after
        self.created: list[dict[str, Any]] = []
        self.indexes = FakeIndexes(self)
        self.closed = False

    async def index(self, name: str = "", *, host: str = "") -> FakeAsyncIndex:
        return self.data

    async def __aenter__(self) -> FakePinecone:
        return self

    async def __aexit__(self, *args: Any) -> None:
        self.closed = True


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


async def no_sleep(seconds: float) -> None:
    pass
