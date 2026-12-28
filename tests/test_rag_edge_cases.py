"""Edge cases of the Pinecone RAG: sections, hybrid fusion, index, ingestion and scripts.

No test calls an API or reads .env: Pinecone and the embeddings are the fakes of
fake_pinecone.py. Where the behavior of SDK 10.3.0 matters, the fake uses its own
pieces: the IndexModel that describe_index builds and the check of each vector before upsert.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import unittest
from contextlib import asynccontextmanager
from typing import Any
from unittest import mock

import httpx
import openai
from langchain_core.documents import Document
from pinecone._internal.adapters.indexes_adapter import IndexesAdapter
from pinecone._internal.vector_factory import VectorFactory
from pinecone.errors.exceptions import ApiError, ConflictError

import asistente.rag.evaluate
import asistente.rag.ingest
import asistente.rag.setup_index
import asistente.rag.system
from asistente.rag.evaluate import load_golden_set
from asistente.rag.ingest import HEADING, heading_positions, split_pages
from asistente.rag.retrievers import ID_KEY, PineconeRetriever, load_namespace_documents
from asistente.rag.setup_index import ensure_index
from asistente.rag.system import RAGSystem, tokenize
from tests.fake_pinecone import (
    FakeAsyncIndex,
    FakeIndexes,
    FakePinecone,
    KeywordEmbeddings,
    no_sleep,
)
from tests.rag_fixtures import DOCS_DIR, ingest, load_pages
from tests.settings_fixtures import SETTINGS
from tests.test_rag import PREFIX, IngestedCase, TempDirCase

DENSE_1536 = {"values": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}}


def index_model(fields: dict[str, Any]) -> Any:
    """The IndexModel that describe_index returns in SDK 10.3.0 for that schema."""
    body = {
        "name": "docs",
        "host": "docs.svc.pinecone.io",
        "deletion_protection": "disabled",
        "status": {"ready": True, "state": "Ready"},
        "schema": {"fields": fields},
        "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
    }
    return IndexesAdapter.to_index_model(json.dumps(body).encode())


class SchemaIndexes(FakeIndexes):
    async def describe(self, name: str) -> Any:
        return index_model(self.owner.fields)


class SchemaPinecone(FakePinecone):
    """An index that already exists, described with the real IndexModel of the SDK."""

    def __init__(self, fields: dict[str, Any]) -> None:
        super().__init__(dimension=1536)
        self.fields = fields
        self.indexes = SchemaIndexes(self)


class SdkValidatingIndex(FakeAsyncIndex):
    """Checks each batch like the SDK's upsert before sending it: an invalid vector
    fails that whole batch, but the earlier batches are already stored."""

    async def upsert(self, *, vectors: list[dict], namespace: str, show_progress: bool = True) -> None:
        for record in vectors:
            VectorFactory.build(record)
        await super().upsert(vectors=vectors, namespace=namespace, show_progress=show_progress)


class FailingSecondBatchIndex(FakeAsyncIndex):
    async def upsert(self, *, vectors: list[dict], namespace: str, show_progress: bool = True) -> None:
        if self.upsert_sizes:
            raise ApiError("Service unavailable", 503)
        await super().upsert(vectors=vectors, namespace=namespace, show_progress=show_progress)


class TranslatingEmbeddings(KeywordEmbeddings):
    """Reads the Spanish query like a multilingual model would: 'unión' is 'union'."""

    async def aembed_query(self, text: str) -> list[float]:
        return await super().aembed_query(text.lower().replace("unión", "union"))


class RejectedKeyEmbeddings(KeywordEmbeddings):
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        raise openai_auth_error()

    async def aembed_query(self, text: str) -> list[float]:
        raise openai_auth_error()


def openai_auth_error() -> openai.AuthenticationError:
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    return openai.AuthenticationError(
        "Incorrect API key provided", response=httpx.Response(401, request=request), body=None
    )


def page(text: str) -> Document:
    metadata = {"fuente": "g.md", "titulo": "Guía", "pagina": "https://x/g", "categorias": ["a"]}
    return Document(page_content=text, metadata=metadata)


class SectionEdgeCaseTests(unittest.TestCase):
    maxDiff = None

    def test_chunk_starting_with_a_heading_takes_it_as_its_section(self) -> None:
        wrong = {}
        for source in load_pages():
            # Only real headings: a chunk may start with a "# comment" of a code block.
            titles = {title for _, title in heading_positions(source.page_content)}
            for chunk in split_pages([source], SETTINGS):
                match = HEADING.match(chunk.page_content.split("\n", 1)[0])
                title = match.group(2).strip() if match else None
                if title in titles and chunk.metadata["seccion"] != title:
                    wrong[chunk.id] = (title, chunk.metadata["seccion"])
        self.assertEqual(wrong, {}, "chunk: (heading it starts with, stored section)")

    def test_overlap_between_chunks_keeps_the_section(self) -> None:
        def paragraph(tag: str) -> str:
            return (
                f"El párrafo {tag} explica una idea propia del bloque {tag} con varias palabras "
                f"de relleno para llegar a unas cuarenta piezas del tokenizador sin repetir {tag}."
            )

        text = (
            "# Guía\n\nIntro breve.\n\n## Primera\n\n"
            + "\n\n".join(paragraph(f"a{i}") for i in range(20))
            + "\n\n## Segunda\n\n"
            + "\n\n".join(paragraph(f"b{i}") for i in range(20))
        )
        for chunk in split_pages([page(text)], SETTINGS):
            content = chunk.page_content
            expected = "Guía"
            if "párrafo a" in content:
                expected = "Primera"
            if "párrafo b" in content:
                expected = "Segunda"
            with self.subTest(chunk=chunk.id, starts=content[:20]):
                self.assertEqual(chunk.metadata["seccion"], expected)


class HybridEdgeCaseTests(IngestedCase):
    async def test_without_lexical_matches_bm25_adds_no_random_chunks(self) -> None:
        query = "¿Qué es una unión discriminada?"
        documents = await load_namespace_documents(self.pc.data, "ns", PREFIX)
        vocabulary = {token for doc in documents for token in tokenize(doc.page_content)}
        self.assertFalse(set(tokenize(query)) & vocabulary, "the query shares no word")
        vector = PineconeRetriever(
            index=self.pc.data, embeddings=TranslatingEmbeddings(), namespace="ns"
        )
        system = RAGSystem(vector, documents, k=SETTINGS.top_k)
        semantic = {doc.metadata[ID_KEY] for doc in await vector.ainvoke(query)}
        hybrid = [doc.metadata[ID_KEY] for doc in await system.asearch(query)]
        self.assertEqual([id_ for id_ in hybrid if id_ not in semantic], [])


class SetupIndexEdgeCaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_index_without_a_single_dense_vector_exits_with_a_message(self) -> None:
        schemas = {
            "documents": {"text": {"type": "string", "full_text_search": {}}},
            "two dense": {**DENSE_1536, "other": {**DENSE_1536["values"], "dimension": 768}},
        }
        for name, fields in schemas.items():
            with self.subTest(schema=name), mock.patch("logging.basicConfig"), mock.patch.object(
                asistente.rag.setup_index, "get_settings", return_value=SETTINGS
            ), mock.patch.object(
                asistente.rag.setup_index, "pinecone_client", return_value=SchemaPinecone(fields)
            ), self.assertRaises(SystemExit):
                await asyncio.to_thread(asistente.rag.setup_index.main)

    async def test_index_created_meanwhile_by_another_process_is_reused(self) -> None:
        class RacingIndexes(FakeIndexes):
            async def exists(self, name: str) -> bool:
                return False

            async def create(self, **kwargs: Any) -> None:
                self.owner.dimension = 1536
                raise ConflictError(f"Resource {kwargs['name']} already exists")

        pc = FakePinecone()
        pc.indexes = RacingIndexes(pc)
        self.assertFalse(await ensure_index(pc, SETTINGS, sleep=no_sleep))

    async def test_existing_index_described_by_the_sdk_is_reused(self) -> None:
        self.assertFalse(await ensure_index(SchemaPinecone(DENSE_1536), SETTINGS, sleep=no_sleep))
        sparse = {"sparse": {"type": "sparse_vector", "metric": "dotproduct"}}
        with self.assertRaisesRegex(ValueError, "dimensión None"):
            await ensure_index(SchemaPinecone(sparse), SETTINGS, sleep=no_sleep)


class IngestEdgeCaseTests(TempDirCase):
    def copy_dataset(self, extra: dict[str, str]) -> tuple[Any, Any]:
        data = self.tmp / "data"
        shutil.copytree(DOCS_DIR, data)
        manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
        for name, text in extra.items():
            (data / name).write_text(text, encoding="utf-8")
            manifest[name] = {"titulo": name, "pagina": f"https://x/{name}", "categorias": ["a"]}
        (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return data, data / "manifest.json"

    async def test_accented_file_name_fails_before_uploading_anything(self) -> None:
        accented = {"índice.md": "# Índice\n\nGuía de la documentación."}
        data, manifest = self.copy_dataset(accented)
        pc = FakePinecone()
        pc.data = SdkValidatingIndex()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings())
        with self.assertRaisesRegex(ValueError, "índice.md"):
            await ingest(data_dir=data, manifest_path=manifest, **kwargs)
        self.assertEqual(pc.data.namespaces, {})

    async def test_index_of_another_dimension_spends_no_embeddings_and_uploads_nothing(self) -> None:
        pc = FakePinecone(dimension=768)
        embeddings = KeywordEmbeddings()
        with self.assertRaisesRegex(ValueError, "768"):
            await ingest(settings=SETTINGS, pc=pc, embeddings=embeddings)
        self.assertEqual((embeddings.embedded, pc.data.namespaces), (0, {}))

    async def test_reingest_leaves_other_namespaces_alone(self) -> None:
        pc = FakePinecone()
        other = {"id": "validators.md#0", "values": [1.0] * 1536, "metadata": {"text": "mío"}}
        await pc.data.upsert(vectors=[other], namespace="otro-ns")
        await ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings())
        self.assertEqual(pc.data.namespaces["otro-ns"], {"validators.md#0": other})

    async def test_reingest_without_changes_is_idempotent(self) -> None:
        pc = FakePinecone()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings())
        first = await ingest(**kwargs)
        before = json.dumps(pc.data.namespaces, sort_keys=True)
        second = await ingest(**kwargs)
        self.assertEqual((second.chunks, second.deleted), (first.chunks, 0))
        self.assertEqual(json.dumps(pc.data.namespaces, sort_keys=True), before)

    async def test_failed_batch_deletes_nothing_already_stored(self) -> None:
        pc = FakePinecone()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings())
        await ingest(**kwargs)
        old = dict(pc.data.namespaces["ns"])
        old["viejo.md#0"] = {"id": "viejo.md#0", "values": [1.0] * 1536, "metadata": {"text": "x"}}
        failing = FailingSecondBatchIndex()
        failing.namespaces = {"ns": dict(old)}
        pc.data = failing
        with mock.patch.object(asistente.rag.ingest, "UPSERT_BATCH", 3), self.assertRaises(ApiError):
            await ingest(**kwargs)
        self.assertEqual(set(failing.namespaces["ns"]), set(old))
        self.assertTrue(failing.closed, "el índice se cierra aunque falle un lote")


class ScriptEdgeCaseTests(IngestedCase):
    async def test_rejected_openai_key_while_ingesting_exits_with_a_message(self) -> None:
        with mock.patch("logging.basicConfig"), mock.patch.object(
            asistente.rag.ingest, "get_settings", return_value=SETTINGS
        ), mock.patch.object(
            asistente.rag.ingest, "pinecone_client", return_value=FakePinecone()
        ), mock.patch.object(
            asistente.rag.ingest, "embeddings_for", return_value=RejectedKeyEmbeddings()
        ), mock.patch("sys.argv", ["ingest"]), self.assertRaises(SystemExit):
            await asyncio.to_thread(asistente.rag.ingest.main)

    async def test_rejected_openai_key_while_evaluating_exits_with_a_message(self) -> None:
        @asynccontextmanager
        async def fake_open_index(settings: Any):
            yield self.pc.data

        with mock.patch("logging.basicConfig"), mock.patch.object(
            asistente.rag.evaluate, "get_settings", return_value=SETTINGS
        ), mock.patch.object(
            asistente.rag.evaluate, "open_index", fake_open_index
        ), mock.patch.object(
            asistente.rag.system, "embeddings_for", return_value=RejectedKeyEmbeddings()
        ), self.assertRaises(SystemExit):
            await asyncio.to_thread(asistente.rag.evaluate.main)


class GoldenSetEdgeCaseTests(TempDirCase):
    def test_invalid_shapes_raise_valueerror(self) -> None:
        path = self.tmp / "golden.json"
        broken_sets = (
            {"pregunta": "p", "documento_id_esperado": "a.md"},
            ["p"],
            [None],
            [{"pregunta": ["p"], "documento_id_esperado": "a.md"}],
            [{"pregunta": "p", "documento_id_esperado": ["a.md", 3]}],
            [{"pregunta": "p", "documento_id_esperado": [""]}],
            [{"pregunta": "p", "documento_id_esperado": {"a.md": 1}}],
        )
        for broken in broken_sets:
            with self.subTest(broken=broken):
                path.write_text(json.dumps(broken), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_golden_set(path)


if __name__ == "__main__":
    unittest.main()
