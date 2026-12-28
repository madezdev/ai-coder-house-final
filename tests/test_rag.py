"""Pinecone RAG with a Pinecone and embeddings that live in memory: no test calls an API."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import tiktoken

from asistente.rag import RAGSystem
from asistente.rag.evaluate import (
    GoldenItem,
    evaluate,
    format_report,
    load_golden_set,
    precision_at_k,
    recall_at_k,
)
from asistente.rag.ingest import (
    heading_positions,
    namespace_is_complete,
    section_for,
    split_pages,
    to_records,
)
from asistente.rag.retrievers import (
    ID_KEY,
    TEXT_KEY,
    PineconeRetriever,
    load_namespace_documents,
    record_to_document,
)
from asistente.rag.setup_index import ensure_index
from asistente.rag.system import clean_query
from asistente.settings import GOLDEN_SET_PATH, MANIFEST_PATH
from tests.fake_pinecone import FakeAsyncIndex, FakePinecone, KeywordEmbeddings, no_sleep
from tests.rag_fixtures import ingest, load_pages
from tests.settings_fixtures import SETTINGS, make_settings

ENCODING = tiktoken.get_encoding("cl100k_base")
PREFIX = SETTINGS.id_prefix


class TempDirCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def write_dataset(self, pages: dict[str, str]) -> tuple[Path, Path]:
        data = self.tmp / "data"
        data.mkdir(exist_ok=True)
        manifest = {}
        for name, text in pages.items():
            (data / name).write_text(text, encoding="utf-8")
            manifest[name] = {"titulo": name, "pagina": f"https://x/{name}", "categorias": ["a"]}
        (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return data, data / "manifest.json"


class SetupIndexTests(unittest.IsolatedAsyncioTestCase):
    async def test_creates_a_serverless_index_for_the_embeddings_and_waits(self) -> None:
        pc = FakePinecone(ready_after=2)
        sleeps: list[float] = []

        async def record_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        self.assertTrue(await ensure_index(pc, SETTINGS, sleep=record_sleep))
        (call,) = pc.created
        self.assertEqual((call["dimension"], call["metric"]), (1536, "cosine"))
        self.assertEqual((call["spec"].cloud, call["spec"].region), ("aws", "us-east-1"))
        self.assertEqual(len(sleeps), 2)

    async def test_index_shape_comes_from_the_settings(self) -> None:
        pc = FakePinecone()
        settings = make_settings(
            embedding_dimension=768, index_metric="dotproduct", pinecone_region="eu-west-1"
        )
        await ensure_index(pc, settings, sleep=no_sleep)
        (call,) = pc.created
        self.assertEqual((call["dimension"], call["metric"]), (768, "dotproduct"))
        self.assertEqual(call["spec"].region, "eu-west-1")

    async def test_reuses_an_index_with_the_same_shape(self) -> None:
        pc = FakePinecone(dimension=1536)
        self.assertFalse(await ensure_index(pc, SETTINGS, sleep=no_sleep))
        self.assertEqual(pc.created, [])

    async def test_refuses_an_index_of_another_dimension(self) -> None:
        with self.assertRaisesRegex(ValueError, "768.*1536"):
            await ensure_index(FakePinecone(dimension=768), SETTINGS, sleep=no_sleep)

    async def test_gives_up_when_the_index_never_gets_ready(self) -> None:
        pc = FakePinecone(ready_after=1_000)
        with self.assertRaises(TimeoutError):
            await ensure_index(pc, SETTINGS, timeout_s=9, poll_s=3, sleep=no_sleep)


class ChunkingTests(TempDirCase):
    def test_dataset_chunks_fit_the_size_and_pinecone_metadata(self) -> None:
        chunks = split_pages(load_pages(), SETTINGS)
        self.assertGreater(len(chunks), 5)
        self.assertEqual(len({chunk.id for chunk in chunks}), len(chunks))
        vectors = KeywordEmbeddings().embed_documents(["x"] * len(chunks))
        records = to_records(chunks, vectors, SETTINGS)
        for chunk, record in zip(chunks, records, strict=True):
            with self.subTest(chunk=chunk.id):
                tokens = len(ENCODING.encode(chunk.page_content, disallowed_special=()))
                self.assertLessEqual(tokens, SETTINGS.chunk_size)
                self.assertTrue(chunk.id.startswith(PREFIX))
                self.assertTrue(any(char.isalnum() for char in chunk.page_content))
                metadata = record["metadata"]
                self.assertEqual(metadata[TEXT_KEY], chunk.page_content)
                self.assertTrue(metadata["pagina"].startswith("https://"))
                self.assertTrue(metadata["categorias"])
                self.assertNotIn(None, metadata.values())

    def test_chunk_size_and_prefix_come_from_the_settings(self) -> None:
        small = make_settings(chunk_size=100, chunk_overlap=10, id_prefix="otro/")
        chunks = split_pages(load_pages(), small)
        self.assertGreater(len(chunks), len(split_pages(load_pages(), SETTINGS)))
        self.assertTrue(all(chunk.id.startswith("otro/") for chunk in chunks))

    def test_headings_inside_code_blocks_are_python_comments(self) -> None:
        text = "# Título\n\n```python\n# comentario\nx = 1\n```\n\n## Sección\n"
        self.assertEqual([title for _, title in heading_positions(text)], ["Título", "Sección"])

    def test_section_is_the_first_heading_inside_the_chunk(self) -> None:
        headings = [(0, "A"), (100, "B"), (300, "C")]
        self.assertEqual(section_for(headings, 80, 250, "doc"), "B")
        self.assertEqual(section_for(headings, 120, 250, "doc"), "B")
        self.assertEqual(section_for([], 0, 10, "doc"), "doc")

    def test_heading_anchor_is_not_part_of_the_section(self) -> None:
        self.assertEqual(heading_positions("## Field validators {#fv}\n")[0][1], "Field validators")

    def test_manifest_must_cover_exactly_the_files(self) -> None:
        data, manifest = self.write_dataset({"a.md": "# A\n\ntexto"})
        (data / "b.md").write_text("# B\n\notro", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "b.md"):
            load_pages(data, manifest)
        (data / "b.md").unlink()
        entries = json.loads(manifest.read_text())
        entries["c.md"] = entries["a.md"]
        manifest.write_text(json.dumps(entries))
        with self.assertRaisesRegex(ValueError, "c.md"):
            load_pages(data, manifest)


class IngestTests(TempDirCase):
    async def test_uploads_every_chunk_with_its_text_in_batches(self) -> None:
        pc = FakePinecone()
        result = await ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings())
        stored = pc.data.namespaces["ns"]
        self.assertEqual(len(stored), result.chunks)
        self.assertTrue(all(size <= 100 for size in pc.data.upsert_sizes))
        record = stored[f"{PREFIX}validators.md#0"]
        self.assertEqual(record["metadata"]["fuente"], "validators.md")
        self.assertIn("validators", record["metadata"]["pagina"])
        self.assertNotIn("otro-ns", pc.data.namespaces)
        self.assertTrue(pc.data.closed, "el cliente del índice se cierra al terminar")

    async def test_reingest_removes_chunks_of_a_page_that_got_shorter(self) -> None:
        long_page = "\n\n".join(f"## Parte {i}\n\n" + "palabra " * 300 for i in range(4))
        data, manifest = self.write_dataset({"a.md": long_page})
        pc = FakePinecone()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings())
        first = await ingest(data_dir=data, manifest_path=manifest, **kwargs)
        (data / "a.md").write_text("## Parte 0\n\ncorto", encoding="utf-8")
        second = await ingest(data_dir=data, manifest_path=manifest, **kwargs)
        self.assertGreater(first.chunks, 1)
        self.assertEqual(second.deleted, first.chunks - 1)
        self.assertEqual(list(pc.data.namespaces["ns"]), [f"{PREFIX}a.md#0"])

    async def test_vectors_of_someone_else_in_the_namespace_are_left_alone(self) -> None:
        pc = FakePinecone()
        foreign = {"id": "otro/doc#0", "values": [1.0] * 1536, "metadata": {"text": "ajeno"}}
        await pc.data.upsert(vectors=[foreign], namespace="ns")
        result = await ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings())
        self.assertEqual(result.deleted, 0)
        self.assertIn("otro/doc#0", pc.data.namespaces["ns"])
        loaded = {doc.id for doc in await load_namespace_documents(pc.data, "ns", PREFIX)}
        self.assertNotIn("otro/doc#0", loaded)
        self.assertEqual(len(loaded), result.chunks)

    async def test_embeddings_of_another_width_are_not_uploaded(self) -> None:
        pc = FakePinecone()
        with self.assertRaisesRegex(ValueError, "768 dimensiones"):
            await ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(768))
        self.assertEqual(pc.data.namespaces, {})


class SiVacioTests(unittest.IsolatedAsyncioTestCase):
    async def test_does_nothing_when_the_namespace_already_has_project_vectors(self) -> None:
        pc = FakePinecone()
        await ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings())
        before = json.dumps(pc.data.namespaces, sort_keys=True)
        embeddings = KeywordEmbeddings()
        result = await ingest(settings=SETTINGS, pc=pc, embeddings=embeddings, si_vacio=True)
        self.assertTrue(result.skipped)
        self.assertEqual(embeddings.embedded, 0)
        self.assertEqual(json.dumps(pc.data.namespaces, sort_keys=True), before)

    async def test_ingests_when_the_namespace_is_empty(self) -> None:
        pc = FakePinecone()
        result = await ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), si_vacio=True)
        self.assertFalse(result.skipped)
        self.assertEqual(len(pc.data.namespaces["ns"]), result.chunks)

    async def test_vectors_of_someone_else_do_not_count_as_ingested(self) -> None:
        pc = FakePinecone()
        foreign = {"id": "otro/doc#0", "values": [1.0] * 1536, "metadata": {"text": "ajeno"}}
        await pc.data.upsert(vectors=[foreign], namespace="ns")
        self.assertFalse(await namespace_is_complete(pc.data, SETTINGS, {"tienda/doc#0"}))
        result = await ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), si_vacio=True)
        self.assertFalse(result.skipped)


class IngestedCase(unittest.IsolatedAsyncioTestCase):
    """El dataset de prueba en un índice falso, como lo dejaría python -m asistente.rag.ingest."""

    async def asyncSetUp(self) -> None:
        self.pc = FakePinecone()
        self.embeddings = KeywordEmbeddings()
        await ingest(settings=SETTINGS, pc=self.pc, embeddings=self.embeddings)

    async def system(self, **kwargs: Any) -> RAGSystem:
        vector = PineconeRetriever(index=self.pc.data, embeddings=self.embeddings, namespace="ns")
        documents = await load_namespace_documents(self.pc.data, "ns", PREFIX)
        return RAGSystem(vector, documents, k=SETTINGS.top_k, **kwargs)


class RetrieverTests(IngestedCase):
    async def test_vector_retriever_rebuilds_the_text_from_metadata(self) -> None:
        retriever = PineconeRetriever(index=self.pc.data, embeddings=self.embeddings, namespace="ns")
        docs = await retriever.ainvoke("discriminated union")
        self.assertEqual(len(docs), min(10, len(self.pc.data.namespaces["ns"])))
        self.assertIn("union", docs[0].page_content.lower())
        scores = [doc.metadata["score"] for doc in docs]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(docs[0].metadata[ID_KEY], docs[0].id)
        self.assertNotIn(TEXT_KEY, docs[0].metadata)

    async def test_loads_the_whole_namespace_across_pages_and_fetch_batches(self) -> None:
        docs = await load_namespace_documents(self.pc.data, "ns", PREFIX)
        self.assertEqual(len(docs), len(self.pc.data.namespaces["ns"]))
        self.assertTrue(all(size <= 100 for size in self.pc.data.fetch_sizes))

    async def test_a_vector_without_text_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "x#0"):
            record_to_document("x#0", {"fuente": "x.md"})


class RAGSystemTests(IngestedCase):
    async def test_returns_the_top_five_without_repeating_chunks(self) -> None:
        system = await self.system()
        docs = await system.asearch("¿Cómo funciona un field_validator con mode='before'?")
        ids = [doc.metadata[ID_KEY] for doc in docs]
        self.assertEqual(len(ids), 5)
        self.assertEqual(len(set(ids)), 5)
        self.assertEqual(docs[0].metadata["fuente"], "validators.md")

    async def test_create_builds_the_system_from_the_settings_and_the_index(self) -> None:
        with mock.patch("asistente.rag.system.embeddings_for", return_value=self.embeddings):
            system = await RAGSystem.create(make_settings(top_k=3), self.pc.data)
        docs = await system.asearch("discriminated union")
        self.assertEqual(len(docs), 3)
        expected = {"fuente", "titulo", "pagina", "categorias", "seccion", ID_KEY}
        self.assertEqual(expected - docs[0].metadata.keys(), set())

    async def test_bm25_finds_an_exact_identifier(self) -> None:
        docs = await (await self.system()).asearch_bm25("AliasChoices")
        self.assertEqual(docs[0].metadata["fuente"], "alias.md")
        self.assertIn("AliasChoices", docs[0].page_content)

    async def test_fusion_keeps_what_only_one_retriever_found(self) -> None:
        system = await self.system()
        query = "AliasChoices strict"
        hybrid = {doc.metadata[ID_KEY] for doc in await system.asearch(query)}
        lexical = {doc.metadata[ID_KEY] for doc in (await system.asearch_bm25(query))[:2]}
        semantic = {doc.metadata[ID_KEY] for doc in (await system.asearch_vector(query))[:2]}
        self.assertTrue(lexical & hybrid)
        self.assertTrue(semantic & hybrid)

    async def test_empty_namespace_and_bad_queries(self) -> None:
        retriever = PineconeRetriever(index=FakeAsyncIndex(), embeddings=self.embeddings, namespace="x")
        with self.assertRaisesRegex(ValueError, "ingest"):
            RAGSystem(retriever, [], k=5)
        for query, error in (("  ¿? ", ValueError), ("a" * 1001, ValueError), (None, TypeError)):
            with self.subTest(query=str(query)[:10]), self.assertRaises(error):
                clean_query(query)  # type: ignore[arg-type]


class MetricsTests(TempDirCase):
    def test_precision_and_recall_at_k(self) -> None:
        relevant = frozenset({"a.md"})
        retrieved = ["a.md", "b.md", "a.md", "c.md", "d.md", "a.md"]
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 5), 0.4)
        self.assertEqual(recall_at_k(retrieved, relevant, 5), 1.0)
        self.assertEqual(recall_at_k(["b.md"] * 5 + ["a.md"], relevant, 5), 0.0)
        self.assertEqual(recall_at_k(["a.md"], frozenset({"a.md", "b.md"}), 5), 0.5)
        self.assertEqual(precision_at_k(["a.md"], relevant, 5), 0.2)

    def test_golden_set_asks_about_pages_of_the_store_dataset(self) -> None:
        items = load_golden_set()
        pages = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(GOLDEN_SET_PATH.parent, MANIFEST_PATH.parent)
        self.assertEqual(len(items), 8)
        for item in items:
            self.assertTrue(item.esperados <= pages.keys(), item.esperados)

    def test_golden_set_validation(self) -> None:
        path = self.tmp / "golden.json"
        path.write_text(json.dumps([{"pregunta": "p", "documento_id_esperado": ["a.md", "b.md"]}]))
        self.assertEqual(load_golden_set(path)[0].esperados, {"a.md", "b.md"})
        for broken in ([], [{"pregunta": "p"}], [{"pregunta": " ", "documento_id_esperado": "a"}]):
            with self.subTest(broken=broken):
                path.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):
                    load_golden_set(path)

    async def test_report_averages_each_mode(self) -> None:
        items = [GoldenItem("uno", frozenset({"a.md"})), GoldenItem("dos", frozenset({"b.md"}))]

        async def fixed(query: str) -> list[SimpleNamespace]:
            return [SimpleNamespace(metadata={"fuente": "a.md"})] * 5

        report = await evaluate("Fijo", fixed, items, 5)
        self.assertEqual((report.precision, report.recall), (0.5, 0.5))
        text = format_report([report], 5)
        self.assertIn("Fijo", text)
        self.assertIn("0.50", text)


if __name__ == "__main__":
    unittest.main()
