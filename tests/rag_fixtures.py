"""Mini dataset de documentación que usan los tests del RAG en lugar del dataset real."""

from functools import partial
from pathlib import Path

from asistente.rag import ingest as _ingest
from tests.fake_pinecone import no_sleep

DOCS_DIR = Path(__file__).parent / "fixtures" / "docs"
MANIFEST = DOCS_DIR / "manifest.json"

ingest = partial(_ingest.ingest, data_dir=DOCS_DIR, manifest_path=MANIFEST, sleep=no_sleep)


def load_pages(data_dir: Path = DOCS_DIR, manifest_path: Path = MANIFEST):
    return _ingest.load_pages(data_dir, manifest_path)
