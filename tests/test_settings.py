"""Settings: el entorno gana sobre el .env, las claves no se imprimen y los valores se validan."""

import logging
from datetime import date
from pathlib import Path
from unittest import mock

import pytest
from pydantic import ValidationError

from asistente import settings as settings_module
from asistente.clientes import configure_logging
from asistente.settings import ROOT, Settings, get_settings
from tests.settings_fixtures import VALUES, make_settings

REQUIRED_ENV = {
    "OPENAI_API_KEY": "sk-env",
    "PINECONE_API_KEY": "pc-env",
    "LLM_MODEL": "modelo-env",
    "INDEX_NAME": "indice-env",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ninguna variable del equipo que corre los tests puede colarse en Settings."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def write_env(tmp_path: Path, **values: str) -> Path:
    path = tmp_path / ".env"
    path.write_text("".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8")
    return path


def test_reads_the_env_file(tmp_path: Path) -> None:
    path = write_env(tmp_path, **REQUIRED_ENV, PINECONE_NAMESPACE="otro-ns")
    settings = Settings(_env_file=path)
    assert settings.llm_model == "modelo-env"
    assert settings.index_name == "indice-env"
    assert settings.pinecone_namespace == "otro-ns"
    assert settings.openai_api_key.get_secret_value() == "sk-env"


def test_environment_wins_over_the_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_env(tmp_path, **REQUIRED_ENV)
    monkeypatch.setenv("LLM_MODEL", "modelo-docker")
    monkeypatch.setenv("TOP_K", "3")
    settings = Settings(_env_file=path)
    assert settings.llm_model == "modelo-docker"
    assert settings.top_k == 3
    assert settings.index_name == "indice-env"


def test_runs_with_only_the_environment_and_no_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in REQUIRED_ENV.items():
        monkeypatch.setenv(name, value)
    assert Settings(_env_file=None).llm_model == "modelo-env"


def test_defaults_are_declared_in_the_settings() -> None:
    settings = make_settings()
    assert settings.pinecone_namespace == "ns"
    defaults = Settings(_env_file=None, **{**VALUES, "pinecone_namespace": "politicas-tienda"})
    assert (defaults.embedding_model, defaults.embedding_dimension) == ("text-embedding-3-small", 1536)
    assert (defaults.index_metric, defaults.pinecone_cloud, defaults.pinecone_region) == (
        "cosine",
        "aws",
        "us-east-1",
    )
    assert (defaults.chunk_size, defaults.chunk_overlap, defaults.top_k) == (600, 80, 5)
    assert defaults.id_prefix == "tienda/"
    assert (defaults.recursion_limit, defaults.max_delegaciones) == (10, 4)
    assert defaults.fecha_referencia is None
    assert defaults.langsmith_api_key is None
    assert defaults.langsmith_tracing is False
    assert defaults.checkpoint_db == ROOT / "checkpoints.sqlite"


def test_secrets_never_show_in_repr_or_str() -> None:
    settings = make_settings(openai_api_key="sk-secreta", langsmith_api_key="ls-secreta")
    for text in (repr(settings), str(settings), settings.model_dump_json()):
        assert "sk-secreta" not in text
        assert "pc-test" not in text
        assert "ls-secreta" not in text
    assert settings.openai_api_key.get_secret_value() == "sk-secreta"


def test_llm_model_has_no_default(tmp_path: Path) -> None:
    values = {key: value for key, value in REQUIRED_ENV.items() if key != "LLM_MODEL"}
    with pytest.raises(ValidationError, match="llm_model"):
        Settings(_env_file=write_env(tmp_path, **values))


def test_an_empty_variable_counts_as_not_set(tmp_path: Path) -> None:
    path = write_env(tmp_path, **{**REQUIRED_ENV, "LLM_REASONING_EFFORT": "", "FECHA_REFERENCIA": ""})
    settings = Settings(_env_file=path)
    assert settings.llm_reasoning_effort is None
    assert settings.fecha_referencia is None
    with pytest.raises(ValidationError, match="llm_model"):
        Settings(_env_file=write_env(tmp_path, **{**REQUIRED_ENV, "LLM_MODEL": " "}))


def test_names_every_missing_key(tmp_path: Path) -> None:
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=write_env(tmp_path, INDEX_NAME="docs"))
    message = str(error.value)
    for field in ("openai_api_key", "pinecone_api_key", "llm_model"):
        assert field in message


@pytest.mark.parametrize("name", ["Docs", "docs_1", "-docs", "a" * 46, ""])
def test_rejects_an_index_name_pinecone_would_refuse(name: str) -> None:
    with pytest.raises(ValidationError, match="index_name"):
        make_settings(index_name=name)


@pytest.mark.parametrize("namespace", ["con espacio", "a" * 65, "ñandú"])
def test_rejects_an_invalid_namespace(namespace: str) -> None:
    with pytest.raises(ValidationError, match="PINECONE_NAMESPACE"):
        make_settings(pinecone_namespace=namespace)


@pytest.mark.parametrize("prefix", ["tienda", "a/b/", "/x/", ""])
def test_rejects_an_id_prefix_without_the_trailing_slash(prefix: str) -> None:
    with pytest.raises(ValidationError, match="ID_PREFIX"):
        make_settings(id_prefix=prefix)


def test_reasoning_effort_is_normalized_and_validated() -> None:
    assert make_settings(llm_reasoning_effort=" None ").llm_reasoning_effort == "none"
    with pytest.raises(ValidationError, match="LLM_REASONING_EFFORT"):
        make_settings(llm_reasoning_effort="turbo")


def test_overlap_has_to_be_smaller_than_the_chunk() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        make_settings(chunk_size=100, chunk_overlap=100)


def test_checkpoint_db_is_relative_to_the_project_unless_absolute(tmp_path: Path) -> None:
    assert make_settings(checkpoint_db="memoria.sqlite").checkpoint_db == ROOT / "memoria.sqlite"
    absolute = tmp_path / "memoria.sqlite"
    assert make_settings(checkpoint_db=absolute).checkpoint_db == absolute


def test_reference_date_and_limits() -> None:
    assert make_settings(fecha_referencia="2026-12-01").fecha_referencia == date(2026, 12, 1)
    for bad in ({"top_k": 0}, {"top_k": 11}, {"max_delegaciones": 0}, {"request_timeout_s": 0}):
        with pytest.raises(ValidationError):
            make_settings(**bad)


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in REQUIRED_ENV.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()


def test_module_has_no_dotenv_dependency() -> None:
    assert "dotenv" not in vars(settings_module)


def test_script_logging_hides_the_http_calls_of_the_sdks() -> None:
    names = ("httpx", "pinecone", "openai")
    levels = {name: logging.getLogger(name).level for name in names}
    try:
        with mock.patch("logging.basicConfig"):
            configure_logging()
        assert all(logging.getLogger(name).level == logging.WARNING for name in names)
    finally:
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)
