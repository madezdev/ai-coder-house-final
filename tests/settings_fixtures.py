"""Settings explícitos para los tests: no leen el .env real ni dependen de la máquina."""

from typing import Any

from asistente.settings import Settings

VALUES: dict[str, Any] = {
    "openai_api_key": "sk-test",
    "pinecone_api_key": "pc-test",
    "llm_model": "modelo-de-prueba",
    "index_name": "test-index",
    "pinecone_namespace": "ns",
}


def make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **{**VALUES, **overrides})


SETTINGS = make_settings()
