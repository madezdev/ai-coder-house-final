"""Configuración única del proyecto: variables de entorno y, en su defecto, el archivo .env.

Las variables de entorno ganan sobre el .env, así el mismo código corre en Docker sin archivo.
"""

import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_tienda"
MANIFEST_PATH = DATA_DIR / "manifest.json"
GOLDEN_SET_PATH = DATA_DIR / "golden_set.json"
TRACES_DIR = ROOT / "trazas"

# Dos consultas cuestan cinco pasos (modelo, tools, modelo, tools, modelo); diez dejan lugar
# para un reintento tras un error y aun así cortan a un modelo que no deja de pedir herramientas.
DEFAULT_RECURSION_LIMIT = 10
INDEX_NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?$")
NAMESPACE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ID_PREFIX_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}/$")
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # Una variable vacía (LLM_REASONING_EFFORT=) cuenta como no definida.
        env_ignore_empty=True,
    )

    # SecretStr mantiene las claves fuera de repr, logs y trazas.
    openai_api_key: SecretStr = Field(min_length=1)
    pinecone_api_key: SecretStr = Field(min_length=1)
    langsmith_api_key: SecretStr | None = None

    # Sin default a propósito: el modelo se elige en el entorno, no en el código.
    llm_model: str = Field(min_length=1)
    llm_reasoning_effort: str | None = None
    request_timeout_s: float = Field(default=60.0, gt=0)
    recursion_limit: int = Field(default=DEFAULT_RECURSION_LIMIT, ge=2)

    index_name: str
    pinecone_namespace: str = "politicas-tienda"
    pinecone_cloud: Literal["aws", "gcp", "azure"] = "aws"
    # Única región que el plan Starter gratuito permite para índices serverless.
    pinecone_region: str = "us-east-1"
    index_metric: Literal["cosine", "euclidean", "dotproduct"] = "cosine"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = Field(default=1536, ge=1)
    # Todo id que escribe el proyecto empieza con esto, así limpiar o leer el namespace
    # nunca toca vectores ajenos.
    id_prefix: str = "tienda/"
    chunk_size: int = Field(default=200, ge=50)
    chunk_overlap: int = Field(default=30, ge=0)
    top_k: int = Field(default=5, ge=1, le=10)

    checkpoint_db: Path = Path("checkpoints.sqlite")
    max_delegaciones: int = Field(default=4, ge=1)
    fecha_referencia: date | None = None

    langsmith_tracing: bool = False
    langsmith_project: str = "asistente-soporte"
    # Según la región de la cuenta (p. ej. https://aws.api.smith.langchain.com); una clave no sirve en otra.
    langsmith_endpoint: str | None = None

    @field_validator("openai_api_key", "pinecone_api_key", "langsmith_api_key", mode="before")
    @classmethod
    def _strip_keys(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("llm_model", "index_name", "pinecone_namespace", "id_prefix", mode="before")
    @classmethod
    def _strip_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("index_name")
    @classmethod
    def _valid_index_name(cls, value: str) -> str:
        if not INDEX_NAME_PATTERN.match(value):
            raise ValueError(
                f"INDEX_NAME={value!r} no es válido: Pinecone acepta minúsculas, números y "
                "guiones, hasta 45 caracteres"
            )
        return value

    @field_validator("pinecone_namespace")
    @classmethod
    def _valid_namespace(cls, value: str) -> str:
        if not NAMESPACE_PATTERN.match(value):
            raise ValueError(f"PINECONE_NAMESPACE={value!r} no es válido")
        return value

    @field_validator("id_prefix")
    @classmethod
    def _valid_id_prefix(cls, value: str) -> str:
        if not ID_PREFIX_PATTERN.match(value):
            raise ValueError(f"ID_PREFIX={value!r} no es válido: letras, números, - o _ y termina en /")
        return value

    @field_validator("llm_reasoning_effort", mode="before")
    @classmethod
    def _valid_effort(cls, value: object) -> object:
        if value is None:
            return None
        effort = str(value).strip().lower()
        if effort not in REASONING_EFFORTS:
            raise ValueError(
                f"LLM_REASONING_EFFORT={effort!r} no es válido: usa {', '.join(REASONING_EFFORTS)}"
            )
        return effort

    @field_validator("checkpoint_db")
    @classmethod
    def _checkpoint_inside_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else ROOT / value

    @model_validator(mode="after")
    def _overlap_fits_chunk(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP tiene que ser menor que CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
