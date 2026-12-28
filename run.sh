#!/usr/bin/env bash
# Levanta el asistente y espera a que esté listo.
#   ./run.sh         con Docker (ingesta + API)
#   ./run.sh local   sin Docker, con uv
set -euo pipefail

cd "$(dirname "$0")"

PORT="${API_PORT:-8000}"
URL="http://localhost:${PORT}"
ESPERA_S=180

if [[ ! -f .env ]]; then
  echo "Falta el archivo .env. Creálo con:" >&2
  echo "  cp .env.example .env" >&2
  echo "y completá OPENAI_API_KEY, PINECONE_API_KEY e INDEX_NAME." >&2
  exit 1
fi

esperar_ready() {
  echo "Esperando a ${URL}/ready (hasta ${ESPERA_S} s)..."
  for ((i = 0; i < ESPERA_S; i += 2)); do
    if curl -fsS -o /dev/null "${URL}/ready" 2>/dev/null; then
      echo "Listo. Documentación: ${URL}/docs"
      return 0
    fi
    sleep 2
  done
  echo "La API no quedó lista a tiempo." >&2
  return 1
}

if [[ "${1:-}" == "local" ]]; then
  uv run python -m asistente.rag.setup_index
  uv run python -m asistente.rag.ingest --si-vacio
  uv run uvicorn asistente.api.app:app --host 127.0.0.1 --port "${PORT}" &
  servidor=$!
  trap 'kill "${servidor}" 2>/dev/null || true' EXIT INT TERM
  esperar_ready
  wait "${servidor}"
else
  API_PORT="${PORT}" docker compose up --build -d
  esperar_ready || {
    docker compose logs --tail 40 ingesta api >&2
    exit 1
  }
fi
