FROM ghcr.io/astral-sh/uv:0.13.6 AS uv

FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv

# El entorno vive fuera de /app para que el código se pueda reemplazar sin tocar las dependencias.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Primero solo lo que define las dependencias: esta capa se reutiliza mientras no cambien.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY asistente ./asistente
COPY data_tienda ./data_tienda
RUN uv sync --frozen --no-dev

# /data guarda el checkpointer; el volumen nombrado hereda este dueño.
RUN useradd --create-home --uid 1000 app && mkdir /data && chown app:app /data
USER app

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

# Un solo worker: el lock que serializa los turnos de un hilo vive en el proceso.
CMD ["uvicorn", "asistente.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
