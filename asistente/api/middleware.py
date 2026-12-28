"""Ids por request: X-Request-Id para los logs y X-Trace-Id para la traza en LangSmith."""

import logging
import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from asistente.api.errors import error_interno
from asistente.api.registro import request_id_var

logger = logging.getLogger("asistente.api")
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        recibido = request.headers.get("x-request-id", "")
        request_id = recibido if REQUEST_ID_PATTERN.fullmatch(recibido) else uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.trace_id = uuid.uuid4()
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            try:
                response = await call_next(request)
            except Exception as exc:
                # Acá el request_id sigue puesto; el handler de la app corre después del reset.
                response = error_interno(exc)
            response.headers["X-Request-Id"] = request_id
            response.headers["X-Trace-Id"] = str(request.state.trace_id)
            self._registrar(request, response, started)
        finally:
            request_id_var.reset(token)
        return response

    @staticmethod
    def _registrar(request: Request, response: Response, started: float) -> None:
        logger.info(
            "request",
            extra={
                "datos": {
                    "metodo": request.method,
                    "ruta": request.url.path,
                    "status": response.status_code,
                    "duracion_ms": round((time.perf_counter() - started) * 1000),
                    "trace_id": str(request.state.trace_id),
                }
            },
        )
