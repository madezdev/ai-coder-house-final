"""Errores de la API: todos salen como ErrorResponse, sin trazas ni datos internos."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from openai import OpenAIError
from pinecone.exceptions import PineconeException
from starlette.exceptions import HTTPException as StarletteHTTPException

from asistente.api.schemas import ErrorResponse

logger = logging.getLogger(__name__)

RESPONSES = {
    422: {"model": ErrorResponse, "description": "La entrada no cumple el contrato."},
    503: {"model": ErrorResponse, "description": "OpenAI o Pinecone no están disponibles."},
    504: {"model": ErrorResponse, "description": "La consulta superó el tiempo máximo."},
}


class ApiError(Exception):
    def __init__(self, status: int, codigo: str, detalle: str) -> None:
        super().__init__(detalle)
        self.status = status
        self.codigo = codigo
        self.detalle = detalle


def error_response(status: int, codigo: str, detalle: str) -> JSONResponse:
    return JSONResponse(ErrorResponse(codigo=codigo, detalle=detalle).model_dump(), status_code=status)


async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
    return error_response(exc.status, exc.codigo, exc.detalle)


async def _validacion(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Solo el campo y el motivo: el valor recibido no se devuelve ni se registra.
    campos = "; ".join(
        f"{'.'.join(str(parte) for parte in error['loc'] if parte != 'body')}: {error['msg']}"
        for error in exc.errors()
    )
    return error_response(422, "validacion", campos)


async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    codigo = "no_encontrado" if exc.status_code == 404 else f"http_{exc.status_code}"
    return error_response(exc.status_code, codigo, str(exc.detail))


async def _servicio(_: Request, exc: Exception) -> JSONResponse:
    logger.warning("Servicio externo caído: %s", type(exc).__name__)
    return error_response(
        503, "servicio_no_disponible", "OpenAI o Pinecone no responden; reintentá en unos segundos."
    )


async def _timeout(_: Request, exc: TimeoutError) -> JSONResponse:
    return error_response(504, "tiempo_agotado", "La consulta tardó más del máximo permitido.")


def error_interno(exc: Exception) -> JSONResponse:
    """El 500 genérico: la excepción solo va al log, nunca a la respuesta."""
    logger.error("Error no controlado", exc_info=exc)
    return error_response(500, "error_interno", "Error interno del servidor.")


async def _inesperado(_: Request, exc: Exception) -> JSONResponse:
    return error_interno(exc)


def register_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RequestValidationError, _validacion)
    app.add_exception_handler(StarletteHTTPException, _http)
    app.add_exception_handler(OpenAIError, _servicio)
    app.add_exception_handler(PineconeException, _servicio)
    app.add_exception_handler(TimeoutError, _timeout)
    app.add_exception_handler(Exception, _inesperado)
