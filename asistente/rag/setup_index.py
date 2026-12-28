"""Creates the serverless index when it is missing and checks that an existing one fits.

``python -m asistente.rag.setup_index``
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from pinecone import AsyncPinecone, ConflictError, ServerlessSpec
from pinecone.exceptions import PineconeException

from asistente.clientes import configure_logging, pinecone_client
from asistente.settings import Settings, get_settings

logger = logging.getLogger(__name__)

READY_TIMEOUT_S = 180.0
POLL_INTERVAL_S = 3.0


async def ensure_index(
    pc: AsyncPinecone,
    settings: Settings,
    *,
    timeout_s: float = READY_TIMEOUT_S,
    poll_s: float = POLL_INTERVAL_S,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> bool:
    """Asegura que el índice exista, calce con los embeddings y esté listo. True si lo creó."""
    name = settings.index_name
    if await pc.indexes.exists(name):
        check_index(await pc.indexes.describe(name), settings)
        created = False
    else:
        logger.info(
            "Creando el índice %s (serverless, %s %s)",
            name,
            settings.pinecone_cloud,
            settings.pinecone_region,
        )
        try:
            await pc.indexes.create(
                name=name,
                dimension=settings.embedding_dimension,
                metric=settings.index_metric,
                spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
                timeout=-1,
            )
            created = True
        except ConflictError:
            # Otro proceso lo creó entre exists y create.
            check_index(await pc.indexes.describe(name), settings)
            created = False
    await wait_until_ready(pc, name, timeout_s=timeout_s, poll_s=poll_s, sleep=sleep)
    return created


def check_index(description: Any, settings: Settings) -> None:
    """Vectors of another width cannot be stored, and another metric changes the ranking."""
    try:
        dimension = description.dimension
    except AttributeError as exc:
        # The SDK raises when the index has no single dense vector field.
        raise ValueError(
            f"El índice {description.name} no guarda un único vector denso: usa otro INDEX_NAME"
        ) from exc
    if dimension != settings.embedding_dimension:
        raise ValueError(
            f"El índice {description.name} tiene dimensión {dimension} y "
            f"{settings.embedding_model} genera {settings.embedding_dimension}: "
            "usa otro INDEX_NAME o borra ese índice"
        )
    if description.metric != settings.index_metric:
        raise ValueError(
            f"El índice {description.name} usa la métrica {description.metric} y no {settings.index_metric}"
        )


async def wait_until_ready(
    pc: AsyncPinecone,
    name: str,
    *,
    timeout_s: float,
    poll_s: float,
    sleep: Callable[[float], Awaitable[None]],
) -> None:
    waited = 0.0
    while not (status := (await pc.indexes.describe(name)).status).ready:
        if status.state == "InitializationFailed":
            raise ValueError(f"Pinecone no pudo inicializar el índice {name}")
        if waited >= timeout_s:
            raise TimeoutError(f"El índice {name} no quedó listo en {timeout_s:.0f} s")
        await sleep(poll_s)
        waited += poll_s


async def run(settings: Settings) -> tuple[bool, Any]:
    async with pinecone_client(settings) as pc:
        created = await ensure_index(pc, settings)
        return created, await pc.indexes.describe(settings.index_name)


def main() -> None:
    configure_logging()
    try:
        created, description = asyncio.run(run(get_settings()))
    except (ValueError, TimeoutError, PineconeException) as exc:
        raise SystemExit(f"No se pudo preparar el índice: {exc}") from exc
    state = "creado" if created else "ya existía"
    print(
        f"Índice {description.name} {state}: {description.dimension} dimensiones, "
        f"métrica {description.metric}, listo"
    )


if __name__ == "__main__":
    main()
