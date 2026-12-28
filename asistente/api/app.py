"""La app FastAPI: arma el sistema una vez al arrancar y lo cierra en orden al apagar.

    uvicorn asistente.api.app:app --port 8000

Un solo worker: el lock que serializa los turnos de un hilo vive en el proceso.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from asistente.api.dependencias import Sistema
from asistente.api.errors import register_handlers
from asistente.api.middleware import RequestContextMiddleware
from asistente.api.registro import configure_api_logging
from asistente.api.routes import router
from asistente.clientes import chat_model_for, open_index
from asistente.observabilidad import enviar_trazas, exportar_langsmith
from asistente.rag.system import RAGSystem
from asistente.settings import get_settings
from asistente.supervisor.graph import build_sistema

logger = logging.getLogger(__name__)


async def _armar(stack: AsyncExitStack) -> Sistema:
    settings = get_settings()
    trazando = exportar_langsmith(settings)
    logger.info("LangSmith %s", f"activo, proyecto {settings.langsmith_project}" if trazando else "apagado")
    index = await stack.enter_async_context(open_index(settings))
    rag = await RAGSystem.create(settings, index)
    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    saver = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)))
    graph = build_sistema(chat_model_for(settings), rag, saver, settings=settings)
    return Sistema(graph=graph, settings=settings, checkpointer=saver, fragmentos=len(rag.bm25.docs))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_api_logging()
    async with AsyncExitStack() as stack:
        app.state.sistema = await _armar(stack)
        logger.info("Sistema listo con %d fragmentos", app.state.sistema.fragmentos)
        try:
            yield
        finally:
            app.state.sistema = None
            await enviar_trazas()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Asistente de soporte",
        version="0.1.0",
        description="Supervisor multiagente (pedidos y políticas) con memoria por hilo y trazas en LangSmith",
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    register_handlers(app)
    app.include_router(router)
    return app


app = create_app()
