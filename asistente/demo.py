"""Demo del sistema completo: la pregunta del TP y una de seguimiento en el mismo hilo, con traza en trazas/.

    python -m asistente.demo [--hilo demo-102]

Cada turno abre de nuevo el checkpointer SQLite, así que el seguimiento solo conoce la primera
pregunta si el estado del hilo se leyó de disco.
"""

import argparse
import asyncio
import logging
import re
from datetime import datetime

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from asistente.agentes.react import CONTEXT_MAX_TOKENS
from asistente.clientes import chat_model_for, configure_logging, open_index
from asistente.rag.system import RAGSystem
from asistente.runner import Turn, config_for, run_turn
from asistente.settings import TRACES_DIR, Settings, get_settings
from asistente.supervisor.graph import build_sistema, limite_recursion
from asistente.trace import format_step, write_trace

QUESTIONS = (
    "¿Puede el cliente 102 devolver su último pedido?",
    "¿Y cuánto había pagado por ese pedido?",
)
THREAD_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

logger = logging.getLogger("asistente.demo")


def thread_id_arg(value: str) -> str:
    if not THREAD_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError("usa letras, números, guiones o guiones bajos")
    return value


async def run_questions(
    thread_id: str, settings: Settings, llm: BaseChatModel, rag_system: RAGSystem
) -> None:
    started = datetime.now().isoformat(timespec="seconds")
    turns: list[Turn] = []
    for question in QUESTIONS:
        async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
            graph = build_sistema(llm, rag_system, saver, settings=settings)
            logger.info("\nPregunta (hilo %s): %s", thread_id, question)
            turn = await run_turn(
                graph,
                question,
                thread_id,
                recursion_limit=limite_recursion(settings),
                on_step=lambda step: logger.info(format_step(step)),
            )
            turns.append(turn)
            stored = await graph.aget_state(config_for(thread_id))
        meta = {
            "fecha": started,
            "hilo": thread_id,
            "modelo": settings.llm_model,
            "max_delegaciones": settings.max_delegaciones,
            "recursion_limit_agentes": settings.recursion_limit,
            "contexto_max_tokens": CONTEXT_MAX_TOKENS,
            "checkpointer": f"AsyncSqliteSaver ({settings.checkpoint_db.name})",
            "mensajes_en_el_hilo": len(stored.values["messages"]),
        }
        # Se escribe después de cada turno: si el seguimiento falla, queda la traza del primero.
        json_path, log_path = write_trace(TRACES_DIR, thread_id, meta, turns)
    logger.info("\nTraza: %s y %s", json_path, log_path)


async def run_demo(thread_id: str) -> None:
    settings = get_settings()
    async with open_index(settings) as index:
        rag_system = await RAGSystem.create(settings, index)
        await run_questions(thread_id, settings, chat_model_for(settings), rag_system)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--hilo",
        type=thread_id_arg,
        default=f"demo-{datetime.now():%Y%m%d-%H%M%S}",
        help="thread_id de la conversación; también nombra los archivos de la traza",
    )
    configure_logging()
    asyncio.run(run_demo(parser.parse_args().hilo))


if __name__ == "__main__":
    main()
