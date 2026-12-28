"""Supervisor con un modelo guionado: delegación en orden, tope, errores de agentes y persistencia."""

import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from openai import OpenAIError

from asistente.runner import ANSWER, OBSERVATION, config_for, run_turn
from asistente.supervisor.graph import build_sistema, limite_recursion
from tests.fakes import FakeRAG, ScriptedChatModel, answer, calls
from tests.settings_fixtures import make_settings

QUESTION = "¿Puede el cliente 102 devolver su último pedido?"
TODAY = date(2026, 11, 25)


def delegate(agent: str, task: str):
    return calls((f"delegar_a_{agent}", {"tarea": task}))


def pedidos_lookup() -> list:
    return [
        delegate("pedidos", "Fecha y estado del último pedido del cliente 102"),
        calls(("buscar_cliente", {"cliente_id": 102})),
        calls(("buscar_pedidos", {"cuenta": "CTA-8K2M"})),
        answer("El último pedido es P-5042, del 2026-11-21, en camino."),
    ]


def policy_lookup() -> list:
    return [
        delegate("conocimiento", "Plazo y condiciones para devolver un pedido"),
        calls(("buscar_politicas", {"consulta": "plazo de devolución"})),
        answer("Se devuelve hasta 30 días desde la entrega (devoluciones.md, Plazos)."),
    ]


def system(model, rag=None, checkpointer=None, **overrides):
    settings = make_settings(fecha_referencia=TODAY, **overrides)
    graph = build_sistema(model, rag or FakeRAG(), checkpointer, settings=settings)
    return graph, settings


async def ask(graph, settings, question=QUESTION, thread="hilo-1"):
    return await run_turn(graph, question, thread, recursion_limit=limite_recursion(settings))


def system_texts(model: ScriptedChatModel) -> list[str]:
    return [p[0].text for p in model.prompts if isinstance(p[0], SystemMessage)]


class SupervisorFlowTest(unittest.IsolatedAsyncioTestCase):
    async def test_delegates_to_pedidos_then_conocimiento_then_answers(self):
        final = "Todavía no: el pedido P-5042 está en camino; el plazo corre desde la entrega."
        model = ScriptedChatModel(script=[*pedidos_lookup(), *policy_lookup(), answer(final)])
        graph, settings = system(model, checkpointer=InMemorySaver())

        turn = await ask(graph, settings)

        self.assertEqual(turn.answer, final)
        self.assertEqual(turn.agents_used, ["pedidos", "conocimiento"])
        self.assertFalse(turn.stopped_by_limit)
        self.assertEqual(model.bound_tools, ["delegar_a_conocimiento", "delegar_a_pedidos"])
        observed = [(s["agente"], s["herramienta"]) for s in turn.steps if s["tipo"] == OBSERVATION]
        self.assertEqual(
            observed,
            [
                ("pedidos", "buscar_cliente"),
                ("pedidos", "buscar_pedidos"),
                ("pedidos", "pedidos"),
                ("conocimiento", "buscar_politicas"),
                ("conocimiento", "conocimiento"),
            ],
        )
        agents = [s["agente"] for s in turn.steps]
        self.assertEqual(agents[0], "supervisor")
        self.assertEqual(agents[-1], "supervisor")
        self.assertEqual([s["tipo"] for s in turn.steps if s["agente"] == "supervisor"][-1], ANSWER)

    async def test_agents_get_their_own_prompt_and_only_the_task(self):
        model = ScriptedChatModel(script=[*pedidos_lookup(), *policy_lookup(), answer("Listo.")])
        graph, settings = system(model)

        await ask(graph, settings)

        prompts = model.prompts
        self.assertIn("2026-11-25", prompts[0][0].text)
        self.assertIn("delegar_a_pedidos", prompts[0][0].text)
        pedidos_prompt = prompts[1]
        self.assertEqual(
            [m.text for m in pedidos_prompt[1:]], ["Fecha y estado del último pedido del cliente 102"]
        )
        self.assertIn("buscar_cliente", pedidos_prompt[0].text)
        conocimiento_prompt = prompts[5]
        self.assertIn("Respondés solo con lo que dicen", conocimiento_prompt[0].text)
        self.assertNotIn(QUESTION, "\n".join(m.text for m in conocimiento_prompt))
        # El supervisor vio la respuesta de cada agente como observación de su delegación.
        last = prompts[-1]
        replies = [m for m in last if isinstance(m, ToolMessage)]
        self.assertEqual([m.name for m in replies], ["pedidos", "conocimiento"])
        self.assertEqual([m.status for m in replies], ["success", "success"])

    async def test_answers_without_delegating(self):
        model = ScriptedChatModel(script=[answer("¡Hola! ¿En qué te ayudo?")])
        graph, settings = system(model)

        turn = await ask(graph, settings, "Hola")

        self.assertEqual(turn.answer, "¡Hola! ¿En qué te ayudo?")
        self.assertEqual(turn.agents_used, [])
        self.assertEqual([s["tipo"] for s in turn.steps], [ANSWER])
        self.assertEqual(len(model.prompts), 1)

    async def test_the_knowledge_agent_reads_the_rag_it_was_given(self):
        rag = FakeRAG()
        model = ScriptedChatModel(script=[*policy_lookup(), answer("30 días.")])
        graph, settings = system(model, rag)

        await ask(graph, settings, "¿Cuántos días tengo para devolver?")

        self.assertEqual(rag.queries, ["plazo de devolución"])


class DelegationLimitTest(unittest.IsolatedAsyncioTestCase):
    async def test_answers_with_what_it_has_after_the_cap(self):
        model = ScriptedChatModel(
            script=[
                *pedidos_lookup(),
                delegate("pedidos", "otra vez"),
                answer("ok"),
                answer("Con lo que hay."),
            ]
        )
        graph, settings = system(model, max_delegaciones=2)

        turn = await ask(graph, settings)

        self.assertEqual(turn.answer, "Con lo que hay.")
        self.assertIn("Ya usaste todas las delegaciones", system_texts(model)[-1])
        self.assertNotIn("Ya usaste todas las delegaciones", system_texts(model)[0])

    async def test_a_model_that_keeps_delegating_is_forced_to_answer(self):
        model = ScriptedChatModel(
            script=[], loop=("delegar_a_pedidos", {"tarea": "de nuevo"})
        )
        graph, settings = system(model, max_delegaciones=1)

        turn = await ask(graph, settings)

        self.assertFalse(turn.stopped_by_limit)
        self.assertIn("No pude completar la consulta", turn.answer)
        self.assertEqual(turn.agents_used, ["pedidos"])

    async def test_outer_recursion_limit_cuts_the_turn(self):
        model = ScriptedChatModel(script=[], loop=("delegar_a_pedidos", {"tarea": "x"}))
        graph, _ = system(model, max_delegaciones=50)

        turn = await run_turn(graph, QUESTION, "hilo-corte", recursion_limit=4)

        self.assertTrue(turn.stopped_by_limit)
        self.assertIn("No pude resolver", turn.answer)

    async def test_the_counter_restarts_with_each_user_message(self):
        model = ScriptedChatModel(
            script=[*pedidos_lookup(), answer("Primero."), *pedidos_lookup(), answer("Segundo.")]
        )
        graph, settings = system(model, InMemorySaver(), max_delegaciones=1)

        first = await ask(graph, settings)
        second = await ask(graph, settings, "¿y el anterior?")

        self.assertEqual((first.answer, second.answer), ("Primero.", "Segundo."))
        self.assertEqual(second.agents_used, ["pedidos"])
        self.assertNotIn("Ya usaste", system_texts(model)[5])


class AgentFailureTest(unittest.IsolatedAsyncioTestCase):
    async def test_an_agent_that_hits_its_recursion_limit_returns_an_error_observation(self):
        model = ScriptedChatModel(
            script=[
                delegate("pedidos", "Pedidos del cliente 102"),
                calls(("buscar_cliente", {"cliente_id": 102})),
                calls(("buscar_cliente", {"cliente_id": 102})),
                answer("No pude consultar los pedidos."),
            ]
        )
        graph, settings = system(model, recursion_limit=3)

        turn = await ask(graph, settings)

        observation = [s for s in turn.steps if s["tipo"] == OBSERVATION][-1]
        self.assertTrue(observation["error"])
        self.assertIn("no terminó en 3 pasos", observation["resultado"])
        self.assertEqual(turn.answer, "No pude consultar los pedidos.")
        self.assertFalse(turn.stopped_by_limit)

    async def test_an_api_failure_inside_an_agent_returns_an_error_observation(self):
        model = FailingAt(
            {2},
            script=[
                delegate("conocimiento", "Plazo de devolución"),
                answer("No pude consultar las políticas ahora."),
            ],
        )
        graph, settings = system(model)

        turn = await ask(graph, settings)

        error = [s for s in turn.steps if s["tipo"] == OBSERVATION][-1]
        self.assertTrue(error["error"])
        self.assertIn("no está disponible ahora", error["resultado"])
        self.assertNotIn("Fallo interno", error["resultado"])
        self.assertEqual(turn.answer, "No pude consultar las políticas ahora.")

    async def test_a_knowledge_search_error_reaches_the_agent_and_then_the_supervisor(self):
        rag = FakeRAG(error=ValueError("La consulta está vacía"))
        model = ScriptedChatModel(
            script=[
                delegate("conocimiento", "Plazo"),
                calls(("buscar_politicas", {"consulta": "plazo"})),
                answer("Las políticas no están disponibles ahora."),
                answer("No pude verificar la política."),
            ]
        )
        graph, settings = system(model, rag)

        turn = await ask(graph, settings)

        observations = [s for s in turn.steps if s["tipo"] == OBSERVATION]
        self.assertTrue(observations[0]["error"])
        self.assertIn("consulta inválida", observations[0]["resultado"])
        self.assertEqual(turn.answer, "No pude verificar la política.")


class DelegationValidationTest(unittest.IsolatedAsyncioTestCase):
    async def test_an_empty_task_goes_back_to_the_supervisor_as_an_error(self):
        model = ScriptedChatModel(script=[delegate("pedidos", ""), answer("Necesito más datos.")])
        graph, settings = system(model)

        turn = await ask(graph, settings)

        observation = [s for s in turn.steps if s["tipo"] == OBSERVATION][0]
        self.assertTrue(observation["error"])
        self.assertTrue(observation["resultado"].startswith("Error: argumentos inválidos"))
        self.assertEqual(turn.agents_used, [])
        self.assertEqual(turn.answer, "Necesito más datos.")

    async def test_unknown_handoff_and_extra_parallel_calls_get_error_results(self):
        model = ScriptedChatModel(
            script=[
                calls(("delegar_a_pedidos", {"tarea": "uno"}), ("delegar_a_conocimiento", {"tarea": "dos"})),
                answer("Pedidos listo."),
                calls(("borrar_todo", {"x": 1})),
                answer("Final."),
            ]
        )
        graph, settings = system(model)

        turn = await ask(graph, settings)

        errors = [s["resultado"] for s in turn.steps if s["tipo"] == OBSERVATION and s["error"]]
        self.assertEqual(len(errors), 2)
        self.assertIn("de a una por vez", errors[0])
        self.assertIn("borrar_todo no existe", errors[1])
        self.assertEqual(turn.agents_used, ["pedidos"])
        self.assertEqual(turn.answer, "Final.")


class FailingAt(ScriptedChatModel):
    """Falla como una API caída en las llamadas indicadas (1 es la primera)."""

    fail_at: set[int]

    def __init__(self, fail_at: set[int], **kwargs):
        super().__init__(fail_at=fail_at, **kwargs)

    def _reply(self, messages):
        if len(self.prompts) + 1 in self.fail_at:
            self.prompts.append(list(messages))
            raise OpenAIError("Fallo interno de la API")
        return super()._reply(messages)


class PersistenceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.db = str(self.tmp / "checkpoints.sqlite")

    async def test_the_thread_is_read_back_by_a_new_checkpointer(self):
        model = ScriptedChatModel(
            script=[*pedidos_lookup(), answer("El último es P-5042."), answer("Había pagado $62.300.")]
        )
        async with AsyncSqliteSaver.from_conn_string(self.db) as saver:
            graph, settings = system(model, checkpointer=saver)
            await ask(graph, settings, thread="hilo-a")

        async with AsyncSqliteSaver.from_conn_string(self.db) as reopened:
            graph, settings = system(model, checkpointer=reopened)
            before = await graph.aget_state(config_for("hilo-a"))
            turn = await ask(graph, settings, "¿Y cuánto había pagado?", thread="hilo-a")
            after = await graph.aget_state(config_for("hilo-a"))
            other = await graph.aget_state(config_for("otro-hilo"))

        self.assertEqual(len(before.values["messages"]), 4)
        self.assertEqual(before.values["agentes_usados"], ["pedidos"])
        self.assertEqual(turn.answer, "Había pagado $62.300.")
        self.assertEqual(turn.agents_used, [])
        self.assertEqual(len(after.values["messages"]), 6)
        self.assertEqual(after.values["delegaciones"], 0)
        self.assertEqual(other.values, {})
        prompt = "\n".join(m.text for m in model.prompts[-1])
        self.assertIn(QUESTION, prompt)
        self.assertIn("P-5042", prompt)
        self.assertIsInstance(model.prompts[-1][1], HumanMessage)


if __name__ == "__main__":
    unittest.main()
