"""Chat model, trace files and the demo script end to end with a scripted model."""

import argparse
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asistente import demo
from asistente.clientes import chat_model_for
from asistente.runner import ACTION, ANSWER, OBSERVATION, Turn
from asistente.trace import format_log, format_step, write_trace
from tests.fakes import FakeRAG, ScriptedChatModel, answer, calls
from tests.settings_fixtures import make_settings


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def env(self, text: str) -> Path:
        path = self.tmp / ".env"
        path.write_text(text, encoding="utf-8")
        return path


class ChatModelTest(unittest.TestCase):
    def test_chat_model_uses_temperature_or_reasoning_effort(self):
        plain = chat_model_for(make_settings(llm_model="gpt-4o-mini", request_timeout_s=12))
        self.assertEqual((plain.model_name, plain.temperature), ("gpt-4o-mini", 0))
        self.assertEqual(plain.request_timeout, 12)
        self.assertIsNone(plain.reasoning_effort)
        reasoning = chat_model_for(make_settings(llm_model="gpt-6-luna", llm_reasoning_effort="none"))
        self.assertEqual(reasoning.reasoning_effort, "none")
        self.assertIsNone(reasoning.temperature)


class TraceTest(TempDirTestCase):
    def turn(self) -> Turn:
        steps = [
            {
                "paso": 1,
                "tipo": ACTION,
                "razonamiento": "Busco la cuenta.",
                "llamadas": [
                    {"herramienta": "buscar_cliente", "args": {"cliente_id": 102}, "id": "c1"}
                ],
                "tokens": None,
            },
            {
                "paso": 2,
                "tipo": OBSERVATION,
                "herramienta": "buscar_cliente",
                "id": "c1",
                "resultado": "Error: no existe",
                "error": True,
            },
            {"paso": 3, "tipo": ANSWER, "texto": "¿Qué número?", "tokens": None},
        ]
        return Turn("hilo-1", "¿Y el cliente?", "¿Qué número?", steps, False, 0.5)

    def test_steps_read_as_thought_action_observation_answer(self):
        lines = [format_step(step) for step in self.turn().steps]
        self.assertEqual(lines[0].splitlines()[0], " 1. Razonamiento: Busco la cuenta.")
        self.assertIn('Acción: buscar_cliente({"cliente_id": 102})', lines[0])
        self.assertEqual(lines[1], " 2. Observación con error [buscar_cliente]: Error: no existe")
        self.assertEqual(lines[2], " 3. Respuesta: ¿Qué número?")

    def test_writes_json_and_log_with_every_turn(self):
        meta = {"hilo": "hilo-1", "modelo": "fake"}
        json_path, log_path = write_trace(self.tmp / "trazas", "hilo-1", meta, [self.turn()])
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["modelo"], "fake")
        self.assertEqual(len(payload["turnos"][0]["steps"]), 3)
        self.assertEqual(log_path.read_text(encoding="utf-8"), format_log(meta, [self.turn()]))
        self.assertIn("(1 llamadas a herramientas, 0.5 s)", log_path.read_text(encoding="utf-8"))


class DemoTest(TempDirTestCase):
    def test_runs_both_questions_in_one_thread_and_saves_the_trace(self):
        model = ScriptedChatModel(
            script=[
                calls(("delegar_a_pedidos", {"tarea": "Último pedido del cliente 102"})),
                calls(("buscar_cliente", {"cliente_id": 102})),
                calls(("buscar_pedidos", {"cuenta": "CTA-8K2M"})),
                answer("El último es P-5042, en camino."),
                calls(("delegar_a_conocimiento", {"tarea": "Plazo de devolución"})),
                calls(("buscar_politicas", {"consulta": "plazo de devolución"})),
                answer("30 días desde la entrega."),
                answer("Todavía no puede: el pedido está en camino."),
                answer("Había pagado $62.300."),
            ]
        )
        settings = make_settings(checkpoint_db=self.tmp / "checkpoints.sqlite")
        with (
            mock.patch.object(demo, "TRACES_DIR", self.tmp / "trazas"),
            self.assertLogs("asistente.demo", level="INFO"),
        ):
            demo.asyncio.run(demo.run_questions("demo-test", settings, model, FakeRAG()))

        payload = json.loads((self.tmp / "trazas" / "demo-test.json").read_text(encoding="utf-8"))
        first, follow_up = payload["turnos"]
        self.assertEqual([first["question"], follow_up["question"]], list(demo.QUESTIONS))
        self.assertEqual(first["agentes_usados"], ["pedidos", "conocimiento"])
        self.assertEqual(follow_up["agentes_usados"], [])
        self.assertIn("62.300", follow_up["answer"])
        self.assertEqual(payload["mensajes_en_el_hilo"], 8)
        self.assertNotIn(str(self.tmp), payload["checkpointer"])
        self.assertTrue((self.tmp / "trazas" / "demo-test.log").is_file())
        # The follow-up was answered from the thread that the reopened checkpointer read back.
        self.assertIn(demo.QUESTIONS[0], "\n".join(m.text for m in model.prompts[-1]))

    def test_thread_id_cannot_leave_the_traces_folder(self):
        self.assertEqual(demo.thread_id_arg("demo-102"), "demo-102")
        for bad in ("../fuera", "a/b", "", "x" * 65):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                demo.thread_id_arg(bad)


if __name__ == "__main__":
    unittest.main()
