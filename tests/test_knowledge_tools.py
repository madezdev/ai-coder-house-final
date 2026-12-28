"""buscar_politicas con un RAG falso, y los schemas Pydantic de las tools: errores como texto."""

import json
import unittest

import httpx
from langchain_core.documents import Document
from openai import APIConnectionError
from pinecone.exceptions import PineconeException

from asistente.conocimiento.schemas import Fragmento
from asistente.conocimiento.tools import crear_buscar_politicas
from asistente.pedidos.schemas import BuscarClienteInput, Cliente, ResumenPedidos
from asistente.pedidos.tools import buscar_cliente, buscar_pedidos
from tests.fakes import POLICY, FakeRAG
from tests.test_tools import tool_message


def search(rag: FakeRAG, **args):
    tool = crear_buscar_politicas(rag)
    return tool.ainvoke({"name": tool.name, "args": args, "id": "call_test", "type": "tool_call"})


class BuscarPoliticasTest(unittest.IsolatedAsyncioTestCase):
    async def test_returns_fragments_with_source_title_section_and_text(self):
        rag = FakeRAG()
        message = await search(rag, consulta="plazo de devolución")
        fragments = [Fragmento.model_validate(item) for item in json.loads(message.text)]
        self.assertEqual(rag.queries, ["plazo de devolución"])
        self.assertEqual(
            fragments[0],
            Fragmento(
                fuente="devoluciones.md",
                titulo="Devoluciones",
                seccion="Plazos",
                texto=POLICY.page_content,
            ),
        )
        self.assertEqual(message.status, "success")

    async def test_no_match_is_an_empty_list_not_an_error(self):
        message = await search(FakeRAG(documents=[]), consulta="criptomonedas")
        self.assertEqual((message.text, message.status), ("[]", "success"))

    async def test_missing_metadata_does_not_break_the_answer(self):
        message = await search(FakeRAG(documents=[Document(page_content="texto")]), consulta="x")
        self.assertEqual(json.loads(message.text)[0]["fuente"], "")

    async def test_each_tool_is_bound_to_its_own_rag(self):
        first, second = FakeRAG(), FakeRAG()
        await search(first, consulta="uno")
        await search(second, consulta="dos")
        self.assertEqual((first.queries, second.queries), (["uno"], ["dos"]))

    async def test_schema_violations_come_back_as_error_text(self):
        for args in ({}, {"consulta": ""}, {"consulta": "x" * 1001}, {"consulta": 5}):
            with self.subTest(args=args):
                rag = FakeRAG()
                message = await search(rag, **args)
                self.assertEqual(message.status, "error")
                self.assertTrue(message.text.startswith("Error: argumentos inválidos"))
                self.assertEqual(rag.queries, [])

    async def test_blank_query_is_an_error_text(self):
        rag = FakeRAG(error=ValueError("La consulta está vacía"))
        message = await search(rag, consulta="   ")
        self.assertEqual(message.status, "error")
        self.assertIn("consulta inválida", message.text)

    async def test_service_failures_become_error_text_without_internals(self):
        failures = (
            PineconeException("host pinecone.internal caído"),
            APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/embeddings")),
            TimeoutError("secreto-interno"),
        )
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                message = await search(FakeRAG(error=failure), consulta="devoluciones")
                self.assertEqual(message.status, "error")
                self.assertTrue(message.text.startswith("Error: el servicio de búsqueda"))
                self.assertNotIn("interno", message.text)

    async def test_unexpected_errors_are_not_hidden(self):
        with self.assertRaises(KeyError):
            await search(FakeRAG(error=KeyError("bug")), consulta="devoluciones")


class PedidosSchemasTest(unittest.TestCase):
    def test_tools_expose_the_explicit_schemas(self):
        self.assertIs(buscar_cliente.args_schema, BuscarClienteInput)
        fields = BuscarClienteInput.model_fields
        self.assertTrue(all(field.description for field in fields.values()))
        self.assertIn("CTA-XXXX", buscar_pedidos.args_schema.model_fields["cuenta"].description)

    def test_outputs_are_models_serialized_to_json(self):
        customer = Cliente.model_validate_json(buscar_cliente.invoke({"cliente_id": 102}))
        self.assertEqual(customer.cuenta, "CTA-8K2M")
        summary = ResumenPedidos.model_validate_json(buscar_pedidos.invoke({"cuenta": "CTA-8K2M"}))
        self.assertEqual(summary.pedidos[-1].id, "P-5042")
        self.assertEqual(summary.pedidos[-1].fecha.isoformat(), "2026-11-21")

    def test_wrong_types_are_error_text_not_exceptions(self):
        cases = (
            (buscar_cliente, {"cliente_id": "abc"}),
            (buscar_cliente, {"nombre": ["Ana"]}),
            (buscar_pedidos, {}),
            (buscar_pedidos, {"cuenta": 102}),
        )
        for tool, args in cases:
            with self.subTest(tool=tool.name, args=args):
                message = tool_message(tool, **args)
                self.assertEqual(message.status, "error")
                self.assertTrue(message.text.startswith("Error: argumentos inválidos"))


if __name__ == "__main__":
    unittest.main()
