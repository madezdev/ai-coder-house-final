"""Casos hostiles contra la API y el supervisor: entradas raras, fallas a mitad de turno y fugas."""

import asyncio
import io
import json
import logging

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from asistente.api.app import create_app
from asistente.api.dependencias import Sistema, get_sistema
from asistente.api.registro import JsonFormatter
from asistente.runner import config_for
from asistente.supervisor.graph import build_sistema
from tests.fakes import FakeRAG, ScriptedChatModel, answer, calls
from tests.settings_fixtures import make_settings
from tests.test_api import CHAT, cliente, sistema


class ModeloQueCuelga(ScriptedChatModel):
    """Se queda colgado en las llamadas indicadas (1 = la primera), como un OpenAI que no responde."""

    colgar_en: set[int] = set()

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if len(self.prompts) + 1 in self.colgar_en:
            self.prompts.append(list(messages))
            await asyncio.sleep(30)
        return self._reply(messages)


def sin_respuesta_pendiente(prompt) -> bool:
    respondidas = {m.tool_call_id for m in prompt if isinstance(m, ToolMessage)}
    pedidas = {
        c["id"] for m in prompt if isinstance(m, AIMessage) for c in [*m.tool_calls, *m.invalid_tool_calls]
    }
    return pedidas <= respondidas


# --- Validación de ChatRequest -------------------------------------------------------------


@pytest.mark.parametrize("mensaje", ["​​​", "\x00\x00", "⁠﻿"])
async def test_mensaje_de_solo_caracteres_invisibles_o_de_control_da_422(mensaje):
    async with cliente(sistema()) as http:
        res = await http.post("/v1/chat", json={"mensaje": mensaje, "thread_id": "invisibles"})

    assert res.status_code == 422
    assert res.json()["codigo"] == "validacion"


async def test_mensaje_con_surrogate_suelto_no_da_500():
    # "\ud800" es JSON válido, pero no se puede codificar en UTF-8 al guardar ni al responder.
    raw = '{"thread_id": "surrogate", "mensaje": "hola \\ud800"}'
    async with cliente(sistema()) as http:
        res = await http.post("/v1/chat", content=raw, headers={"Content-Type": "application/json"})

    assert res.status_code == 422
    assert res.json()["codigo"] == "validacion"


@pytest.mark.parametrize("thread_id", ["hilo-١٢٣", "ｈｉｌｏ", "hilo%0A", "../etc", "a" * 64 + "é"])
async def test_thread_id_unicode_o_con_separadores_da_422(thread_id):
    async with cliente(sistema()) as http:
        res = await http.post("/v1/chat", json={**CHAT, "thread_id": thread_id})

    assert res.status_code == 422


@pytest.mark.parametrize("ruta", ["/v1/threads/hilo%0A/mensajes", "/v1/threads/%E2%80%8B/mensajes"])
async def test_historial_con_id_hostil_da_422_uniforme(ruta):
    async with cliente(sistema()) as http:
        res = await http.get(ruta)

    assert res.status_code == 422
    assert res.json()["codigo"] == "validacion"


# --- Fallas a mitad de turno ------------------------------------------------------------------


async def test_timeout_con_el_agente_colgado_deja_el_hilo_usable(tmp_path):
    settings = make_settings(request_timeout_s=0.05)
    modelo = ModeloQueCuelga(
        colgar_en={2},
        script=[
            calls(("delegar_a_conocimiento", {"tarea": "Plazo de devolución"})),
            # la llamada 2 (el agente) se cuelga; el resto es el segundo turno
            answer("Tenés 30 días."),
        ],
    )
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "cp.sqlite")) as saver:
        graph = build_sistema(modelo, FakeRAG(), saver, settings=settings)
        sis = Sistema(graph=graph, settings=settings, checkpointer=saver, fragmentos=7)
        async with cliente(sis) as http:
            primero = await http.post("/v1/chat", json={**CHAT, "thread_id": "colgado"})
            segundo = await http.post("/v1/chat", json={"thread_id": "colgado", "mensaje": "¿y entonces?"})
            historial = await http.get("/v1/threads/colgado/mensajes")

    assert primero.status_code == 504
    assert segundo.status_code == 200, segundo.text
    assert segundo.json()["respuesta"] == "Tenés 30 días."
    assert sin_respuesta_pendiente(modelo.prompts[-1])
    assert [m["rol"] for m in historial.json()["mensajes"]][-1] == "asistente"


async def test_un_error_inesperado_del_rag_no_corrompe_el_hilo():
    modelo = ScriptedChatModel(
        script=[
            calls(("delegar_a_conocimiento", {"tarea": "Plazo"})),
            calls(("buscar_politicas", {"consulta": "plazo"})),
            answer("Segundo turno ok."),
        ]
    )
    rag_roto = FakeRAG(error=KeyError("metadata"))
    sis = sistema(build_sistema(modelo, rag_roto, _saver(), settings=make_settings()))
    async with cliente(sis) as http:
        try:
            await http.post("/v1/chat", json={**CHAT, "thread_id": "rag-roto"})
        except KeyError:
            pass
        segundo = await http.post("/v1/chat", json={"thread_id": "rag-roto", "mensaje": "¿y?"})

    assert segundo.status_code == 200
    assert sin_respuesta_pendiente(modelo.prompts[-1])


def _saver():
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver()


# --- Respuestas del modelo con formas inesperadas -----------------------------------------------


async def test_respuesta_final_vacia_del_supervisor_no_sale_como_respuesta_vacia():
    modelo = ScriptedChatModel(script=[answer("")])
    async with cliente(sistema(build_sistema(modelo, FakeRAG(), _saver(), settings=make_settings()))) as http:
        res = await http.post("/v1/chat", json={**CHAT, "thread_id": "vacia"})

    assert res.status_code == 200
    assert res.json()["respuesta"].strip() != ""


async def test_entero_enorme_anidado_en_la_delegacion_no_rompe_el_checkpoint(tmp_path):
    settings = make_settings()
    modelo = ScriptedChatModel(
        script=[
            calls(("delegar_a_pedidos", {"tarea": "Pedidos", "cliente": {"id": 10**20}})),
            answer("No encuentro ese cliente."),
            answer("No encuentro ese cliente, ¿me confirmás el número?"),
        ]
    )
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "cp.sqlite")) as saver:
        graph = build_sistema(modelo, FakeRAG(), saver, settings=settings)
        sis = Sistema(graph=graph, settings=settings, checkpointer=saver, fragmentos=7)
        async with cliente(sis) as http:
            res = await http.post("/v1/chat", json={**CHAT, "thread_id": "entero"})

    assert res.status_code == 200, res.text


async def test_tarea_de_solo_espacios_no_llega_al_agente():
    modelo = ScriptedChatModel(
        script=[
            calls(("delegar_a_pedidos", {"tarea": "   \n\t "})),
            answer("¿Qué cliente querés consultar?"),
            answer("Respuesta de sobra si el agente se comió la anterior."),
        ]
    )
    sis = sistema(build_sistema(modelo, FakeRAG(), _saver(), settings=make_settings()))
    async with cliente(sis) as http:
        res = await http.post("/v1/chat", json={**CHAT, "thread_id": "tarea-vacia"})

    assert res.status_code == 200
    assert res.json()["agentes_usados"] == []


# --- Tope de delegaciones -------------------------------------------------------------------------


async def test_errores_de_delegacion_repetidos_no_superan_el_tope_ni_el_limite_del_grafo():
    modelo = ScriptedChatModel(script=[], loop=("delegar_a_nadie", {"tarea": "x"}))
    settings = make_settings(max_delegaciones=3)
    sis = sistema(build_sistema(modelo, FakeRAG(), _saver(), settings=settings), max_delegaciones=3)
    async with cliente(sis) as http:
        res = await http.post("/v1/chat", json={**CHAT, "thread_id": "tope"})

    body = res.json()
    assert res.status_code == 200
    assert body["cortado_por_limite"] is False
    assert body["respuesta"]
    assert len(modelo.prompts) == 4


# --- Concurrencia ---------------------------------------------------------------------------------


async def test_dos_requests_simultaneos_al_mismo_hilo_guardan_los_dos_turnos(tmp_path):
    settings = make_settings()
    modelo = ScriptedChatModel(script=[answer("Respuesta A"), answer("Respuesta B")])
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "cp.sqlite")) as saver:
        graph = build_sistema(modelo, FakeRAG(), saver, settings=settings)
        sis = Sistema(graph=graph, settings=settings, checkpointer=saver, fragmentos=7)
        async with cliente(sis) as http:
            a, b = await asyncio.gather(
                http.post("/v1/chat", json={"thread_id": "par", "mensaje": "Pregunta A"}),
                http.post("/v1/chat", json={"thread_id": "par", "mensaje": "Pregunta B"}),
            )
        stored = (await graph.aget_state(config_for("par"))).values["messages"]

    assert (a.status_code, b.status_code) == (200, 200)
    textos = [m.text for m in stored]
    assert {"Pregunta A", "Pregunta B", "Respuesta A", "Respuesta B"} <= set(textos)


# --- Fugas en errores y logs ------------------------------------------------------------------------


async def test_validacion_no_devuelve_el_valor_recibido_en_ningun_campo():
    secreto = "valor-SECRETO-de-prueba"
    async with cliente(sistema()) as http:
        res = await http.post(
            "/v1/chat",
            json={"thread_id": f"{secreto}!", "mensaje": secreto},
            headers={"X-Escenario": secreto * 5},
        )

    assert res.status_code == 422
    assert "SECRETO" not in res.text


async def test_error_interno_no_expone_la_excepcion_y_lleva_request_id():
    class Revienta:
        def astream(self, *a, **k):
            return self._s()

        async def _s(self):
            raise RuntimeError("password=hunter2 en /srv/app/db.py")
            yield

    app = create_app()
    app.dependency_overrides[get_sistema] = lambda: sistema(Revienta())
    transporte = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    salida = io.StringIO()
    handler = logging.StreamHandler(salida)
    handler.setFormatter(JsonFormatter())
    errores = logging.getLogger("asistente.api.errors")
    errores.addHandler(handler)
    try:
        async with httpx.AsyncClient(transport=transporte, base_url="http://test") as http:
            res = await http.post("/v1/chat", json=CHAT, headers={"X-Request-Id": "req-ataque-1"})
    finally:
        errores.removeHandler(handler)

    assert res.status_code == 500
    assert res.json()["codigo"] == "error_interno"
    assert "hunter2" not in res.text
    # El 500 es el error que más hace falta correlacionar con su log.
    assert res.headers.get("X-Request-Id") == "req-ataque-1"
    log = json.loads(salida.getvalue().splitlines()[0])
    assert log["request_id"] == "req-ataque-1"


async def test_historial_no_muestra_pasos_internos_ni_resultados_de_tools():
    async with cliente(sistema()) as http:
        await http.post("/v1/chat", json={**CHAT, "thread_id": "interno"})
        res = await http.get("/v1/threads/interno/mensajes")

    texto = res.text
    assert "delegar_a_" not in texto
    assert "Hasta 30 días desde la entrega." not in texto  # reporte del agente al supervisor


# --- Ingesta con --si-vacio ---------------------------------------------------------------------------


async def test_si_vacio_completa_una_ingesta_que_se_corto_a_mitad():
    from pinecone.exceptions import PineconeException

    from tests.fake_pinecone import FakePinecone, KeywordEmbeddings
    from tests.rag_fixtures import ingest

    settings = make_settings(chunk_size=50, chunk_overlap=10)  # 102 fragmentos: dos lotes de upsert
    pc = FakePinecone()
    upsert_real = pc.data.upsert
    lotes = 0

    async def upsert_que_se_corta(**kwargs):
        nonlocal lotes
        lotes += 1
        if lotes == 2:
            raise PineconeException("conexión cortada en el segundo lote")
        await upsert_real(**kwargs)

    pc.data.upsert = upsert_que_se_corta
    with pytest.raises(PineconeException):
        await ingest(settings=settings, pc=pc, embeddings=KeywordEmbeddings())
    pc.data.upsert = upsert_real

    result = await ingest(settings=settings, pc=pc, embeddings=KeywordEmbeddings(), si_vacio=True)

    assert len(pc.data.namespaces["ns"]) == 102, f"skipped={result.skipped}"
