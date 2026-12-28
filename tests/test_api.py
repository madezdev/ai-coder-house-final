"""API sin red: el sistema real con un modelo guionado, o un grafo que falla a propósito."""

import asyncio
import uuid
from contextlib import asynccontextmanager

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from openai import OpenAIError

from asistente.api.app import create_app
from asistente.api.dependencias import Sistema, get_sistema
from asistente.observabilidad import config_de_traza, exportar_langsmith
from asistente.supervisor.graph import build_sistema
from tests.fakes import FakeRAG, ScriptedChatModel, answer, calls
from tests.settings_fixtures import make_settings

CHAT = {"mensaje": "¿Cuál es el plazo de devolución?"}


def politicas_script() -> list:
    return [
        calls(("delegar_a_conocimiento", {"tarea": "Plazo de devolución"})),
        calls(("buscar_politicas", {"consulta": "plazo de devolución"})),
        answer("Hasta 30 días desde la entrega."),
        answer("Tenés 30 días desde la entrega para devolverlo."),
    ]


def sistema(graph=None, *, fragmentos=7, **overrides) -> Sistema:
    settings = make_settings(**overrides)
    saver = InMemorySaver()
    graph = graph or build_sistema(
        ScriptedChatModel(script=politicas_script()), FakeRAG(), saver, settings=settings
    )
    return Sistema(graph=graph, settings=settings, checkpointer=saver, fragmentos=fragmentos)


class GrafoQueFalla:
    def __init__(self, error: BaseException | None = None, demora: float = 0):
        self.error, self.demora = error, demora

    def astream(self, *args, **kwargs):
        return self._stream()

    async def _stream(self):
        await asyncio.sleep(self.demora)
        if self.error:
            raise self.error
        return
        yield


@asynccontextmanager
async def cliente(sis: Sistema):
    app = create_app()
    app.dependency_overrides[get_sistema] = lambda: sis
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
        yield http


async def test_chat_devuelve_respuesta_agentes_y_trace_id():
    async with cliente(sistema()) as http:
        res = await http.post(
            "/v1/chat", json={**CHAT, "thread_id": "hilo-1"}, headers={"X-Escenario": "politica"}
        )

    body = res.json()
    assert res.status_code == 200
    assert body["respuesta"] == "Tenés 30 días desde la entrega para devolverlo."
    assert body["agentes_usados"] == ["conocimiento"]
    assert body["thread_id"] == "hilo-1"
    assert body["cortado_por_limite"] is False
    assert {paso["tipo"] for paso in body["pasos"]} >= {"accion", "observacion", "respuesta"}
    assert res.headers["X-Trace-Id"] == body["trace_id"]
    assert uuid.UUID(body["trace_id"])
    assert res.headers["X-Request-Id"]


async def test_chat_sin_thread_id_genera_uno():
    async with cliente(sistema()) as http:
        res = await http.post("/v1/chat", json=CHAT)

    assert uuid.UUID(res.json()["thread_id"])


@pytest.mark.parametrize(
    "body",
    [
        {"mensaje": ""},
        {"mensaje": "   "},
        {"mensaje": "x" * 1001},
        {},
        {**CHAT, "thread_id": "hilo\nfalso"},
        {**CHAT, "thread_id": "hilo-1\n"},
        {**CHAT, "thread_id": "a" * 65},
    ],
)
async def test_entrada_invalida_da_422_uniforme(body):
    async with cliente(sistema()) as http:
        res = await http.post("/v1/chat", json=body)

    assert res.status_code == 422
    assert res.json()["codigo"] == "validacion"
    assert "x" * 50 not in res.text


async def test_historial_solo_trae_usuario_y_respuestas_finales():
    async with cliente(sistema()) as http:
        await http.post("/v1/chat", json={**CHAT, "thread_id": "hilo-2"})
        res = await http.get("/v1/threads/hilo-2/mensajes")

    assert res.status_code == 200
    assert res.json()["mensajes"] == [
        {"rol": "usuario", "texto": CHAT["mensaje"]},
        {"rol": "asistente", "texto": "Tenés 30 días desde la entrega para devolverlo."},
    ]


async def test_historial_de_hilo_inexistente_da_404():
    async with cliente(sistema()) as http:
        res = await http.get("/v1/threads/no-existe/mensajes")

    assert res.status_code == 404
    assert res.json()["codigo"] == "no_encontrado"


async def test_falla_de_openai_da_503_sin_detalles_internos():
    graph = GrafoQueFalla(OpenAIError("sk-secreto agotó la cuota"))
    async with cliente(sistema(graph)) as http:
        res = await http.post("/v1/chat", json=CHAT)

    assert res.status_code == 503
    assert res.json()["codigo"] == "servicio_no_disponible"
    assert "sk-secreto" not in res.text


async def test_consulta_lenta_da_504():
    graph = GrafoQueFalla(demora=5)
    async with cliente(sistema(graph, request_timeout_s=0.02)) as http:
        res = await http.post("/v1/chat", json=CHAT)

    assert res.status_code == 504
    assert res.json()["codigo"] == "tiempo_agotado"


async def test_health_y_ready():
    async with cliente(sistema()) as http:
        assert (await http.get("/health")).json() == {"estado": "vivo", "fragmentos": None}
        ready = await http.get("/ready")

    assert ready.status_code == 200
    assert ready.json()["fragmentos"] == 7


async def test_ready_da_503_con_rag_vacio():
    async with cliente(sistema(fragmentos=0)) as http:
        res = await http.get("/ready")

    assert res.status_code == 503
    assert res.json()["codigo"] == "rag_vacio"


async def test_sin_sistema_armado_da_503():
    app = create_app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
        res = await http.get("/ready")

    assert res.status_code == 503
    assert res.json()["codigo"] == "iniciando"


def test_openapi_documenta_ejemplos_y_errores():
    schema = create_app().openapi()

    assert schema["components"]["schemas"]["ChatRequest"]["examples"]
    assert set(schema["paths"]["/v1/chat"]["post"]["responses"]) >= {"200", "422", "503", "504"}


def test_exportar_langsmith_no_pisa_variables_existentes():
    settings = make_settings(
        langsmith_tracing=True, langsmith_api_key="ls-nueva", langsmith_project="desde-settings"
    )
    entorno = {"LANGSMITH_PROJECT": "ya-definido"}

    assert exportar_langsmith(settings, entorno) is True
    assert entorno["LANGSMITH_PROJECT"] == "ya-definido"
    assert entorno["LANGSMITH_API_KEY"] == "ls-nueva"
    assert entorno["LANGSMITH_TRACING"] == "true"


def test_exportar_langsmith_no_hace_nada_sin_tracing_o_sin_clave():
    for overrides in ({"langsmith_tracing": False, "langsmith_api_key": "ls"}, {"langsmith_tracing": True}):
        entorno: dict[str, str] = {}
        assert exportar_langsmith(make_settings(**overrides), entorno) is False
        assert entorno == {}


def test_config_de_traza_lleva_run_id_tags_y_metadata():
    trace_id = uuid.uuid4()
    config = config_de_traza(trace_id, "hilo-1", "req-1", "politica")

    assert config["run_id"] == trace_id
    assert config["run_name"] == "chat"
    assert config["tags"] == ["api", "soporte"]
    assert config["metadata"] == {"thread_id": "hilo-1", "request_id": "req-1", "escenario": "politica"}


async def test_el_run_raiz_lleva_el_trace_id_el_nombre_los_tags_y_la_metadata():
    from langchain_core.tracers.context import collect_runs

    from asistente.runner import run_turn

    trace_id = uuid.uuid4()
    sis = sistema()
    config = config_de_traza(trace_id, "hilo-t", "req-t", "politica")
    with collect_runs() as cb:
        await run_turn(sis.graph, CHAT["mensaje"], "hilo-t", config_extra=config)

    raiz = next(run for run in cb.traced_runs if run.name == "chat")
    assert (raiz.id, raiz.name, raiz.tags) == (trace_id, "chat", ["api", "soporte"])
    assert raiz.metadata["request_id"] == "req-t"
    assert raiz.metadata["thread_id"] == "hilo-t"
