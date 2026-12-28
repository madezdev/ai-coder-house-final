"""Corre los escenarios de la entrega contra la API y guarda un resumen en trazas/.

    uv run python -m asistente.escenarios [--url http://localhost:8000]
    uv run python -m asistente.escenarios --despues-de-reinicio

Cada pregunta viaja con X-Escenario, así la traza de LangSmith queda etiquetada. Para probar que el
hilo sobrevive a un reinicio: correr todo, ``docker compose restart api`` y volver a correr con
--despues-de-reinicio, que repite el seguimiento en el hilo del escenario 3.
"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import httpx

from asistente.settings import TRACES_DIR

RESUMEN_MAX = 220
TIMEOUT_S = 240

PEDIDO_102 = "¿Puede el cliente 102 devolver su último pedido?"
SEGUIMIENTO = "¿Y cuánto había pagado por ese pedido?"


@dataclass(frozen=True)
class Escenario:
    numero: int
    nombre: str
    pregunta: str
    hilo_de: int | None = None  # continúa el hilo de otro escenario


ESCENARIOS = (
    Escenario(1, "politica", "¿Cuál es el plazo de devolución de un producto?"),
    Escenario(2, "pedidos-102", "¿Qué pedidos tiene el cliente 102?"),
    Escenario(3, "devolucion-102", PEDIDO_102),
    Escenario(4, "seguimiento", SEGUIMIENTO, hilo_de=3),
    Escenario(5, "ambiguo-bruno", "¿Qué pedidos tiene Bruno?"),
    Escenario(6, "fuera-de-dominio", "¿Me recomendás una receta de tarta de manzana?"),
)


@dataclass
class Resultado:
    numero: int
    nombre: str
    thread_id: str
    pregunta: str
    status: int
    agentes_usados: list[str]
    respuesta: str
    trace_id: str
    duracion_s: float


def resumir(texto: str) -> str:
    plano = " ".join(texto.split())
    return plano if len(plano) <= RESUMEN_MAX else plano[: RESUMEN_MAX - 1] + "…"


def mostrar(resultado: Resultado) -> None:
    print(f"\n[{resultado.numero}] {resultado.nombre} (hilo {resultado.thread_id})")
    print(f"  Pregunta: {resultado.pregunta}")
    print(f"  Agentes:  {', '.join(resultado.agentes_usados) or 'ninguno'}")
    print(f"  Respuesta: {resumir(resultado.respuesta)}")
    print(f"  trace_id: {resultado.trace_id}  ({resultado.duracion_s} s, HTTP {resultado.status})")


async def preguntar(
    http: httpx.AsyncClient, escenario: Escenario, thread_id: str, corrida: str
) -> Resultado:
    res = await http.post(
        "/v1/chat",
        json={"thread_id": thread_id, "mensaje": escenario.pregunta},
        headers={"X-Escenario": f"{escenario.nombre}-{corrida}"},
    )
    trace_id = res.headers.get("X-Trace-Id", "")
    if res.status_code != 200:
        error = res.json() if res.headers.get("content-type", "").startswith("application/json") else {}
        return Resultado(
            escenario.numero, escenario.nombre, thread_id, escenario.pregunta, res.status_code,
            [], f"Error {error.get('codigo', '')}: {error.get('detalle', res.text[:120])}", trace_id, 0.0,
        )  # fmt: skip
    cuerpo = res.json()
    return Resultado(
        escenario.numero, escenario.nombre, thread_id, escenario.pregunta, res.status_code,
        cuerpo["agentes_usados"], cuerpo["respuesta"], cuerpo["trace_id"], cuerpo["duracion_s"],
    )  # fmt: skip


def ultimo_resumen(carpeta: Path) -> dict:
    archivos = sorted(carpeta.glob("escenarios-????????-??????.json"))
    if not archivos:
        raise SystemExit("No hay un resumen previo en trazas/: corré primero los escenarios completos.")
    return json.loads(archivos[-1].read_text(encoding="utf-8"))


async def historial(http: httpx.AsyncClient, thread_id: str) -> int:
    res = await http.get(f"/v1/threads/{thread_id}/mensajes")
    return len(res.json()["mensajes"]) if res.status_code == 200 else 0


async def correr(url: str, *, despues_de_reinicio: bool, carpeta: Path) -> list[Resultado]:
    corrida = datetime.now().strftime("%Y%m%d%H%M%S")
    hilos: dict[int, str] = {}
    escenarios = ESCENARIOS
    if despues_de_reinicio:
        previo = ultimo_resumen(carpeta)
        hilos = {r["numero"]: r["thread_id"] for r in previo["resultados"]}
        escenarios = tuple(e for e in ESCENARIOS if e.hilo_de)
    resultados: list[Resultado] = []
    async with httpx.AsyncClient(base_url=url, timeout=TIMEOUT_S) as http:
        for escenario in escenarios:
            thread_id = hilos.get(escenario.hilo_de or 0) or f"esc{escenario.numero}-{corrida}"
            if despues_de_reinicio:
                print(f"El hilo {thread_id} tiene {await historial(http, thread_id)} mensajes guardados.")
            resultado = await preguntar(http, escenario, thread_id, corrida)
            hilos[escenario.numero] = thread_id
            resultados.append(resultado)
            mostrar(resultado)
    return resultados


def guardar(carpeta: Path, url: str, resultados: list[Resultado], despues_de_reinicio: bool) -> Path:
    carpeta.mkdir(parents=True, exist_ok=True)
    ahora = datetime.now()
    sufijo = "-reinicio" if despues_de_reinicio else ""
    ruta = carpeta / f"escenarios-{ahora:%Y%m%d-%H%M%S}{sufijo}.json"
    resumen = {
        "fecha": ahora.isoformat(timespec="seconds"),
        "url": url,
        "despues_de_reinicio": despues_de_reinicio,
        "resultados": [asdict(r) for r in resultados],
    }
    ruta.write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    return ruta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000", help="base de la API")
    parser.add_argument(
        "--despues-de-reinicio",
        action="store_true",
        help="repite solo el seguimiento (escenario 4) en el hilo del escenario 3 del último resumen",
    )
    args = parser.parse_args()
    try:
        resultados = asyncio.run(
            correr(args.url, despues_de_reinicio=args.despues_de_reinicio, carpeta=TRACES_DIR)
        )
    except httpx.TransportError as exc:
        raise SystemExit(f"No se pudo hablar con {args.url}: {exc!r}. ¿Está levantada la API?") from exc
    ruta = guardar(TRACES_DIR, args.url, resultados, args.despues_de_reinicio)
    print(f"\nResumen guardado en {ruta}")
    sys.exit(0 if all(r.status == 200 for r in resultados) else 1)


if __name__ == "__main__":
    main()
