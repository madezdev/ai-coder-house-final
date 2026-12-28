# Asistente de soporte con RAG y agentes

Trabajo final del curso AI Coder. Las entregas anteriores están en [ai-coder-house](https://github.com/madezdev/ai-coder-house), [ai-coder-house-rag-pinecone](https://github.com/madezdev/ai-coder-house-rag-pinecone) (pre-entrega 4) y [ai-coder-house-agente-langgraph](https://github.com/madezdev/ai-coder-house-agente-langgraph) (pre-entrega 5).

Un asistente de soporte para Casa Ceibo, una tienda simulada. Junta las dos pre-entregas en un solo sistema: el RAG híbrido (BM25 + vectores sobre Pinecone) pasa a ser el agente de `conocimiento`, que responde con las políticas de la tienda, y el agente ReAct de pedidos pasa a ser el agente de `pedidos`. Arriba hay un supervisor que decide a cuál delegar, o a los dos. Una API FastAPI lo expone, cada conversación se guarda en SQLite y cada consulta deja una traza en LangSmith. Todo corre de forma asíncrona.

Un ejemplo: "¿Puede el cliente 102 devolver su último pedido?" no se resuelve con un solo agente. Hace falta la fecha y el estado del pedido P-5042 (en camino), que sabe `pedidos`, y la política de devoluciones (el plazo cuenta desde la entrega), que sabe `conocimiento`. El supervisor delega en los dos y arma la respuesta.

## Instalación

Se requiere Docker con Compose, una clave de OpenAI y una cuenta de [Pinecone](https://app.pinecone.io) (alcanza el plan gratuito Starter). LangSmith es opcional.

```bash
cp .env.example .env
```

Completa las claves en `.env`. El archivo está excluido de Git. Una variable definida en el sistema o en Docker gana sobre lo que diga el `.env`.

```bash
./run.sh
```

Una sola instrucción: construye la imagen, crea el índice de Pinecone si falta, sube las políticas solo si el namespace está vacío, levanta la API y espera a que `/ready` responda. Al terminar imprime la URL de la documentación interactiva (`http://localhost:8000/docs`).

Si el puerto 8000 está ocupado, elegí otro: `API_PORT=8010 ./run.sh`. La API se publica solo en `127.0.0.1`: no tiene autenticación y cada consulta usa tu clave de OpenAI, así que no conviene exponerla a la red.

Para correr sin Docker (necesita [uv](https://docs.astral.sh/uv/) y Python 3.12):

```bash
./run.sh local
```

| Variable | Descripción |
| --- | --- |
| `OPENAI_API_KEY` | Obligatoria. Chat y embeddings |
| `PINECONE_API_KEY` | Obligatoria |
| `LANGSMITH_API_KEY` | Opcional. Solo para las trazas |
| `LLM_MODEL` | Obligatoria, sin valor por defecto en el código: el modelo se elige en el entorno. El ejemplo usa `gpt-4o-mini` |
| `LLM_REASONING_EFFORT` | Solo para modelos de razonamiento: `none`, `low`, `medium`, `high`, `xhigh` o `max`. Vacía, el modelo corre con `temperature=0` |
| `REQUEST_TIMEOUT_S` | Timeout de cada llamada a OpenAI y a Pinecone; por defecto 60 |
| `RECURSION_LIMIT` | Pasos máximos de cada agente ReAct; por defecto 10 |
| `INDEX_NAME` | Obligatoria. Nombre del índice: minúsculas, números y guiones |
| `PINECONE_NAMESPACE` | Por defecto `politicas-tienda` |
| `PINECONE_CLOUD`, `PINECONE_REGION` | Por defecto `aws` y `us-east-1`, la única región serverless del plan gratuito |
| `INDEX_METRIC` | Por defecto `cosine` |
| `ID_PREFIX` | Prefijo de los ids de los vectores de este proyecto, termina en `/`; por defecto `tienda/`. Evita tocar vectores ajenos del mismo namespace |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION` | Por defecto `text-embedding-3-small` y 1536; tienen que coincidir con el índice |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Tokens por fragmento y solape; por defecto 200 y 30 |
| `TOP_K` | Fragmentos que devuelve cada búsqueda, de 1 a 10; por defecto 5 |
| `CHECKPOINT_DB` | Archivo SQLite de las conversaciones. En Docker vale `/data/checkpoints.sqlite`, dentro del volumen `checkpoints` |
| `MAX_DELEGACIONES` | Delegaciones máximas por consulta; por defecto 4 |
| `FECHA_REFERENCIA` | Fecha "de hoy" (AAAA-MM-DD) para las políticas con plazos; vacía usa la real |
| `LANGSMITH_TRACING` | `true` para enviar trazas; por defecto `false` |
| `LANGSMITH_PROJECT` | Proyecto de LangSmith; por defecto `asistente-soporte` |
| `LANGSMITH_ENDPOINT` | Depende de la región de la cuenta: `https://aws.api.smith.langchain.com` si entrás por `aws.smith.langchain.com`, `https://eu.api.smith.langchain.com` si entrás por `eu.smith.langchain.com`. Con la región equivocada LangSmith responde 403 |
| `API_PORT` | Puerto del host para `run.sh` y Compose; por defecto 8000 |

## Qué pide la consigna y dónde está

| Consigna | Dónde |
| --- | --- |
| Estructura unificada con las pre-entregas | Paquete `asistente/`: `rag/` (pre-entrega 4), `agentes/` y `pedidos/` (pre-entrega 5), `supervisor/` y `api/` (nuevos) |
| Supervisor que delega en agentes | `build_sistema` y `_supervisor_node` en `asistente/supervisor/graph.py`; las dos delegaciones en `crear_handoffs` de `asistente/supervisor/handoff.py` |
| RAG como agente | `crear_buscar_politicas` en `asistente/conocimiento/tools.py`, sobre `RAGSystem` en `asistente/rag/system.py` |
| Todo asíncrono | `ainvoke` y `astream` en `asistente/supervisor/graph.py` y `run_turn` en `asistente/runner.py`; Pinecone con `AsyncPinecone` en `open_index` (`asistente/clientes.py`); FastAPI con endpoints `async` |
| Checkpointer que no pierde conversaciones al reiniciar | `AsyncSqliteSaver` en `_armar` (`asistente/api/app.py`); volumen `checkpoints` en `docker-compose.yml`; [Persistencia](#persistencia) |
| Pydantic en la API | `ChatRequest`, `ChatResponse`, `Historial` y `ErrorResponse` en `asistente/api/schemas.py` |
| Pydantic en las tools | `BuscarClienteInput` y `BuscarPedidosInput` en `asistente/pedidos/schemas.py`, `BuscarPoliticasInput` y `Fragmento` en `asistente/conocimiento/schemas.py`, `Delegacion` en `asistente/supervisor/handoff.py` |
| API profesional y documentada | `asistente/api/routes.py`, errores en `asistente/api/errors.py`, OpenAPI en `/docs`; [API](#api) |
| Trazabilidad con LangSmith | `exportar_langsmith` y `config_de_traza` en `asistente/observabilidad.py`; [Observabilidad](#observabilidad) |
| Al menos 5 pruebas con trazas | `asistente/escenarios.py`; [Evidencias](#evidencias) |
| Diagrama de flujo del grafo de agentes | [Cómo funciona](#cómo-funciona) |
| Levantar con una sola instrucción | `./run.sh`, `docker-compose.yml`, `Dockerfile` |
| Sin hard-coding: índice y modelos por entorno | `Settings` en `asistente/settings.py`: `INDEX_NAME` y `LLM_MODEL` no tienen valor por defecto; [variables](#instalación) |
| Python 3.12 o superior | `requires-python` en `pyproject.toml`, `.python-version`, `Dockerfile` |
| Pruebas sin red | `tests/`, [Pruebas](#pruebas) |

## Estructura

```text
asistente/
├── settings.py        # Lectura del entorno y del .env, validada con Pydantic
├── clientes.py        # Modelo de chat, embeddings y cliente async de Pinecone
├── runner.py          # Un turno con astream: pasos, agentes usados y lock por hilo
├── observabilidad.py  # Configuración de LangSmith y config del run raíz
├── herramientas.py    # Errores de las tools devueltos al modelo como observación
├── trace.py, demo.py  # Traza en trazas/ y demo de dos preguntas en un hilo
├── escenarios.py      # Los 6 escenarios de la entrega, contra la API
├── supervisor/        # Grafo del supervisor, handoffs y prompt
├── agentes/react.py   # Grafo ReAct que usan los dos agentes
├── pedidos/           # Base simulada, tools buscar_cliente y buscar_pedidos, prompt
├── conocimiento/      # Tool buscar_politicas y prompt
├── rag/               # setup_index, ingest, retrievers, RAGSystem y evaluate
└── api/               # FastAPI: app, rutas, schemas, errores, middleware y logs JSON
data_tienda/           # Ocho políticas de Casa Ceibo, manifest.json y golden_set.json
tests/                 # Pruebas sin red
trazas/                # Resúmenes de los escenarios
run.sh                 # Levanta todo (Docker, o ./run.sh local)
```

## Cómo funciona

```mermaid
flowchart LR
    C[Cliente] -->|POST /v1/chat| A[FastAPI]
    A --> S[Supervisor]
    S --> P[Agente pedidos]
    S --> K[Agente conocimiento]
    P --> TP[buscar_cliente y buscar_pedidos]
    K --> TK[buscar_politicas]
    TP --> DB[(Base simulada de clientes y pedidos)]
    TK --> H[RAGSystem híbrido]
    H --> PC[(Pinecone: vectores)]
    H --> BM[BM25 en memoria]
    S <--> CK[(AsyncSqliteSaver en el volumen checkpoints)]
    A -. trazas .-> LS[LangSmith]
```

El grafo del supervisor, tal como lo dibuja LangGraph, con el ciclo interno de cada agente:

```mermaid
flowchart TD
    S((START)) --> SUP[supervisor]
    SUP -- "delegar_a_pedidos" --> PED[pedidos]
    SUP -- "delegar_a_conocimiento" --> CON[conocimiento]
    SUP -- "respuesta final" --> E((END))
    SUP -- "delegación inválida" --> SUP
    PED --> SUP
    CON --> SUP

    subgraph AG["Dentro de cada agente (grafo ReAct)"]
        direction LR
        AS((START)) --> M[modelo]
        M -- "pide herramientas" --> T[tools]
        T --> M
        M -- "responde" --> AE((END))
    end
```

- **Supervisor**: es un `StateGraph` propio (`SupervisorState`, sobre `MessagesState`). El modelo ve dos "tools", `delegar_a_pedidos` y `delegar_a_conocimiento`, cada una con una `tarea` completa y autocontenida. No se ejecutan como tools: el nodo `_supervisor_node` devuelve un `Command` que manda el grafo al nodo del agente. Cuando el agente termina, vuelve al supervisor con su respuesta como `ToolMessage` del mismo `tool_call_id`.
- **Cuándo termina**: el supervisor responde sin pedir una delegación. Después de `MAX_DELEGACIONES` (4) el modelo se invoca con `tool_choice="none"` y tiene que contestar con lo que tiene. El `recursion_limit` del supervisor sale de `limite_recursion`: `2 * MAX_DELEGACIONES + 3`.
- **Una delegación por vez**: si el modelo pide varias a la vez, se atiende la primera y las demás vuelven como error. Una delegación a un agente que no existe, o con una tarea que no valida, vuelve al supervisor como error para que la repita.
- **Agentes**: los dos son el mismo grafo ReAct (`build_graph` en `asistente/agentes/react.py`) con distintas tools y distinto prompt. Cada uno se invoca con un estado nuevo y su propio `recursion_limit`, así que no ve el historial del hilo.
- **Errores**: una falla de OpenAI o Pinecone dentro de un agente, o un corte por límite de recursión, no rompe el turno. Vuelve al supervisor como una observación con estado `error` y el supervisor decide cómo contestar sin inventar.

### Tools

| Tool | Agente | Recibe | Devuelve |
| --- | --- | --- | --- |
| `buscar_cliente` | pedidos | `cliente_id` (entero) o `nombre` | Ficha del cliente en JSON, con su cuenta `CTA-XXXX` |
| `buscar_pedidos` | pedidos | `cuenta` (`CTA-XXXX`) | Cantidad, total en ARS y la lista de pedidos |
| `buscar_politicas` | conocimiento | `consulta` | Lista JSON de fragmentos con fuente, título, sección y texto |

Los pedidos están archivados por cuenta, no por número de cliente, así que consultar los pedidos del cliente 102 son dos llamadas. Un cliente inexistente, un nombre ambiguo ("Bruno") o una cuenta mal escrita devuelven un mensaje que empieza con `Error:` y dice qué hacer. El modelo lo lee y pide el dato que falta. Los detalles están en el README de la [pre-entrega 5](https://github.com/madezdev/ai-coder-house-agente-langgraph).

### Recuperación híbrida

`RAGSystem` combina `LexicalRetriever` (BM25) y `PineconeRetriever` con un `EnsembleRetriever` (Reciprocal Rank Fusion, pesos 0.5 y 0.5, 10 candidatos de cada uno) y se queda con el top-5. BM25 se arma al arrancar con los fragmentos que ya están en Pinecone. El detalle está en la [pre-entrega 4](https://github.com/madezdev/ai-coder-house-rag-pinecone).

## API

La documentación interactiva está en `http://localhost:8000/docs` y el esquema en `/openapi.json`.

| Método y ruta | Qué hace |
| --- | --- |
| `POST /v1/chat` | Corre un turno. Sin `thread_id` crea una conversación nueva |
| `GET /v1/threads/{thread_id}/mensajes` | Historial: mensajes del usuario y respuestas finales |
| `GET /health` | Liveness: el proceso responde |
| `GET /ready` | Readiness: el checkpointer responde y el índice tiene fragmentos |

`mensaje` va de 1 a 1000 caracteres. `thread_id` admite letras, números, `-` y `_` (hasta 64).

```bash
curl -s -X POST http://localhost:8000/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"thread_id": "cliente-102", "mensaje": "¿Puede el cliente 102 devolver su último pedido?"}'
```

La respuesta trae `thread_id`, `respuesta`, `agentes_usados`, `pasos` (cada acción, observación y respuesta, con el agente que la dio), `cortado_por_limite`, `duracion_s` y `trace_id`. Los headers `X-Request-Id` y `X-Trace-Id` vuelven en todas las respuestas.

```bash
curl -s http://localhost:8000/v1/threads/cliente-102/mensajes
```

```json
{
  "thread_id": "cliente-102",
  "mensajes": [
    {"rol": "usuario", "texto": "¿Puede el cliente 102 devolver su último pedido?"},
    {"rol": "asistente", "texto": "..."}
  ]
}
```

Todos los errores salen como `{"codigo": ..., "detalle": ...}`, sin trazas ni datos internos.

| Código HTTP | `codigo` | Cuándo |
| --- | --- | --- |
| 404 | `no_encontrado` | El hilo no existe |
| 422 | `validacion` | La entrada no cumple el contrato. Dice el campo y el motivo, no el valor recibido |
| 503 | `servicio_no_disponible` | OpenAI o Pinecone no responden |
| 503 | `checkpointer_caido`, `rag_vacio` | Solo en `/ready` |
| 504 | `tiempo_agotado` | El turno superó `REQUEST_TIMEOUT_S` por 4 |
| 500 | `error_interno` | Cualquier otro error, que queda en el log |

## Persistencia

Cada conversación se guarda con `AsyncSqliteSaver`, con el `thread_id` como clave. En Docker el archivo está en el volumen `checkpoints`, así que sobrevive a `docker compose restart api` e incluso a bajar y subir los contenedores (no a `docker compose down -v`). Solo se persiste el estado del supervisor: los agentes se compilan con `checkpointer=False`.

Para comprobarlo:

```bash
uv run python -m asistente.escenarios                         # los 6 escenarios; el 4 continúa el hilo del 3
docker compose restart api
uv run python -m asistente.escenarios --despues-de-reinicio   # repite el seguimiento en el mismo hilo
```

El segundo comando imprime cuántos mensajes tiene guardado el hilo y vuelve a preguntar "¿Y cuánto había pagado por ese pedido?". Si responde 62.300 ARS, el sistema recordó el pedido de la primera pregunta.

## Observabilidad

- **LangSmith**: con `LANGSMITH_TRACING=true` y `LANGSMITH_API_KEY`, `exportar_langsmith` activa el trazado al arrancar. Cada request abre un run raíz llamado `chat` con los tags `api` y `soporte`, y la metadata `thread_id`, `request_id` y, si viene, `escenario`. Dentro cuelga el supervisor, cada agente, cada llamada al modelo y cada tool. Al apagar, `enviar_trazas` espera a que se envíen las últimas.
- **`X-Trace-Id`**: es el id del run raíz `chat`. Es el mismo valor que `trace_id` en el cuerpo de la respuesta, así que desde una respuesta se llega directo a su traza.
- **`X-Escenario`**: un header opcional que se guarda como `escenario` en la metadata. Los escenarios lo usan para encontrar cada traza en LangSmith.
- **Logs**: JSON de una línea por evento (`JsonFormatter` en `asistente/api/registro.py`), todos con el `request_id` de la request. Si el cliente manda un `X-Request-Id` válido se respeta; si no, se genera uno. Cada request registra método, ruta, status, duración y `trace_id`.

```bash
docker compose logs api --tail 20
```

## Evidencias

`python -m asistente.escenarios` corre las seis preguntas contra la API y guarda un resumen en `trazas/escenarios-<fecha>.json`, con el hilo, los agentes usados, la respuesta y el `trace_id` de cada una. La corrida de abajo es del 28/12/2026, contra la API en Docker. Cada `trace_id` es el id del run raíz `chat` en LangSmith (proyecto `asistente-soporte-coder`): se busca en el proyecto o se filtra por la metadata `escenario`. Las siete trazas terminaron con estado `success`.

| # | Escenario | Pregunta | Agentes usados | Traza en LangSmith |
| --- | --- | --- | --- | --- |
| 1 | Política | ¿Cuál es el plazo de devolución de un producto? | `conocimiento` | `c31aa18c-f6ca-4034-95e3-e75ff83d9c05` |
| 2 | Pedidos | ¿Qué pedidos tiene el cliente 102? | `pedidos` | `86e288bd-7af1-4687-abda-8a597fd9a5e7` |
| 3 | Devolución | ¿Puede el cliente 102 devolver su último pedido? | `pedidos`, `conocimiento` | `8357d0b1-3fe2-487b-84e9-0cc62b475178` |
| 4 | Seguimiento | ¿Y cuánto había pagado por ese pedido? (mismo hilo que el 3) | ninguno: responde con el historial | `528cfbb2-3a4f-4de2-b1d9-db8373a74286` |
| 5 | Ambiguo | ¿Qué pedidos tiene Bruno? | `pedidos` | `ffae41cd-12ed-4231-9fc0-ef0cc690571c` |
| 6 | Fuera de dominio | ¿Me recomendás una receta de tarta de manzana? | ninguno | `70f19d6e-b4b8-4baf-9421-a5c7ac9e2ee4` |
| 4 bis | Seguimiento después de `docker compose restart api` | la misma que el 4, en el mismo hilo | ninguno: el historial sale del checkpointer | `40e71ddc-79bd-472f-917f-fdc52d5439ad` |

1. Los 30 días corren desde que el pedido figura como entregado. Mientras está preparando o en camino no se puede iniciar una devolución.
2. Bruno Díaz tiene tres pedidos: P-5001, P-5017 y P-5042.
3. No puede: P-5042 está en camino y el plazo de devolución empieza con la entrega. Puede rechazarlo cuando se lo entreguen.
4. Pagó 62.300 ARS (P-5042). La respuesta es la misma después de reiniciar la API (`--despues-de-reinicio`).
5. "Bruno" coincide con Bruno Díaz (Rosario) y Bruno Fernández (Buenos Aires): el agente de pedidos no adivina y el supervisor pide que el usuario elija.
6. Rechaza la pregunta: solo atiende consultas de la tienda y sus pedidos.

El modelo no siempre delega igual en los escenarios 4 y 5: en algunas corridas el supervisor contestó el 5 pidiendo la aclaración sin consultar a `pedidos`. La respuesta es la misma; cambia la lista de agentes.

## Resultados del RAG

`python -m asistente.rag.evaluate` corre las ocho preguntas de `data_tienda/golden_set.json` con BM25, con la búsqueda vectorial y con el híbrido. Precision@5 es la parte de los cinco fragmentos recuperados que viene del documento esperado, y Recall@5 es si ese documento aparece entre ellos.

| Modo | Precision@5 con 600 tokens (8 vectores) | Precision@5 con 200/30 tokens (24 fragmentos) | Recall@5 con 200/30 |
| --- | --- | --- | --- |
| BM25 | 0.20 | 0.33 | 1.00 |
| Vectorial | 0.20 | 0.48 | 1.00 |
| Híbrido | 0.20 | 0.38 | 1.00 |

Con fragmentos de 600 tokens cada página de política entraba entera en un fragmento: el índice tenía 8 vectores, uno por página. `evaluate.py` mide a nivel de fragmento, y cada pregunta tiene un solo documento relevante. Con un fragmento por página, el máximo posible es 1 de 5 posiciones (0.20), y los tres modos lo alcanzaban aunque encontraran la página correcta. La métrica no distinguía a un recuperador de otro.

Con 200 tokens y 30 de solape, las páginas se parten por secciones y quedan 24 fragmentos. Ahora el techo de cada pregunta es la cantidad de fragmentos que tiene su página (hasta 5), así que la precisión separa a los modos: la búsqueda vectorial es la mejor (0.48), el híbrido queda en el medio (0.38) y BM25 en el último lugar (0.33). El Recall@5 es 1.00 en los tres: siempre encuentran la página correcta. Eso explica el valor por defecto `CHUNK_SIZE=200`.

Ocho preguntas son pocas para ajustar los pesos del híbrido sin sobreajustar, y el híbrido no le gana a la búsqueda vectorial sola en este golden set.

## Pruebas

```bash
uv run pytest
```

Ninguna prueba llama a una API: 182 pruebas con un modelo de chat que responde según un guion (`tests/fakes.py`) y un Pinecone en memoria (`tests/fake_pinecone.py`).

| Archivo | Qué cubre |
| --- | --- |
| `test_supervisor.py` | La delegación a `pedidos` y a `conocimiento`, el prompt de cada agente, el límite de delegaciones y los errores de delegación |
| `test_api.py` | Los endpoints, la validación (422), el 404 del historial, los headers de trazabilidad y los errores de servicio |
| `test_graph.py`, `test_agent_edge_cases.py` | El ciclo ReAct, la memoria por `thread_id`, el corte por recursión y los argumentos que no son JSON |
| `test_tools.py`, `test_knowledge_tools.py` | Las tools de pedidos y de políticas, con cada error devuelto al modelo |
| `test_rag.py`, `test_rag_edge_cases.py` | El chunking, la carga a Pinecone, BM25, la fusión y las métricas |
| `test_settings.py` | La validación de la configuración y que falte el modelo o el índice |
| `test_demo.py` | La demo completa con una base SQLite temporal |
| `test_ataques.py` | Entradas hostiles y fallas a mitad de un turno: caracteres invisibles, enteros enormes en los argumentos, dos turnos simultáneos en un hilo, timeouts, errores sin request id y una ingesta cortada a medias |

## Decisiones

**Un supervisor propio en lugar de `langgraph-supervisor`.** El supervisor es un `StateGraph` con handoffs y `Command`. La librería esconde el estado y los contadores, y acá hacía falta limitar las delegaciones, devolver los errores de los agentes como observación y saber qué agentes participaron de cada turno. Con un grafo propio todo eso es código visible y con pruebas. Además, la propia página de `langgraph-supervisor` en PyPI recomienda armar el supervisor a mano con LangGraph en lugar de usar la librería.

**Los agentes con `checkpointer=False`.** Solo se persiste el estado del supervisor. Cada agente arranca con la tarea que le delegaron y no hereda el historial: la conversación completa no crece dentro de los agentes, y el seguimiento ("¿y cuánto había pagado?") lo resuelve el supervisor con su propio historial.

**SQLite y no Postgres.** Alcanza para un solo worker y no necesita otro servicio en el Compose. El lock que serializa los turnos de un mismo hilo (`_lock_for` en `asistente/runner.py`) vive en el proceso, por eso la imagen corre un solo worker de uvicorn. Con varios workers o réplicas haría falta Postgres y un lock compartido.

**BM25 en memoria.** Se arma al arrancar leyendo los fragmentos de Pinecone, así los dos recuperadores ven los mismos fragmentos. Con 24 fragmentos es instantáneo. Con millones habría que pasar a vectores sparse de Pinecone.

**Fragmentos de 200 tokens.** Con 600 cada página era un solo fragmento y la evaluación no discriminaba (ver [Resultados del RAG](#resultados-del-rag)).

## Limitaciones conocidas

- La base de clientes y pedidos es simulada y vive en memoria: cinco clientes y siete pedidos.
- Un solo worker de la API: los turnos de un hilo se serializan solo dentro del proceso.
- Si un turno supera el timeout de la API (504), se cancela a mitad de camino: el hilo queda con la pregunta sin respuesta y sigue funcionando en el turno siguiente, porque las llamadas a herramientas sin respuesta se descartan antes de volver al modelo.
- La API no tiene autenticación: quien conozca un `thread_id` puede leer su historial. Para un uso real, cada hilo tendría que quedar asociado a un usuario autenticado.
- El checkpoint guarda el hilo completo y crece con cada turno; el modelo solo ve los últimos mensajes que entran en 3000 tokens.
- Las políticas se leen del repositorio (`data_tienda/`) y se suben al namespace solo si está vacío. Si cambian, hay que volver a correr `python -m asistente.rag.ingest`.
