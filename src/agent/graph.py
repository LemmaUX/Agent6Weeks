"""
Definición del grafo de agentes con LangGraph.

Este archivo es el CORAZÓN ARQUITECTÓNICO del sistema. Define:
  - El estado tipado que fluye entre nodos.
  - Los nodos (funciones que procesan el ticket).
  - Los edges (conexiones entre nodos, incluyendo condicionales).
  - El punto de interrupción para HITL (Human-In-The-Loop).

ARCHITECTURAL_DECISION: LangGraph sobre alternativas.

¿Por qué LangGraph en vez de un pipeline secuencial simple (asyncio chain)?
  1. Estado persistente: LangGraph serializa el estado entre nodos, permitiendo
     interrumpir y reanudar (crítico para HITL donde el humano puede tardar horas).
  2. Edges condicionales: El routing por confianza es un if/else en LangGraph,
     pero sería un switch manual en un pipeline ad-hoc.
  3. Observabilidad nativa: Cada nodo es un punto nombrado en el grafo,
     facilitando spans de OTEL y debugging.
  4. Reusabilidad: Se pueden componer grafos (sub-grafos para canales específicos).

¿Por qué NO usar herramientas más simples?
  - CrewAI/AutoGen: Diseñados para agentes conversacionales multi-turno.
    Nuestro pipeline es determinista (A→B→C), no conversacional.
  - Prefect/Airflow: Orquestadores de batch, no de request/response.
    Añaden latencia de scheduling (~seconds) inaceptable para soporte en vivo.
  - Simple asyncio: Funcionaría, pero sin persistencia de estado ni interrupciones.
    Reimplementar eso es reimplementar LangGraph.

Anatomía de un Grafo LangGraph:
  ┌─────────────────────────────────────────────────────────┐
  │  StateGraph(state_schema)                               │
  │  ├── .add_node("nombre", función)                       │
  │  ├── .add_edge("origen", "destino")                     │
  │  ├── .add_conditional_edges("origen", router_fn, map)   │
  │  ├── .set_entry_point("primer_nodo")                    │
  │  └── .compile() → CompiledGraph (ejecutable)            │
  └─────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langgraph.graph import END, StateGraph

from src.agent.nodes import (
    classify_ticket,
    confidence_router,
    escalate_model,
    generate_draft,
    human_review,
    log_feedback,
    normalize_ticket,
)
from src.observability.metrics import logger


# ---------------------------------------------------------------------------
# Definición del Estado del Grafo
# ---------------------------------------------------------------------------

# ARCHITECTURAL_DECISION: TypedDict en lugar de Pydantic model para el State
# de LangGraph. Razón: LangGraph trabaja internamente con dicts y usa
# TypedDict para type-checking estático. Usar un Pydantic model como state
# requiere conversión constante (model_dump/model_validate) que añade
# complejidad sin beneficio en este punto.
#
# La validación Pydantic se hace en la FRONTERA (API endpoints y nodos de output),
# no en cada transición interna. Esto es un patrón llamado "Parse, don't validate"
# aplicado a nivel arquitectónico: los límites del sistema validan, el interior confía.

class GraphState(TypedDict, total=False):
    """
    Estado tipado del grafo de LangGraph.

    total=False significa que todas las claves son opcionales.
    Esto permite que cada nodo retorne solo las claves que modifica,
    y LangGraph se encarga de mergear con el estado existente.

    ARCHITECTURAL_DECISION: Se usa un TypedDict plano con todas las claves
    del pipeline. Alternativa: múltiples TypedDicts (ClassificationState,
    GenerationState, etc.) pero LangGraph no soporta uniones de types en
    un solo grafo de forma nativa. La simplicidad de un dict plano gana.
    """
    # Identificación
    ticket_id: str
    trace_id: str

    # Datos del ticket
    raw_ticket: dict  # RawTicket serializado.
    normalized_text: str

    # Clasificación
    classification: dict  # ClassificationResult serializado.

    # Generación
    draft: dict  # DraftResponse serializado.

    # Revisión humana
    human_feedback: dict  # HumanFeedback serializado.

    # Control
    stage: str  # ProcessingStage.value
    escalated: bool
    error_message: str
    created_at: str  # ISO 8601
    updated_at: str  # ISO 8601

    # Costos
    total_tokens: dict  # TokenUsage serializado.


# ---------------------------------------------------------------------------
# Construcción del Grafo
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """
    Construye el grafo de procesamiento de tickets.

    El grafo implementa el siguiente flujo:

    [START]
       │
       ▼
    normalize_ticket ──→ classify_ticket
                              │
                         [confidence_router]
                            /          \\
                    (< 0.65)          (>= 0.65)
                      /                    \\
               escalate_model          generate_draft
                      │                     │
                      └──→ classify_ticket  │
                           (2da vez)        │
                              │             │
                              └─────────────┘
                                     │
                                     ▼
                               human_review
                                     │
                                     ▼
                               log_feedback
                                     │
                                     ▼
                                   [END]

    ARCHITECTURAL_DECISION: El grafo es compilado una vez al inicio y se
    reutiliza para todos los tickets. Compilar crea un plan de ejecución
    optimizado. Re-compilar por ticket sería un desperdicio.
    """

    # Paso 1: Crear el grafo con el esquema de estado.
    graph = StateGraph(GraphState)

    # Paso 2: Registrar nodos.
    # Cada nodo es una función async que recibe y retorna (parcialmente) GraphState.
    graph.add_node("normalize_ticket", normalize_ticket)
    graph.add_node("classify_ticket", classify_ticket)
    graph.add_node("escalate_model", escalate_model)
    graph.add_node("generate_draft", generate_draft)
    graph.add_node("human_review", human_review)
    graph.add_node("log_feedback", log_feedback)

    # Paso 3: Definir edges (conexiones entre nodos).

    # Punto de entrada: siempre comenzamos normalizando.
    graph.set_entry_point("normalize_ticket")

    # normalize → classify (siempre)
    graph.add_edge("normalize_ticket", "classify_ticket")

    # classify → [condicional] → escalate | generate_draft
    # ARCHITECTURAL_DECISION: El edge condicional usa una función de routing
    # que inspecciona el estado y retorna un string indicando el destino.
    # LangGraph usa este string como key en el mapa de destinos.
    graph.add_conditional_edges(
        source="classify_ticket",
        path=confidence_router,
        path_map={
            "escalate_model": "escalate_model",
            "generate_draft": "generate_draft",
        },
    )

    # escalate → classify (re-clasificar con modelo mayor)
    graph.add_edge("escalate_model", "classify_ticket")

    # generate_draft → human_review (HITL obligatorio)
    graph.add_edge("generate_draft", "human_review")

    # human_review → log_feedback
    graph.add_edge("human_review", "log_feedback")

    # log_feedback → END
    graph.add_edge("log_feedback", END)

    logger.info("Grafo de agentes construido exitosamente.")
    return graph


def compile_graph():
    """
    Compila el grafo para ejecución.

    ARCHITECTURAL_DECISION: La compilación se separa de la construcción
    para permitir inspección del grafo antes de compilar (útil para
    generar diagramas, validar estructura, etc.).

    El método .compile() de LangGraph:
      1. Valida que no haya nodos huérfanos (sin edges de entrada).
      2. Detecta ciclos infinitos (el ciclo escalate→classify es finito
         porque escalate marca escalated=True, y classify ya no retrigerea).
      3. Crea un plan de ejecución optimizado.
    """
    graph = build_graph()
    compiled = graph.compile()
    logger.info("Grafo compilado y listo para ejecución.")
    return compiled


# ---------------------------------------------------------------------------
# Ejecución del grafo
# ---------------------------------------------------------------------------

async def process_ticket(compiled_graph, initial_state: dict) -> dict:
    """
    Ejecuta el grafo para procesar un ticket hasta el punto de interrupción humana.

    ARCHITECTURAL_DECISION: Se usa ainvoke (async) en lugar de invoke (sync)
    porque los nodos hacen llamadas async a Anthropic. LangGraph ejecuta
    los nodos secuencialmente (el grafo es un DAG lineal), pero cada nodo
    internamente puede hacer operaciones async sin bloquear el event loop.

    PERFORMANCE_NOTE: ainvoke ejecuta el grafo completo de una vez.
    Para implementar streaming real de nodo a nodo (ver progreso en tiempo real),
    se usaría astream_events() en lugar de ainvoke(). En V1, ainvoke es
    suficiente porque el feedback es asíncrono (el humano responde después).

    Args:
        compiled_graph: Grafo compilado por compile_graph().
        initial_state: Estado inicial del ticket.

    Returns:
        Estado final después de que el grafo llega a human_review.
    """
    try:
        final_state = await compiled_graph.ainvoke(initial_state)
        logger.info(
            f"Grafo ejecutado para ticket {final_state.get('ticket_id', 'unknown')}. "
            f"Stage final: {final_state.get('stage', 'unknown')}"
        )
        return final_state

    except Exception as e:
        logger.error(f"Error ejecutando grafo: {e}", exc_info=True)
        return {
            **initial_state,
            "stage": "failed",
            "error_message": str(e),
        }


async def process_feedback(compiled_graph, state: dict, feedback: dict) -> dict:
    """
    Reanuda el grafo después de recibir feedback humano.

    ARCHITECTURAL_DECISION: En lugar de re-ejecutar todo el grafo, se
    inyecta el feedback en el estado y se ejecuta solo el nodo log_feedback.
    Esto es más eficiente (no re-clasifica ni re-genera) y preserva la
    idempotencia (el mismo feedback produce el mismo resultado).

    En LangGraph con checkpointing habilitado, esto se haría con
    graph.ainvoke(state, config={"configurable": {"thread_id": ticket_id}}).
    En V1 sin checkpointing, simulamos el patrón inyectando el feedback
    manualmente y ejecutando solo el nodo final.
    """
    state["human_feedback"] = feedback

    # Ejecutar solo el nodo de logging.
    from src.agent.nodes import log_feedback as _log_feedback
    result = await _log_feedback(state)
    state.update(result)

    logger.info(
        f"Feedback procesado para ticket {state.get('ticket_id', 'unknown')}. "
        f"Verdict: {feedback.get('verdict', 'unknown')}"
    )
    return state
