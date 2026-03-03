"""
Endpoints de la API REST con FastAPI.

ARCHITECTURAL_DECISION: FastAPI sobre Flask/Django. Razones:
  1. Async nativo: Los nodos del grafo son async (llaman a Anthropic async).
     Flask requeriría workarounds (celery, threads). FastAPI es async-first.
  2. Type-hinting → documentación automática: Pydantic models en firma de
     función = OpenAPI schema auto-generado en /docs. Cero esfuerzo extra.
  3. Validación automática: FastAPI valida request bodies contra Pydantic
     models antes de que el código del endpoint se ejecute.
  4. Performance: FastAPI + Uvicorn maneja ~10K req/s. Sobramos para 500/día.

Estructura de endpoints:
  - POST /tickets          → Inicia procesamiento de un ticket.
  - GET  /tickets/{id}     → Consulta estado de un ticket.
  - POST /tickets/{id}/feedback → Envía feedback humano.
  - GET  /health           → Health check para load balancers.
  - GET  /metrics          → Prometheus metrics (en puerto separado, ver observability).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

from src.agent.graph import compile_graph, process_ticket, process_feedback
from src.config import settings
from src.observability.metrics import (
    logger,
    start_metrics_server,
    ticket_processing_latency,
)
from src.schemas import (
    AgentState,
    HumanFeedback,
    ProcessingStage,
    RawTicket,
    SubmitFeedbackRequest,
    SubmitTicketRequest,
    TicketStatusResponse,
)
from src.storage.store import create_store


# ---------------------------------------------------------------------------
# Application lifespan (startup/shutdown)
# ---------------------------------------------------------------------------

# ARCHITECTURAL_DECISION: Se usa el patrón lifespan de FastAPI en lugar de
# @app.on_event("startup"). Razón: on_event está deprecated desde FastAPI 0.93+.
# El patrón lifespan es un async context manager que gestiona el ciclo de vida,
# y permite cleanup explícito en shutdown (cerrar conexiones, flush spans, etc.).

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestiona el ciclo de vida de la aplicación.

    Startup:
      1. Compilar grafo de LangGraph (una sola vez).
      2. Inicializar store de persistencia.
      3. Iniciar servidor Prometheus.

    Shutdown:
      1. Flush de spans de OTEL pendientes.
      2. Cerrar conexiones (DynamoDB, etc.).
    """
    logger.info("Iniciando AgentPatri...")

    # Compilar grafo (costoso, solo una vez).
    app.state.graph = compile_graph()
    logger.info("Grafo de LangGraph compilado.")

    # Inicializar store.
    app.state.store = create_store()
    logger.info("Store de persistencia inicializado.")

    # Iniciar Prometheus metrics server.
    try:
        start_metrics_server()
    except OSError as e:
        # Puerto ya en uso (común en reloads de desarrollo).
        logger.warning(f"No se pudo iniciar Prometheus server: {e}")

    logger.info(
        f"AgentPatri listo. API en :{settings.api_port}, "
        f"Prometheus en :{settings.prometheus_port}"
    )

    yield  # La aplicación corre aquí.

    # Shutdown.
    logger.info("Apagando AgentPatri...")


# ---------------------------------------------------------------------------
# Instancia de FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AgentPatri - Sistema de Soporte HITL",
    description=(
        "Sistema de asistencia de soporte basado en agentes con Human-In-The-Loop. "
        "Clasifica tickets, genera borradores de respuesta con RAG, y permite "
        "revisión humana antes del envío."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoint: Health Check
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    tags=["system"],
    summary="Health check",
    response_model=dict,
)
async def health_check():
    """
    Endpoint de health check para balanceadores de carga y monitoring.

    ARCHITECTURAL_DECISION: Health check simple (200 OK) en lugar de
    deep health check (que verifica DB, LLM, etc.). Razón: un deep health
    check que falla cuando DynamoDB está lento causaría que el load balancer
    retire instancias sanas. El health check solo verifica que la app responde.
    Los checks de dependencias se hacen con probes separadas en Kubernetes.
    """
    return {
        "status": "healthy",
        "service": "agentpatri",
        "version": "1.0.0",
    }


# ---------------------------------------------------------------------------
# Endpoint: Enviar ticket
# ---------------------------------------------------------------------------

@app.post(
    "/tickets",
    tags=["tickets"],
    summary="Enviar nuevo ticket para procesamiento",
    response_model=TicketStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_ticket(request: SubmitTicketRequest):
    """
    Recibe un ticket y lo procesa a través del grafo de agentes.

    ARCHITECTURAL_DECISION: Retorna 202 (Accepted) en lugar de 200 (OK).
    Razón: El procesamiento incluye llamadas async a LLM que toman ~1-5s.
    En producción, este endpoint debería encolar el ticket y retornar
    inmediatamente un ticket_id. En V1, para simplicidad, procesamos
    sincrónicamente pero usamos 202 para indicar que el resultado no es
    final (falta la revisión humana).

    PERFORMANCE_NOTE: En V1, el procesamiento es sincrónico dentro del
    request. Para V2, se debería mover a un worker async (celery, SQS, etc.)
    para desacoplar la ingesta del procesamiento y no bloquear el endpoint
    ~3 segundos por ticket.
    """
    # Convertir request a modelo interno.
    raw_ticket = request.to_raw_ticket()
    ticket_id = str(uuid.uuid4())

    # Construir estado inicial para el grafo.
    initial_state = {
        "ticket_id": ticket_id,
        "trace_id": "",
        "raw_ticket": raw_ticket.model_dump(),
        "normalized_text": "",
        "classification": None,
        "draft": None,
        "human_feedback": None,
        "stage": ProcessingStage.INGESTED.value,
        "escalated": False,
        "error_message": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_tokens": {"input_tokens": 0, "output_tokens": 0},
    }

    # Ejecutar grafo con medición de latencia.
    import time
    start_time = time.monotonic()

    final_state = await process_ticket(app.state.graph, initial_state)

    elapsed = time.monotonic() - start_time

    # Registrar métrica de latencia.
    classification = final_state.get("classification", {}) or {}
    ticket_processing_latency.labels(
        channel=raw_ticket.channel.value,
        category=classification.get("category", "unknown"),
        escalated=str(final_state.get("escalated", False)).lower(),
    ).observe(elapsed)

    # Persistir estado.
    agent_state = AgentState(**final_state)
    await app.state.store.save_state(agent_state)

    logger.info(
        f"Ticket {ticket_id} procesado en {elapsed:.2f}s. "
        f"Stage: {final_state.get('stage')}"
    )

    return TicketStatusResponse.from_agent_state(agent_state)


# ---------------------------------------------------------------------------
# Endpoint: Consultar estado
# ---------------------------------------------------------------------------

@app.get(
    "/tickets/{ticket_id}",
    tags=["tickets"],
    summary="Consultar estado de un ticket",
    response_model=TicketStatusResponse,
)
async def get_ticket(ticket_id: str):
    """Retorna el estado actual de un ticket."""
    state = await app.state.store.get_state(ticket_id)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket {ticket_id} no encontrado.",
        )
    return TicketStatusResponse.from_agent_state(state)


# ---------------------------------------------------------------------------
# Endpoint: Enviar feedback humano
# ---------------------------------------------------------------------------

@app.post(
    "/tickets/{ticket_id}/feedback",
    tags=["tickets"],
    summary="Enviar feedback humano sobre el borrador",
    response_model=TicketStatusResponse,
)
async def submit_feedback(ticket_id: str, request: SubmitFeedbackRequest):
    """
    Recibe feedback del operador humano y completa el procesamiento.

    ARCHITECTURAL_DECISION: El feedback se procesa sincrónicamente porque
    solo ejecuta un nodo (log_feedback) que es rápido (~10ms). No hay beneficio
    en encolarlo. Esto simplifica la experiencia del operador humano:
    "hago click en aprobar → veo confirmación inmediata".

    Flujo:
      1. Recuperar estado del ticket.
      2. Validar que el ticket esté en stage HUMAN_REVIEW.
      3. Inyectar feedback en el estado.
      4. Ejecutar nodo log_feedback (genera par DPO si aplica).
      5. Persistir estado final.
    """
    # Recuperar estado actual.
    state = await app.state.store.get_state(ticket_id)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket {ticket_id} no encontrado.",
        )

    # Validar que el ticket esté esperando feedback.
    if state.stage != ProcessingStage.HUMAN_REVIEW:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Ticket {ticket_id} no está en espera de feedback. "
                f"Stage actual: {state.stage.value}"
            ),
        )

    # Construir feedback.
    feedback = HumanFeedback(
        verdict=request.verdict,
        reviewer_id=request.reviewer_id,
        edited_content=request.edited_content,
        rejection_reason=request.rejection_reason,
    )

    # Procesar feedback a través del grafo.
    state_dict = state.model_dump(mode="json")
    final_state = await process_feedback(
        app.state.graph,
        state_dict,
        feedback.model_dump(mode="json"),
    )

    # Persistir estado final.
    updated_state = AgentState(**final_state)
    await app.state.store.save_state(updated_state)

    logger.info(
        f"Feedback procesado para ticket {ticket_id}: "
        f"verdict={request.verdict.value}"
    )

    return TicketStatusResponse.from_agent_state(updated_state)


# ---------------------------------------------------------------------------
# Endpoint: Listar tickets (desarrollo/debug)
# ---------------------------------------------------------------------------

@app.get(
    "/tickets",
    tags=["debug"],
    summary="Listar todos los tickets (solo desarrollo)",
    response_model=list[TicketStatusResponse],
)
async def list_tickets():
    """
    Lista todos los tickets almacenados.

    ARCHITECTURAL_DECISION: Este endpoint solo existe para desarrollo/debug.
    En producción, listar TODOS los tickets es una operación costosa en DynamoDB
    (full table scan). Se reemplazaría por queries paginadas con GSI por stage
    o por fecha.
    """
    store = app.state.store
    if not hasattr(store, "get_all_tickets"):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Listado no disponible en este store.",
        )

    all_tickets = store.get_all_tickets()
    responses = []
    for ticket_data in all_tickets.values():
        state = AgentState(**ticket_data)
        responses.append(TicketStatusResponse.from_agent_state(state))

    return responses
