"""
Esquemas de datos centrales del sistema AgentPatri.

ARCHITECTURAL_DECISION: Todos los modelos usan Pydantic v2 BaseModel.
Se eligió Pydantic sobre dataclasses o TypedDict por tres razones:
  1. Validación en runtime: Los tickets llegan de fuentes externas (email, chat, WhatsApp)
     con formatos impredecibles. Pydantic valida y coerce automáticamente.
  2. Serialización nativa: .model_dump() / .model_json_schema() permiten
     persistir el estado del grafo en DynamoDB sin transformaciones manuales.
  3. Compatibilidad con FastAPI: FastAPI usa Pydantic natively para request/response,
     evitando capas de transformación intermedias.

Trade-off: Pydantic v2 es ~10x más rápido que v1 pero tiene breaking changes.
Se acepta el costo de migración porque a 500 tickets/día la validación NO es cuello
de botella, pero la claridad del esquema SÍ es crítica para mantenimiento.

Alternativas descartadas:
  - TypedDict: No valida en runtime. Para datos de fuentes externas, esto es inaceptable.
  - attrs: Buena librería, pero pierde la integración nativa con FastAPI y LangGraph.
  - dataclasses: Sin validación. Mezclar con un validador externo añade complejidad sin beneficio.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enumeraciones del dominio
# ---------------------------------------------------------------------------

class TicketChannel(str, Enum):
    """
    Canal de origen del ticket.

    ARCHITECTURAL_DECISION: Se usa str+Enum para que el valor serialice
    directamente como string en JSON, evitando el patrón .value en cada uso.
    Esto simplifica la persistencia en DynamoDB (que no entiende enums nativos).
    """
    EMAIL = "email"
    CHAT = "chat"
    WHATSAPP = "whatsapp"


class TicketPriority(str, Enum):
    """Prioridad inferida durante la clasificación."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class TicketCategory(str, Enum):
    """
    Categorías de soporte disponibles.

    ARCHITECTURAL_DECISION: Se usa un enum cerrado en V1 en lugar de categorías
    dinámicas. Razón: el clasificador basado en embeddings necesita una taxonomía
    fija contra la cual calcular similitud de coseno. En V2 se podría migrar a
    un sistema de taxonomía dinámica con clustering, pero para 500 tickets/día
    un enum estático es suficiente y mucho más debuggeable.
    """
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    SHIPPING = "shipping"
    RETURNS = "returns"
    GENERAL = "general"


class FeedbackVerdict(str, Enum):
    """
    Resultado del review humano sobre el borrador generado.

    ARCHITECTURAL_DECISION: Se usan exactamente 3 opciones porque mapean
    directamente a señales de entrenamiento para DPO (Direct Preference Optimization):
      - ACCEPTED: El borrador es correcto → par (prompt, chosen_response)
      - EDITED:   El humano corrigió → par (prompt, chosen=editado, rejected=original)
      - REJECTED: Descartado → par (prompt, rejected_response)

    Esto permite construir un dataset de preferencias sin post-procesamiento.
    """
    ACCEPTED = "accepted"
    EDITED = "edited"
    REJECTED = "rejected"


class ProcessingStage(str, Enum):
    """Etapa actual del ticket dentro del grafo de LangGraph."""
    INGESTED = "ingested"
    NORMALIZED = "normalized"
    CLASSIFIED = "classified"
    CONFIDENCE_CHECK = "confidence_check"
    ESCALATED = "escalated"
    DRAFT_GENERATED = "draft_generated"
    HUMAN_REVIEW = "human_review"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Modelos de datos: Input
# ---------------------------------------------------------------------------

class RawTicket(BaseModel):
    """
    Ticket tal como llega de la fuente externa (email, webhook, etc.).

    Este modelo representa la FRONTERA DEL SISTEMA: es el primer punto donde
    datos no confiables del exterior se validan.

    SECURITY_BOUNDARY: Todos los campos string tienen max_length para prevenir
    ataques de payload inflado (un email malicioso de 10MB crashearía el embedding).
    """
    channel: TicketChannel
    sender_id: str = Field(
        ...,
        max_length=256,
        description="Identificador del remitente (email, phone, user_id)",
    )
    subject: str = Field(
        default="",
        max_length=500,
        description="Asunto del mensaje. Vacío para canales sin asunto (WhatsApp).",
    )
    body: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="Cuerpo del mensaje. Límite de 10K chars cubre el 99.9%% de tickets reales.",
    )
    metadata: dict = Field(
        default_factory=dict,
        description="Datos adicionales del canal (headers email, wa_message_id, etc.).",
    )

    # SECURITY_BOUNDARY: Sanitización básica del cuerpo del ticket.
    # En producción esto se complementaría con una lib de sanitización HTML
    # (como bleach) para canales que pueden contener markup (email).
    @field_validator("body")
    @classmethod
    def sanitize_body(cls, v: str) -> str:
        """Elimina null bytes y normaliza whitespace excesivo."""
        v = v.replace("\x00", "")
        # No stripear todo el whitespace porque puede ser significativo
        # en mensajes formateados, pero sí colapsar líneas vacías excesivas.
        import re
        return re.sub(r"\n{4,}", "\n\n\n", v)


# ---------------------------------------------------------------------------
# Modelos de datos: Estado del grafo (LangGraph State)
# ---------------------------------------------------------------------------

# ARCHITECTURAL_DECISION: El estado del grafo se define como un Pydantic model
# en lugar del TypedDict que sugiere la documentación de LangGraph.
# Razón: Pydantic nos da validación en cada transición de nodo, lo cual es
# invaluable para debugging. El overhead de validación es ~0.1ms por transición,
# negligible frente a los ~200ms de cada llamada LLM.
#
# Para usar este model como State de LangGraph, se convierte a dict con
# .model_dump() al entrar al grafo y se reconstruye al salir. Ver graph.py.

class ClassificationResult(BaseModel):
    """Resultado del nodo de clasificación."""
    category: TicketCategory
    confidence_score: Annotated[
        float,
        Field(ge=0.0, le=1.0, description="Score de confianza [0, 1]"),
    ]
    embedding: list[float] = Field(
        default_factory=list,
        description="Vector de embedding del ticket normalizado. Dimensión depende del modelo.",
    )
    model_used: str = Field(
        default="",
        description="Identificador del modelo que generó la clasificación.",
    )


class DraftResponse(BaseModel):
    """Borrador de respuesta generado por el LLM."""
    content: str = Field(
        ...,
        description="Texto del borrador de respuesta.",
    )
    model_used: str = Field(
        default="claude-3-5-haiku-20241022",
        description="Modelo LLM que generó el borrador.",
    )
    rag_context_ids: list[str] = Field(
        default_factory=list,
        description="IDs de los documentos usados como contexto RAG.",
    )
    token_usage: TokenUsage | None = None


class TokenUsage(BaseModel):
    """
    Tracking de tokens consumidos.

    PERFORMANCE_NOTE: Se registra por cada llamada LLM para alimentar
    la métrica de Prometheus `llm_token_usage` y para control de costos.
    A 500 tickets/día con ~1000 tokens promedio, el costo con Haiku es ~$0.50/día.
    Con Sonnet sube a ~$7.50/día. Esta diferencia justifica el sistema de
    escalamiento condicional por confianza.
    """
    input_tokens: int = 0
    output_tokens: int = 0


# Re-declare DraftResponse.token_usage now that TokenUsage is defined
DraftResponse.model_rebuild()


class HumanFeedback(BaseModel):
    """
    Feedback del operador humano sobre el borrador.

    ARCHITECTURAL_DECISION: Se almacena tanto el borrador original como la
    versión editada (si aplica). Esto es crítico para DPO: necesitamos pares
    (chosen, rejected) y sin el original no podemos generar el par cuando
    verdict == EDITED.
    """
    verdict: FeedbackVerdict
    reviewer_id: str = Field(
        ...,
        description="ID del operador humano que revisó.",
    )
    edited_content: str | None = Field(
        default=None,
        description="Versión editada. Solo presente si verdict == EDITED.",
    )
    rejection_reason: str | None = Field(
        default=None,
        description="Motivo del rechazo. Solo presente si verdict == REJECTED.",
    )
    review_duration_ms: int | None = Field(
        default=None,
        ge=0,
        description="Tiempo que tomó la revisión en milisegundos.",
    )
    reviewed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )


class AgentState(BaseModel):
    """
    Estado completo del ticket en tránsito por el grafo de LangGraph.

    ARCHITECTURAL_DECISION: Un modelo plano (flat) en lugar de estado anidado
    con herencia. Razón: LangGraph serializa/deserializa el estado completo en
    cada transición entre nodos. Un modelo plano minimiza la complejidad de
    serialización y hace trivial la inspección del estado en logs/dashboards.

    Trade-off: Algunos campos son opcionales (None) porque solo se populan
    en ciertos nodos. Esto sacrifica type-safety estricta por simplicidad del
    flujo de datos. En V2, se podrían usar Union types con discriminador para
    modelar cada etapa como un tipo distinto, pero la complejidad no se justifica
    para V1.

    PERFORMANCE_NOTE: El campo `embedding` (list[float]) puede ser hasta 1536 floats
    para ada-002 o 1024 para modelos Anthropic. Se mantiene en el state para evitar
    re-computación, pero se excluye de la serialización a DynamoDB (ver storage.py)
    para ahorrar WCU (Write Capacity Units).
    """
    # --- Identificación ---
    ticket_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="ID único del ticket. UUID v4 para evitar colisiones sin coordinación.",
    )
    trace_id: str = Field(
        default="",
        description="OpenTelemetry trace_id para correlación de logs.",
    )

    # --- Datos del ticket ---
    raw_ticket: RawTicket
    normalized_text: str = Field(
        default="",
        description="Texto limpio y normalizado para procesamiento.",
    )

    # --- Clasificación ---
    classification: ClassificationResult | None = None

    # --- Generación ---
    draft: DraftResponse | None = None

    # --- Revisión humana ---
    human_feedback: HumanFeedback | None = None

    # --- Metadatos de control ---
    stage: ProcessingStage = ProcessingStage.INGESTED
    escalated: bool = Field(
        default=False,
        description="True si el ticket fue escalado a modelo mayor por baja confianza.",
    )
    error_message: str | None = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    # --- Trazabilidad de costos ---
    total_tokens: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Acumulado de tokens usados en todas las llamadas LLM.",
    )


# ---------------------------------------------------------------------------
# Modelos de API (Request/Response para FastAPI)
# ---------------------------------------------------------------------------

class SubmitTicketRequest(BaseModel):
    """
    Request body para el endpoint POST /tickets.

    ARCHITECTURAL_DECISION: Se usa un modelo separado del RawTicket para la API.
    Razón: el modelo de API define el contrato público, mientras que RawTicket
    es un modelo interno. Si mañana se añade autenticación por API key, el cambio
    solo afecta al modelo de API, no al modelo interno del grafo.
    """
    channel: TicketChannel
    sender_id: str = Field(..., max_length=256)
    subject: str = Field(default="", max_length=500)
    body: str = Field(..., min_length=1, max_length=10_000)
    metadata: dict = Field(default_factory=dict)

    def to_raw_ticket(self) -> RawTicket:
        """Convierte el request de API a modelo interno."""
        return RawTicket(**self.model_dump())


class TicketStatusResponse(BaseModel):
    """Response para GET /tickets/{ticket_id}."""
    ticket_id: str
    stage: ProcessingStage
    category: TicketCategory | None = None
    confidence_score: float | None = None
    escalated: bool = False
    draft_content: str | None = None
    human_feedback: HumanFeedback | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_agent_state(cls, state: AgentState) -> TicketStatusResponse:
        """Factory method para construir response desde el estado del agente."""
        return cls(
            ticket_id=state.ticket_id,
            stage=state.stage,
            category=state.classification.category if state.classification else None,
            confidence_score=state.classification.confidence_score if state.classification else None,
            escalated=state.escalated,
            draft_content=state.draft.content if state.draft else None,
            human_feedback=state.human_feedback,
            created_at=state.created_at,
            updated_at=state.updated_at,
        )


class SubmitFeedbackRequest(BaseModel):
    """Request para POST /tickets/{ticket_id}/feedback."""
    verdict: FeedbackVerdict
    reviewer_id: str
    edited_content: str | None = None
    rejection_reason: str | None = None

    @field_validator("edited_content")
    @classmethod
    def edited_content_required_for_edit(cls, v: str | None, info) -> str | None:
        """Valida que se proporcione contenido editado cuando el veredicto es EDITED."""
        if info.data.get("verdict") == FeedbackVerdict.EDITED and not v:
            raise ValueError("edited_content es requerido cuando verdict es 'edited'")
        return v

    @field_validator("rejection_reason")
    @classmethod
    def rejection_reason_required_for_reject(cls, v: str | None, info) -> str | None:
        """Valida que se proporcione razón cuando el veredicto es REJECTED."""
        if info.data.get("verdict") == FeedbackVerdict.REJECTED and not v:
            raise ValueError("rejection_reason es requerido cuando verdict es 'rejected'")
        return v


# ---------------------------------------------------------------------------
# Modelos para DPO (Direct Preference Optimization) logging
# ---------------------------------------------------------------------------

class DPOTrainingPair(BaseModel):
    """
    Par de entrenamiento para DPO futuro.

    ARCHITECTURAL_DECISION: Se genera en el momento del feedback, no como
    batch posterior. Razón: en el momento del feedback tenemos todo el contexto
    (prompt, respuesta original, edición humana) en memoria. Generarlo después
    requeriría re-hidratar el estado completo, lo cual es más frágil y costoso.

    El formato sigue la convención de Anthropic para fine-tuning:
    - prompt: El texto del ticket + contexto RAG
    - chosen: La respuesta preferida (editada por humano o aceptada)
    - rejected: La respuesta no preferida (borrador original si fue editado)
    """
    ticket_id: str
    prompt: str = Field(
        ...,
        description="Texto de entrada que se dio al modelo.",
    )
    chosen: str = Field(
        ...,
        description="Respuesta preferida (humano o aceptada).",
    )
    rejected: str = Field(
        default="",
        description="Respuesta rechazada. Vacío si fue ACCEPTED sin edición.",
    )
    category: TicketCategory
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
