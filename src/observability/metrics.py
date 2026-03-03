"""
Instrumentación de observabilidad: OpenTelemetry tracing + Prometheus métricas.

ARCHITECTURAL_DECISION: Se separa la observabilidad en su propio módulo en lugar
de instrumentar inline en cada función. Razones:
  1. Single Responsibility: La lógica de negocio no debería saber cómo se exportan trazas.
  2. Configuración centralizada: Un solo lugar para cambiar de OTLP a Jaeger,
     o de Prometheus a CloudWatch.
  3. Testabilidad: Se puede importar el módulo con exportadores nulos en tests.

Este módulo configura tres pilares de observabilidad:
  - Tracing distribuido (OpenTelemetry): Span por cada nodo del grafo.
  - Métricas (Prometheus): Contadores, histogramas, gauges.
  - Logging estructurado (stdlib logging con trace_id injection).

PERFORMANCE_NOTE: La instrumentación añade ~1-2ms de overhead por nodo.
Con una latencia promedio de ~500ms por nodo (dominada por llamadas LLM),
esto representa <0.5%% de overhead. Aceptable para el valor que aporta.
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable, TypeVar

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from src.config import settings

# ---------------------------------------------------------------------------
# Context variable para propagar el trace_id a los logs
# ---------------------------------------------------------------------------

# ARCHITECTURAL_DECISION: Se usa ContextVar en lugar de threading.local().
# Razón: ContextVar es compatible con asyncio (cada coroutine tiene su propio
# contexto), mientras que threading.local() comparte estado entre coroutines
# del mismo thread, lo cual causaría trace_ids incorrectos en FastAPI async.
_current_trace_id: ContextVar[str] = ContextVar("current_trace_id", default="no-trace")

F = TypeVar("F", bound=Callable[..., Any])


# ---------------------------------------------------------------------------
# Logging estructurado con trace_id
# ---------------------------------------------------------------------------

class TraceIdFilter(logging.Filter):
    """
    Filtro de logging que inyecta el trace_id en cada log record.

    ARCHITECTURAL_DECISION: Se inyecta como filtro de logging, no como
    formatter custom. Razón: los filtros pueden añadir campos al LogRecord
    que luego cualquier formatter puede usar. Esto permite cambiar el formato
    de logging (texto, JSON) sin tocar la lógica de inyección.

    Uso: Cada línea de log incluirá [trace_id=abc123...] permitiendo
    buscar en CloudWatch/Kibana todos los logs de un ticket específico.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = _current_trace_id.get()  # type: ignore[attr-defined]
        return True


def setup_logging() -> logging.Logger:
    """Configura logging estructurado con inyección de trace_id."""
    logger = logging.getLogger("agentpatri")
    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(TraceIdFilter())
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | trace_id=%(trace_id)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    handler.setFormatter(formatter)

    # Evitar duplicación si se llama múltiples veces (e.g., en tests).
    if not logger.handlers:
        logger.addHandler(handler)

    return logger


logger = setup_logging()


# ---------------------------------------------------------------------------
# OpenTelemetry Tracing
# ---------------------------------------------------------------------------

def setup_tracing() -> trace.Tracer:
    """
    Configura el proveedor de tracing de OpenTelemetry.

    ARCHITECTURAL_DECISION: Se usa BatchSpanProcessor en vez de SimpleSpanProcessor.
    Razón: BatchSpanProcessor envía spans en lotes asíncronos al colector,
    evitando que cada span bloquee el thread principal. Para un sistema con
    ~6 spans por ticket (uno por nodo), la diferencia es ~6ms de latencia
    ahorrado en el happy path.

    En desarrollo se añade también ConsoleSpanExporter para ver trazas en stdout
    sin necesidad de un colector OTLP corriendo.
    """
    resource = Resource.create(
        attributes={
            "service.name": settings.otel_service_name,
            "service.version": "1.0.0",
            "deployment.environment": "development",
        }
    )

    provider = TracerProvider(resource=resource)

    # Exportador OTLP para producción (Jaeger, Tempo, etc.)
    otlp_exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_endpoint)
    provider.add_span_processor(BatchSpanProcessor(otlp_exporter))

    # Exportador de consola para desarrollo local (desactivar en producción).
    # PERFORMANCE_NOTE: ConsoleSpanExporter es síncrono y escribe a stdout.
    # En producción, remover esta línea o condicionarla a un flag de debug.
    if settings.log_level.upper() == "DEBUG":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    return trace.get_tracer(settings.otel_service_name)


# Singleton del tracer. Se inicializa al importar el módulo.
# ARCHITECTURAL_DECISION: Inicialización eager (al import) en lugar de lazy.
# Razón: si OTEL no puede conectarse al colector, queremos saberlo al arrancar
# la app, no 10 minutos después cuando llega el primer ticket.
try:
    tracer = setup_tracing()
except Exception as e:
    # Fallback: si OTEL falla, usar un tracer nulo que no hace nada.
    # Esto permite que la app funcione sin observabilidad en desarrollo local.
    logging.getLogger("agentpatri").warning(
        f"No se pudo inicializar OpenTelemetry: {e}. Usando tracer nulo."
    )
    tracer = trace.get_tracer("agentpatri-fallback")


# ---------------------------------------------------------------------------
# Prometheus Métricas
# ---------------------------------------------------------------------------

# ARCHITECTURAL_DECISION: Las métricas se definen como variables de módulo
# (no dentro de clases). Razón: Prometheus client de Python usa un registry
# global y no permite registrar la misma métrica dos veces. Definirlas a nivel
# módulo garantiza unicidad y permite importarlas desde cualquier parte:
#   from src.observability.metrics import ticket_processing_latency

ticket_processing_latency = Histogram(
    name="ticket_processing_latency_seconds",
    documentation=(
        "Latencia end-to-end de procesamiento de un ticket, "
        "desde ingesta hasta borrador generado (sin incluir revisión humana)."
    ),
    labelnames=["channel", "category", "escalated"],
    # PERFORMANCE_NOTE: Los buckets están calibrados para el rango esperado:
    # - Haiku: ~200ms-1s por llamada.
    # - Sonnet: ~500ms-3s por llamada.
    # - Pipeline completo: ~1s-10s.
    buckets=(0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 30.0),
)

llm_token_usage = Counter(
    name="llm_token_usage_total",
    documentation="Total de tokens consumidos, desglosados por modelo y tipo (input/output).",
    labelnames=["model", "token_type"],
)

draft_acceptance_rate = Counter(
    name="draft_feedback_total",
    documentation=(
        "Conteo de feedbacks por veredicto. La tasa de aceptación se calcula "
        "como accepted / (accepted + edited + rejected) en Grafana."
    ),
    labelnames=["verdict", "category"],
)

tickets_in_progress = Gauge(
    name="tickets_in_progress",
    documentation="Número de tickets actualmente en procesamiento en el grafo.",
    labelnames=["stage"],
)

classification_confidence = Histogram(
    name="classification_confidence_score",
    documentation="Distribución de scores de confianza del clasificador.",
    labelnames=["category", "model"],
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9, 0.95, 1.0),
)


def start_metrics_server() -> None:
    """
    Inicia el servidor HTTP de Prometheus para scraping.

    ARCHITECTURAL_DECISION: Servidor HTTP separado (no integrado en FastAPI).
    Razón: Prometheus scrapeará /metrics en un puerto dedicado. Mezclar con
    la API de negocio en el mismo puerto complicaría el routing y el control
    de acceso (métricas no deberían requerir autenticación de la API).
    """
    start_http_server(port=settings.prometheus_port)
    logger.info(f"Servidor Prometheus iniciado en puerto {settings.prometheus_port}")


# ---------------------------------------------------------------------------
# Decorador para instrumentar nodos del grafo
# ---------------------------------------------------------------------------

def traced_node(node_name: str):
    """
    Decorador que instrumenta un nodo de LangGraph con tracing y métricas.

    Cada nodo decorado:
      1. Crea un span de OTEL con el nombre del nodo.
      2. Inyecta el trace_id en el ContextVar para que los logs lo incluyan.
      3. Actualiza el gauge de tickets_in_progress.
      4. Captura excepciones y las registra en el span.

    ARCHITECTURAL_DECISION: Decorador en lugar de middleware de LangGraph.
    Razón: LangGraph no tiene un sistema de middleware nativo. La alternativa
    sería wrappear el grafo con un callback handler, pero eso acopla la
    observabilidad a la implementación interna de LangGraph. Un decorador
    por nodo es explícito, testeable, y sobrevive cambios de versión de LangGraph.

    Uso:
        @traced_node("classify_ticket")
        async def classify_ticket(state: dict) -> dict:
            ...
    """
    def decorator(func: F) -> F:
        @wraps(func)
        async def wrapper(state: dict, *args: Any, **kwargs: Any) -> dict:
            with tracer.start_as_current_span(
                name=f"node.{node_name}",
                attributes={
                    "node.name": node_name,
                    "ticket.id": state.get("ticket_id", "unknown"),
                    "ticket.channel": state.get("raw_ticket", {}).get("channel", "unknown")
                    if isinstance(state.get("raw_ticket"), dict)
                    else "unknown",
                },
            ) as span:
                # Inyectar trace_id en el ContextVar para logging.
                span_context = span.get_span_context()
                trace_id_hex = format(span_context.trace_id, "032x")
                _current_trace_id.set(trace_id_hex)

                # Actualizar gauge de tickets en progreso.
                tickets_in_progress.labels(stage=node_name).inc()

                try:
                    result = await func(state, *args, **kwargs)
                    span.set_attribute("node.success", True)
                    return result

                except Exception as e:
                    span.set_attribute("node.success", False)
                    span.record_exception(e)
                    logger.error(
                        f"Error en nodo {node_name}: {e}",
                        exc_info=True,
                    )
                    raise

                finally:
                    tickets_in_progress.labels(stage=node_name).dec()

        return wrapper  # type: ignore[return-value]
    return decorator


def get_current_trace_id() -> str:
    """Obtiene el trace_id actual para inyección en campos del estado."""
    return _current_trace_id.get()
