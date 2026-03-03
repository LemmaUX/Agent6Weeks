"""
Configuración centralizada del sistema AgentPatri.

ARCHITECTURAL_DECISION: Se usa pydantic-settings (BaseSettings) en lugar de
archivos .yaml, .toml, o configparser. Razones:
  1. Herencia automática de variables de entorno: En Docker/ECS las variables
     de entorno son el mecanismo estándar de configuración (12-Factor App).
  2. Validación tipada: Un CONFIDENCE_THRESHOLD="abc" falla al arrancar,
     no en runtime cuando un ticket lo necesita.
  3. Valores por defecto documentados: Cada campo tiene un default explícito
     con descripción, sirviendo como documentación viva de la configuración.

Alternativas descartadas:
  - python-dotenv suelto: Sin validación de tipos.
  - YAML/TOML: Requiere parsing manual y no valida tipos sin esquema adicional.
  - Dynaconf: Excesivamente complejo para V1 con ~15 parámetros de configuración.
"""

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Configuración del sistema, cargada desde variables de entorno.

    Cada campo mapea a una variable de entorno con el prefijo definido
    en model_config. Ejemplo: ANTHROPIC_API_KEY → settings.anthropic_api_key

    SECURITY_BOUNDARY: Las API keys se leen exclusivamente desde variables
    de entorno, NUNCA desde archivos de configuración versionados en git.
    El .env se incluye en .gitignore y solo existe en entornos de desarrollo.
    """

    # --- Anthropic LLM ---
    anthropic_api_key: str = Field(
        default="",
        description="API key de Anthropic. Requerida para clasificación y generación.",
    )
    haiku_model: str = Field(
        default="claude-3-5-haiku-20241022",
        description=(
            "Modelo 'rápido' para clasificación inicial y generación de borradores. "
            "Haiku ofrece ~0.25$/MTok input vs ~3$/MTok de Sonnet. Para 500 tickets/día "
            "esto representa ~$0.50/día vs ~$7.50/día."
        ),
    )
    sonnet_model: str = Field(
        default="claude-sonnet-4-20250514",
        description=(
            "Modelo 'potente' para escalamientos cuando la confianza es baja. "
            "Se usa solo cuando confidence_score < confidence_threshold."
        ),
    )

    # --- Clasificación ---
    confidence_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description=(
            "Umbral de confianza para escalamiento. Si el clasificador reporta un score "
            "inferior a este valor, el ticket se re-procesa con el modelo mayor (Sonnet). "
            "0.65 es un valor empírico: lo suficientemente alto para atrapar clasificaciones "
            "dudosas, lo suficientemente bajo para no escalar más del ~15%% del volumen."
        ),
    )
    embedding_dimension: int = Field(
        default=1024,
        description="Dimensión de los vectores de embedding. Depende del modelo usado.",
    )

    # --- RAG ---
    rag_top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description=(
            "Número de documentos a recuperar del índice de similitud. "
            "3 ofrece buen balance: suficiente contexto sin exceder el context window "
            "ni inflar costos de tokens."
        ),
    )
    rag_similarity_threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Score mínimo de similitud de coseno para incluir un documento como contexto.",
    )

    # --- AWS ---
    aws_region: str = Field(
        default="us-east-1",
        description="Región AWS para DynamoDB y S3.",
    )
    dynamodb_table_name: str = Field(
        default="agentpatri-tickets",
        description="Nombre de la tabla DynamoDB para persistencia de tickets.",
    )
    s3_bucket_name: str = Field(
        default="agentpatri-attachments",
        description="Bucket S3 para attachments de tickets (emails con archivos adjuntos).",
    )

    # --- Observabilidad ---
    otel_exporter_endpoint: str = Field(
        default="http://localhost:4317",
        description="Endpoint del colector OTEL (gRPC). En producción apunta al sidecar o daemon.",
    )
    otel_service_name: str = Field(
        default="agentpatri",
        description="Nombre del servicio en trazas y métricas.",
    )
    prometheus_port: int = Field(
        default=9090,
        description="Puerto donde se exponen las métricas de Prometheus.",
    )
    log_level: str = Field(
        default="INFO",
        description="Nivel de logging. DEBUG en desarrollo, INFO en producción.",
    )

    # --- API ---
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(
        default=4,
        description=(
            "Número de workers Uvicorn. 4 es suficiente para 500 tickets/día "
            "(~0.006 req/s). El cuello de botella es la latencia LLM, no la concurrencia HTTP."
        ),
    )

    model_config = {
        # ARCHITECTURAL_DECISION: No se usa prefijo de env var.
        # Razón: las variables como ANTHROPIC_API_KEY son estándar del SDK
        # y no deberían renombrarse. Para variables custom propias se podría
        # añadir un prefijo, pero en V1 con pocas variables la simplicidad gana.
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


# Singleton de configuración.
# ARCHITECTURAL_DECISION: Singleton módulo-level en lugar de dependency injection.
# En V1 con una sola instancia de la app, la simplicidad de un singleton global
# supera la testabilidad de DI. Para testing se puede parchear con monkeypatch
# o crear instancias ad-hoc: Settings(anthropic_api_key="test-key").
settings = Settings()
