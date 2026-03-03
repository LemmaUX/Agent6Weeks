"""
Capa de persistencia para el sistema AgentPatri.

ARCHITECTURAL_DECISION: Se usa DynamoDB (NoSQL) en lugar de PostgreSQL/MySQL. Razones:
  1. Modelo de acceso simple: Los tickets se acceden por ticket_id (key-value lookup).
     No hay JOINs, no hay queries complejas. DynamoDB sobresale en este patrón.
  2. Escalamiento sin ops: DynamoDB auto-escala. A 500 tickets/día (0.006 TPS) estamos
     en free tier, pero si el volumen crece 100x, no hay que re-configurar nada.
  3. Pay-per-request: Sin servidores de DB que pagar cuando no hay tráfico.

Trade-off principal: Sin queries ad-hoc tipo SQL. Si se necesitan reportes complejos
(ej. "todos los tickets de billing escalados en los últimos 7 días"), se necesita
un GSI (Global Secondary Index) o exportar a un data warehouse. Para V1, los reportes
se generan desde las métricas de Prometheus/Grafana, no desde la DB.

En V1, se provee un InMemoryStore para desarrollo sin AWS.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Protocol

from src.config import settings
from src.observability.metrics import logger
from src.schemas import AgentState, DPOTrainingPair


# ---------------------------------------------------------------------------
# Interfaz del Store
# ---------------------------------------------------------------------------

class TicketStore(Protocol):
    """Contrato para la capa de persistencia de tickets."""

    async def save_state(self, state: AgentState) -> None:
        """Persiste el estado completo de un ticket."""
        ...

    async def get_state(self, ticket_id: str) -> AgentState | None:
        """Recupera el estado de un ticket por ID. None si no existe."""
        ...

    async def save_dpo_pair(self, pair: DPOTrainingPair) -> None:
        """Persiste un par de entrenamiento DPO."""
        ...


# ---------------------------------------------------------------------------
# InMemoryStore para desarrollo
# ---------------------------------------------------------------------------

class InMemoryStore:
    """
    Store en memoria para desarrollo local y testing.

    ARCHITECTURAL_DECISION: Dict simple en lugar de SQLite o redis mock.
    Razón: Para V1 con un solo worker, un dict es suficiente. No necesitamos
    persistencia entre restarts en desarrollo — los datos son efímeros.

    Limitación conocida: Con múltiples workers de Uvicorn, cada worker tiene
    su propio dict. En producción, DynamoDB resuelve esto. En desarrollo
    local, usar --workers 1 o aceptar la limitación.
    """

    def __init__(self) -> None:
        self._tickets: dict[str, dict] = {}
        self._dpo_pairs: list[dict] = []
        logger.info("InMemoryStore inicializado (datos se perderán al reiniciar).")

    async def save_state(self, state: AgentState) -> None:
        """Serializa y almacena el estado en el dict interno."""
        state.updated_at = datetime.now(timezone.utc)
        serialized = state.model_dump(mode="json")
        self._tickets[state.ticket_id] = serialized
        logger.debug(f"Estado guardado para ticket {state.ticket_id} (stage={state.stage})")

    async def get_state(self, ticket_id: str) -> AgentState | None:
        """Deserializa y retorna el estado, o None si no existe."""
        data = self._tickets.get(ticket_id)
        if data is None:
            return None
        return AgentState(**data)

    async def save_dpo_pair(self, pair: DPOTrainingPair) -> None:
        """
        Almacena un par DPO en memoria.

        ARCHITECTURAL_DECISION: Se almacena como dict serializado (no como
        Pydantic model) para simular la serialización que ocurriría con DynamoDB.
        Esto permite detectar problemas de serialización en desarrollo.
        """
        self._dpo_pairs.append(pair.model_dump(mode="json"))
        logger.info(
            f"Par DPO guardado para ticket {pair.ticket_id} "
            f"(categoría={pair.category}, total_pairs={len(self._dpo_pairs)})"
        )

    def get_all_dpo_pairs(self) -> list[dict]:
        """Retorna todos los pares DPO almacenados. Solo para desarrollo/testing."""
        return list(self._dpo_pairs)

    def get_all_tickets(self) -> dict[str, dict]:
        """Retorna todos los tickets almacenados. Solo para desarrollo/testing."""
        return dict(self._tickets)


# ---------------------------------------------------------------------------
# DynamoDBStore para producción
# ---------------------------------------------------------------------------

class DynamoDBStore:
    """
    Store basado en DynamoDB para producción.

    ARCHITECTURAL_DECISION: Se usa aioboto3 (async) en vez de boto3 (sync) porque
    FastAPI es async y bloquear un worker con I/O síncrona a DynamoDB reduciría
    la capacidad de concurrencia efectiva.

    Esquema de la tabla:
      - PK: ticket_id (String)
      - Atributos: state_json (String, JSON serializado), updated_at (String, ISO 8601)
      - GSI: stage-index (PK: stage, SK: updated_at) para consultar tickets por etapa.

    PERFORMANCE_NOTE: DynamoDB tiene latencia de ~5-10ms para reads/writes simples.
    Con 500 tickets/día y ~6 writes por ticket (uno por nodo), son ~3000 writes/día
    ≈ 0.035 WPS. Muy por debajo del free tier de 25 WCU.
    """

    def __init__(self) -> None:
        # Importación condicional: aioboto3 solo se necesita cuando se usa DynamoDB.
        try:
            import aioboto3
            self._session = aioboto3.Session()
        except ImportError:
            raise ImportError(
                "aioboto3 es requerido para DynamoDBStore. "
                "Instalar con: pip install aioboto3"
            )
        self._table_name = settings.dynamodb_table_name
        logger.info(f"DynamoDBStore inicializado (tabla: {self._table_name})")

    async def _get_table(self):
        """Obtiene una referencia async a la tabla DynamoDB."""
        async with self._session.resource(
            "dynamodb",
            region_name=settings.aws_region,
        ) as dynamodb:
            return await dynamodb.Table(self._table_name)

    async def save_state(self, state: AgentState) -> None:
        """
        Persiste el estado en DynamoDB.

        PERFORMANCE_NOTE: Se excluye el campo 'embedding' de la clasificación
        para reducir el tamaño del item y ahorrar WCU. Un embedding de 1024 floats
        ocupa ~8KB en JSON. El embedding se puede re-computar si se necesita.
        """
        state.updated_at = datetime.now(timezone.utc)

        # Serializar excluyendo campos costosos de almacenar.
        data = state.model_dump(mode="json")
        if data.get("classification") and "embedding" in data["classification"]:
            data["classification"]["embedding"] = []  # No persistir embeddings en DynamoDB.

        async with self._session.resource(
            "dynamodb", region_name=settings.aws_region
        ) as dynamodb:
            table = await dynamodb.Table(self._table_name)
            await table.put_item(
                Item={
                    "ticket_id": state.ticket_id,
                    "state_json": json.dumps(data),
                    "stage": state.stage.value,
                    "updated_at": state.updated_at.isoformat(),
                }
            )

        logger.debug(f"Estado guardado en DynamoDB para ticket {state.ticket_id}")

    async def get_state(self, ticket_id: str) -> AgentState | None:
        """Recupera el estado desde DynamoDB."""
        async with self._session.resource(
            "dynamodb", region_name=settings.aws_region
        ) as dynamodb:
            table = await dynamodb.Table(self._table_name)
            response = await table.get_item(Key={"ticket_id": ticket_id})

        item = response.get("Item")
        if item is None:
            return None

        data = json.loads(item["state_json"])
        return AgentState(**data)

    async def save_dpo_pair(self, pair: DPOTrainingPair) -> None:
        """Persiste un par DPO en una tabla DynamoDB separada (o item con PK diferente)."""
        async with self._session.resource(
            "dynamodb", region_name=settings.aws_region
        ) as dynamodb:
            table = await dynamodb.Table(f"{self._table_name}-dpo")
            await table.put_item(
                Item={
                    "ticket_id": pair.ticket_id,
                    "pair_json": json.dumps(pair.model_dump(mode="json")),
                    "created_at": pair.created_at.isoformat(),
                }
            )

        logger.info(f"Par DPO guardado en DynamoDB para ticket {pair.ticket_id}")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_store() -> InMemoryStore | DynamoDBStore:
    """
    Factory que selecciona el store apropiado según la configuración.

    ARCHITECTURAL_DECISION: Default a InMemoryStore si no hay credenciales AWS.
    Esto permite que la app arranque sin AWS en desarrollo local, sin
    configuración adicional.
    """
    # En V1, siempre usar InMemoryStore.
    # En producción: verificar si hay credenciales AWS y tabla configurada.
    return InMemoryStore()
