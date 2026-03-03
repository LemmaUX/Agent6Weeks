"""
Módulo de RAG (Retrieval-Augmented Generation) para el sistema de soporte.

ARCHITECTURAL_DECISION: En V1, el retrieval se implementa con un mock in-memory.
Esto NO es un atajo perezoso — es una decisión deliberada por tres razones:
  1. Desacoplamiento: La interfaz (Protocol) define el contrato que debe cumplir
     cualquier implementación futura (Pinecone, Weaviate, pgvector, etc.).
  2. Desarrollo paralelo: El equipo de frontend/API puede trabajar con el mock
     mientras el equipo de infra provisionael vector store.
  3. Testing determinista: Los tests no dependen de un servicio externo.

En V2, reemplazar MockRetriever por PineconeRetriever (o similar) debería ser
un cambio de una línea en la factory function, sin tocar ningún nodo del grafo.

PERFORMANCE_NOTE: La similitud de coseno se calcula con numpy (si disponible)
o con implementación Python pura. Para V1 con ~100 documentos mock, la diferencia
es negligible (<1ms). Con 100K+ documentos, numpy sería obligatorio (o mejor,
delegar a un vector DB especializado).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

from src.config import settings
from src.observability.metrics import logger


# ---------------------------------------------------------------------------
# Interfaz del Retriever (Protocol)
# ---------------------------------------------------------------------------

# ARCHITECTURAL_DECISION: Se usa Protocol (structural subtyping) en lugar de
# ABC (abstract base class). Razón: Protocol permite duck typing tipado —
# cualquier clase que tenga un método `retrieve` con la firma correcta es un
# Retriever válido, sin necesidad de heredar. Esto reduce el acoplamiento y
# facilita testing con mocks simples.

class Retriever(Protocol):
    """Contrato para cualquier sistema de retrieval de documentos."""

    async def retrieve(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        threshold: float = 0.70,
    ) -> list[RetrievedDocument]:
        """
        Recupera los documentos más similares al embedding de consulta.

        Args:
            query_embedding: Vector de embedding de la consulta.
            top_k: Número máximo de documentos a retornar.
            threshold: Score mínimo de similitud para incluir un documento.

        Returns:
            Lista de documentos ordenados por similitud descendente.
        """
        ...


@dataclass
class RetrievedDocument:
    """
    Documento recuperado del índice de similitud.

    ARCHITECTURAL_DECISION: dataclass en vez de Pydantic model.
    Razón: Este es un modelo interno del módulo RAG, no cruza fronteras
    de serialización (API/DB). dataclass es más ligero y suficiente aquí.
    Los datos que SÍ cruzan fronteras (IDs de documentos usados como contexto)
    se copian al AgentState como list[str], no como RetrievedDocument.
    """
    doc_id: str
    content: str
    category: str
    similarity_score: float
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Similitud de coseno — implementación educativa
# ---------------------------------------------------------------------------

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Calcula la similitud de coseno entre dos vectores.

    ARCHITECTURAL_DECISION: Implementación Python pura en lugar de numpy.
    Razón educativa: Mostrar qué hace exactamente la similitud de coseno,
    que es la operación fundamental detrás de todo sistema de embeddings/RAG.

    Fórmula:  cos(θ) = (A · B) / (||A|| × ||B||)

    Donde:
      - A · B = Σ(ai × bi)  → producto punto
      - ||A|| = √Σ(ai²)     → norma euclidiana

    El resultado está en [-1, 1]:
      -  1.0 = vectores idénticos (mismo significado semántico)
      -  0.0 = vectores ortogonales (sin relación semántica)
      - -1.0 = vectores opuestos (significados opuestos, raro en embeddings)

    PERFORMANCE_NOTE: Para V1 con ~100 documentos y dimensión 1024, esto
    toma ~0.1ms. Con 100K documentos, habría que usar numpy vectorizado
    o un índice ANN (Approximate Nearest Neighbor) como FAISS/HNSW.

    Trade-off explícito: Se sacrifica rendimiento por claridad educativa.
    """
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Los vectores deben tener la misma dimensión: {len(vec_a)} vs {len(vec_b)}"
        )

    # Producto punto: Σ(ai × bi)
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))

    # Normas: √Σ(xi²)
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    # Protección contra división por cero (vector nulo).
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Mock Retriever para V1
# ---------------------------------------------------------------------------

class MockRetriever:
    """
    Retriever in-memory con documentos sintéticos para desarrollo y testing.

    ARCHITECTURAL_DECISION: Los documentos mock representan respuestas históricas
    reales (sanitizadas). Cada documento tiene un embedding pre-computado que es
    simplemente un one-hot vector indicando su categoría. Esto permite que el
    sistema funcione end-to-end sin un servicio de embeddings real.

    Para transicionar a producción:
      1. Reemplazar _MOCK_DOCUMENTS con un índice vectorial real.
      2. Reemplazar los embeddings one-hot por embeddings reales del modelo.
      3. Esta clase se puede conservar como fallback para cuando el vector DB
         no esté disponible (circuit breaker pattern).
    """

    def __init__(self) -> None:
        self._documents = self._build_mock_index()
        logger.info(
            f"MockRetriever inicializado con {len(self._documents)} documentos."
        )

    async def retrieve(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[RetrievedDocument]:
        """
        Busca documentos similares al embedding de consulta.

        Flujo:
          1. Calcular similitud de coseno entre query y cada documento.
          2. Filtrar por threshold.
          3. Ordenar por similitud descendente.
          4. Retornar top_k resultados.
        """
        top_k = top_k or settings.rag_top_k
        threshold = threshold or settings.rag_similarity_threshold

        scored_docs: list[tuple[float, RetrievedDocument]] = []

        for doc, embedding in self._documents:
            # PERFORMANCE_NOTE: Iteración lineal O(n). Aceptable para ~100 docs.
            # Con millones de docs, esto debe ser un índice ANN.
            score = cosine_similarity(query_embedding, embedding)

            if score >= threshold:
                doc_with_score = RetrievedDocument(
                    doc_id=doc["id"],
                    content=doc["content"],
                    category=doc["category"],
                    similarity_score=score,
                    metadata=doc.get("metadata", {}),
                )
                scored_docs.append((score, doc_with_score))

        # Ordenar por score descendente y tomar top_k.
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        results = [doc for _, doc in scored_docs[:top_k]]

        logger.info(
            f"RAG retrieval: {len(results)} docs recuperados "
            f"(de {len(self._documents)} totales, threshold={threshold})"
        )
        return results

    def _build_mock_index(self) -> list[tuple[dict, list[float]]]:
        """
        Construye un índice mock con documentos de ejemplo por categoría.

        Los embeddings son vectores simplificados donde la posición de la categoría
        tiene valor alto (0.9) y el resto son valores bajos (0.1). Esto simula
        que documentos de la misma categoría tienen embeddings cercanos.
        """
        # Mapeo de categorías a posiciones en el vector mock.
        category_positions = {
            "billing": 0,
            "technical": 1,
            "account": 2,
            "shipping": 3,
            "returns": 4,
            "general": 5,
        }

        mock_docs = [
            {
                "id": "doc-billing-001",
                "category": "billing",
                "content": (
                    "Para consultas sobre facturación, el estado de los cargos se puede "
                    "verificar en la sección 'Historial de pagos' de su cuenta. Si hay un "
                    "cargo no reconocido, podemos iniciar una investigación que toma 5-7 días hábiles."
                ),
                "metadata": {"resolution_time_hours": 48, "success_rate": 0.92},
            },
            {
                "id": "doc-billing-002",
                "category": "billing",
                "content": (
                    "Los reembolsos se procesan dentro de 3 a 5 días hábiles después de la "
                    "aprobación. Si no ve el reembolso en su estado de cuenta después de este "
                    "período, por favor contáctenos con el número de referencia del caso."
                ),
                "metadata": {"resolution_time_hours": 24, "success_rate": 0.95},
            },
            {
                "id": "doc-technical-001",
                "category": "technical",
                "content": (
                    "Si experimenta problemas de conexión, recomendamos: 1) Verificar su conexión "
                    "a internet, 2) Limpiar caché del navegador, 3) Deshabilitar extensiones, "
                    "4) Intentar en modo incógnito. Si el problema persiste, necesitaremos los "
                    "logs del navegador (F12 → Console)."
                ),
                "metadata": {"resolution_time_hours": 4, "success_rate": 0.88},
            },
            {
                "id": "doc-technical-002",
                "category": "technical",
                "content": (
                    "Los errores de API 429 (Too Many Requests) indican que ha excedido el "
                    "límite de tasa. El límite actual es de 100 requests/minuto. Implemente "
                    "retry con backoff exponencial o solicite un aumento de límite contactando "
                    "a su account manager."
                ),
                "metadata": {"resolution_time_hours": 2, "success_rate": 0.97},
            },
            {
                "id": "doc-account-001",
                "category": "account",
                "content": (
                    "Para restablecer su contraseña, visite la página de login y haga clic en "
                    "'¿Olvidó su contraseña?'. Recibirá un email con un enlace de restablecimiento "
                    "válido por 24 horas. Si no recibe el email, verifique la carpeta de spam."
                ),
                "metadata": {"resolution_time_hours": 1, "success_rate": 0.99},
            },
            {
                "id": "doc-shipping-001",
                "category": "shipping",
                "content": (
                    "El tiempo estimado de envío es de 3-5 días hábiles para envío estándar "
                    "y 1-2 días hábiles para envío express. Puede rastrear su paquete con el "
                    "número de seguimiento proporcionado en el email de confirmación."
                ),
                "metadata": {"resolution_time_hours": 2, "success_rate": 0.94},
            },
            {
                "id": "doc-returns-001",
                "category": "returns",
                "content": (
                    "Nuestra política de devoluciones permite retornos dentro de los 30 días "
                    "posteriores a la compra. El producto debe estar en su empaque original y "
                    "sin uso. Para iniciar una devolución, acceda a 'Mis pedidos' y seleccione "
                    "'Solicitar devolución' en el pedido correspondiente."
                ),
                "metadata": {"resolution_time_hours": 72, "success_rate": 0.90},
            },
            {
                "id": "doc-general-001",
                "category": "general",
                "content": (
                    "Nuestro horario de atención es de lunes a viernes, 9:00 AM a 6:00 PM "
                    "(hora local). Para urgencias fuera de horario, puede usar nuestro chatbot "
                    "automatizado o dejar un mensaje y le responderemos al inicio del siguiente "
                    "día hábil."
                ),
                "metadata": {"resolution_time_hours": 12, "success_rate": 0.85},
            },
        ]

        # Generar embeddings mock. Dimensión = 6 (una por categoría) para simplicidad.
        # En producción, la dimensión sería 1024+ y provendría del modelo de embeddings.
        index = []
        dim = len(category_positions)
        for doc in mock_docs:
            embedding = [0.1] * dim
            pos = category_positions.get(doc["category"], dim - 1)
            embedding[pos] = 0.9
            index.append((doc, embedding))

        return index


def create_mock_query_embedding(category: str) -> list[float]:
    """
    Genera un embedding mock para una consulta basado en la categoría predicha.

    ARCHITECTURAL_DECISION: En V1, el "embedding" del ticket es simplemente
    un vector one-hot derivado de la categoría predicha. Esto funciona porque
    el mock retriever también usa vectores one-hot. En V2, aquí se llamaría
    a la API de embeddings de Anthropic o a un modelo de embeddings local.

    Esta función existe como punto de extensión claro: cuando se integre un
    modelo de embeddings real, solo hay que reemplazar su cuerpo, no su interfaz.
    """
    category_positions = {
        "billing": 0,
        "technical": 1,
        "account": 2,
        "shipping": 3,
        "returns": 4,
        "general": 5,
    }
    dim = len(category_positions)
    embedding = [0.1] * dim
    pos = category_positions.get(category, dim - 1)
    embedding[pos] = 0.9
    return embedding


# ---------------------------------------------------------------------------
# Factory function para crear el retriever
# ---------------------------------------------------------------------------

def create_retriever() -> MockRetriever:
    """
    Factory que instancia el retriever apropiado.

    ARCHITECTURAL_DECISION: Factory function en lugar de instanciación directa.
    Razón: Cuando existan múltiples implementaciones (MockRetriever, PineconeRetriever,
    WeaviateRetriever), esta función decide cuál usar basándose en la configuración.

    Ejemplo futuro:
        if settings.vector_db == "pinecone":
            return PineconeRetriever(api_key=settings.pinecone_api_key)
        elif settings.vector_db == "weaviate":
            return WeaviateRetriever(url=settings.weaviate_url)
        else:
            return MockRetriever()
    """
    return MockRetriever()
