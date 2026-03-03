"""
Nodos del grafo de agentes LangGraph.

Cada función en este módulo es un NODO del grafo: recibe el estado completo
del ticket, ejecuta una operación, y retorna el estado actualizado.

ARCHITECTURAL_DECISION: Los nodos son funciones async independientes, no métodos
de una clase. Razones:
  1. LangGraph espera callables con firma (state) -> state.
  2. Funciones independientes son más fáciles de testear unitariamente.
  3. Las dependencias (retriever, store, anthropic client) se inyectan como
     argumentos del closure que crea el grafo (ver graph.py), evitando globals.

Convención de nodos:
  - Input: dict (estado serializado del grafo).
  - Output: dict con las claves del estado que fueron modificadas.
  - LangGraph mergea automáticamente el output con el estado existente.

PERFORMANCE_NOTE: Cada nodo es async porque las llamadas a LLM (Anthropic) y
storage (DynamoDB) son I/O-bound. Usar async permite que FastAPI maneje otros
requests mientras un ticket espera la respuesta del LLM.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone

import anthropic

from src.config import settings
from src.observability.metrics import (
    classification_confidence,
    draft_acceptance_rate,
    llm_token_usage,
    logger,
    traced_node,
    get_current_trace_id,
)
from src.rag.retriever import (
    MockRetriever,
    RetrievedDocument,
    create_mock_query_embedding,
)
from src.schemas import (
    AgentState,
    ClassificationResult,
    DPOTrainingPair,
    DraftResponse,
    FeedbackVerdict,
    HumanFeedback,
    ProcessingStage,
    TicketCategory,
    TokenUsage,
)
from src.storage.store import InMemoryStore


# ---------------------------------------------------------------------------
# Nodo 1: Normalización del ticket
# ---------------------------------------------------------------------------

@traced_node("normalize_ticket")
async def normalize_ticket(state: dict) -> dict:
    """
    Normaliza el texto crudo del ticket para procesamiento uniforme.

    ARCHITECTURAL_DECISION: La normalización es un nodo separado (no parte
    de la clasificación) porque:
      1. Separación de responsabilidades: Normalizar texto != clasificar texto.
      2. Reutilización: El texto normalizado se usa tanto para clasificación
         como para generación del borrador y RAG.
      3. Debugging: Si la clasificación falla, podemos inspeccionar el texto
         normalizado para saber si el problema es de calidad de datos.

    Operaciones de normalización:
      - Unicode NFKC (normaliza caracteres equivalentes).
      - Eliminación de HTML básico (emails suelen tener tags).
      - Colapso de whitespace excesivo.
      - Preservación de estructura (no StripAll, los linebreaks importan).
    """
    raw_ticket_data = state.get("raw_ticket", {})
    subject = raw_ticket_data.get("subject", "")
    body = raw_ticket_data.get("body", "")

    # Combinar subject + body para procesamiento unificado.
    raw_text = f"{subject}\n\n{body}" if subject else body

    # Paso 1: Normalización Unicode NFKC.
    # NFKC normaliza variantes de caracteres (ej: ﬁ → fi, ² → 2).
    # Esto previene que el clasificador trate "ﬁnance" y "finance" como distintos.
    normalized = unicodedata.normalize("NFKC", raw_text)

    # Paso 2: Eliminación de tags HTML básicos.
    # SECURITY_BOUNDARY: No se usa BeautifulSoup en V1 por simplicidad,
    # pero regex para HTML es frágil. En producción, usar bleach o lxml.
    normalized = re.sub(r"<[^>]+>", " ", normalized)

    # Paso 3: Colapso de whitespace.
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    normalized = normalized.strip()

    logger.info(
        f"Ticket normalizado: {len(raw_text)} chars → {len(normalized)} chars"
    )

    return {
        "normalized_text": normalized,
        "stage": ProcessingStage.NORMALIZED.value,
        "trace_id": get_current_trace_id(),
    }


# ---------------------------------------------------------------------------
# Nodo 2: Clasificación del ticket
# ---------------------------------------------------------------------------

@traced_node("classify_ticket")
async def classify_ticket(state: dict) -> dict:
    """
    Clasifica el ticket en una categoría usando Claude como clasificador.

    ARCHITECTURAL_DECISION: Se usa un LLM para clasificación en lugar de un
    modelo ML tradicional (SVM, BERT fine-tuned, etc.). Razones:
      1. Zero-shot: No requiere datos de entrenamiento etiquetados para arrancar.
      2. Explicabilidad: El LLM puede explicar por qué eligió la categoría.
      3. Costo aceptable: Con Haiku a ~$0.25/MTok input y ~100 tokens por
         clasificación, el costo es ~$0.000025/ticket ≈ $0.0125/día.

    Trade-off: Un modelo ML local sería ~100x más rápido (1ms vs 200ms) y
    sin costo de API. Pero requiere datos etiquetados, infraestructura de
    training, y mantenimiento. Para V1 con 500 tickets/día, el LLM es más
    pragmático.

    El prompt está diseñado para retornar JSON estructurado, NO para generar
    texto libre. Esto facilita el parsing y reduce alucinaciones.
    """
    normalized_text = state.get("normalized_text", "")
    escalated = state.get("escalated", False)

    # Seleccionar modelo según si es primera vez o escalamiento.
    model = settings.sonnet_model if escalated else settings.haiku_model

    categories = [cat.value for cat in TicketCategory]

    # ARCHITECTURAL_DECISION: Prompt con JSON schema explícito.
    # Se le pide al modelo que retorne SOLO JSON, sin explicaciones.
    # Esto reduce tokens de output (~60%) y facilita parsing.
    classification_prompt = f"""Clasifica el siguiente ticket de soporte en exactamente UNA de estas categorías: {', '.join(categories)}

Ticket:
\"\"\"
{normalized_text}
\"\"\"

Responde SOLO con un JSON válido con este formato exacto:
{{"category": "<categoría>", "confidence": <float entre 0 y 1>, "reasoning": "<explicación breve>"}}

Reglas:
- confidence debe reflejar qué tan seguro estás de la clasificación.
- Si el ticket es ambiguo o podría pertenecer a múltiples categorías, usa un confidence bajo (<0.6).
- reasoning debe ser una frase corta explicando la decisión."""

    try:
        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        response = await client.messages.create(
            model=model,
            max_tokens=200,
            messages=[{"role": "user", "content": classification_prompt}],
        )

        # Extraer el texto de la respuesta.
        response_text = response.content[0].text

        # SECURITY_BOUNDARY: Parsear JSON de forma segura.
        # El regex extrae solo el primer objeto JSON para evitar injection
        # donde el LLM incluya texto adicional antes/después del JSON.
        import json
        json_match = re.search(r"\{[^}]+\}", response_text)
        if json_match:
            parsed = json.loads(json_match.group())
        else:
            raise ValueError(f"No se encontró JSON en la respuesta: {response_text}")

        # Validar que la categoría retornada sea válida.
        category_str = parsed.get("category", "general").lower()
        try:
            category = TicketCategory(category_str)
        except ValueError:
            logger.warning(
                f"Categoría inválida del LLM: '{category_str}'. Usando 'general'."
            )
            category = TicketCategory.GENERAL

        confidence = float(parsed.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))  # Clamp a [0, 1].

        # Registrar métricas.
        token_usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        llm_token_usage.labels(model=model, token_type="input").inc(token_usage.input_tokens)
        llm_token_usage.labels(model=model, token_type="output").inc(token_usage.output_tokens)
        classification_confidence.labels(category=category.value, model=model).observe(confidence)

        # Generar embedding mock (en V2, llamar a API de embeddings real).
        embedding = create_mock_query_embedding(category.value)

        logger.info(
            f"Clasificación: category={category.value}, confidence={confidence:.2f}, "
            f"model={model}, tokens={token_usage.input_tokens}+{token_usage.output_tokens}"
        )

        classification = ClassificationResult(
            category=category,
            confidence_score=confidence,
            embedding=embedding,
            model_used=model,
        )

        # Acumular tokens usados.
        existing_tokens = state.get("total_tokens", {})
        total_input = existing_tokens.get("input_tokens", 0) + token_usage.input_tokens
        total_output = existing_tokens.get("output_tokens", 0) + token_usage.output_tokens

        return {
            "classification": classification.model_dump(),
            "stage": ProcessingStage.CLASSIFIED.value,
            "total_tokens": {"input_tokens": total_input, "output_tokens": total_output},
        }

    except anthropic.APIError as e:
        logger.error(f"Error de API Anthropic en clasificación: {e}")
        return {
            "stage": ProcessingStage.FAILED.value,
            "error_message": f"Error de clasificación: {str(e)}",
        }


# ---------------------------------------------------------------------------
# Nodo 3: Check de confianza (Edge condicional helper)
# ---------------------------------------------------------------------------

def confidence_router(state: dict) -> str:
    """
    Función de routing condicional para el edge después de la clasificación.

    ARCHITECTURAL_DECISION: Esto NO es un nodo, es una función de routing que
    LangGraph usa para decidir el siguiente nodo. Se mantiene separada de los
    nodos porque:
      1. Los edges condicionales de LangGraph esperan una función que retorne
         un string (nombre del nodo destino).
      2. No modifica el estado, solo lo inspecciona.
      3. Es más testeable como función pura (input → string output).

    Lógica:
      - Si ya fue escalado y la confianza sigue baja → generar de todos modos
        (no hay modelo más potente disponible).
      - Si confianza < threshold y NO ha sido escalado → escalar a Sonnet.
      - Si confianza >= threshold → generar borrador.
    """
    classification = state.get("classification", {})
    confidence = classification.get("confidence_score", 0.0)
    already_escalated = state.get("escalated", False)

    if confidence < settings.confidence_threshold and not already_escalated:
        logger.info(
            f"Confianza ({confidence:.2f}) < threshold ({settings.confidence_threshold}). "
            f"Escalando a modelo mayor."
        )
        return "escalate_model"
    else:
        if already_escalated and confidence < settings.confidence_threshold:
            logger.warning(
                f"Confianza sigue baja ({confidence:.2f}) después de escalamiento. "
                f"Procediendo con borrador de todos modos."
            )
        return "generate_draft"


# ---------------------------------------------------------------------------
# Nodo 4: Escalamiento a modelo mayor
# ---------------------------------------------------------------------------

@traced_node("escalate_model")
async def escalate_model(state: dict) -> dict:
    """
    Marca el ticket para re-clasificación con un modelo más potente.

    ARCHITECTURAL_DECISION: Este nodo NO re-clasifica directamente. Solo marca
    el estado como escalado y retorna al nodo de clasificación. Razón:
    Reutilizar el nodo classify_ticket evita duplicar lógica. El nodo de
    clasificación ya sabe seleccionar el modelo según el flag `escalated`.

    Patrón: Este es un ejemplo del patrón "retry with escalation" común en
    sistemas de agentes. En lugar de reintentar con los mismos parámetros
    (que daría el mismo resultado), se escala un parámetro (el modelo).
    """
    logger.info("Escalando a modelo mayor para re-clasificación.")

    return {
        "escalated": True,
        "stage": ProcessingStage.ESCALATED.value,
    }


# ---------------------------------------------------------------------------
# Nodo 5: Generación de borrador (RAG)
# ---------------------------------------------------------------------------

@traced_node("generate_draft")
async def generate_draft(state: dict, retriever: MockRetriever | None = None) -> dict:
    """
    Genera un borrador de respuesta usando RAG (Retrieval-Augmented Generation).

    ARCHITECTURAL_DECISION: RAG en lugar de generación directa. Razón:
    Un LLM sin contexto genera respuestas genéricas. Con RAG, el modelo
    recibe respuestas históricas que fueron exitosas para tickets similares,
    produciendo respuestas específicas al contexto del negocio.

    Flujo:
      1. Recuperar documentos similares al ticket (RAG retrieval).
      2. Construir prompt con contexto RAG + ticket normalizado.
      3. Generar borrador con Claude.
      4. Almacenar metadata de la generación para trazabilidad.

    PERFORMANCE_NOTE: Este nodo es el más costoso en latencia porque hace
    dos operaciones I/O secuenciales: retrieval + generación LLM.
    Se podría paralelizar con asyncio.gather() si el retrieval fuera a un
    servicio externo, pero con MockRetriever en memoria no tiene sentido.
    """
    normalized_text = state.get("normalized_text", "")
    classification = state.get("classification", {})
    category = classification.get("category", "general")
    escalated = state.get("escalated", False)

    # Seleccionar modelo: Si fue escalado, usar Sonnet también para generación.
    model = settings.sonnet_model if escalated else settings.haiku_model

    # --- Paso 1: RAG Retrieval ---
    if retriever is None:
        from src.rag.retriever import create_retriever
        retriever = create_retriever()

    query_embedding = create_mock_query_embedding(category)
    retrieved_docs: list[RetrievedDocument] = await retriever.retrieve(
        query_embedding=query_embedding,
        top_k=settings.rag_top_k,
        threshold=settings.rag_similarity_threshold,
    )

    # Construir contexto RAG como texto.
    rag_context = ""
    rag_doc_ids = []
    if retrieved_docs:
        rag_context = "\n\n".join(
            f"[Referencia {i+1} - Categoría: {doc.category}, "
            f"Similitud: {doc.similarity_score:.2f}]\n{doc.content}"
            for i, doc in enumerate(retrieved_docs)
        )
        rag_doc_ids = [doc.doc_id for doc in retrieved_docs]

    # --- Paso 2: Prompt con RAG ---
    # ARCHITECTURAL_DECISION: El prompt incluye instrucciones explícitas sobre
    # tono, formato, y limitaciones. Esto es preferible a system prompts genéricos
    # porque cada nodo puede tener instrucciones específicas.
    generation_prompt = f"""Eres un agente de soporte al cliente profesional y empático. Genera un borrador de respuesta para el siguiente ticket.

CONTEXTO DE TICKETS SIMILARES RESUELTOS PREVIAMENTE:
{rag_context if rag_context else "(No se encontraron referencias similares)"}

TICKET DEL CLIENTE:
\"\"\"
{normalized_text}
\"\"\"

CATEGORÍA DETECTADA: {category}

INSTRUCCIONES:
1. Usa un tono profesional pero cercano.
2. Aborda el problema específico del cliente, no des respuestas genéricas.
3. Si las referencias de tickets similares contienen información útil, incorpórala naturalmente.
4. Incluye un próximo paso claro para el cliente.
5. Mantén la respuesta concisa (máximo 200 palabras).
6. NO inventes datos específicos (números de orden, montos, fechas) que no estén en el ticket original.

Genera SOLO el texto del borrador de respuesta, sin encabezados ni metadatos."""

    try:
        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        response = await client.messages.create(
            model=model,
            max_tokens=500,
            messages=[{"role": "user", "content": generation_prompt}],
        )

        draft_content = response.content[0].text

        token_usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        llm_token_usage.labels(model=model, token_type="input").inc(token_usage.input_tokens)
        llm_token_usage.labels(model=model, token_type="output").inc(token_usage.output_tokens)

        draft = DraftResponse(
            content=draft_content,
            model_used=model,
            rag_context_ids=rag_doc_ids,
            token_usage=token_usage,
        )

        # Acumular tokens.
        existing_tokens = state.get("total_tokens", {})
        total_input = existing_tokens.get("input_tokens", 0) + token_usage.input_tokens
        total_output = existing_tokens.get("output_tokens", 0) + token_usage.output_tokens

        logger.info(
            f"Borrador generado: {len(draft_content)} chars, "
            f"RAG docs usados: {len(rag_doc_ids)}, modelo: {model}"
        )

        return {
            "draft": draft.model_dump(),
            "stage": ProcessingStage.DRAFT_GENERATED.value,
            "total_tokens": {"input_tokens": total_input, "output_tokens": total_output},
        }

    except anthropic.APIError as e:
        logger.error(f"Error de API Anthropic en generación: {e}")
        return {
            "stage": ProcessingStage.FAILED.value,
            "error_message": f"Error de generación: {str(e)}",
        }


# ---------------------------------------------------------------------------
# Nodo 6: Interrupt humano (HITL)
# ---------------------------------------------------------------------------

@traced_node("human_review")
async def human_review(state: dict) -> dict:
    """
    Nodo de interrupción para revisión humana.

    ARCHITECTURAL_DECISION: Este nodo es un "checkpoint" — pausa la ejecución
    del grafo y espera input externo (del operador humano vía API).

    En LangGraph, esto se implementa con el pattern de interrupción:
    el nodo retorna el estado con stage=HUMAN_REVIEW, y el grafo se
    serializa/persiste. Cuando el humano envía feedback vía API, se
    re-hidrata el estado y se invoca el siguiente nodo.

    IMPORTANTE: Este nodo NO bloquea un thread/worker esperando feedback.
    El estado se persiste en el store y el worker queda libre. El feedback
    llega como un nuevo HTTP request al endpoint POST /tickets/{id}/feedback.
    """
    logger.info(
        f"Ticket {state.get('ticket_id', 'unknown')} en espera de revisión humana."
    )

    return {
        "stage": ProcessingStage.HUMAN_REVIEW.value,
    }


# ---------------------------------------------------------------------------
# Nodo 7: Procesar feedback y logging DPO
# ---------------------------------------------------------------------------

@traced_node("log_feedback")
async def log_feedback(state: dict, store: InMemoryStore | None = None) -> dict:
    """
    Procesa el feedback humano y genera pares de entrenamiento DPO.

    ARCHITECTURAL_DECISION: El logging DPO se hace en un nodo separado
    (no inline en el endpoint de API) porque:
      1. Separación de capas: El endpoint de API solo recibe datos y los
         inyecta en el estado. La lógica de negocio (generar pares DPO)
         vive en el grafo.
      2. Trazabilidad: Al ser un nodo, tiene su propio span de OTEL.
      3. Testabilidad: Se puede testear la lógica DPO sin levantar FastAPI.

    Flujo:
      - ACCEPTED: El borrador original es el 'chosen' response.
      - EDITED: El borrador editado es 'chosen', el original es 'rejected'.
      - REJECTED: El borrador original es 'rejected' (sin 'chosen').
    """
    feedback_data = state.get("human_feedback", {})
    draft_data = state.get("draft", {})
    classification_data = state.get("classification", {})

    if not feedback_data:
        logger.warning("log_feedback invocado sin feedback en el estado.")
        return {"stage": ProcessingStage.COMPLETED.value}

    verdict = feedback_data.get("verdict", "")

    # Registrar métrica de aceptación.
    category = classification_data.get("category", "unknown")
    draft_acceptance_rate.labels(verdict=verdict, category=category).inc()

    # Generar par DPO según el tipo de feedback.
    prompt_text = state.get("normalized_text", "")
    original_draft = draft_data.get("content", "")

    dpo_pair: DPOTrainingPair | None = None

    if verdict == FeedbackVerdict.ACCEPTED.value:
        dpo_pair = DPOTrainingPair(
            ticket_id=state.get("ticket_id", ""),
            prompt=prompt_text,
            chosen=original_draft,
            rejected="",  # Sin rejected en aceptación directa.
            category=TicketCategory(category) if category != "unknown" else TicketCategory.GENERAL,
        )

    elif verdict == FeedbackVerdict.EDITED.value:
        edited_content = feedback_data.get("edited_content", "")
        dpo_pair = DPOTrainingPair(
            ticket_id=state.get("ticket_id", ""),
            prompt=prompt_text,
            chosen=edited_content,
            rejected=original_draft,
            category=TicketCategory(category) if category != "unknown" else TicketCategory.GENERAL,
        )

    elif verdict == FeedbackVerdict.REJECTED.value:
        dpo_pair = DPOTrainingPair(
            ticket_id=state.get("ticket_id", ""),
            prompt=prompt_text,
            chosen="",  # Sin chosen — solo rejected.
            rejected=original_draft,
            category=TicketCategory(category) if category != "unknown" else TicketCategory.GENERAL,
        )

    # Persistir par DPO.
    if dpo_pair and store:
        await store.save_dpo_pair(dpo_pair)

    logger.info(
        f"Feedback procesado: verdict={verdict}, "
        f"DPO pair={'generado' if dpo_pair else 'no generado'}"
    )

    return {
        "stage": ProcessingStage.COMPLETED.value,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
