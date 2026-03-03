# AgentPatri — Sistema de Soporte HITL basado en Agentes

Sistema de asistencia de soporte que clasifica tickets (email/chat/WhatsApp), genera borradores de respuesta con RAG, y requiere aprobación humana antes del envío.

## Diagrama del Grafo de Agentes

```mermaid
graph TD
    START([Ticket recibido]) --> N1[normalize_ticket]
    N1 -->|Texto limpio| N2[classify_ticket]
    N2 --> CR{confidence_router}
    CR -->|"score < 0.65<br/>AND not escalated"| N3[escalate_model]
    CR -->|"score >= 0.65<br/>OR already escalated"| N4[generate_draft]
    N3 -->|"escalated=True"| N2
    N4 -->|Borrador + RAG context| N5[human_review]
    N5 -->|"Operador revisa<br/>(HITL interrupt)"| N6[log_feedback]
    N6 -->|"DPO pair generado"| END_NODE([Completado])

    style CR fill:#f9f,stroke:#333
    style N5 fill:#ffa,stroke:#333
    style N3 fill:#fbb,stroke:#333
```

## Flujo detallado

```
POST /tickets (email/chat/whatsapp)
       │
       ▼
┌─────────────────┐
│ normalize_ticket │  Unicode NFKC, strip HTML, colapsar whitespace
└────────┬────────┘
         ▼
┌─────────────────┐
│ classify_ticket  │  Claude Haiku → {category, confidence, embedding}
└────────┬────────┘
         ▼
    confidence >= 0.65? ──── NO ──→ escalate_model ──→ classify_ticket (Sonnet)
         │                                                     │
        YES                                              (2do intento)
         │                                                     │
         ├─────────────────────────────────────────────────────┘
         ▼
┌─────────────────┐
│ generate_draft   │  RAG retrieval + Claude → borrador de respuesta
└────────┬────────┘
         ▼
┌─────────────────┐
│ human_review     │  ⏸ PAUSA — espera feedback del operador
└────────┬────────┘
         │  POST /tickets/{id}/feedback
         ▼
┌─────────────────┐
│ log_feedback     │  Genera par DPO (chosen/rejected) para fine-tuning futuro
└────────┬────────┘
         ▼
      [COMPLETADO]
```

## Estructura del proyecto

```
AgentPatri/
├── main.py                         # Entrypoint. Lanza Uvicorn.
├── requirements.txt                # Dependencias pinned.
├── Dockerfile                      # Multi-stage build (builder + runtime).
├── docker-compose.yml              # Stack completo: app + OTEL + Jaeger + Prometheus + Grafana.
├── .env.example                    # Template de variables de entorno.
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── config.py                   # Settings con pydantic-settings (env vars).
│   ├── schemas.py                  # Modelos Pydantic: tickets, clasificación, feedback, DPO.
│   │
│   ├── agent/                      # Núcleo del sistema de agentes.
│   │   ├── __init__.py
│   │   ├── graph.py                # Definición del grafo LangGraph (nodos, edges, compilación).
│   │   └── nodes.py                # Implementación de cada nodo del grafo.
│   │
│   ├── api/                        # Capa HTTP.
│   │   ├── __init__.py
│   │   └── endpoints.py            # FastAPI: POST /tickets, GET /tickets/{id}, POST /feedback.
│   │
│   ├── observability/              # Instrumentación.
│   │   ├── __init__.py
│   │   └── metrics.py              # OTEL tracing + Prometheus métricas + logging estructurado.
│   │
│   ├── rag/                        # Retrieval-Augmented Generation.
│   │   ├── __init__.py
│   │   └── retriever.py            # MockRetriever + cosine similarity + Protocol interface.
│   │
│   └── storage/                    # Persistencia.
│       ├── __init__.py
│       └── store.py                # InMemoryStore (dev) + DynamoDBStore (prod).
│
├── infra/                          # Configuración de infraestructura.
│   ├── otel-config.yaml            # Config del OTEL Collector.
│   └── prometheus.yml              # Scrape config de Prometheus.
│
└── tests/
    └── __init__.py
```

## Decisiones arquitectónicas clave

### 1. LangGraph como orquestador (no Airflow, no CrewAI)

**Problema:** Necesitamos un pipeline que pueda pausarse (HITL) y tomar decisiones condicionales (escalamiento por confianza).

**Decisión:** LangGraph provee estado persistente entre nodos, edges condicionales, y soporte nativo para interrupciones. A diferencia de Airflow (batch, no request/response) o CrewAI (multi-agente conversacional, no pipeline determinista), LangGraph modela exactamente nuestro flujo: un DAG con un branch condicional y un punto de interrupción.

### 2. Clasificación con LLM (no ML tradicional)

**Problema:** Clasificar tickets en categorías sin datos de entrenamiento etiquetados.

**Decisión:** Claude Haiku como clasificador zero-shot. Costo: ~$0.0125/día a 500 tickets. Un modelo ML tradicional (SVM, BERT) sería ~100x más rápido y sin costo de API, pero requiere miles de tickets etiquetados que no existen en V1. El LLM arranca inmediatamente.

**Trade-off:** Latencia de ~200ms/clasificación vs ~1ms con ML local. Aceptable para soporte asíncrono.

### 3. Escalamiento condicional por confianza

**Problema:** Haiku es barato pero a veces poco preciso en tickets ambiguos.

**Decisión:** Si `confidence < 0.65`, re-clasificar con Sonnet (más potente). Esto mantiene el costo bajo (solo ~15% de tickets se escalan) mientras mejora precisión en casos difíciles. El umbral de 0.65 es configurable.

### 4. RAG con mock retriever (no vector DB desde día 1)

**Problema:** Necesitamos contexto de tickets históricos para generar respuestas específicas, pero no tenemos un vector DB provisionado.

**Decisión:** Interfaz `Protocol` con implementación `MockRetriever`. El grafo trabaja con la interfaz, no con la implementación. Cambiar a Pinecone/Weaviate es un cambio de una línea en la factory. El mock permite desarrollo end-to-end sin dependencias externas.

### 5. DPO logging desde día 1

**Problema:** El feedback humano (aceptar/editar/rechazar) es valioso para fine-tuning futuro.

**Decisión:** Capturar pares (prompt, chosen, rejected) en el momento del feedback, no como batch posterior. El formato es directamente compatible con DPO training de Anthropic. Esto convierte la operación diaria en generación automática de datos de entrenamiento.

### 6. Observabilidad como ciudadano de primera clase

**Problema:** Sistemas de LLM son difíciles de debuggear (no determinísticos, latencia variable).

**Decisión:** Cada nodo emite spans de OTEL, métricas de Prometheus, y logs con trace_id inyectado. Esto permite correlacionar "el ticket X tardó 5s" con "la llamada a Sonnet tardó 4.8s" sin revisar logs manualmente. El `@traced_node` decorator hace que instrumentar un nodo nuevo sea una línea.

## Quickstart

```bash
# 1. Clonar y configurar
cp .env.example .env
# Editar .env con tu ANTHROPIC_API_KEY

# 2. Opción A: Docker (recomendado)
docker compose up --build

# 2. Opción B: Local
python -m venv .venv
source .venv/bin/activate  # o .venv\Scripts\activate en Windows
pip install -r requirements.txt
python main.py

# 3. Probar
# Enviar un ticket
curl -X POST http://localhost:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{
    "channel": "email",
    "sender_id": "user@example.com",
    "subject": "No puedo acceder a mi cuenta",
    "body": "Llevo 3 días sin poder entrar. Ya intenté restablecer la contraseña pero no me llega el email."
  }'

# Consultar estado (usar el ticket_id de la respuesta anterior)
curl http://localhost:8000/tickets/{ticket_id}

# Enviar feedback humano
curl -X POST http://localhost:8000/tickets/{ticket_id}/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "verdict": "accepted",
    "reviewer_id": "operador-001"
  }'
```

## URLs de servicios (docker-compose)

| Servicio              | URL                          |
|-----------------------|------------------------------|
| API (FastAPI docs)    | http://localhost:8000/docs   |
| Jaeger (tracing UI)   | http://localhost:16686       |
| Prometheus             | http://localhost:9091        |
| Grafana                | http://localhost:3000        |

## Métricas disponibles (Prometheus)

| Métrica                              | Tipo       | Descripción                                      |
|--------------------------------------|------------|--------------------------------------------------|
| `ticket_processing_latency_seconds`  | Histogram  | Latencia end-to-end (ingesta → borrador)         |
| `llm_token_usage_total`              | Counter    | Tokens consumidos por modelo y tipo              |
| `draft_feedback_total`               | Counter    | Feedbacks por veredicto y categoría              |
| `tickets_in_progress`                | Gauge      | Tickets en procesamiento por stage               |
| `classification_confidence_score`    | Histogram  | Distribución de scores de confianza              |

## Convenciones de código

El código usa bloques de comentario especiales para educación:

- `# ARCHITECTURAL_DECISION:` — Por qué se eligió este patrón. Trade-offs y alternativas descartadas.
- `# PERFORMANCE_NOTE:` — Implicaciones de latencia, concurrencia, o costo.
- `# SECURITY_BOUNDARY:` — Puntos de validación de input o manejo de secretos.
