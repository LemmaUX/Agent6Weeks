# ARCHITECTURAL_DECISION: Multi-stage build para minimizar tamaño de imagen.
# Stage 1 (builder): Instala dependencias en un venv.
# Stage 2 (runtime): Solo copia el venv y el código.
# Resultado: Imagen de ~200MB vs ~800MB con single-stage.

# Stage 1: Builder
FROM python:3.12-slim AS builder

WORKDIR /app

# Instalar dependencias del sistema necesarias para compilar paquetes nativos.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Crear virtualenv aislado.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copiar e instalar dependencias primero (caching de Docker layers).
# PERFORMANCE_NOTE: Al copiar requirements.txt ANTES que el código,
# Docker cachea la layer de dependencias. Solo se re-instalan cuando
# requirements.txt cambia, no cuando cambia el código fuente.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: Runtime
FROM python:3.12-slim AS runtime

WORKDIR /app

# Copiar virtualenv del builder.
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copiar código fuente.
COPY . .

# SECURITY_BOUNDARY: No correr como root.
RUN useradd --create-home appuser
USER appuser

# Exponer puertos: API (8000) y Prometheus (9090).
EXPOSE 8000 9090

# Health check para Docker/ECS.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# ARCHITECTURAL_DECISION: Uvicorn con --workers en lugar de Gunicorn+Uvicorn.
# Razón: Para V1 con bajo volumen, Uvicorn solo es más simple de configurar
# y debuggear. Gunicorn añade un process manager que no necesitamos todavía.
CMD ["uvicorn", "src.api.endpoints:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
