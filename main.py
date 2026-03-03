"""
Punto de entrada principal del sistema AgentPatri.

ARCHITECTURAL_DECISION: Este archivo es deliberadamente pequeño.
Siguiendo el principio de "thin main", solo orquesta el arranque:
  1. Importa la app de FastAPI (que a su vez importa todos los módulos).
  2. Lanza Uvicorn con la configuración apropiada.

Toda la lógica vive en sus módulos respectivos:
  - API: src/api/endpoints.py
  - Grafo: src/agent/graph.py
  - Nodos: src/agent/nodes.py
  - Configuración: src/config.py
  - Observabilidad: src/observability/metrics.py

Modos de ejecución:
  - Desarrollo: python main.py (un solo worker, reload automático)
  - Producción: uvicorn src.api.endpoints:app --workers 4
  - Docker: CMD definido en Dockerfile
"""

import uvicorn

from src.api.endpoints import app  # noqa: F401 — importar para que Uvicorn la encuentre.
from src.config import settings


def main() -> None:
    """
    Inicia el servidor Uvicorn.

    PERFORMANCE_NOTE: En desarrollo se usa reload=True para hot-reload.
    En producción, Uvicorn corre con múltiples workers (--workers N) donde
    N = número de CPU cores. Con 500 tickets/día, incluso 1 worker sobra,
    pero 4 workers proveen redundancia contra requests lentas.
    """
    uvicorn.run(
        app="src.api.endpoints:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,  # Solo en desarrollo. En producción: False.
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
