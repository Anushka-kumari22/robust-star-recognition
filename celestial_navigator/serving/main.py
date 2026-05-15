"""
Production server entrypoint.

Run locally:
    python -m celestial_navigator.serving.main

Run in production (via Docker CMD):
    gunicorn celestial_navigator.serving.api:app \
        --workers 4 \
        --worker-class uvicorn.workers.UvicornWorker \
        --bind 0.0.0.0:8000 \
        --timeout 30 \
        --access-logfile -
"""

import uvicorn
from celestial_navigator.core.settings import settings

if __name__ == "__main__":
    uvicorn.run(
        "celestial_navigator.serving.api:app",
        host=settings.server_host,
        port=settings.server_port,
        workers=settings.workers,
        reload=False,
        log_level="info",
    )
