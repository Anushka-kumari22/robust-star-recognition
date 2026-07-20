# ── Stage 1: Build dependencies ───────────────────────────────────────────────
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim

# libgomp1: required by onnxruntime
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy only what the server needs at runtime
COPY celestial_navigator/ ./celestial_navigator/
COPY artifacts/           ./artifacts/

# Create writable directories
RUN mkdir -p /app/logs

# Create non-root user with a home directory
RUN useradd -m -s /bin/bash appuser

# Give ownership of the application directory
RUN chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD curl -f http://localhost:8000/health || exit 1

# gunicorn with uvicorn workers — production WSGI runner
CMD sh -c 'gunicorn celestial_navigator.serving.api:app \
    --workers 4 \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:${PORT:-8000} \
    --timeout 30 \
    --access-logfile -'
