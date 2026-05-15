"""
FastAPI application — production hardened.

Observability stack:
  - structlog: every log line is machine-parseable JSON
  - Prometheus: request count, latency histogram, confidence histogram,
                ensemble size gauge — scraped via /metrics
  - Trace ID:  every request gets a UUID in X-Trace-ID response header
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import List

import structlog
from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from prometheus_client import Counter, Gauge, Histogram, Summary
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, model_validator

import numpy as np

from celestial_navigator.core.features import extract_feature_130
from celestial_navigator.core.settings import settings

# ── Structured logging setup ──────────────────────────────────────────────────
structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.JSONRenderer(),   # every line = valid JSON
    ],
    wrapper_class=structlog.make_filtering_bound_logger(20),  # INFO
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)
log = structlog.get_logger(__name__)

# ── Custom Prometheus metrics ─────────────────────────────────────────────────
PREDICTION_CONFIDENCE = Histogram(
    "star_prediction_confidence",
    "Top-1 prediction confidence score",
    buckets=[0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0],
)
PREDICTION_LATENCY = Histogram(
    "star_prediction_latency_ms",
    "End-to-end prediction latency in milliseconds",
    buckets=[1, 2, 5, 10, 20, 50, 100, 200, 500],
)
REQUEST_COUNTER = Counter(
    "star_prediction_requests_total",
    "Total prediction requests",
    ["status"],   # labels: success | error | low_confidence
)
ENSEMBLE_SIZE = Gauge(
    "star_ensemble_size",
    "Number of ONNX models in the ensemble",
)
LOW_CONFIDENCE_COUNTER = Counter(
    "star_low_confidence_predictions_total",
    "Predictions where top-1 confidence < threshold",
)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Robust Star Recognition API",
    version="1.0.0",
    description="Rotation-invariant star identification using ensemble ONNX inference.",
)

# Auto-instrument all routes (adds http_request_duration_seconds etc.)
Instrumentator(
    should_group_status_codes=True,
    excluded_handlers=["/health", "/metrics"],
).instrument(app).expose(app)

# ── Auth ──────────────────────────────────────────────────────────────────────
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(key: str = Security(_api_key_header)) -> str:
    configured = settings.api_key
    if not configured:
        return "no-auth"
    if key != configured:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return key

# ── Global state ──────────────────────────────────────────────────────────────
ensemble       = None
inference_log  = None
id_to_class:  dict[int, int] = {}
class_to_id:  dict[int, int] = {}

@app.on_event("startup")
async def startup():
    global ensemble, inference_log, id_to_class, class_to_id

    from celestial_navigator.serving.ensemble import ONNXEnsemble
    from celestial_navigator.monitoring.logger import InferenceLogger

    # Load id ↔ class mapping
    mapping_path = settings.artifact_dir / "id_to_class.json"
    if mapping_path.exists():
        raw = json.loads(mapping_path.read_text())
        id_to_class = {int(k): v for k, v in raw.items()}
        class_to_id = {v: int(k) for k, v in raw.items()}
        log.info("id_to_class_loaded", n_entries=len(id_to_class))
    else:
        log.warning("id_to_class_missing", path=str(mapping_path))

    # Load ONNX ensemble
    onnx_paths = sorted(settings.model_dir.glob("*.onnx"))
    if not onnx_paths:
        raise RuntimeError(f"No .onnx models found in {settings.model_dir}")

    checksum_path = settings.model_dir / "checksums.json"
    checksums = json.loads(checksum_path.read_text()) if checksum_path.exists() else None
    ensemble  = ONNXEnsemble([str(p) for p in onnx_paths], checksums=checksums)

    # Set ensemble size gauge (static after startup)
    ENSEMBLE_SIZE.set(len(ensemble.sessions))

    # Inference logger
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    inference_log = InferenceLogger(settings.inference_log_path)

    log.info(
        "startup_complete",
        n_models=len(ensemble.sessions),
        n_classes=len(id_to_class),
        model_dir=str(settings.model_dir),
    )

# ── Middleware: trace ID ───────────────────────────────────────────────────────
@app.middleware("http")
async def add_trace_id(request: Request, call_next):
    trace_id = str(uuid.uuid4())
    request.state.trace_id = trace_id
    t0 = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Trace-ID"] = trace_id
    response.headers["X-Duration-Ms"] = f"{duration_ms:.2f}"
    return response

# ── Schemas ───────────────────────────────────────────────────────────────────
class StarObservation(BaseModel):
    guide_ra:  float      = Field(..., ge=0,   le=360)
    guide_dec: float      = Field(..., ge=-90, le=90)
    comp_ra:   List[float] = Field(..., min_length=1, max_length=500)
    comp_dec:  List[float] = Field(..., min_length=1, max_length=500)
    comp_mag:  List[float] = Field(..., min_length=1, max_length=500)
    top_k:     int        = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def arrays_same_length(self) -> "StarObservation":
        if not (len(self.comp_ra) == len(self.comp_dec) == len(self.comp_mag)):
            raise ValueError("comp_ra, comp_dec, comp_mag must have the same length")
        return self

    @model_validator(mode="after")
    def mag_range(self) -> "StarObservation":
        if any(m < -5 or m > 20 for m in self.comp_mag):
            raise ValueError("comp_mag values must be in [-5, 20]")
        return self


class IdentificationResult(BaseModel):
    guide_hip_ids:  List[int]
    probabilities:  List[float]
    latency_ms:     float
    n_ensemble:     int
    trace_id:       str
    low_confidence: bool

# ── Routes ────────────────────────────────────────────────────────────────────
@app.post("/identify", response_model=IdentificationResult)
def identify_star(
    obs: StarObservation,
    request: Request,
    _: str = Security(verify_api_key),
):
    if ensemble is None:
        REQUEST_COUNTER.labels(status="error").inc()
        raise HTTPException(503, "Model not loaded")

    trace_id = getattr(request.state, "trace_id", str(uuid.uuid4()))

    t0 = time.perf_counter()
    try:
        feat = extract_feature_130(
            obs.guide_ra, obs.guide_dec,
            np.asarray(obs.comp_ra),
            np.asarray(obs.comp_dec),
            np.asarray(obs.comp_mag),
        )
        top_idx, top_probs = ensemble.predict_top_k(feat, k=obs.top_k)
        latency_ms = (time.perf_counter() - t0) * 1000

    except Exception as e:
        REQUEST_COUNTER.labels(status="error").inc()
        log.error("inference_failed", trace_id=trace_id, error=str(e))
        raise HTTPException(500, f"Inference error: {e}")

    top1_conf    = float(top_probs[0, 0])
    low_conf     = top1_conf < settings.min_confidence
    hip_ids      = [class_to_id.get(int(i), -1) for i in top_idx[0]]

    # ── Prometheus metrics ────────────────────────────────────────────────
    PREDICTION_CONFIDENCE.observe(top1_conf)
    PREDICTION_LATENCY.observe(latency_ms)
    REQUEST_COUNTER.labels(status="low_confidence" if low_conf else "success").inc()
    if low_conf:
        LOW_CONFIDENCE_COUNTER.inc()

    # ── Structured log — fully queryable in any log aggregator ───────────
    log.info(
        "prediction_made",
        trace_id=trace_id,
        guide_ra=round(obs.guide_ra, 4),
        guide_dec=round(obs.guide_dec, 4),
        n_companions=len(obs.comp_ra),
        top1_hip=hip_ids[0] if hip_ids else -1,
        top1_confidence=round(top1_conf, 5),
        low_confidence=low_conf,
        latency_ms=round(latency_ms, 3),
        n_ensemble=len(ensemble.sessions),
    )

    # ── Inference log (buffered JSONL) ────────────────────────────────────
    if inference_log:
        inference_log.record(
            feat, int(top_idx[0, 0]), top1_conf, latency_ms,
            class_to_id.get(int(top_idx[0, 0]), -1),
        )

    return IdentificationResult(
        guide_hip_ids=hip_ids,
        probabilities=top_probs[0].tolist(),
        latency_ms=round(latency_ms, 3),
        n_ensemble=len(ensemble.sessions),
        trace_id=trace_id,
        low_confidence=low_conf,
    )


@app.get("/health")
def health():
    """Kubernetes liveness + readiness probe."""
    if ensemble is None:
        raise HTTPException(503, "Model not loaded")
    if not ensemble.is_ready():
        raise HTTPException(503, "ONNX sessions not responding")
    return {
        "status":    "ok",
        "n_models":  len(ensemble.sessions),
        "n_classes": len(id_to_class) or "unknown",
    }


@app.get("/metrics/confidence")
def confidence_metrics(_: str = Security(verify_api_key)):
    """Recent inference confidence statistics from the JSONL log."""
    if inference_log is None:
        raise HTTPException(503, "Logger not initialised")
    stats = inference_log.confidence_stats()
    log.info("confidence_metrics_requested", **stats)
    return stats
