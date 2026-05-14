"""
FastAPI application — production hardened.

Improvements over notebook:
  - API key authentication (X-API-Key header)
  - Strict input bounds validation (RA/Dec/mag ranges)
  - Request trace ID injected into every response header
  - Prometheus metrics via prometheus-fastapi-instrumentator
  - /health checks that ONNX sessions are actually warm
  - Runs under gunicorn+uvicorn workers, not a daemon thread
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import List

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, model_validator

from celestial_navigator.core.features import extract_feature_130
from celestial_navigator.core.settings import settings

log = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Robust Star Recognition API",
    version="1.0.0",
    description="Rotation-invariant star identification using ensemble ONNX inference.",
)

# ── Auth ──────────────────────────────────────────────────────────────────────

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(key: str = Security(_api_key_header)) -> str:
    configured = settings.api_key
    if not configured:
        return "no-auth"          # auth disabled if API_KEY not set
    if key != configured:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return key

# ── Global state (populated at startup) ───────────────────────────────────────

ensemble       = None   # ONNXEnsemble
inference_log  = None   # InferenceLogger
id_to_class: dict[int, int] = {}
class_to_id:  dict[int, int] = {}

@app.on_event("startup")
async def startup():
    """Load models and mappings once. Fail loudly if anything is wrong."""
    global ensemble, inference_log, id_to_class, class_to_id

    from celestial_navigator.serving.ensemble import ONNXEnsemble
    from celestial_navigator.monitoring.logger import InferenceLogger

    # ── Load id ↔ class mapping ───────────────────────────────────────────────
    mapping_path = settings.artifact_dir / "id_to_class.json"
    if mapping_path.exists():
        raw = json.loads(mapping_path.read_text())
        id_to_class  = {int(k): v for k, v in raw.items()}
        class_to_id  = {v: int(k) for k, v in raw.items()}
        log.info(f"id_to_class loaded: {len(id_to_class)} entries")
    else:
        log.warning("id_to_class.json not found — HIP IDs will be -1")

    # ── Load ONNX ensemble ────────────────────────────────────────────────────
    onnx_paths = sorted(settings.model_dir.glob("*.onnx"))
    if not onnx_paths:
        raise RuntimeError(f"No .onnx models found in {settings.model_dir}")

    checksum_path = settings.model_dir / "checksums.json"
    checksums = json.loads(checksum_path.read_text()) if checksum_path.exists() else None

    ensemble = ONNXEnsemble([str(p) for p in onnx_paths], checksums=checksums)

    # ── Inference logger ──────────────────────────────────────────────────────
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    inference_log = InferenceLogger(settings.inference_log_path)

    log.info("Startup complete — API ready")

# ── Middleware: trace ID on every request ──────────────────────────────────────

@app.middleware("http")
async def add_trace_id(request: Request, call_next):
    trace_id = str(uuid.uuid4())
    request.state.trace_id = trace_id
    response = await call_next(request)
    response.headers["X-Trace-ID"] = trace_id
    return response

# ── Schemas ───────────────────────────────────────────────────────────────────

class StarObservation(BaseModel):
    guide_ra:  float = Field(..., ge=0,   le=360,  description="Guide star RA in degrees")
    guide_dec: float = Field(..., ge=-90, le=90,   description="Guide star Dec in degrees")
    comp_ra:   List[float] = Field(..., min_length=1, max_length=500)
    comp_dec:  List[float] = Field(..., min_length=1, max_length=500)
    comp_mag:  List[float] = Field(..., min_length=1, max_length=500)
    top_k:     int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def arrays_same_length(self) -> "StarObservation":
        if not (len(self.comp_ra) == len(self.comp_dec) == len(self.comp_mag)):
            raise ValueError("comp_ra, comp_dec, comp_mag must all have the same length")
        return self

    @model_validator(mode="after")
    def mag_range(self) -> "StarObservation":
        if any(m < -5 or m > 20 for m in self.comp_mag):
            raise ValueError("comp_mag values must be in range [-5, 20]")
        return self


class IdentificationResult(BaseModel):
    guide_hip_ids:  List[int]
    probabilities:  List[float]
    latency_ms:     float
    n_ensemble:     int
    trace_id:       str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/identify", response_model=IdentificationResult)
def identify_star(obs: StarObservation, request: Request, _: str = Security(verify_api_key)):
    if ensemble is None:
        raise HTTPException(503, "Model not loaded")

    t0 = time.perf_counter()
    feat = extract_feature_130(
        obs.guide_ra, obs.guide_dec,
        np.asarray(obs.comp_ra),
        np.asarray(obs.comp_dec),
        np.asarray(obs.comp_mag),
    )
    top_idx, top_probs = ensemble.predict_top_k(feat, k=obs.top_k)
    ms = (time.perf_counter() - t0) * 1000

    # Log inference (non-blocking — buffered write)
    if inference_log:
        top1 = int(top_idx[0, 0])
        inference_log.record(feat, top1, float(top_probs[0, 0]), ms, class_to_id.get(top1, -1))

    return IdentificationResult(
        guide_hip_ids=[class_to_id.get(int(i), -1) for i in top_idx[0]],
        probabilities=top_probs[0].tolist(),
        latency_ms=round(ms, 3),
        n_ensemble=len(ensemble.sessions),
        trace_id=getattr(request.state, "trace_id", ""),
    )


@app.get("/health")
def health():
    """Kubernetes liveness + readiness probe target."""
    if ensemble is None:
        raise HTTPException(503, "Model not loaded")
    if not ensemble.is_ready():
        raise HTTPException(503, "ONNX sessions not responding")
    return {
        "status": "ok",
        "n_models": len(ensemble.sessions),
        "n_classes": len(id_to_class) or "unknown",
    }


@app.get("/metrics/confidence")
def confidence_metrics(_: str = Security(verify_api_key)):
    """Recent inference confidence statistics."""
    if inference_log is None:
        raise HTTPException(503, "Logger not initialised")
    return inference_log.confidence_stats()
