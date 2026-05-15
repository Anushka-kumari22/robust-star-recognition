"""
Shadow Mode — safe model promotion via parallel inference.

How it works:
  - PRIMARY model serves real predictions (what the user gets)
  - SHADOW model runs in parallel on every request, results logged but NOT returned
  - /shadow/compare shows agreement rate between old and new model
  - Only promote shadow → primary when agreement + accuracy both confirm it's better

Usage in api.py:
    from celestial_navigator.serving.shadow import ShadowEnsemble
    shadow = ShadowEnsemble(primary_ensemble, shadow_ensemble)
    result = shadow.predict_top_k(features, k=5)

Promotion decision:
    GET /shadow/compare → {"promote_recommended": true, "agreement_rate": 0.97}
    If true → swap shadow into primary, restart with new model
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import structlog
from numpy.typing import NDArray

log = structlog.get_logger(__name__)


@dataclass
class ShadowRecord:
    timestamp: str
    primary_top1: int
    shadow_top1: int
    agree: bool
    primary_conf: float
    shadow_conf: float
    latency_primary: float  # ms
    latency_shadow: float  # ms


@dataclass
class ShadowReport:
    n_requests: int
    agreement_rate: float
    mean_primary_conf: float
    mean_shadow_conf: float
    shadow_wins: int  # shadow_conf > primary_conf
    promote_recommended: bool
    promotion_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


class ShadowEnsemble:
    """
    Runs primary and shadow ONNX ensembles in parallel.

    The shadow runs in a background thread so it never adds latency
    to the primary prediction path. Results are buffered in memory
    (last N requests) and written to a JSONL file.

    Parameters
    ----------
    primary : ONNXEnsemble
        The currently deployed model — its predictions are returned to callers.
    shadow : ONNXEnsemble
        The candidate model being evaluated — runs silently.
    log_path : Path
        Where to write shadow comparison records.
    buffer_size : int
        How many recent records to keep in memory for /compare.
    promote_threshold : float
        Minimum agreement rate to recommend promotion (default 0.95).
    min_requests : int
        Minimum requests before promotion can be recommended.
    """

    def __init__(
        self,
        primary,
        shadow,
        log_path: Path = Path("./logs/shadow_log.jsonl"),
        buffer_size: int = 5000,
        promote_threshold: float = 0.95,
        min_requests: int = 500,
    ):
        self._primary = primary
        self._shadow = shadow
        self._log_path = Path(log_path)
        self._buffer: deque[ShadowRecord] = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._promote_threshold = promote_threshold
        self._min_requests = min_requests
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

        log.info(
            "shadow_mode_active",
            primary_models=len(primary.sessions),
            shadow_models=len(shadow.sessions),
            promote_threshold=promote_threshold,
            min_requests=min_requests,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def predict_top_k(self, features: NDArray, k: int = 5) -> tuple[NDArray, NDArray]:
        """
        Returns primary model's top-k predictions.
        Shadow inference runs in background thread — zero latency impact.
        """
        # Primary — on the hot path
        t0 = time.perf_counter()
        p_idx, p_probs = self._primary.predict_top_k(features, k=k)
        latency_primary = (time.perf_counter() - t0) * 1000

        # Shadow — fire and forget in background thread
        threading.Thread(
            target=self._run_shadow,
            args=(features, k, p_idx, p_probs, latency_primary),
            daemon=True,
        ).start()

        return p_idx, p_probs

    def compare(self) -> ShadowReport:
        """
        Compute agreement statistics over all buffered records.
        Called by GET /shadow/compare endpoint.
        """
        with self._lock:
            records = list(self._buffer)

        if not records:
            return ShadowReport(
                n_requests=0,
                agreement_rate=0.0,
                mean_primary_conf=0.0,
                mean_shadow_conf=0.0,
                shadow_wins=0,
                promote_recommended=False,
                promotion_reason="Not enough data yet",
            )

        n = len(records)
        agree_rate = sum(r.agree for r in records) / n
        p_confs = np.array([r.primary_conf for r in records])
        s_confs = np.array([r.shadow_conf for r in records])
        s_wins = int((s_confs > p_confs).sum())

        promote = (
            n >= self._min_requests
            and agree_rate >= self._promote_threshold
            and s_confs.mean() >= p_confs.mean()
        )

        if n < self._min_requests:
            reason = f"Need {self._min_requests} requests, have {n}"
        elif agree_rate < self._promote_threshold:
            reason = f"Agreement {agree_rate:.3f} < threshold {self._promote_threshold}"
        elif s_confs.mean() < p_confs.mean():
            reason = f"Shadow mean confidence {s_confs.mean():.3f} < primary {p_confs.mean():.3f}"
        else:
            reason = "All criteria met — safe to promote shadow to primary"

        report = ShadowReport(
            n_requests=n,
            agreement_rate=round(agree_rate, 5),
            mean_primary_conf=round(float(p_confs.mean()), 5),
            mean_shadow_conf=round(float(s_confs.mean()), 5),
            shadow_wins=s_wins,
            promote_recommended=promote,
            promotion_reason=reason,
        )

        log.info(
            "shadow_compare",
            n=n,
            agreement_rate=report.agreement_rate,
            promote_recommended=promote,
            reason=reason,
        )
        return report

    def is_shadow_ready(self) -> bool:
        return self._shadow.is_ready()

    # ── Internals ─────────────────────────────────────────────────────────────

    def _run_shadow(
        self,
        features: NDArray,
        k: int,
        p_idx: NDArray,
        p_probs: NDArray,
        latency_primary: float,
    ) -> None:
        try:
            t0 = time.perf_counter()
            s_idx, s_probs = self._shadow.predict_top_k(features, k=k)
            latency_shadow = (time.perf_counter() - t0) * 1000

            record = ShadowRecord(
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                primary_top1=int(p_idx[0, 0]),
                shadow_top1=int(s_idx[0, 0]),
                agree=bool(p_idx[0, 0] == s_idx[0, 0]),
                primary_conf=round(float(p_probs[0, 0]), 5),
                shadow_conf=round(float(s_probs[0, 0]), 5),
                latency_primary=round(latency_primary, 3),
                latency_shadow=round(latency_shadow, 3),
            )

            with self._lock:
                self._buffer.append(record)
                # Async write to JSONL
                with open(self._log_path, "a") as f:
                    f.write(json.dumps(asdict(record)) + "\n")

        except Exception as e:
            log.warning("shadow_inference_failed", error=str(e))
