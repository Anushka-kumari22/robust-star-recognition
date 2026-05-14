"""
InferenceLogger — thread-safe, buffered JSONL writer.

Production note: mount a persistent volume at settings.log_dir
so logs survive container restarts. For cloud deployments,
replace _flush() with a Kafka producer or CloudWatch Logs client.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)


class InferenceLogger:
    """
    Buffers inference records in memory, flushes to JSONL file every
    `buffer_size` records or on explicit flush().

    Parameters
    ----------
    log_path    : Path to the JSONL output file.
    buffer_size : Number of records to buffer before auto-flush.
    """

    def __init__(self, log_path: Path | str, buffer_size: int = 100):
        self._path    = Path(log_path)
        self._buf:    list[dict] = []
        self._buf_sz  = buffer_size
        self._lock    = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        features:    NDArray,
        top1_class:  int,
        top1_prob:   float,
        latency_ms:  float,
        hip_id:      int = -1,
    ) -> None:
        entry = {
            "ts":         time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "feat_hash":  hashlib.md5(features.tobytes()).hexdigest()[:8],
            "top1_class": int(top1_class),
            "top1_hip":   int(hip_id),
            "confidence": round(float(top1_prob), 5),
            "latency_ms": round(float(latency_ms), 3),
        }
        with self._lock:
            self._buf.append(entry)
            if len(self._buf) >= self._buf_sz:
                self._flush()

    def flush(self) -> None:
        with self._lock:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        with open(self._path, "a") as f:
            for e in self._buf:
                f.write(json.dumps(e) + "\n")
        self._buf.clear()

    def load_recent(self, n_lines: int = 10_000) -> list[dict]:
        if not self._path.exists():
            return []
        lines = self._path.read_text().splitlines()[-n_lines:]
        return [json.loads(l) for l in lines if l.strip()]

    def confidence_stats(self, n_lines: int = 10_000) -> dict:
        records = self.load_recent(n_lines)
        if not records:
            return {"n": 0, "mean_confidence": None}
        confs = np.array([r["confidence"] for r in records])
        return {
            "n":               int(len(confs)),
            "mean_confidence": round(float(confs.mean()), 4),
            "p5_confidence":   round(float(np.percentile(confs, 5)), 4),
            "p95_confidence":  round(float(np.percentile(confs, 95)), 4),
            "pct_below_0_5":   round(float((confs < 0.5).mean()), 4),
        }
