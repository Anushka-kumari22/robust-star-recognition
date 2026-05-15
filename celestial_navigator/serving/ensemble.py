"""
ONNX Ensemble inference — production grade.

Key improvements over notebook version:
  - SHA256 checksum verification on load (catches corrupted/swapped models)
  - Typed, documented public API
  - LoggedEnsemble wrapper records every inference without slowing the hot path
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

log = logging.getLogger(__name__)


# ── ONNX Ensemble ─────────────────────────────────────────────────────────────


class ONNXEnsemble:
    """
    Loads N ONNX models and averages their softmax outputs.

    Parameters
    ----------
    onnx_paths : list[str | Path]
        Paths to .onnx model files.
    checksums : dict[str, str] | None
        Optional SHA256 checksums keyed by filename. If provided, each model
        is verified on load — raises ValueError on mismatch.
    """

    def __init__(
        self,
        onnx_paths: list[str | Path],
        checksums: Optional[dict[str, str]] = None,
    ):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sessions: list[ort.InferenceSession] = []
        for p in onnx_paths:
            path = Path(p)
            if checksums:
                self._verify_checksum(path, checksums)
            sess = ort.InferenceSession(
                str(path),
                sess_options=opts,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            self.sessions.append(sess)
            log.info(
                f"Loaded ONNX model: {path.name}  ({path.stat().st_size / 1e6:.1f} MB)"
            )

        if not self.sessions:
            raise RuntimeError("ONNXEnsemble: no models loaded")
        log.info(f"Ensemble ready — {len(self.sessions)} model(s)")

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, features: NDArray) -> NDArray:
        """
        Returns averaged softmax probabilities.

        Parameters
        ----------
        features : NDArray shape (D,) or (B, D)
        Returns  : NDArray shape (B, N_CLASSES)
        """
        if features.ndim == 1:
            features = features[np.newaxis, :]
        features = features.astype(np.float32)

        probs = []
        for sess in self.sessions:
            logits = sess.run(["logits"], {"star_features": features})[0]
            logits -= logits.max(axis=1, keepdims=True)  # numerical stability
            exp = np.exp(logits)
            probs.append(exp / exp.sum(axis=1, keepdims=True))

        return np.stack(probs).mean(axis=0)  # shape (B, N_CLASSES)

    def predict_top_k(self, features: NDArray, k: int = 5) -> tuple[NDArray, NDArray]:
        """Returns (top_k_class_indices, top_k_probabilities), both shape (B, k)."""
        probs = self.predict(features)
        top_k_idx = np.argsort(probs, axis=1)[:, -k:][:, ::-1]
        top_k_prob = np.take_along_axis(probs, top_k_idx, axis=1)
        return top_k_idx, top_k_prob

    def is_ready(self) -> bool:
        """Health check — verifies sessions are alive."""
        try:
            dummy = np.zeros(
                (1, self.sessions[0].get_inputs()[0].shape[1] or 130), np.float32
            )
            self.sessions[0].run(["logits"], {"star_features": dummy})
            return True
        except Exception:
            return False

    # ── Internals ─────────────────────────────────────────────────────────────

    @staticmethod
    def _verify_checksum(path: Path, checksums: dict[str, str]) -> None:
        expected = checksums.get(path.name)
        if expected is None:
            log.warning(
                f"No checksum registered for {path.name} — skipping verification"
            )
            return
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha256 != expected:
            raise ValueError(
                f"Checksum mismatch for {path.name}!\n"
                f"  expected: {expected}\n"
                f"  got:      {sha256}\n"
                "Model file may be corrupted or tampered with."
            )
        log.info(f"Checksum OK: {path.name}")

    @staticmethod
    def build_checksum_file(onnx_paths: list[Path], out_path: Path) -> dict[str, str]:
        """
        Utility: compute and save SHA256 for each model.
        Call once after training, commit checksums.json to repo.
        """
        checksums = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in onnx_paths
        }
        out_path.write_text(json.dumps(checksums, indent=2))
        log.info(f"Checksums saved → {out_path}")
        return checksums


# ── Logging wrapper ───────────────────────────────────────────────────────────


class LoggedEnsemble:
    """
    Wraps ONNXEnsemble and records every prediction to the InferenceLogger.
    The hot path is unchanged — logging happens after the prediction.
    """

    def __init__(self, ensemble: ONNXEnsemble, logger, class_to_id: dict[int, int]):
        self._ens = ensemble
        self._logger = logger
        self._c2id = class_to_id

    def predict_top_k(self, features: NDArray, k: int = 5) -> tuple[NDArray, NDArray]:
        t0 = time.perf_counter()
        probs = self._ens.predict(features)
        ms = (time.perf_counter() - t0) * 1000

        rows = features if features.ndim == 2 else features[np.newaxis, :]
        for i, row in enumerate(rows):
            top1 = int(probs[i].argmax())
            hip_id = self._c2id.get(top1, -1)
            self._logger.record(row, top1, float(probs[i, top1]), ms, hip_id)

        idx = np.argsort(probs, axis=1)[:, -k:][:, ::-1]
        return idx, np.take_along_axis(probs, idx, axis=1)
