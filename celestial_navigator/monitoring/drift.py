"""
Feature drift monitoring using Population Stability Index (PSI).

Production fix vs notebook:
  The reference distribution is a VERSIONED FROZEN artifact saved once
  after the first training run. It is loaded at startup and never
  rebuilt automatically. Call fit() + save() deliberately only when
  you intentionally re-baseline (e.g. after a retrain).
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)


@dataclass
class DriftReport:
    timestamp:        str
    n_samples:        int
    features_mean:    List[float]
    features_std:     List[float]
    psi_scores:       List[float]
    drift_detected:   bool
    drifted_features: List[int]
    max_psi:          float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_psi(
    expected: NDArray, actual: NDArray, n_bins: int = 10, eps: float = 1e-6
) -> float:
    """Population Stability Index between two 1-D arrays."""
    expected = np.clip(expected, None, np.percentile(expected, 99))
    actual   = np.clip(actual,   None, np.percentile(actual,   99))
    lo = min(expected.min(), actual.min())
    hi = max(expected.max(), actual.max()) + eps
    bins    = np.linspace(lo, hi, n_bins + 1)
    exp_pct = np.histogram(expected, bins=bins)[0] / (len(expected) + eps) + eps
    act_pct = np.histogram(actual,   bins=bins)[0] / (len(actual)   + eps) + eps
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


class FeatureDriftMonitor:
    """
    Monitors feature distributions using PSI against a frozen reference.

    Usage
    -----
    # Once, after training:
    monitor = FeatureDriftMonitor()
    monitor.fit(reference_features)
    monitor.save(settings.drift_ref_path)

    # At runtime:
    monitor = FeatureDriftMonitor.load(settings.drift_ref_path)
    report  = monitor.check(new_features)
    """

    PSI_THRESHOLD: float = 0.2   # >0.2 = significant drift

    def __init__(self):
        self.reference_mean:   Optional[NDArray] = None
        self.reference_std:    Optional[NDArray] = None
        self.reference_sample: Optional[NDArray] = None
        self._fitted_at: Optional[str] = None

    def fit(self, features: NDArray, sample_size: int = 5000) -> None:
        """Fit the reference distribution. Call ONCE after training."""
        self.reference_mean  = features.mean(axis=0)
        self.reference_std   = features.std(axis=0) + 1e-8
        idx = np.random.choice(len(features), min(sample_size, len(features)), replace=False)
        self.reference_sample = features[idx]
        self._fitted_at = time.strftime("%Y-%m-%dT%H:%M:%SZ")
        log.info(
            f"DriftMonitor fitted: {len(features):,} samples, "
            f"{features.shape[1]} features, fitted_at={self._fitted_at}"
        )

    def check(self, new_features: NDArray) -> DriftReport:
        """Compare new_features against frozen reference. Returns a DriftReport."""
        if self.reference_sample is None:
            raise RuntimeError("DriftMonitor not fitted. Call fit() or load() first.")

        psi_scores = [
            compute_psi(self.reference_sample[:, i], new_features[:, i])
            for i in range(new_features.shape[1])
        ]
        psi_arr  = np.array(psi_scores)
        drifted  = list(np.where(psi_arr > self.PSI_THRESHOLD)[0])
        detected = len(drifted) > 0

        report = DriftReport(
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            n_samples=len(new_features),
            features_mean=new_features.mean(axis=0).tolist(),
            features_std=new_features.std(axis=0).tolist(),
            psi_scores=psi_scores,
            drift_detected=detected,
            drifted_features=drifted,
            max_psi=float(psi_arr.max()),
        )

        level = logging.WARNING if detected else logging.INFO
        log.log(
            level,
            f"Drift check: max_PSI={report.max_psi:.3f} "
            f"{'⚠ DRIFT DETECTED' if detected else '✓ stable'} "
            f"({len(drifted)} features above threshold)",
        )
        return report

    def save(self, path: Path | str) -> None:
        """Serialize the reference distribution to JSON (safe, no pickle)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "fitted_at":       self._fitted_at,
            "reference_mean":  self.reference_mean.tolist()   if self.reference_mean   is not None else None,
            "reference_std":   self.reference_std.tolist()    if self.reference_std    is not None else None,
            "reference_sample": self.reference_sample.tolist() if self.reference_sample is not None else None,
        }
        path.write_text(json.dumps(state))
        log.info(f"DriftMonitor reference saved → {path}")

    @classmethod
    def load(cls, path: Path | str) -> "FeatureDriftMonitor":
        """Load a previously saved reference distribution."""
        state = json.loads(Path(path).read_text())
        m = cls()
        if state.get("reference_mean"):
            m.reference_mean   = np.array(state["reference_mean"],   dtype=np.float32)
            m.reference_std    = np.array(state["reference_std"],    dtype=np.float32)
            m.reference_sample = np.array(state["reference_sample"], dtype=np.float32)
            m._fitted_at       = state.get("fitted_at")
        log.info(f"DriftMonitor loaded from {path} (fitted_at={m._fitted_at})")
        return m
