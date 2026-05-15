"""
Confidence alerting — monitors rolling inference confidence
and triggers retraining when sustained low confidence is detected.

Plugs into the InferenceLogger and RetrainingOrchestrator:
  - Maintains a sliding window of recent confidence scores
  - Fires when mean drops below threshold for N consecutive requests
  - Calls RetrainingOrchestrator.trigger_retrain_job() automatically

Usage (in api.py startup or as a background thread):
    alerter = ConfidenceAlerter(threshold=0.5, window=200, trigger_after=100)
    alerter.observe(confidence_score)   # call on every prediction
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import structlog

log = structlog.get_logger(__name__)


@dataclass
class AlertEvent:
    timestamp: str
    window_size: int
    mean_confidence: float
    threshold: float
    consecutive_low: int
    action_taken: str


class ConfidenceAlerter:
    """
    Sliding-window confidence monitor with automatic alert + retrain trigger.

    Parameters
    ----------
    threshold     : Alert fires when mean confidence drops below this.
    window        : Number of recent predictions to average over.
    trigger_after : Consecutive low-confidence predictions before firing.
    on_alert      : Optional callback — called with AlertEvent on trigger.
                    If None, logs warning only.
    cooldown_s    : Seconds to wait before firing again (avoid alert storms).
    """

    def __init__(
        self,
        threshold: float = 0.50,
        window: int = 200,
        trigger_after: int = 100,
        on_alert: Optional[Callable[[AlertEvent], None]] = None,
        cooldown_s: float = 3600.0,  # 1 hour between alerts
    ):
        self._threshold = threshold
        self._window: deque[float] = deque(maxlen=window)
        self._trigger_after = trigger_after
        self._on_alert = on_alert or self._default_alert
        self._cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._consecutive = 0
        self._last_alert_ts = 0.0
        self._alert_history: list[AlertEvent] = []

    def observe(self, confidence: float) -> bool:
        """
        Record one confidence score. Returns True if an alert was fired.
        Thread-safe — can be called from multiple workers.
        """
        with self._lock:
            self._window.append(float(confidence))

            if len(self._window) < 10:
                return False  # not enough data yet

            mean_conf = float(np.mean(self._window))

            if mean_conf < self._threshold:
                self._consecutive += 1
            else:
                self._consecutive = 0
                return False

            if self._consecutive < self._trigger_after:
                return False

            # Check cooldown
            now = time.time()
            if now - self._last_alert_ts < self._cooldown_s:
                return False

            # Fire alert
            self._last_alert_ts = now
            self._consecutive = 0  # reset after firing

            event = AlertEvent(
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                window_size=len(self._window),
                mean_confidence=round(mean_conf, 5),
                threshold=self._threshold,
                consecutive_low=self._trigger_after,
                action_taken="retrain_triggered",
            )
            self._alert_history.append(event)
            self._on_alert(event)
            return True

    def stats(self) -> dict:
        """Current alerter state — exposed via API."""
        with self._lock:
            conf_arr = np.array(list(self._window)) if self._window else np.array([])
            return {
                "window_size": len(self._window),
                "mean_confidence": round(float(conf_arr.mean()), 5)
                if len(conf_arr) > 0
                else None,
                "p5_confidence": round(float(np.percentile(conf_arr, 5)), 5)
                if len(conf_arr) >= 10
                else None,
                "consecutive_low": self._consecutive,
                "threshold": self._threshold,
                "trigger_after": self._trigger_after,
                "total_alerts_fired": len(self._alert_history),
                "last_alert": self._alert_history[-1].timestamp
                if self._alert_history
                else None,
            }

    # ── Default alert handler ──────────────────────────────────────────────────

    @staticmethod
    def _default_alert(event: AlertEvent) -> None:
        log.warning(
            "low_confidence_alert",
            mean_confidence=event.mean_confidence,
            threshold=event.threshold,
            window_size=event.window_size,
            action=event.action_taken,
        )


# ── Factory: alerter wired to RetrainingOrchestrator ──────────────────────────


def make_alerter_with_retrain(
    threshold: float = 0.50,
    window: int = 200,
    trigger_after: int = 100,
    cooldown_s: float = 3600.0,
) -> ConfidenceAlerter:
    """
    Creates a ConfidenceAlerter that automatically triggers retraining
    via the RetrainingOrchestrator when confidence stays low.
    """
    from celestial_navigator.orchestration.trigger import (
        RetrainingDecision,
        RetrainingOrchestrator,
    )

    orchestrator = RetrainingOrchestrator()

    def _alert_and_retrain(event: AlertEvent) -> None:
        log.warning(
            "confidence_alert_firing",
            mean_confidence=event.mean_confidence,
            threshold=event.threshold,
            window_size=event.window_size,
        )
        decision = RetrainingDecision(
            should_retrain=True,
            reasons=[
                f"Mean confidence {event.mean_confidence:.3f} < "
                f"threshold {event.threshold} for "
                f"{event.consecutive_low} consecutive predictions"
            ],
            urgency="high",
        )
        orchestrator.trigger_retrain_job(decision)

    return ConfidenceAlerter(
        threshold=threshold,
        window=window,
        trigger_after=trigger_after,
        on_alert=_alert_and_retrain,
        cooldown_s=cooldown_s,
    )
