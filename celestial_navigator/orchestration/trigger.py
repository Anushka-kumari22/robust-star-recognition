"""
Retraining orchestrator — wired to GitHub Actions workflow_dispatch.

Production improvement: instead of a webhook stub, this calls the
GitHub Actions API directly to trigger the retrain workflow.
Set GH_TOKEN and GH_REPO in environment / .env file.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import urllib.request

from celestial_navigator.monitoring.drift import DriftReport

log = logging.getLogger(__name__)


@dataclass
class RetrainingDecision:
    should_retrain: bool
    reasons: List[str] = field(default_factory=list)
    urgency: str = "none"  # none | low | high | critical

    def __str__(self) -> str:
        return (
            f"RetrainingDecision(retrain={self.should_retrain}, "
            f"urgency={self.urgency}, reasons={self.reasons})"
        )

    def to_dict(self) -> dict:
        return asdict(self)


class RetrainingOrchestrator:
    """
    Evaluates model health signals and triggers retraining via GitHub Actions.

    Thresholds
    ----------
    MIN_ACCURACY_HARD  : Top-1 on hard paper baseline must exceed this.
    MIN_ACCURACY_CLEAN : Top-1 on clean data must exceed this.
    MAX_PSI            : Feature drift PSI must stay below this.
    MIN_CONFIDENCE     : Mean inference confidence must stay above this.
    """

    MIN_ACCURACY_HARD: float = 0.18
    MIN_ACCURACY_CLEAN: float = 0.97
    MAX_PSI: float = 0.25
    MIN_CONFIDENCE: float = 0.50

    def evaluate(
        self,
        eval_results: dict,
        drift_report: Optional[DriftReport] = None,
        mean_confidence: Optional[float] = None,
    ) -> RetrainingDecision:
        reasons, urgency = [], "none"

        hard = eval_results.get("hard_paper_baseline", {}).get("top1_accuracy")
        if hard is not None and hard < self.MIN_ACCURACY_HARD:
            reasons.append(f"Hard accuracy {hard:.3f} < {self.MIN_ACCURACY_HARD}")
            urgency = "critical"

        clean = eval_results.get("clean", {}).get("top1_accuracy")
        if clean is not None and clean < self.MIN_ACCURACY_CLEAN:
            reasons.append(f"Clean accuracy {clean:.3f} < {self.MIN_ACCURACY_CLEAN}")
            urgency = "high" if urgency != "critical" else urgency

        if drift_report and drift_report.max_psi > self.MAX_PSI:
            reasons.append(f"PSI {drift_report.max_psi:.3f} > {self.MAX_PSI}")
            urgency = "high" if urgency == "none" else urgency

        if mean_confidence is not None and mean_confidence < self.MIN_CONFIDENCE:
            reasons.append(
                f"Mean confidence {mean_confidence:.3f} < {self.MIN_CONFIDENCE}"
            )
            urgency = "low" if urgency == "none" else urgency

        decision = RetrainingDecision(
            should_retrain=bool(reasons), reasons=reasons, urgency=urgency
        )
        log.info(str(decision))
        return decision

    def trigger_retrain_job(self, decision: RetrainingDecision) -> bool:
        """
        Triggers the retrain GitHub Actions workflow via workflow_dispatch API.

        Required env vars:
          GH_TOKEN : Personal access token with repo/actions scope
          GH_REPO  : e.g. "Anushka-kumari22/robust-star-recognition"

        Returns True if the trigger succeeded.
        """
        if not decision.should_retrain:
            log.info("No retraining needed — all thresholds met")
            return False

        log.warning(f"🔁 RETRAIN TRIGGERED (urgency={decision.urgency})")
        for r in decision.reasons:
            log.warning(f"   → {r}")

        gh_token = os.getenv("GH_TOKEN", "")
        gh_repo = os.getenv("GH_REPO", "")

        if not gh_token or not gh_repo:
            log.warning(
                "GH_TOKEN or GH_REPO not set — cannot trigger GitHub Actions. "
                "Set these in your .env file for automated retraining."
            )
            return False

        try:
            payload = json.dumps(
                {
                    "ref": "main",
                    "inputs": {
                        "urgency": decision.urgency,
                        "reasons": "; ".join(decision.reasons),
                    },
                }
            ).encode()

            req = urllib.request.Request(
                f"https://api.github.com/repos/{gh_repo}/actions/workflows/retrain.yml/dispatches",
                data=payload,
                headers={
                    "Authorization": f"Bearer {gh_token}",
                    "Accept": "application/vnd.github+json",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            urllib.request.urlopen(req, timeout=10)
            log.info(f"GitHub Actions retrain workflow triggered for {gh_repo}")
            return True

        except Exception as e:
            log.error(f"Failed to trigger GitHub Actions: {e}")
            return False
