"""
Evaluation suite — tests the ONNX ensemble across all noise conditions.

Produces:
  - Per-condition top-1 / top-5 accuracy
  - Mean inference latency (p50, p95, p99)
  - Regression check against hardcoded thresholds
  - eval_results.json saved to artifacts/ (used by CI)

Run:
    python -m celestial_navigator.evaluation.suite

    python -m celestial_navigator.evaluation.suite \
        --fail-below-threshold
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from celestial_navigator.core.constants import INPUT_DIM

from celestial_navigator.core.features import (
    extract_feature_130,
    apply_positional_noise,
    inject_false_stars,
    apply_missing_stars,
)

from celestial_navigator.core.settings import settings

from celestial_navigator.training.data import (
    NOISE_CONFIGS,
    NoiseConfig,
    load_companion_table,
)

log = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ── Regression thresholds ──────────────────────────────────────────────
# Any drop below these on main triggers a retrain + CI failure

THRESHOLDS: dict[str, float] = {
    "clean": 0.990,
    "light_noise": 0.960,
    "medium": 0.880,
    "heavy": 0.720,
    "hard_paper_baseline": 0.180,
}


# ── Single-condition evaluator ─────────────────────────────────────────


def evaluate_condition(
    ensemble,
    companion_table,
    class_to_idx: dict[int, int],
    cfg: NoiseConfig,
    n_samples: int = 2000,
    k: int = 5,
) -> dict:
    """
    Evaluate ensemble on n_samples stars under one noise configuration.

    Returns:
        dict with top1_accuracy, top5_accuracy, latency stats.
    """

    rows = companion_table.sample(
        min(n_samples, len(companion_table)),
        random_state=42,
    ).reset_index(drop=True)

    top1_hits = 0
    top5_hits = 0

    latencies: list[float] = []

    skipped = 0

    for _, row in tqdm(
        rows.iterrows(),
        total=len(rows),
        desc=cfg.name,
        leave=False,
    ):

        hip_id = int(row["hip_id"])

        if hip_id not in class_to_idx:
            skipped += 1
            continue

        true_class = class_to_idx[hip_id]

        g_ra = float(row["guide_ra"])
        g_dec = float(row["guide_dec"])

        comp_ra = np.asarray(
            row["comp_ra"],
            dtype=np.float32,
        )

        comp_dec = np.asarray(
            row["comp_dec"],
            dtype=np.float32,
        )

        comp_mag = np.asarray(
            row["comp_mag"],
            dtype=np.float32,
        )

        # ── Apply noise ───────────────────────────────────────────────

        if cfg.sigma_px > 0:

            comp_ra, comp_dec = apply_positional_noise(
                comp_ra,
                comp_dec,
                cfg.sigma_px,
            )

        if cfg.false_rate > 0:

            comp_ra, comp_dec, comp_mag = inject_false_stars(
                comp_ra,
                comp_dec,
                comp_mag,
                len(comp_ra),
                cfg.false_rate,
                g_ra,
                g_dec,
            )

        if cfg.missing_rate > 0:

            comp_ra, comp_dec, comp_mag = apply_missing_stars(
                comp_ra,
                comp_dec,
                comp_mag,
                cfg.missing_rate,
            )

        feat = extract_feature_130(
            g_ra,
            g_dec,
            comp_ra,
            comp_dec,
            comp_mag,
        )

        # ── Inference timing ──────────────────────────────────────────

        t0 = time.perf_counter()

        top_idx, _ = ensemble.predict_top_k(
            feat,
            k=k,
        )

        latencies.append((time.perf_counter() - t0) * 1000)

        preds = top_idx[0].tolist()

        if preds[0] == true_class:
            top1_hits += 1

        if true_class in preds:
            top5_hits += 1

    n_eval = len(rows) - skipped

    lats = np.array(latencies)

    result = {
        "n_evaluated": n_eval,
        "n_skipped": skipped,
        "top1_accuracy": (round(top1_hits / n_eval, 5) if n_eval > 0 else 0.0),
        "top5_accuracy": (round(top5_hits / n_eval, 5) if n_eval > 0 else 0.0),
        "latency_p50_ms": round(
            float(np.percentile(lats, 50)),
            3,
        ),
        "latency_p95_ms": round(
            float(np.percentile(lats, 95)),
            3,
        ),
        "latency_p99_ms": round(
            float(np.percentile(lats, 99)),
            3,
        ),
    }

    log.info(
        f"[{cfg.name:22s}] "
        f"top1={result['top1_accuracy']:.4f} | "
        f"top5={result['top5_accuracy']:.4f} | "
        f"p95={result['latency_p95_ms']:.1f}ms"
    )

    return result


# ── Full suite ─────────────────────────────────────────────────────────


def run_evaluation_suite(
    n_samples: int = 2000,
    fail_below_threshold: bool = False,
) -> dict:
    """
    Run evaluation across all 5 noise conditions.

    Saves results to artifacts/eval_results.json.
    """

    from celestial_navigator.serving.ensemble import ONNXEnsemble

    # ── Load ensemble ────────────────────────────────────────────────

    onnx_paths = sorted(settings.model_dir.glob("*.onnx"))

    if not onnx_paths:

        raise FileNotFoundError(
            f"No .onnx models in {settings.model_dir}. "
            "Run training first: "
            "python -m celestial_navigator.training.retrain"
        )

    checksum_path = settings.model_dir / "checksums.json"

    checksums = (
        json.loads(checksum_path.read_text()) if checksum_path.exists() else None
    )

    ensemble = ONNXEnsemble(
        [str(p) for p in onnx_paths],
        checksums=checksums,
    )

    # ── Load data ────────────────────────────────────────────────────

    companion_table = load_companion_table(settings.artifact_dir)

    id_to_class_path = settings.artifact_dir / "id_to_class.json"

    id_to_class = {
        int(k): v for k, v in json.loads(id_to_class_path.read_text()).items()
    }

    # FIXED MAPPING
    class_to_idx = {hip_id: class_idx for class_idx, hip_id in id_to_class.items()}

    log.info(
        f"\nEvaluation suite — {len(onnx_paths)} models | "
        f"{len(companion_table):,} stars | "
        f"{n_samples} samples/condition\n"
        f"{'=' * 60}"
    )

    # ── Evaluate each condition ──────────────────────────────────────

    results: dict[str, dict] = {}

    for cfg in NOISE_CONFIGS:

        results[cfg.name] = evaluate_condition(
            ensemble,
            companion_table,
            class_to_idx,
            cfg,
            n_samples,
        )

    # ── Regression check ─────────────────────────────────────────────

    log.info(f"\n{'=' * 60}\n" f"Regression check\n" f"{'=' * 60}")

    failed: list[str] = []

    for condition, threshold in THRESHOLDS.items():

        acc = results.get(
            condition,
            {},
        ).get(
            "top1_accuracy",
            0.0,
        )

        passed = acc >= threshold

        symbol = "✅" if passed else "❌"

        log.info(
            f"  {symbol} "
            f"{condition:22s}: "
            f"{acc:.4f} "
            f"(threshold={threshold:.3f})"
        )

        if not passed:

            failed.append(f"{condition}: " f"{acc:.4f} < {threshold:.3f}")

    # ── Save results ─────────────────────────────────────────────────

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_models": len(onnx_paths),
        "n_samples": n_samples,
        "thresholds": THRESHOLDS,
        "regression_passed": len(failed) == 0,
        "failed_conditions": failed,
        **results,
    }

    out_path = settings.artifact_dir / "eval_results.json"

    settings.artifact_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_path.write_text(json.dumps(out, indent=2))

    log.info(f"\nResults saved → {out_path}")

    if failed:

        log.error(
            f"\n🚨 REGRESSION FAILED: " f"{len(failed)} condition(s) below threshold"
        )

        for f in failed:
            log.error(f"   {f}")

        if fail_below_threshold:

            import sys

            sys.exit(1)

    else:
        log.info("\n✅ All regression checks passed")

    return out


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fail-below-threshold",
        action="store_true",
        help=("Exit with code 1 if any threshold " "is missed (for CI)"),
    )

    parser.add_argument(
        "--n-samples",
        type=int,
        default=2000,
        help="Stars to evaluate per noise condition",
    )

    args = parser.parse_args()

    run_evaluation_suite(
        n_samples=args.n_samples,
        fail_below_threshold=args.fail_below_threshold,
    )
