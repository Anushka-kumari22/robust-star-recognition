"""
Pytest test suite for Robust Star Recognition.
Run: pytest tests/ -v --tb=short
"""
import json
import numpy as np
import pytest
import torch

from celestial_navigator.core.constants import INPUT_DIM, N_CLASSES, DEG_PER_PX
from celestial_navigator.core.features import (
    extract_feature_130,
    angular_distance_deg,
    apply_positional_noise,
    inject_false_stars,
    apply_missing_stars,
)
from celestial_navigator.core.model import StarResidualModel


# ── Feature extraction ────────────────────────────────────────────────────────

class TestFeatureExtraction:
    def test_output_shape(self):
        ra  = np.array([83.0, 84.0, 82.5], np.float32)
        dec = np.array([-5.0, -6.0, -4.5], np.float32)
        mag = np.array([2.1, 3.4, 4.1],    np.float32)
        f   = extract_feature_130(83.82, -5.39, ra, dec, mag)
        assert f.shape == (INPUT_DIM,)

    def test_all_nonnegative(self):
        rng = np.random.default_rng(0)
        ra  = rng.uniform(5, 15, 20).astype(np.float32)
        dec = rng.uniform(15, 25, 20).astype(np.float32)
        mag = rng.uniform(1, 5, 20).astype(np.float32)
        assert (extract_feature_130(10.0, 20.0, ra, dec, mag) >= 0).all()

    def test_all_finite(self):
        ra  = np.array([83.0, 84.0], np.float32)
        dec = np.array([-5.0, -6.0], np.float32)
        mag = np.array([2.1, 3.4],   np.float32)
        f   = extract_feature_130(83.82, -5.39, ra, dec, mag)
        assert np.isfinite(f).all()

    def test_empty_companions(self):
        f = extract_feature_130(0.0, 0.0, np.array([]), np.array([]), np.array([]))
        assert f.shape == (INPUT_DIM,)
        assert np.isfinite(f).all()

    def test_rotation_invariance_approx(self):
        """Rotating all companions by the same offset should give a similar feature."""
        rng = np.random.default_rng(42)
        ra  = rng.uniform(80, 86, 15).astype(np.float32)
        dec = rng.uniform(-8, -2, 15).astype(np.float32)
        mag = rng.uniform(1, 5, 15).astype(np.float32)
        f1  = extract_feature_130(83.0, -5.0, ra, dec, mag)
        # Shift both guide and companions by same offset — distances unchanged
        f2  = extract_feature_130(83.0 + 5, -5.0, ra + 5, dec, mag)
        assert np.allclose(f1, f2, atol=1e-4), "Feature should be shift-invariant"


# ── Angular distance ──────────────────────────────────────────────────────────

class TestAngularDistance:
    def test_zero_distance(self):
        d = angular_distance_deg(10.0, 20.0, np.array([10.0]), np.array([20.0]))
        assert d[0] < 1e-6

    def test_known_distance(self):
        # Two stars 1 degree apart in RA at equator
        d = angular_distance_deg(0.0, 0.0, np.array([1.0]), np.array([0.0]))
        assert abs(d[0] - 1.0) < 0.01


# ── Noise augmentation ────────────────────────────────────────────────────────

class TestNoiseAugmentation:
    def test_positional_noise_scale(self):
        ra  = np.zeros(500, np.float32)
        dec = np.zeros(500, np.float32)
        ra2, dec2 = apply_positional_noise(ra, dec, sigma_px=1.5)
        # Empirical: std of shifted ra*cos(dec) should be ~sigma_px*DEG_PER_PX
        actual_sigma = np.std(ra2 - ra)
        expected     = 1.5 * DEG_PER_PX
        assert 0.3 * expected < actual_sigma < 3.0 * expected

    def test_false_star_count(self):
        ra  = np.linspace(80, 87, 10, dtype=np.float32)
        dec = np.zeros(10, np.float32)
        mag = np.ones(10, np.float32) * 3
        ra2, _, _ = inject_false_stars(ra, dec, mag, 10, 0.5, 83.0, 0.0)
        added = len(ra2) - len(ra)
        assert 0 < added <= 10

    def test_missing_stars_keeps_at_least_one(self):
        ra  = np.arange(5, dtype=np.float32)
        dec = np.zeros(5, np.float32)
        mag = np.ones(5, np.float32)
        ra2, _, _ = apply_missing_stars(ra, dec, mag, rate=0.99)
        assert len(ra2) >= 1

    def test_missing_stars_reduces_count(self):
        ra  = np.arange(100, dtype=np.float32)
        dec = np.zeros(100, np.float32)
        mag = np.ones(100, np.float32)
        ra2, _, _ = apply_missing_stars(ra, dec, mag, rate=0.5)
        assert len(ra2) < len(ra)


# ── Model ─────────────────────────────────────────────────────────────────────

class TestStarResidualModel:
    def test_output_shape(self):
        m = StarResidualModel()
        m.eval()
        with torch.no_grad():
            out = m(torch.randn(4, INPUT_DIM))
        assert out.shape == (4, N_CLASSES)

    def test_batch_size_1(self):
        m = StarResidualModel()
        m.eval()
        with torch.no_grad():
            out = m(torch.randn(1, INPUT_DIM))
        assert out.shape == (1, N_CLASSES)

    def test_deterministic_in_eval(self):
        m = StarResidualModel()
        m.eval()
        x = torch.randn(2, INPUT_DIM)
        with torch.no_grad():
            assert torch.allclose(m(x), m(x))

    def test_param_count_in_range(self):
        count = StarResidualModel().count_params()
        assert 1_000_000 < count < 20_000_000, f"Unexpected param count: {count:,}"

    def test_gradient_flows(self):
        m   = StarResidualModel()
        x   = torch.randn(2, INPUT_DIM)
        out = m(x)
        loss = out.sum()
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        assert len(grads) > 0, "No gradients computed"


# ── Regression check thresholds ───────────────────────────────────────────────

THRESHOLDS = {
    "clean":               0.99,
    "light_noise":         0.97,
    "medium":              0.90,
    "heavy":               0.75,
    "hard_paper_baseline": 0.18,
}

def regression_check(eval_results: dict) -> bool:
    return all(
        eval_results.get(k, {}).get("top1_accuracy", 0) >= v
        for k, v in THRESHOLDS.items()
        if k in eval_results
    )

class TestRegressionCheck:
    def test_all_pass(self):
        results = {
            "clean":               {"top1_accuracy": 0.995},
            "light_noise":         {"top1_accuracy": 0.975},
            "medium":              {"top1_accuracy": 0.91},
            "heavy":               {"top1_accuracy": 0.76},
            "hard_paper_baseline": {"top1_accuracy": 0.21},
        }
        assert regression_check(results)

    def test_clean_fails(self):
        results = {
            "clean":               {"top1_accuracy": 0.95},  # below threshold
            "light_noise":         {"top1_accuracy": 0.975},
            "medium":              {"top1_accuracy": 0.91},
            "heavy":               {"top1_accuracy": 0.76},
            "hard_paper_baseline": {"top1_accuracy": 0.21},
        }
        assert not regression_check(results)

    def test_empty_passes(self):
        # No conditions checked → vacuously true
        assert regression_check({})
