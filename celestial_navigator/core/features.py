"""
Feature extraction — identical math to training notebook.
All functions are pure (no side effects) and fully typed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from celestial_navigator.core.constants import FOV_RADIUS, N_BINS, DEG_PER_PX, INPUT_DIM


# ── Helpers ───────────────────────────────────────────────────────────────────


def angular_distance_deg(
    ra1: float,
    dec1: float,
    ra2: NDArray,
    dec2: NDArray,
) -> NDArray:
    """Haversine angular distance between one guide star and N companions (degrees)."""
    ra1 = np.radians(ra1)
    dec1 = np.radians(dec1)
    ra2 = np.radians(ra2)
    dec2 = np.radians(dec2)
    a = (
        np.sin((dec2 - dec1) / 2) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    )
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def _l1_normalize(x: NDArray) -> NDArray:
    s = x.sum()
    return x / s if s > 0 else x


# ── Core feature functions ────────────────────────────────────────────────────


def extract_radial_bins(
    g_ra: float,
    g_dec: float,
    comp_ra: NDArray,
    comp_dec: NDArray,
    fov: float = FOV_RADIUS,
    bins: int = N_BINS,
) -> NDArray:
    """EFB-RF: equal-frequency binning of companion distances in [0, fov]."""
    if len(comp_ra) == 0:
        return np.zeros(bins, np.float32)
    dist = angular_distance_deg(g_ra, g_dec, comp_ra, comp_dec)
    mask = (dist > 0) & (dist <= fov)
    dist = dist[mask]
    if len(dist) == 0:
        return np.zeros(bins, np.float32)
    idx = np.clip((bins * (dist / fov) ** 2).astype(int), 0, bins - 1)
    return np.bincount(idx, minlength=bins).astype(np.float32)


def multiscale_feature(
    g_ra: float,
    g_dec: float,
    comp_ra: NDArray,
    comp_dec: NDArray,
) -> NDArray:
    """3-scale L1-normalised histogram — 78-dim (3 × N_BINS)."""
    r = FOV_RADIUS
    return np.concatenate(
        [
            _l1_normalize(extract_radial_bins(g_ra, g_dec, comp_ra, comp_dec, r / 3)),
            _l1_normalize(
                extract_radial_bins(g_ra, g_dec, comp_ra, comp_dec, 2 * r / 3)
            ),
            _l1_normalize(extract_radial_bins(g_ra, g_dec, comp_ra, comp_dec, r)),
        ]
    ).astype(np.float32)


def mag_weighted_feature(
    g_ra: float,
    g_dec: float,
    comp_ra: NDArray,
    comp_dec: NDArray,
    comp_mag: NDArray,
) -> NDArray:
    """Magnitude-weighted radial histogram — 26-dim."""
    dist = angular_distance_deg(g_ra, g_dec, comp_ra, comp_dec)
    mask = (dist > 0) & (dist <= FOV_RADIUS)
    dist, mag = dist[mask], np.asarray(comp_mag)[mask]
    feat = np.zeros(N_BINS, np.float32)
    if len(dist) == 0:
        return feat
    idx = np.clip((N_BINS * (dist / FOV_RADIUS) ** 2).astype(int), 0, N_BINS - 1)
    np.add.at(feat, idx, np.clip(6.5 - mag, 0.1, None))
    return _l1_normalize(feat)


def extract_feature_130(
    g_ra: float,
    g_dec: float,
    comp_ra: NDArray,
    comp_dec: NDArray,
    comp_mag: NDArray,
) -> NDArray:
    """
    Full 130-dim feature vector:
      [0:78]   multiscale radial histogram (3 × 26, L1-normalised)
      [78:104] magnitude-weighted histogram (26, L1-normalised)
      [104:130] binary occupancy mask       (26)

    This is the ONLY function the API and training pipeline should call.
    """
    comp_ra, comp_dec, comp_mag = map(np.asarray, (comp_ra, comp_dec, comp_mag))
    ms = multiscale_feature(g_ra, g_dec, comp_ra, comp_dec)
    mw = mag_weighted_feature(g_ra, g_dec, comp_ra, comp_dec, comp_mag)
    full = extract_radial_bins(g_ra, g_dec, comp_ra, comp_dec)
    bm = (full > 0).astype(np.float32)
    feat = np.concatenate([ms, mw, bm])
    assert feat.shape == (INPUT_DIM,), f"Expected ({INPUT_DIM},), got {feat.shape}"
    return feat


# ── Noise augmentation (used by training/data.py) ─────────────────────────────


def apply_positional_noise(
    ra: NDArray, dec: NDArray, sigma_px: float
) -> tuple[NDArray, NDArray]:
    """Add Gaussian positional noise (sigma in pixels → degrees)."""
    if len(ra) == 0 or sigma_px == 0:
        return ra.copy(), dec.copy()
    s = sigma_px * DEG_PER_PX
    cos_dec = np.cos(np.radians(dec + 1e-9))
    ra_n = (ra + np.random.normal(0, s, len(ra)) / cos_dec).astype(np.float32)
    dec_n = (dec + np.random.normal(0, s, len(dec))).astype(np.float32)
    return ra_n, dec_n


def inject_false_stars(
    ra: NDArray,
    dec: NDArray,
    mag: NDArray,
    n_true: int,
    rate: float,
    g_ra: float,
    g_dec: float,
    fov: float = FOV_RADIUS,
) -> tuple[NDArray, NDArray, NDArray]:
    """Inject uniformly-distributed false stars inside the FOV disk."""
    n_false = int(n_true * rate)
    if n_false == 0:
        return ra.copy(), dec.copy(), mag.copy()
    out_mag = []
    out_dec: list[float] = []
    out_ra: list[float] = []
    attempts, max_att = 0, n_false * 30
    while len(out_ra) < n_false and attempts < max_att:
        x = np.random.uniform(-fov, fov)
        y = np.random.uniform(-fov, fov)
        if x**2 + y**2 <= fov**2:
            cos_dec = max(np.cos(np.radians(g_dec)), 1e-9)
            out_ra.append(g_ra + x / cos_dec)
            out_dec.append(g_dec + y)
            out_mag.append(np.random.uniform(0, 6.5))
        attempts += 1
    if not out_ra:
        return ra.copy(), dec.copy(), mag.copy()
    return (
        np.concatenate([ra, out_ra]).astype(np.float32),
        np.concatenate([dec, out_dec]).astype(np.float32),
        np.concatenate([mag, out_mag]).astype(np.float32),
    )


def apply_missing_stars(
    ra: NDArray, dec: NDArray, mag: NDArray, rate: float
) -> tuple[NDArray, NDArray, NDArray]:
    """Randomly drop stars with probability `rate`."""
    if len(ra) == 0 or rate == 0:
        return ra.copy(), dec.copy(), mag.copy()
    mask = np.random.rand(len(ra)) > rate
    if not mask.any():
        mask[0] = True  # always keep at least one star
    return ra[mask], dec[mask], mag[mask]
