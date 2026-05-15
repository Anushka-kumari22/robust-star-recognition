"""
Dataset and data pipeline for star recognition training.

Converts the companion_table (Parquet, safe replacement for pickle)
into augmented feature vectors ready for training.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from celestial_navigator.core.constants import FOV_RADIUS, MAG_LIMIT
from celestial_navigator.core.features import (
    extract_feature_130,
    apply_positional_noise,
    inject_false_stars,
    apply_missing_stars,
)

log = logging.getLogger(__name__)


# ── Noise configurations ───────────────────────────────────────────────────────

@dataclass
class NoiseConfig:
    name:          str
    sigma_px:      float = 0.0
    false_rate:    float = 0.0
    missing_rate:  float = 0.0
    weight:        float = 1.0   # sampling weight during training


NOISE_CONFIGS: list[NoiseConfig] = [
    NoiseConfig("clean",               sigma_px=0.0, false_rate=0.00, missing_rate=0.00, weight=1.0),
    NoiseConfig("light_noise",         sigma_px=0.5, false_rate=0.05, missing_rate=0.10, weight=2.0),
    NoiseConfig("medium",              sigma_px=1.0, false_rate=0.10, missing_rate=0.20, weight=2.0),
    NoiseConfig("heavy",               sigma_px=2.0, false_rate=0.30, missing_rate=0.30, weight=1.5),
    NoiseConfig("hard_paper_baseline", sigma_px=2.0, false_rate=0.30, missing_rate=0.30, weight=1.0),
]


# ── Safe data loading (Parquet replaces pickle) ────────────────────────────────

def load_companion_table(artifact_dir: Path) -> pd.DataFrame:
    """
    Load the companion star table.
    Tries Parquet first (safe), falls back to pickle with a warning.
    """
    parquet_path = artifact_dir / "companion_table.parquet"
    pickle_path  = artifact_dir / "companion_table.pkl"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        log.info(f"Loaded companion table from Parquet: {len(df):,} rows")
        return df

    if pickle_path.exists():
        log.warning(
            "Loading companion_table.pkl via pickle — this is a security risk. "
            "Convert to Parquet with: df.to_parquet('companion_table.parquet')"
        )
        import pickle
        with open(pickle_path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, pd.DataFrame):
            return obj
        # Handle dict-of-lists format from notebook
        return pd.DataFrame(obj)

    raise FileNotFoundError(
        f"companion_table not found in {artifact_dir}. "
        "Expected companion_table.parquet or companion_table.pkl"
    )


def convert_pickle_to_parquet(artifact_dir: Path) -> None:
    """One-time migration: convert companion_table.pkl → .parquet"""
    df = load_companion_table(artifact_dir)
    out = artifact_dir / "companion_table.parquet"
    df.to_parquet(out, index=False)
    log.info(f"Converted to Parquet → {out}")


# ── PyTorch Dataset ────────────────────────────────────────────────────────────

class StarDataset(Dataset):
    """
    PyTorch Dataset for star identification.

    Each item is a (feature_vector, class_label) pair.
    Features are extracted on-the-fly with random noise augmentation.

    Parameters
    ----------
    companion_table : pd.DataFrame
        Must have columns: hip_id, comp_ra, comp_dec, comp_mag (lists per row)
    class_to_idx : dict[int, int]
        Maps HIP ID → class index
    noise_configs : list[NoiseConfig]
        List of noise configurations to sample from
    augment : bool
        If False, always use clean config (for validation)
    """

    def __init__(
        self,
        companion_table: pd.DataFrame,
        class_to_idx:   dict[int, int],
        noise_configs:  list[NoiseConfig] = NOISE_CONFIGS,
        augment:        bool = True,
    ):
        self.table        = companion_table.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.configs      = noise_configs
        self.augment      = augment

        # Pre-compute sampling weights
        weights = np.array([c.weight for c in noise_configs], dtype=np.float64)
        self.config_probs = weights / weights.sum()

        # Filter rows whose HIP ID has a class mapping
        valid = self.table["hip_id"].isin(class_to_idx)
        n_dropped = (~valid).sum()
        if n_dropped > 0:
            log.warning(f"Dropping {n_dropped} rows with unknown HIP IDs")
        self.table = self.table[valid].reset_index(drop=True)
        log.info(
            f"StarDataset: {len(self.table):,} stars, "
            f"augment={augment}, configs={[c.name for c in noise_configs]}"
        )

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row    = self.table.iloc[idx]
        hip_id = int(row["hip_id"])
        label  = self.class_to_idx[hip_id]

        g_ra   = float(row["guide_ra"])
        g_dec  = float(row["guide_dec"])
        comp_ra  = np.asarray(row["comp_ra"],  dtype=np.float32)
        comp_dec = np.asarray(row["comp_dec"], dtype=np.float32)
        comp_mag = np.asarray(row["comp_mag"], dtype=np.float32)

        # Sample noise config
        cfg = (
            np.random.choice(self.configs, p=self.config_probs)
            if self.augment
            else self.configs[0]   # always clean for validation
        )

        # Apply augmentation
        if cfg.sigma_px > 0:
            comp_ra, comp_dec = apply_positional_noise(comp_ra, comp_dec, cfg.sigma_px)
        if cfg.false_rate > 0:
            comp_ra, comp_dec, comp_mag = inject_false_stars(
                comp_ra, comp_dec, comp_mag, len(comp_ra), cfg.false_rate, g_ra, g_dec
            )
        if cfg.missing_rate > 0:
            comp_ra, comp_dec, comp_mag = apply_missing_stars(
                comp_ra, comp_dec, comp_mag, cfg.missing_rate
            )

        feat = extract_feature_130(g_ra, g_dec, comp_ra, comp_dec, comp_mag)
        return torch.tensor(feat, dtype=torch.float32), label


def build_dataloaders(
    companion_table: pd.DataFrame,
    class_to_idx:   dict[int, int],
    val_fraction:   float = 0.1,
    batch_size:     int   = 256,
    num_workers:    int   = 2,
    seed:           int   = 42,
) -> tuple[DataLoader, DataLoader]:
    """Split table into train/val and return DataLoaders."""
    rng   = np.random.default_rng(seed)
    idx   = rng.permutation(len(companion_table))
    n_val = int(len(companion_table) * val_fraction)

    val_df   = companion_table.iloc[idx[:n_val]].reset_index(drop=True)
    train_df = companion_table.iloc[idx[n_val:]].reset_index(drop=True)

    train_ds = StarDataset(train_df, class_to_idx, augment=True)
    val_ds   = StarDataset(val_df,   class_to_idx, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    log.info(
        f"DataLoaders ready — train: {len(train_ds):,} | val: {len(val_ds):,} | "
        f"batch: {batch_size}"
    )
    return train_loader, val_loader
