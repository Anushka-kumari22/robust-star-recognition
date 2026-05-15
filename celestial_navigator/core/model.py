"""
StarResidualModel — production definition.
Import this for training, ONNX export, and checksum verification.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from celestial_navigator.core.constants import INPUT_DIM, N_CLASSES


class StarResidualModel(nn.Module):
    """
    Residual MLP for star identification.

    Architecture:
        LayerNorm → 5 ResBlocks (256→512→512→256→128) → classification head

    Parameters
    ----------
    input_dim : int
        Size of the feature vector (default: 130).
    n_classes : int
        Number of star classes / HIP IDs (default: 2306).
    dropout : float
        Dropout probability used inside residual blocks.
    """

    class ResBlock(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.25):
            super().__init__()
            self.proj = (
                nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
            )
            self.block = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(out_dim, out_dim),
                nn.BatchNorm1d(out_dim),
            )
            self.act = nn.GELU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.proj(x) + self.block(x))

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        n_classes: int = N_CLASSES,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.encoder = nn.Sequential(
            self.ResBlock(input_dim, 256, dropout),
            self.ResBlock(256, 512, dropout),
            self.ResBlock(512, 512, dropout),
            self.ResBlock(512, 256, dropout),
            self.ResBlock(256, 128, dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.input_norm(x)))

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
