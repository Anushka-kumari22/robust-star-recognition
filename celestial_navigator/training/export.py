"""
ONNX export + smoke test.
Called by retrain.py but also runnable standalone for verification.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from celestial_navigator.core.constants import INPUT_DIM
from celestial_navigator.core.model import StarResidualModel

log = logging.getLogger(__name__)


def export_and_verify(
    model: StarResidualModel,
    out_path: Path,
    device: torch.device
) -> bool:
    """
    Export to ONNX and run smoke test.
    """

    model.eval()

    dummy = torch.zeros(
        1,
        INPUT_DIM,
        device=device
    )

    torch.onnx.export(
        model,
        dummy,
        str(out_path),

        input_names=["star_features"],
        output_names=["logits"],

        dynamic_axes={
            "star_features": {0: "batch"},
            "logits": {0: "batch"},
        },

        opset_version=17,
        do_constant_folding=True,
    )

    log.info(
        f"ONNX exported → {out_path} "
        f"({out_path.stat().st_size / 1e6:.1f} MB)"
    )

    # ── Smoke test ──────────────────────────────────────────────────────────
    sess = ort.InferenceSession(
        str(out_path),
        providers=["CPUExecutionProvider"]
    )

    test_input = np.random.rand(
        4,
        INPUT_DIM
    ).astype(np.float32)

    onnx_out = sess.run(
        ["logits"],
        {"star_features": test_input}
    )[0]

    with torch.no_grad():

        pt_out = model(
            torch.tensor(
                test_input,
                device=device
            )
        ).cpu().numpy()

    max_diff = float(
        np.abs(onnx_out - pt_out).max()
    )

    if max_diff > 1e-4:

        log.error(
            f"ONNX/PyTorch mismatch: "
            f"max_diff={max_diff:.6f}"
        )

        return False

    log.info(
        f"Smoke test passed: "
        f"max_diff={max_diff:.2e}"
    )

    return True