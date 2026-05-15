"""
Gradio Demo — Robust Star Recognition
======================================
Run locally:
    python demo/app.py

What it does:
  - Takes guide star RA/Dec + companion star list as input
  - Extracts the 130-dim rotation-invariant feature vector
  - Runs through the ONNX ensemble (if models present) OR shows
    feature visualisation in demo mode (no models needed)
  - Shows top-5 predictions with confidence bar chart
  - Shows the 130-dim feature vector as a heatmap

This works in TWO modes:
  MODEL MODE  : place .onnx files + id_to_class.json in ./artifacts/
  DEMO MODE   : no models needed — shows feature extraction only
                (perfect for showing the project before training is done)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from celestial_navigator.core.features import extract_feature_130
from celestial_navigator.core.constants import INPUT_DIM

# ── Try loading ensemble (optional) ───────────────────────────────────────────
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "./artifacts"))
ensemble = None
id_to_class: dict[int, int] = {}


def _try_load_models():
    global ensemble, id_to_class
    onnx_paths = sorted(ARTIFACT_DIR.glob("*.onnx"))
    if not onnx_paths:
        return False
    try:
        from celestial_navigator.serving.ensemble import ONNXEnsemble

        ensemble = ONNXEnsemble([str(p) for p in onnx_paths])
        mapping = ARTIFACT_DIR / "id_to_class.json"
        if mapping.exists():
            raw = json.loads(mapping.read_text())
            id_to_class = {int(k): v for k, v in raw.items()}
        return True
    except Exception as e:
        print(f"[demo] Could not load models: {e} — running in demo mode")
        return False


MODEL_MODE = _try_load_models()
print(f"[demo] Running in {'MODEL' if MODEL_MODE else 'DEMO (feature-vis)'} mode")


# ── Helper: parse companion table text ────────────────────────────────────────


def parse_companions(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse 'RA,Dec,Mag' lines into three numpy arrays."""
    ra_list, dec_list, mag_list = [], [], []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            raise ValueError(f"Bad line (expected RA,Dec,Mag): '{line}'")
        ra_list.append(float(parts[0]))
        dec_list.append(float(parts[1]))
        mag_list.append(float(parts[2]))
    if not ra_list:
        raise ValueError("No companion stars found — enter at least one line")
    return (
        np.array(ra_list, np.float32),
        np.array(dec_list, np.float32),
        np.array(mag_list, np.float32),
    )


# ── Feature heatmap plot ───────────────────────────────────────────────────────


def plot_feature(feat: np.ndarray) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.5))
    fig.patch.set_facecolor("#0d1117")

    segments = [
        (feat[0:78].reshape(3, 26), "Multiscale radial\n(3×26)"),
        (feat[78:104].reshape(1, 26), "Mag-weighted\n(1×26)"),
        (feat[104:130].reshape(1, 26), "Binary occupancy\n(1×26)"),
    ]
    cmaps = ["viridis", "plasma", "cividis"]

    for ax, (data, title), cmap in zip(axes, segments, cmaps):
        im = ax.imshow(data, aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_title(title, color="white", fontsize=9, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(
            color="white", labelcolor="white"
        )

    fig.suptitle(
        "130-dim rotation-invariant feature vector", color="white", fontsize=11, y=1.02
    )
    fig.tight_layout()
    return fig


# ── Confidence bar chart ───────────────────────────────────────────────────────


def plot_confidence(hip_ids: list, probs: list) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    labels = [f"HIP {h}" if h > 0 else f"Class {i}" for i, h in enumerate(hip_ids)]
    colors = ["#58a6ff", "#3fb950", "#d2a8ff", "#ffa657", "#f85149"]
    bars = ax.barh(
        labels[::-1],
        [p * 100 for p in probs[::-1]],
        color=colors[: len(probs)][::-1],
        height=0.5,
    )

    for bar, prob in zip(bars, probs[::-1]):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{prob*100:.1f}%",
            va="center",
            color="white",
            fontsize=9,
        )

    ax.set_xlabel("Confidence (%)", color="white")
    ax.set_xlim(0, 110)
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.set_title("Top-5 predictions", color="white", fontsize=11)
    fig.tight_layout()
    return fig


# ── Main inference function ────────────────────────────────────────────────────


def identify(
    guide_ra: float,
    guide_dec: float,
    companions_text: str,
) -> tuple:
    # Parse companions
    try:
        comp_ra, comp_dec, comp_mag = parse_companions(companions_text)
    except ValueError as e:
        return None, None, f"❌ Input error: {e}"

    # Extract features
    try:
        feat = extract_feature_130(guide_ra, guide_dec, comp_ra, comp_dec, comp_mag)
    except Exception as e:
        return None, None, f"❌ Feature extraction failed: {e}"

    feat_plot = plot_feature(feat)

    # Predict
    if MODEL_MODE and ensemble is not None:
        try:
            top_idx, top_probs = ensemble.predict_top_k(feat, k=5)
            hip_ids = [id_to_class.get(int(i), -1) for i in top_idx[0]]
            probs = top_probs[0].tolist()
            conf_plot = plot_confidence(hip_ids, probs)
            result_md = "\n".join(
                f"**#{r+1}** — HIP {h if h > 0 else '?'} — `{p*100:.2f}%`"
                for r, (h, p) in enumerate(zip(hip_ids, probs))
            )
            status = f"✅ Identified from {len(comp_ra)} companion stars using {len(ensemble.sessions)}-model ensemble"
            return feat_plot, conf_plot, f"{status}\n\n{result_md}"
        except Exception as e:
            return feat_plot, None, f"⚠️ Inference error: {e}"
    else:
        status = (
            f"🔬 **Demo mode** — feature extracted from {len(comp_ra)} companions\n\n"
            f"Place `.onnx` models in `./artifacts/` to enable predictions.\n\n"
            f"Feature vector: `{INPUT_DIM}` dimensions | "
            f"Non-zero bins: `{int((feat > 0).sum())}`"
        )
        return feat_plot, None, status


# ── Example inputs ─────────────────────────────────────────────────────────────

EXAMPLE_COMPANIONS = """\
83.5, -5.8, 2.1
84.1, -6.2, 3.4
82.9, -4.9, 4.1
85.0, -5.1, 1.8
83.2, -6.8, 3.9
84.8, -4.5, 4.5
82.5, -5.5, 2.8
83.9, -7.1, 3.2
"""

# ── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(
    title="Robust Star Recognition",
    theme=gr.themes.Base(
        primary_hue="blue",
        neutral_hue="slate",
    ),
    css="""
    .gr-button-primary { background: #238636 !important; border-color: #238636 !important; }
    footer { display: none !important; }
    """,
) as demo:
    gr.Markdown("""
    # 🌟 Robust Star Recognition
    **Rotation-invariant feature learning for star identification**

    Enter a guide star's coordinates and the surrounding companion stars.
    The system extracts a **130-dimensional rotation-invariant feature vector**
    and identifies the guide star using an ensemble of ONNX models.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Guide Star")
            guide_ra = gr.Number(
                label="Guide RA (degrees)", value=83.82, minimum=0, maximum=360
            )
            guide_dec = gr.Number(
                label="Guide Dec (degrees)", value=-5.39, minimum=-90, maximum=90
            )

            gr.Markdown("### Companion Stars")
            gr.Markdown("One per line: `RA, Dec, Magnitude`")
            companions = gr.Textbox(
                label="Companion stars",
                value=EXAMPLE_COMPANIONS,
                lines=10,
                placeholder="83.5, -5.8, 2.1\n84.1, -6.2, 3.4",
            )
            identify_btn = gr.Button("🔭 Identify Star", variant="primary", size="lg")

        with gr.Column(scale=2):
            status_md = gr.Markdown("*Click Identify Star to run*")
            feat_plot = gr.Plot(label="Feature vector visualisation")
            conf_plot = gr.Plot(label="Top-5 predictions")

    identify_btn.click(
        fn=identify,
        inputs=[guide_ra, guide_dec, companions],
        outputs=[feat_plot, conf_plot, status_md],
    )

    gr.Markdown("""
    ---
    **How it works:**
    - Computes angular distances from guide star to all companions within 8.5°
    - Builds a multiscale radial histogram (3×26 bins) → rotation invariant
    - Adds magnitude-weighted (26) and binary occupancy (26) features
    - 130-dim vector → 3-model ONNX ensemble → top-5 HIP ID predictions
    """)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("GRADIO_PORT", 7860)),
        share=False,
    )
