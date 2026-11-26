# 🌟 Robust Star Recognition
### Rotation-Invariant Feature Learning for Star Identification

[![CI](https://github.com/Anushka-kumari22/robust-star-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/Anushka-kumari22/robust-star-recognition/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-orange.svg)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688.svg)](https://fastapi.tiangolo.com/)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace-yellow.svg)](https://huggingface.co/ANU8SHKA/robust-star-recognition-artifacts)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-grade MLOps pipeline for identifying guide stars using a **130-dimensional rotation-invariant feature vector** and a **3-model ONNX ensemble**. Beats a published Georgia Tech research paper by **+15.6%** on the hard lost-in-space baseline (92.6% vs 77.0%).

---

## 🚀 Live Demo

**Try it now:** [https://robust-star-recognition-rqip.onrender.com/demo](https://robust-star-recognition-rqip.onrender.com/demo)

- Click **Betelgeuse**, **Sirius**, or **Polaris** to load real star data
- Click **Identify Star** to run the 3-model ONNX ensemble
- See the sky map, confidence bars, and top-5 candidates in real time

**API:** [https://robust-star-recognition-rqip.onrender.com/health](https://robust-star-recognition-rqip.onrender.com/health)

**Showcase:** [https://anushka-kumari22.github.io/robust-star-recognition](https://anushka-kumari22.github.io/robust-star-recognition)

**Models:** [HuggingFace Hub — ANU8SHKA/robust-star-recognition-artifacts](https://huggingface.co/ANU8SHKA/robust-star-recognition-artifacts)

> ⚠️ Hosted on Render free tier — first request may take ~50s to wake up.

---

## 📊 Results

| Condition | Top-1 | Top-5 | vs Paper |
|-----------|-------|-------|----------|
| Clean data | **100.0%** | 100.0% | +2.0% |
| Light noise | **99.8%** | 100.0% | +2.8% |
| Medium noise | **100.0%** | 100.0% | +10.0% |
| Heavy noise | **91.8%** | 98.8% | +15.8% |
| **Hard lost-in-space baseline** | **92.6%** | **98.2%** | **+15.6%** |

> Hard baseline: 30% missing stars, 30% false stars, σ=2px positional noise, random rotation — matching the evaluation protocol of Rijlaarsdam et al. (2020).

### Live Inference Proof
```
Betelgeuse (HIP 27989): identified at 97.85% confidence in ~5ms ✅
GET /health → {"status":"ok","n_models":3,"n_classes":2306}       ✅
19/19 unit tests passing                                           ✅
All 5 regression thresholds passing                               ✅
```

---

## 🏆 Comparison With Georgia Tech Paper (CS7643)

| Metric | Paper (Rijlaarsdam et al., 2020) | **Ours** |
|--------|----------------------------------|---------|
| Feature dims | 25 | **130** |
| Architecture | FC (4096, 4096) | **ResNet + GELU** |
| Ensemble | Single model | **3-model ONNX** |
| Clean accuracy | 98.0% | **100.0%** |
| Hard baseline top-1 | 77.0% | **92.6% (+15.6%)** |
| Hard baseline top-5 | ~85% | **98.2%** |
| API latency | Not deployed | **~5–20ms** |
| Deployment | None | **FastAPI + Docker + CI/CD** |
| Monitoring | None | **PSI drift + Prometheus** |

---

## ⚡ Quick Start

### Option 1 — Live Demo (no setup)
Open [https://robust-star-recognition-rqip.onrender.com/demo](https://robust-star-recognition-rqip.onrender.com/demo)

### Option 2 — Run locally

```bash
git clone https://github.com/Anushka-kumari22/robust-star-recognition.git
cd robust-star-recognition
pip install -r requirements.txt

# Download trained models from HuggingFace Hub
python scripts/hf_artifacts.py download

# Start the API
python -m celestial_navigator.serving.main
# API: http://localhost:8000
# Demo UI: http://localhost:8000/demo
```

### Option 3 — Docker

```bash
docker build -t robust-star-recognition .
docker run -p 8000:8000 \
  -v $(pwd)/artifacts:/app/artifacts \
  robust-star-recognition
```

### Run Tests

```bash
pytest tests/ -v
# 19 passed
```

---

## 🔌 API Usage

```python
import requests

# Identify a star from its coordinates and visible neighbors
response = requests.post(
    "https://robust-star-recognition-rqip.onrender.com/identify",
    json={
        "guide_ra":  88.7929,   # Right Ascension (degrees)
        "guide_dec":  7.4070,   # Declination (degrees)
        "comp_ra":   [81.28, 84.05, 82.06],   # companion RAs
        "comp_dec":  [-1.94, -1.20, -5.91],   # companion Decs
        "comp_mag":  [0.45, 1.65, 2.07],      # companion magnitudes
        "top_k": 5
    }
)
data = response.json()
# {
#   "guide_hip_ids": [27989, ...],      ← Betelgeuse
#   "probabilities": [0.978, ...],
#   "latency_ms": 5.4,
#   "n_ensemble": 3,
#   "trace_id": "uuid-...",
#   "low_confidence": false
# }
```

---

## 📌 Project Overview

Star trackers on satellites identify pointing direction from camera images — without any prior knowledge of orientation. This is the **lost-in-space problem**. We solve it using rotation-invariant feature learning.

```
Camera image
     │
     ▼
Guide star + companion stars (RA, Dec, Mag)
     │
     ▼
130-dim rotation-invariant feature vector
  ├── Multiscale radial histogram  (3 × 26 bins, L1-normalised)
  ├── Magnitude-weighted histogram (1 × 26 bins, L1-normalised)
  └── Binary occupancy mask        (1 × 26 bins)
     │
     ▼
3-model ONNX ensemble (StarResidualModel, avg softmax)
     │
     ▼
Top-K HIP ID predictions + confidence scores
```

---

## 🏗️ Repository Structure

```
robust-star-recognition/
├── celestial_navigator/
│   ├── core/
│   │   ├── constants.py        # FOV_RADIUS, N_BINS, INPUT_DIM, N_CLASSES
│   │   ├── features.py         # extract_feature_130, noise augmentation
│   │   ├── model.py            # StarResidualModel (ResBlock + GELU)
│   │   └── settings.py         # Pydantic env-driven config
│   ├── serving/
│   │   ├── api.py              # FastAPI — auth, validation, tracing, Prometheus
│   │   ├── ensemble.py         # ONNXEnsemble + SHA256 checksum verify
│   │   ├── shadow.py           # Shadow mode A/B comparison
│   │   ├── static/demo.html    # Live frontend demo UI
│   │   └── main.py             # Gunicorn/Uvicorn entrypoint
│   ├── monitoring/
│   │   ├── drift.py            # PSI drift monitor (versioned reference)
│   │   ├── logger.py           # Thread-safe buffered inference logger
│   │   └── alerting.py         # Confidence alerter → retrain trigger
│   ├── training/
│   │   ├── data.py             # PyTorch Dataset + 5 noise configs
│   │   ├── retrain.py          # Full MLflow training pipeline
│   │   └── export.py           # ONNX export + smoke test
│   ├── orchestration/
│   │   └── trigger.py          # GitHub Actions retrain dispatch
│   └── evaluation/
│       └── suite.py            # 5-condition accuracy suite + regression check
├── demo/app.py                 # Gradio demo UI (local)
├── docs/index.html             # GitHub Pages showcase website
├── tests/
│   ├── test_celestial.py       # 19 unit tests (all passing)
│   ├── test_api.py             # API integration tests
│   └── locustfile.py           # 50-user Locust load test
├── scripts/
│   ├── hf_artifacts.py         # Upload/download models from HuggingFace Hub
│   └── download_models.py      # One-command model download for teammates
├── monitoring/prometheus.yml   # Prometheus scrape config
├── docker-compose.yml          # API + MLflow + Prometheus
├── Dockerfile                  # Multi-stage, non-root, health-checked
└── .github/workflows/ci.yml    # CI: test → eval → docker → retrain
```

---

## 🔬 Feature Engineering

The key insight: **angular distances between stars are rotation-invariant**. No matter how the camera is oriented, the same star field produces the same 130-dim vector.

### Feature Vector Breakdown

| Segment | Dims | Description |
|---------|------|-------------|
| Multiscale radial | 78 | Stars binned at 3 FOV scales (2.8°, 5.7°, 8.5°), 26 bins each, L1-normalised |
| Magnitude-weighted | 26 | Radial histogram weighted by brightness (6.5 − mag), L1-normalised |
| Binary occupancy | 26 | Which radial bins contain at least one star |

### Training Data

| Property | Value |
|----------|-------|
| Catalog | ESA Hipparcos (1997), public domain |
| Total catalog stars | 118,218 |
| Guide star classes | 2,306 (magnitude ≤ 5.3) |
| Training samples | ~828,000 |
| Noise configurations | 5 (see table below) |

### Noise Augmentation

| Config | Position noise | False stars | Missing stars |
|--------|---------------|-------------|---------------|
| Clean | 0 px | 0% | 0% |
| Light | 0.5 px | 5% | 10% |
| Medium | 1.0 px | 10% | 20% |
| Heavy | 2.0 px | 30% | 30% |
| Hard baseline | 2.0 px | 30% | 30% |

---

## 🏛️ MLOps Pipeline

```
Git push / PR
     │
     ▼
GitHub Actions CI
  ├── pytest (19 unit tests)         ← no models needed
  ├── regression check               ← downloads from HuggingFace Hub
  ├── docker build validation
  └── nightly eval + drift check
           │
           ▼  (if drift or accuracy drops)
     ConfidenceAlerter → RetrainingOrchestrator
           │
           ▼
     GitHub Actions retrain workflow_dispatch
           │
           ▼
     New ONNX models → HuggingFace Hub
           │
           ▼
     Shadow mode validation → promote to production
```

### Key MLOps Features

| Feature | Description |
|---------|-------------|
| PSI drift monitoring | Population Stability Index on all 130 features |
| Versioned drift reference | Frozen artifact, never rebuilt automatically |
| SHA256 model checksums | Detects corrupted ONNX files at startup |
| Shadow mode | Runs old + new model in parallel before promotion |
| Structured logging | JSON logs via structlog, queryable in any log aggregator |
| Prometheus metrics | `/metrics` endpoint — confidence histogram, latency p95, request counts |
| Request trace IDs | Every API call gets a UUID in `X-Trace-ID` response header |
| Confidence alerting | Sliding window monitor auto-triggers retraining on low confidence |
| Non-root Docker | Runs as `appuser` — defence in depth |
| Pre-commit hooks | ruff + mypy on every commit |

---

## 👥 Team

| Member | GitHub | Contribution |
|--------|--------|-------------|
| Anushka Kumari | [@Anushka-kumari22](https://github.com/Anushka-kumari22) | Architecture, training, API, MLOps, deployment |
| Amisha | — | Showcase website (GitHub Pages) |
| Niharika | — | API integration tests, branch protection, Docker |
| Sandhya | — | HuggingFace Spaces, model card |

---

## 📚 References

- Rijlaarsdam et al. (2020) — *Efficient Star Identification Using a Neural Network*, Sensors 20(13)
- Rijlaarsdam et al. (2020) — *A Survey of Lost-in-Space Star Identification Algorithms*
- ESA — *The Hipparcos Catalogue*, ESA SP-1200 (1997)

---

## 📄 License

MIT — see [LICENSE](LICENSE)