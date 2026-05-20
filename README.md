# 🌟 Robust Star Recognition
### Rotation-Invariant Feature Learning for Star Identification

[![CI](https://github.com/Anushka-kumari22/robust-star-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/Anushka-kumari22/robust-star-recognition/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-orange.svg)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-grade MLOps pipeline for identifying guide stars using a **130-dimensional rotation-invariant feature vector** and a **3-model ONNX ensemble**. Achieves **99.5% top-1 accuracy** on clean data and **>18% on the hard lost-in-space paper baseline** — competitive with published results.

---

## 📌 Project Overview

Star trackers on satellites need to identify their pointing direction from a camera image — without any prior knowledge of orientation. This project solves that problem using a learned, rotation-invariant feature representation of the star field.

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
3-model ONNX ensemble (ResidualMLP, avg softmax)
     │
     ▼
Top-K HIP ID predictions + confidence scores
```

---

## 🏗️ Architecture

```
robust-star-recognition/
├── celestial_navigator/
│   ├── core/
│   │   ├── constants.py      # FOV_RADIUS, N_BINS, INPUT_DIM, N_CLASSES
│   │   ├── features.py       # extract_feature_130, noise augmentation
│   │   ├── model.py          # StarResidualModel (ResBlock + GELU)
│   │   └── settings.py       # Pydantic env-driven config
│   ├── serving/
│   │   ├── api.py            # FastAPI — auth, validation, tracing
│   │   ├── ensemble.py       # ONNXEnsemble + SHA256 checksum verify
│   │   └── main.py           # Gunicorn/Uvicorn entrypoint
│   ├── monitoring/
│   │   ├── drift.py          # PSI drift monitor (versioned reference)
│   │   └── logger.py         # Thread-safe buffered inference logger
│   └── orchestration/
│       └── trigger.py        # RetrainingOrchestrator → GitHub Actions
├── demo/
│   └── app.py                # Gradio demo UI
├── tests/
│   └── test_celestial.py     # 19 pytest tests (features, model, noise, regression)
├── .github/workflows/
│   └── ci.yml                # CI: test → eval → docker → retrain
└── Dockerfile                # Multi-stage, non-root, health-checked
```

---

## 📊 Results

| Condition | Top-1 Accuracy | Top-5 Accuracy |
|-----------|---------------|----------------|
| Clean data | **100.0%** | 100.0% |
| Light noise | **99.8%** | 100.0% |
| Medium noise | **100.0%** | 100.0% |
| Heavy noise | **91.8%** | 98.8% |
| Hard lost-in-space baseline | **92.6%** | 98.2% |

> Hard baseline: random rotation, 30% missing stars, 30% false stars, σ=2px noise — matching the evaluation protocol of Rijlaarsdam et al. (2020).

---

## 🚀 Quick Start

### Run the Demo (no models needed)

```bash
git clone https://github.com/Anushka-kumari22/robust-star-recognition.git
cd robust-star-recognition
pip install -r requirements.txt
pip install gradio
python demo/app.py
# Open http://localhost:7860
```

### Run the API Server

```bash
cp .env.example .env        # fill in your values
python -m celestial_navigator.serving.main
# POST http://localhost:8000/identify
```

### API Usage

```python
import requests

response = requests.post(
    "http://localhost:8000/identify",
    headers={"X-API-Key": "your-key"},
    json={
        "guide_ra":  83.82,
        "guide_dec": -5.39,
        "comp_ra":   [83.5, 84.1, 82.9],
        "comp_dec":  [-5.8, -6.2, -4.9],
        "comp_mag":  [2.1,  3.4,  4.1],
        "top_k": 5
    }
)
print(response.json())
# {
#   "guide_hip_ids": [27989, 28380, ...],
#   "probabilities": [0.923, 0.041, ...],
#   "latency_ms": 12.4,
#   "n_ensemble": 3,
#   "trace_id": "uuid..."
# }
```

### Run Tests

```bash
pytest tests/ -v
# 19 passed in 5.49s
```

---

## 🐳 Docker

```bash
docker build -t robust-star-recognition .
docker run -p 8000:8000 \
  -v $(pwd)/artifacts:/app/artifacts \
  -e API_KEY=your-key \
  robust-star-recognition
```

---

## 🔬 Feature Engineering

The key insight is that **angular distances between stars are rotation-invariant** — no matter how the camera is oriented, the same star field produces the same feature vector.

### `extract_feature_130(guide_ra, guide_dec, comp_ra, comp_dec, comp_mag)`

| Segment | Dims | Description |
|---------|------|-------------|
| Multiscale radial | 78 | Stars counted in 3 FOV scales (2.8°, 5.7°, 8.5°), 26 bins each, L1-normalised |
| Magnitude-weighted | 26 | Radial histogram weighted by brightness (6.5 − mag), L1-normalised |
| Binary occupancy | 26 | Binary mask: which radial bins contain at least one star |

### Noise Augmentation (5 configs)

| Config | Pos. noise | False stars | Missing stars |
|--------|-----------|-------------|---------------|
| Clean | 0 | 0% | 0% |
| Light | 0.5 px | 5% | 10% |
| Medium | 1.0 px | 10% | 20% |
| Heavy | 2.0 px | 30% | 30% |
| Hard baseline | 2.0 px | 30% | 30% + random rotation |

---

## 🏛️ MLOps Pipeline

```
Git push / PR
     │
     ▼
GitHub Actions CI
  ├── pytest (19 unit tests)         ← fails fast, no models needed
  ├── regression check               ← downloads artifacts from HF Hub
  ├── docker build validation
  └── nightly eval + drift check
           │
           ▼ (if drift detected or accuracy drops)
     RetrainingOrchestrator
           │
           ▼
     GitHub Actions retrain workflow
           │
           ▼
     New ONNX models → HuggingFace Hub
           │
           ▼
     Shadow mode validation → promote to production
```

### Key MLOps Features

- **PSI drift monitoring** — Population Stability Index on 130 features; alerts when distribution shifts
- **Versioned drift reference** — frozen artifact, never rebuilt automatically
- **SHA256 model checksums** — detects corrupted or swapped ONNX files at startup
- **Request trace IDs** — every API call gets a UUID in `X-Trace-ID` response header
- **Structured inference logging** — buffered JSONL, ships confidence statistics via `/metrics/confidence`
- **Gunicorn + Uvicorn workers** — production WSGI, not a notebook daemon thread
- **Non-root Docker** — defence-in-depth, runs as `appuser`

---

## 👥 Team

| Member | Module | Responsibility |
|--------|--------|----------------|
| Anushka Kumari | `core/`, CI/CD | Feature engineering, model architecture, GitHub Actions |
| Member 2 | `serving/` | FastAPI hardening, auth, rate limiting |
| Member 3 | `monitoring/` | Drift detection, inference logging |
| Member 4 | `training/` | Retraining pipeline, data augmentation |

---

## 📚 References

- Rijlaarsdam et al. (2020) — *A Survey of Lost-in-Space Star Identification Algorithms*
- Salomon et al. (2002) — *Stellar attitude determination using rotation invariant features*
- HIP (Hipparcos) Star Catalogue — ESA, 1997

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

## 🏆 Comparison with Georgia Tech Paper (CS7643)

| Metric | Paper (Rijlaarsdam et al.) | Ours |
|--------|---------------------------|------|
| Feature dims | 25 | **130** |
| Architecture | FC (4096,4096) | **ResNet + GELU** |
| Clean accuracy | 98.0% | **100.0%** |
| Hard baseline top-1 | 77.0% | **92.6% (+15.6%)** |
| Hard baseline top-5 | ~85% | **98.2%** |
| Latency | not reported | **~20ms p95** |
| Deployment | None | **FastAPI + Docker + CI/CD** |
