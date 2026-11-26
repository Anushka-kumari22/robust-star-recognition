# 🌟 Robust Star Recognition
### Rotation-Invariant Feature Learning for Star Identification

[![CI](https://github.com/Anushka-kumari22/robust-star-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/Anushka-kumari22/robust-star-recognition/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-orange.svg)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688.svg)](https://fastapi.tiangolo.com/)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace-yellow.svg)](https://huggingface.co/ANU8SHKA/robust-star-recognition-artifacts)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A guide-star identification prototype using a **130-dimensional rotation-invariant feature vector** and a **three-model ONNX ensemble**. The API accepts a selected guide position plus companion coordinates and magnitudes, then returns ranked HIP IDs and confidence scores. It implements the identification stage of a star-sensor pipeline. Camera image processing and attitude estimation are outside the demonstrated scope.

## Star Atlas

1. Open [the local Atlas](http://127.0.0.1:8000/atlas).
2. Enter a HIP ID or choose **Browse catalog**. The catalog lists **2,306 guide stars** from the companion table. Search by HIP ID or by name where available.
3. Load a field to update the sky preview, then choose **Identify Star** to get the model's ranked predictions. Try Vega (**HIP 91262**, **731 companions**) or use the Betelgeuse, Sirius, and Polaris presets.

The original hosted [demo](https://robust-star-recognition-rqip.onrender.com/demo) and [showcase](https://anushka-kumari22.github.io/robust-star-recognition) are separate entry points. Use the local Atlas to try the features documented here.

### Stress test this star

1. Load a catalog star and expand **Stress test this star** below the sky chart.
2. Adjust **Missing stars**, **False detections**, or **Position error**. False detections appear in amber and their percentage uses the original companion count. Position error is a maximum angular shift in degrees. A fixed seed makes each setup repeatable.
3. Click **Compare predictions** to submit the original and simulated observations to the same identification API. Compare the top prediction, confidence score, expected HIP rank, and low-confidence flag.

Try Vega with **25% missing stars**, **0% false detections**, and **0° position error**. The simulated field contains **548 of the original 731 companions**. Run the comparison to see where the model ranks Vega.

This demo compares one field under selected settings. The benchmark below aggregates observations using the evaluation suite's noise configuration.

## Benchmark results

The recorded three-model evaluation used **500 catalogue-derived observations per condition**, with zero skipped. Top-1 accuracy counts correct first-ranked predictions. Top-5 accuracy counts observations with the correct HIP ID among the first five predictions. The Atlas confidence score applies to an individual prediction.

| Condition | Evaluated | Top-1 | Top-5 |
|---|---:|---:|---:|
| Clean | 500 | 100.0% | 100.0% |
| Light noise | 500 | 99.8% | 100.0% |
| Medium noise | 500 | 100.0% | 100.0% |
| Heavy noise | 500 | 91.8% | 98.8% |
| Hard baseline | 500 | 92.6% | 98.2% |

In the Hard baseline run, the correct HIP ID ranked first for **463 of 500** observations and appeared in the top five for **491 of 500**. All five configured regression thresholds passed. The available configuration gives Heavy and Hard baseline the same nominal settings (2 px positional noise, 30% false stars, 30% missing stars). The table reports the two recorded outcomes from `artifacts/eval_results.json`.

## Run locally

From the project root with your Python environment active:

    python -m pip install -r requirements.txt
    python -m pip install pyarrow
    python scripts/hf_artifacts.py download
    python -m uvicorn celestial_navigator.serving.api:app --host 127.0.0.1 --port 8000

Before starting Uvicorn, make sure your updated `celestial_navigator/serving/api.py` and `celestial_navigator/serving/static/star_atlas.html` are in place. Put the ONNX weights, `id_to_class.json`, `companion_table.parquet`, and `examples.json` in `artifacts/` or your configured artifact directory. Open [the Atlas](http://127.0.0.1:8000/atlas) or check [API health](http://127.0.0.1:8000/health). If authentication is configured, enter your API key under **Advanced inputs**.

Run the repository tests with `python -m pytest tests/ -v`.

## API and inference

| Route | Purpose |
|---|---|
| `GET /atlas` | Interactive Star Atlas |
| `GET /demo` | Original preset-based demo |
| `GET /examples` | Returns preset fields |
| `GET /stars/{hip_id}` | Loads a known guide position and its companions |
| `POST /identify` | Returns ranked HIP IDs, model scores, latency, trace ID, and low-confidence flag |
| `GET /health` | Reports service and model status |

For a smoke test, load Vega's catalog field and submit it as an observation:

    import os
    import requests

    base = "http://127.0.0.1:8000"
    key = os.getenv("API_KEY")
    headers = {"x-api-key": key} if key else {}
    field = requests.get(f"{base}/stars/91262", headers=headers, timeout=30)
    field.raise_for_status()
    observation = field.json()
    observation.pop("hip_id")
    result = requests.post(
        f"{base}/identify", headers=headers,
        json={**observation, "top_k": 5}, timeout=30,
    )
    result.raise_for_status()
    print(result.json())

Guide and companion coordinates use degrees. The model combines 78 multiscale radial features, 26 magnitude-weighted features, and 26 binary occupancy features. Angular distances stay constant when the same field rotates as a whole. Changes to which companions are detected can change the features and prediction.

## Repository and operations

- `celestial_navigator/core/` contains feature extraction and model code.
- `celestial_navigator/serving/` contains FastAPI, ONNX serving, and the browser interfaces.
- `celestial_navigator/evaluation/suite.py` runs the evaluation and saves its results.
- `celestial_navigator/monitoring/` contains logging, confidence alerting, and PSI-based feature drift monitoring.
- The repository includes Docker configuration and GitHub Actions workflows. The API exposes Prometheus metrics and request trace IDs.

## Team

Robust Star Recognition is a four-member major project spanning model development, automated testing and packaging, the web showcase, and model documentation. Each member contributed a distinct part of the project.

| Team member | Contribution area |
|---|---|
| Amisha Singh | **Project showcase** — developed the GitHub Pages site that presents the project and its results. |
| Anushka Kumari | **Model architecture** — designed the recognition network. **Model training** — trained the ensemble models and integrated them with the inference API. |
| Niharika Kiradoo | **130-dimensional feature engineering and MLOps** (API integration tests, branch protection, and Docker). |
| Sandhya Joshi | **Testing and model demonstration** — contributed to testing, the Hugging Face Spaces demo, and the model card. |

---

## References

- ESA, *The Hipparcos Catalogue*, ESA SP-1200 (1997).

## License

MIT. See [LICENSE](LICENSE).
