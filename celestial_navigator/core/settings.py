from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Paths ─────────────────────────────────────────────────────────────────
    model_dir:    Path = Path("./artifacts")
    artifact_dir: Path = Path("./artifacts")
    log_dir:      Path = Path("./logs")

    # ── Server ────────────────────────────────────────────────────────────────
    server_host:  str = "0.0.0.0"
    server_port:  int = 8000
    workers:      int = 2

    # ── Model ─────────────────────────────────────────────────────────────────
    n_ensemble:   int = 3
    device:       str = "cpu"

    # ── Auth ──────────────────────────────────────────────────────────────────
    api_key:      str = ""          # set via API_KEY env var in production

    # ── HuggingFace Hub ───────────────────────────────────────────────────────
    hf_repo_id:   str = ""          # e.g. "your-org/star-recognition-artifacts"
    hf_token:     str = ""          # set via HF_TOKEN env var

    # ── Monitoring ────────────────────────────────────────────────────────────
    psi_threshold:       float = 0.2
    min_confidence:      float = 0.5
    inference_log_path:  Path  = Path("./logs/inference_log.jsonl")
    drift_ref_path:      Path  = Path("./artifacts/drift_reference.json")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global singleton — import this everywhere
settings = Settings()
