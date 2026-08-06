"""
Upload and download model artifacts to/from HuggingFace Hub.
All 4 team members use this — no Kaggle dependency.

Upload:
    python scripts/hf_artifacts.py upload

Download:
    python scripts/hf_artifacts.py download
"""

import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO_ID = "ANU8SHKA/robust-star-recognition-artifacts"

LOCAL_DIR = Path("./artifacts")


def upload():
    if not LOCAL_DIR.exists() or not any(LOCAL_DIR.iterdir()):
        print("artifacts/ folder is empty — nothing to upload")

        sys.exit(1)

    api = HfApi()

    api.upload_folder(
        folder_path=str(LOCAL_DIR),
        repo_id=REPO_ID,
        repo_type="model",
    )

    print(f"Uploaded {LOCAL_DIR} → {REPO_ID}")


def download():
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    existing_examples = LOCAL_DIR / "examples.json"
    if existing_examples.exists():
        backup_path = LOCAL_DIR / "examples.json.bak"
        shutil.copy2(existing_examples, backup_path)

    ignore_patterns = ["examples.json"] if existing_examples.exists() else None

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        local_dir=str(LOCAL_DIR),
        ignore_patterns=ignore_patterns,
    )

    if existing_examples.exists():
        shutil.copy2(backup_path, existing_examples)
        backup_path.unlink(missing_ok=True)

    print(f"Downloaded {REPO_ID} → {LOCAL_DIR}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "download"

    {"upload": upload, "download": download}[cmd]()
