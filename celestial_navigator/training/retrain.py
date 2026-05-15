"""
Training pipeline — production grade.

Features:
  - MLflow experiment tracking (params, metrics, artifacts)
  - Mixed precision training (torch.cuda.amp)
  - Cosine annealing LR schedule with warmup
  - Early stopping on validation loss
  - ONNX export with input/output naming
  - SHA256 checksum generation after export
  - Automatic HuggingFace Hub upload after successful training

Run:
    python -m celestial_navigator.training.retrain
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from celestial_navigator.core.constants import INPUT_DIM, N_CLASSES, N_MODELS
from celestial_navigator.core.model import StarResidualModel
from celestial_navigator.core.settings import settings
from celestial_navigator.serving.ensemble import ONNXEnsemble
from celestial_navigator.training.data import (
    build_dataloaders,
    load_companion_table,
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# ── Training config ────────────────────────────────────────────────────────────

TRAIN_CFG = {
    "epochs": 80,
    "batch_size": 256,
    "lr_max": 3e-3,
    "weight_decay": 1e-4,
    "dropout": 0.25,
    "val_fraction": 0.10,
    "patience": 12,  # early stopping patience (epochs)
    "label_smoothing": 0.05,
    "n_models": N_MODELS,
    "seed": 42,
}


# ── Core helpers ───────────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        log.info(f"GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    log.warning("No GPU found — training on CPU (will be slow)")
    return torch.device("cpu")


# ── Single model training ──────────────────────────────────────────────────────


def train_one_model(
    train_loader,
    val_loader,
    device: torch.device,
    model_idx: int,
    cfg: dict,
) -> tuple[StarResidualModel, dict]:
    """Train one ensemble member. Returns (model, metrics_dict)."""

    set_seed(cfg["seed"] + model_idx)
    model = StarResidualModel(
        input_dim=INPUT_DIM,
        n_classes=N_CLASSES,
        dropout=cfg["dropout"],
    ).to(device)

    log.info(
        f"[Model {model_idx+1}/{cfg['n_models']}] " f"Params: {model.count_params():,}"
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = AdamW(
        model.parameters(),
        lr=cfg["lr_max"] / 10,
        weight_decay=cfg["weight_decay"],
    )
    scheduler = OneCycleLR(
        optimizer,
        max_lr=cfg["lr_max"],
        epochs=cfg["epochs"],
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        anneal_strategy="cos",
    )
    scaler = GradScaler(enabled=device.type == "cuda")

    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience_count = 0
    best_state = None
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, cfg["epochs"] + 1):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for feats, labels in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                loss = criterion(model(feats), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for feats, labels in val_loader:
                feats, labels = feats.to(device), labels.to(device)
                logits = model(feats)
                val_loss += criterion(logits, labels).item()
                correct += (logits.argmax(1) == labels).sum().item()
                total += len(labels)
        val_loss /= len(val_loader)
        val_acc = correct / total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if epoch % 5 == 0 or epoch == 1:
            log.info(
                f"  Epoch {epoch:3d}/{cfg['epochs']} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.4f}"
            )

        # ── Early stopping ─────────────────────────────────────────────────
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_count = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_count += 1
            if patience_count >= cfg["patience"]:
                log.info(f"  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    log.info(
        f"[Model {model_idx+1}] Done — best val_loss={best_val_loss:.4f}, "
        f"val_acc={best_val_acc:.4f}"
    )
    return model, {
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "history": history,
    }


# ── ONNX export ────────────────────────────────────────────────────────────────


def export_onnx(
    model: StarResidualModel,
    out_path: Path,
    device: torch.device,
) -> None:
    model.eval()
    dummy = torch.zeros(1, INPUT_DIM, device=device)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["star_features"],
        output_names=["logits"],
        dynamic_axes={"star_features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    log.info(f"ONNX exported → {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


# ── Main training function ─────────────────────────────────────────────────────


def retrain_from_scratch(cfg: dict = TRAIN_CFG) -> dict:
    """
    Full training pipeline:
      1. Load data
      2. Train N ensemble members
      3. Export ONNX
      4. Generate checksums
      5. Log to MLflow
      6. Upload to HuggingFace Hub (if configured)

    Returns dict with all eval metrics.
    """
    t_start = time.time()
    device = get_device()

    settings.model_dir.mkdir(parents=True, exist_ok=True)
    settings.artifact_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────
    companion_table = load_companion_table(settings.artifact_dir)

    id_to_class_path = settings.artifact_dir / "id_to_class.json"
    if not id_to_class_path.exists():
        raise FileNotFoundError(
            f"id_to_class.json not found in {settings.artifact_dir}"
        )
    id_to_class = {
        int(k): v for k, v in json.loads(id_to_class_path.read_text()).items()
    }
    # id_to_class: {class_idx → hip_id}
    # class_to_idx needed by StarDataset: {hip_id → class_idx}
    class_to_idx = {hip_id: class_idx for class_idx, hip_id in id_to_class.items()}

    train_loader, val_loader = build_dataloaders(
        companion_table,
        class_to_idx,
        val_fraction=cfg["val_fraction"],
        batch_size=cfg["batch_size"],
    )

    # ── MLflow experiment ──────────────────────────────────────────────────
    mlflow.set_experiment("robust-star-recognition")

    with mlflow.start_run(run_name=f"ensemble_{N_MODELS}x") as run:
        mlflow.log_params(cfg)
        mlflow.log_param("n_train", len(train_loader.dataset))
        mlflow.log_param("n_val", len(val_loader.dataset))

        onnx_paths = []
        all_metrics = []

        # ── Train each ensemble member ─────────────────────────────────
        for i in range(cfg["n_models"]):
            model, metrics = train_one_model(train_loader, val_loader, device, i, cfg)
            all_metrics.append(metrics)

            # Export ONNX
            onnx_path = settings.model_dir / f"model_{i+1}.onnx"
            export_onnx(model, onnx_path, device)
            onnx_paths.append(onnx_path)

            mlflow.log_metrics(
                {
                    f"model_{i+1}_val_loss": metrics["best_val_loss"],
                    f"model_{i+1}_val_acc": metrics["best_val_acc"],
                }
            )

        # ── Generate checksums ─────────────────────────────────────────
        checksum_path = settings.model_dir / "checksums.json"
        ONNXEnsemble.build_checksum_file(onnx_paths, checksum_path)
        mlflow.log_artifact(str(checksum_path))

        # ── Fit drift reference ────────────────────────────────────────
        _fit_drift_reference(train_loader, device)

        # ── Summary metrics ────────────────────────────────────────────
        mean_val_acc = np.mean([m["best_val_acc"] for m in all_metrics])
        mean_val_loss = np.mean([m["best_val_loss"] for m in all_metrics])
        elapsed = time.time() - t_start

        mlflow.log_metrics(
            {
                "ensemble_mean_val_acc": mean_val_acc,
                "ensemble_mean_val_loss": mean_val_loss,
                "training_time_min": elapsed / 60,
            }
        )

        log.info(
            f"\n{'='*60}\n"
            f"Training complete in {elapsed/60:.1f} min\n"
            f"Ensemble mean val_acc:  {mean_val_acc:.4f}\n"
            f"Ensemble mean val_loss: {mean_val_loss:.4f}\n"
            f"MLflow run: {run.info.run_id}\n"
            f"{'='*60}"
        )

        result = {
            "run_id": run.info.run_id,
            "mean_val_acc": mean_val_acc,
            "mean_val_loss": mean_val_loss,
            "training_time_s": elapsed,
            "model_paths": [str(p) for p in onnx_paths],
        }

    # ── Upload to HuggingFace Hub ──────────────────────────────────────────
    if settings.hf_repo_id and settings.hf_token:
        _upload_to_hub()

    return result


def _fit_drift_reference(train_loader, device: torch.device) -> None:
    """Collect features from training set and fit the drift reference."""
    from celestial_navigator.monitoring.drift import FeatureDriftMonitor

    log.info("Fitting drift reference distribution...")
    all_feats = []
    for feats, _ in train_loader:
        all_feats.append(feats.numpy())
        if len(all_feats) * feats.shape[0] >= 10_000:
            break
    feats_np = np.concatenate(all_feats, axis=0)
    monitor = FeatureDriftMonitor()
    monitor.fit(feats_np)
    monitor.save(settings.drift_ref_path)
    log.info(f"Drift reference saved → {settings.drift_ref_path}")


def _upload_to_hub() -> None:
    """Upload artifacts folder to HuggingFace Hub."""
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=settings.hf_token)
        api.upload_folder(
            folder_path=str(settings.artifact_dir),
            repo_id=settings.hf_repo_id,
            repo_type="model",
        )
        log.info(f"Artifacts uploaded → {settings.hf_repo_id}")
    except Exception as e:
        log.error(f"HuggingFace upload failed: {e}")


if __name__ == "__main__":
    retrain_from_scratch()
