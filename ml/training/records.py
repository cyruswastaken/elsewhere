"""Experiment bookkeeping: one folder per run under experiments/.

experiments/<run>/
    config.yaml          everything needed to reproduce the run
    metrics_val.json     validation metrics (used for model selection)
    metrics_test.json    test metrics (only written for final, selected runs)
    history.json         per-epoch validation curve (trained heads only)
    checkpoints/         model weights (git-ignored)
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from ml.training.data import EXPERIMENTS_DIR, PROJECT_ROOT


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def run_dir(name: str) -> Path:
    d = EXPERIMENTS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_config(name: str, config: dict) -> Path:
    d = run_dir(name)
    config = dict(config)
    config["_environment"] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    # JSON round-trip turns numpy scalars / str subclasses (e.g. torch's version
    # object) into plain Python types that YAML can write.
    config = json.loads(json.dumps(config, default=str))
    (d / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return d


def save_metrics(name: str, split: str, metrics: dict) -> Path:
    path = run_dir(name) / f"metrics_{split}.json"
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def load_metrics(name: str, split: str) -> dict | None:
    path = EXPERIMENTS_DIR / name / f"metrics_{split}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_trained(name: str, device: str):
    """Rebuild a trained head and its geocells from experiments/<name>/."""
    import torch

    from ml.geo.geocells import Geocells
    from ml.models.heads import CellClassifier
    from ml.training.classifier import TrainConfig
    from ml.training.data import DEFAULT_SUBSET, geocell_dir

    d = run_dir(name)
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    cells = Geocells.load(geocell_dir(cfg["geocells"], cfg.get("subset", DEFAULT_SUBSET)))
    ckpt = torch.load(d / "checkpoints" / "model.pt", map_location=device)
    tc = TrainConfig(**cfg.get("train", {}))
    model = CellClassifier(ckpt["dim"], cells.num_classes, tc.hidden, tc.dropout).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return cfg, cells, model.eval()
