"""Train a geocell classifier head on cached embeddings (Approach B).

    python scripts/train_head.py --config configs/clip_q250_linear.yaml
    python scripts/train_head.py --config ... --eval-test     # final runs only

Config keys: name, backbone, geocells, and a `train:` block matching
ml.training.classifier.TrainConfig. Results go to experiments/<name>/,
TensorBoard logs to runs/<name>/ (view with: tensorboard --logdir runs).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.geo.geocells import Geocells  # noqa: E402
from ml.models.heads import CellClassifier  # noqa: E402
from ml.training.classifier import TrainConfig, evaluate_classifier, train_classifier  # noqa: E402
from ml.training.data import DEFAULT_SUBSET, geocell_dir, load_split_data  # noqa: E402
from ml.training.records import run_dir, save_config, save_metrics  # noqa: E402


def load_trained(name: str, device: str):
    """Rebuild a trained head and its geocells from experiments/<name>/."""
    d = run_dir(name)
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    cells = Geocells.load(geocell_dir(cfg["geocells"], cfg.get("subset", DEFAULT_SUBSET)))
    ckpt = torch.load(d / "checkpoints" / "model.pt", map_location=device)
    tc = TrainConfig(**cfg.get("train", {}))
    model = CellClassifier(ckpt["dim"], cells.num_classes, tc.hidden, tc.dropout).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return cfg, cells, model.eval()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--eval-test", action="store_true", help="also evaluate the selected model on test")
    p.add_argument("--skip-train", action="store_true", help="reuse the saved checkpoint")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    name = cfg["name"]
    subset = cfg.get("subset", DEFAULT_SUBSET)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.skip_train:
        tc = TrainConfig(**cfg.get("train", {}))
        cells = Geocells.load(geocell_dir(cfg["geocells"], subset))
        train = load_split_data(cfg["backbone"], "train", subset)
        val = load_split_data(cfg["backbone"], "val", subset)
        save_config(name, cfg)
        writer = SummaryWriter(PROJECT_ROOT / "runs" / name)
        t0 = time.perf_counter()
        model, best, history = train_classifier(cells, train, val, tc, writer, device)
        writer.close()
        best["train_seconds"] = time.perf_counter() - t0
        best["num_classes"] = cells.num_classes

        # Head latency per image (batch of 1, GPU warm): the backbone cost is separate.
        x1 = torch.from_numpy(val.x[:1]).to(device)
        with torch.no_grad():
            for _ in range(10):
                model(x1)
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(200):
                model(x1)
            if device == "cuda":
                torch.cuda.synchronize()
        best["head_ms_per_image"] = (time.perf_counter() - t) / 200 * 1000

        ckpt_dir = run_dir(name) / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "dim": train.x.shape[1]}, ckpt_dir / "model.pt")
        save_metrics(name, "val", best)
        (run_dir(name) / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"{name} [val] best epoch {best['epoch']}: median {best['median_km']:.0f} km | "
              f"mean {best['mean_km']:.0f} km | country {best['country_acc']:.3f} | "
              f"@25km {best['acc@25km']:.3f} | @750km {best['acc@750km']:.3f} | geoscore {best['geoscore']:.0f} "
              f"| {best['train_seconds']:.0f}s")

    if args.eval_test:
        _, cells, model = load_trained(name, device)
        test = load_split_data(cfg["backbone"], "test", subset)
        m = evaluate_classifier(model, cells, test, device)
        save_metrics(name, "test", m)
        print(f"{name} [TEST] median {m['median_km']:.0f} km | mean {m['mean_km']:.0f} km | "
              f"country {m['country_acc']:.3f} | @25km {m['acc@25km']:.3f} | @750km {m['acc@750km']:.3f} | "
              f"geoscore {m['geoscore']:.0f}")
    return 0


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    sys.exit(main())
