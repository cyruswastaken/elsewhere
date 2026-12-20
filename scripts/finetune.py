"""Fine-tune CLIP's last transformer block + geocell head on images (Phase 3).

    python scripts/finetune.py --config configs/v2_ft_clip_top75.yaml
    python scripts/finetune.py --config ... --smoke       # 2k images, 1 epoch: checks memory/speed

Config keys:
    name, subset, geocells
    init_head   run name of a cached-feature head (scripts/train_head.py) to warm-start from
    finetune:   fields of ml.training.finetune.FinetuneConfig

Saves experiments/<name>/: config.yaml, metrics_val.json, history.json,
checkpoints/visual.pt (fp16 encoder) and checkpoints/model.pt (head, same format
as train_head.py so run_hybrid.py works). The fine-tuned encoder can then be
used as backbone "ft_<name>" in scripts/extract_embeddings.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.geo.geocells import Geocells  # noqa: E402
from ml.training.data import geocell_dir, subset_dir  # noqa: E402
from ml.training.finetune import FinetuneConfig, GeoCLIP, finetune  # noqa: E402
from ml.training.records import run_dir, save_config, save_metrics  # noqa: E402
from scripts.train_head import load_trained  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ft = FinetuneConfig(**cfg.get("finetune", {}))
    name = cfg["name"] + ("_smoke" if args.smoke else "")
    if args.smoke:
        ft.max_train_images, ft.epochs = 2000, 1
    device = "cuda" if torch.cuda.is_available() else "cpu"

    import open_clip

    clip, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    head_cfg, cells, head = load_trained(cfg["init_head"], device)
    if head_cfg["geocells"] != cfg["geocells"] or head_cfg.get("subset") != cfg["subset"]:
        raise ValueError("init_head must use the same subset and geocells as the fine-tuning run")
    model = GeoCLIP(clip.visual, head).to(device)

    sub = subset_dir(cfg["subset"])
    cols = ["id", "path", "latitude", "longitude", "country"]
    train_df = pd.read_parquet(sub / "train.parquet", columns=cols)
    val_df = pd.read_parquet(sub / "val.parquet", columns=cols)
    if args.smoke:
        val_df = val_df.sample(n=2000, random_state=0)

    # backbone "ft_<name>" = this run's encoder (ml/features/backbones.py), so
    # train_head.load_trained / evaluate_test.py find the matching embeddings.
    save_config(name, cfg | {"finetune": ft.__dict__, "backbone": f"ft_{name}",
                             # head architecture, so load_trained() can rebuild the head
                             "train": head_cfg["train"]})
    log_path = run_dir(name) / "train.log"
    log_file = open(log_path, "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"{name}: {len(train_df):,} train / {len(val_df):,} val images, {cells.num_classes} cells")
    writer = SummaryWriter(PROJECT_ROOT / "runs" / name)
    model, best, history = finetune(model, cells, train_df, val_df, ft, device, writer, log)
    writer.close()
    if device == "cuda":
        best["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1024**3
    best["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"best epoch {best['epoch']}: val median {best['median_km']:.0f} km, country {best['country_acc']:.3f}; "
        f"peak VRAM {best.get('peak_vram_gb', 0):.2f} GB, trainable parameters {best['trainable_params']:,}")

    ckpt = run_dir(name) / "checkpoints"
    ckpt.mkdir(exist_ok=True)
    torch.save({k: v.half() for k, v in model.visual.state_dict().items()}, ckpt / "visual.pt")
    torch.save({"state_dict": model.head.state_dict(), "dim": 512}, ckpt / "model.pt")
    save_metrics(name, "val", best)
    (run_dir(name) / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
