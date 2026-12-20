"""Run a frozen backbone over every downloaded image once and cache the embeddings.

    python scripts/extract_embeddings.py --backbone clip_vitb32            # all shards not yet cached
    python scripts/extract_embeddings.py --backbone clip_vitb32_top75      # bottom 25% cropped away
    python scripts/extract_embeddings.py --backbone resnet50 --shards train_02 train_03

Writes, per zip shard, to data/processed/embeddings/<backbone>/:
    <split>_<shard>.npy       float16 (num_images, dim), rows sorted by image id
    <split>_<shard>_ids.npy   int64 image ids, same order
    meta.json                 backbone, dims, throughput, unreadable images

Embeddings are cached per shard (not per train/val split), so any split of the
same images reuses them (see ml/training/data.py).

Why cache? Training heads on 512-d vectors takes seconds per epoch; running
the image model on every epoch would take minutes. The backbone is frozen, so
its outputs never change and computing them once is exact, not an approximation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.osv5m import OSV5M_ROOT, image_index  # noqa: E402
from ml.features.backbones import load_backbone  # noqa: E402
from ml.training.data import EMBED_DIR  # noqa: E402


class ImageFiles(Dataset):
    """Images given by relative path, transformed for a given backbone."""

    def __init__(self, paths: list[str], preprocess):
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        try:
            with Image.open(OSV5M_ROOT / self.paths[i]) as im:
                return self.preprocess(im.convert("RGB")), True
        except Exception:  # corrupt/unreadable file: keep row alignment, flag it
            return torch.zeros(3, 224, 224), False


@torch.no_grad()
def extract(backbone, paths, device, batch_size, workers) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ImageFiles(paths, backbone.preprocess), batch_size=batch_size,
                        num_workers=workers, pin_memory=(device == "cuda"))
    feats, ok = [], []
    for images, valid in tqdm(loader, unit="batch"):
        images = images.to(device, non_blocking=True)
        # Mixed precision: fp16 maths on the GPU, ~2x faster and half the memory.
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            f = backbone.encode(images)
        feats.append(f.float().cpu().numpy().astype(np.float16))
        ok.append(valid.numpy())
    return np.concatenate(feats), np.concatenate(ok)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="clip_vitb32")
    p.add_argument("--shards", nargs="*", default=None,
                   help="e.g. train_02 test_00; default: every downloaded shard not yet cached")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    images = {s: image_index(s) for s in ("train", "test")}
    available = sorted(f"{s}_{sh}" for s, df in images.items() for sh in df["shard"].unique())
    out_dir = EMBED_DIR / args.backbone
    wanted = args.shards or available
    todo = [k for k in wanted if args.overwrite or not (out_dir / f"{k}.npy").exists()]
    print(f"{args.backbone}: shards on disk {available}; to extract {todo}")
    if not todo:
        return 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = load_backbone(args.backbone, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"backbone": args.backbone, "dim": backbone.dim, "device": device,
                 "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None})

    for key in todo:
        split, shard = key.split("_")
        df = images[split]
        df = df[df["shard"] == shard].sort_values("id")
        print(f"{key}: {len(df):,} images on {device}")
        start = time.perf_counter()
        feats, ok = extract(backbone, df["path"].tolist(), device, args.batch_size, args.workers)
        seconds = time.perf_counter() - start
        np.save(out_dir / f"{key}.npy", feats)
        np.save(out_dir / f"{key}_ids.npy", df["id"].to_numpy())
        meta[key] = {"images": len(df), "seconds": round(seconds, 1),
                     "images_per_second": round(len(df) / seconds, 1),
                     "unreadable_ids": df["id"][~ok].tolist()}
        print(f"  {feats.shape} in {seconds:.0f}s ({len(df) / seconds:.0f} img/s), unreadable: {(~ok).sum()}")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
