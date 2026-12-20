"""Run a frozen backbone over every image once and cache the embeddings.

    python scripts/extract_embeddings.py --backbone clip_vitb32
    python scripts/extract_embeddings.py --backbone resnet50 --splits val

Writes, per split, to data/processed/embeddings/<backbone>/:
    <split>.npy       float16 array (num_images, dim), rows in Parquet order
    <split>_ids.npy   int64 image ids, same order (used to verify alignment)
    meta.json         backbone, dims, throughput, unreadable images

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
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.osv5m import OSV5M_ROOT  # noqa: E402
from ml.features.backbones import load_backbone  # noqa: E402

SUBSET = PROJECT_ROOT / "data" / "processed" / "osv5m_subset"
OUT_ROOT = PROJECT_ROOT / "data" / "processed" / "embeddings"


class ImageFiles(Dataset):
    """Images listed in a Parquet split, transformed for a given backbone."""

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
    p.add_argument("--backbone", default="clip_vitb32", choices=["clip_vitb32", "resnet50"])
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = load_backbone(args.backbone, device)
    out_dir = OUT_ROOT / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"backbone": args.backbone, "dim": backbone.dim, "device": device,
                 "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None})

    for split in args.splits:
        df = pd.read_parquet(SUBSET / f"{split}.parquet", columns=["id", "path"])
        print(f"{split}: {len(df):,} images on {device}")
        start = time.perf_counter()
        feats, ok = extract(backbone, df["path"].tolist(), device, args.batch_size, args.workers)
        seconds = time.perf_counter() - start
        np.save(out_dir / f"{split}.npy", feats)
        np.save(out_dir / f"{split}_ids.npy", df["id"].to_numpy())
        meta[split] = {"images": len(df), "seconds": round(seconds, 1),
                       "images_per_second": round(len(df) / seconds, 1),
                       "unreadable_ids": df["id"][~ok].tolist()}
        print(f"  {feats.shape} in {seconds:.0f}s ({len(df) / seconds:.0f} img/s), unreadable: {(~ok).sum()}")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
