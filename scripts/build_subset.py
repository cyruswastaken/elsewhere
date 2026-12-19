"""Build the processed development subset: train / val / test Parquet files.

Reads the images downloaded by scripts/download_subset.py, joins them with their
metadata, makes a sequence-grouped train/validation split, and writes:

    data/processed/osv5m_subset/train.parquet
    data/processed/osv5m_subset/val.parquet
    data/processed/osv5m_subset/test.parquet
    data/processed/osv5m_subset/manifest.json   (seed, counts, checks)

Every later step (geocells, embeddings, training, evaluation) reads these files,
so the split is made once and is identical for every experiment.

Usage (project root, venv active):
    python scripts/build_subset.py
    python scripts/build_subset.py --val-fraction 0.1 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.osv5m import load_split  # noqa: E402
from ml.datasets.splits import group_split  # noqa: E402

DEFAULT_OUT = PROJECT_ROOT / "data" / "processed" / "osv5m_subset"


def summarise(df) -> dict:
    return {
        "images": int(len(df)),
        "sequences": int(df["sequence"].nunique()),
        "creators": int(df["creator_id"].nunique()),
        "countries": int(df["country"].nunique()),
        "shards": sorted(df["shard"].unique().tolist()),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-fraction", type=float, default=0.1, help="Share of train images for validation")
    p.add_argument("--seed", type=int, default=42, help="Random seed for the split")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    start = time.perf_counter()
    print("Loading train and test images + metadata ...")
    full_train = load_split("train")
    test = load_split("test")

    train, val = group_split(full_train, group_col="sequence", val_fraction=args.val_fraction, seed=args.seed)

    # --- Leakage checks: these must all be zero ------------------------------
    checks = {
        "shared_ids_train_val": len(set(train["id"]) & set(val["id"])),
        "shared_ids_train_test": len(set(train["id"]) & set(test["id"])),
        "shared_sequences_train_val": len(set(train["sequence"]) & set(val["sequence"])),
        "shared_sequences_train_test": len(set(train["sequence"]) & set(test["sequence"])),
        "shared_sequences_val_test": len(set(val["sequence"]) & set(test["sequence"])),
    }
    failed = {k: v for k, v in checks.items() if v}
    if failed:
        print(f"ERROR: leakage checks failed: {failed}")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df.to_parquet(args.out_dir / f"{name}.parquet", index=False)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "osv5m/osv5m (Hugging Face), CC-BY-SA 4.0",
        "split": {"method": "group_split by sequence", "val_fraction": args.val_fraction, "seed": args.seed},
        "train": summarise(train),
        "val": summarise(val),
        "test": summarise(test),
        "countries_in_val_not_in_train": sorted(set(val["country"]) - set(train["country"])),
        "leakage_checks": checks,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {args.out_dir.relative_to(PROJECT_ROOT).as_posix()}/ in {time.perf_counter() - start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
