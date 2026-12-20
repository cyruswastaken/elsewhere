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
    python scripts/build_subset.py --name osv5m_subset_v2 --group-col creator_id   # Phase 3

--group-col decides what may never be shared between train and val:
    sequence    (Phase 1/2)  no capture sequence in both
    creator_id  (Phase 3)    no photographer in both, so validation measures
                             performance on photos by people the model never saw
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
from ml.training.data import subset_dir  # noqa: E402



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
    p.add_argument("--name", default="osv5m_subset", help="output folder under data/processed/")
    p.add_argument("--group-col", default="sequence", choices=["sequence", "creator_id"])
    p.add_argument("--max-group-fraction", type=float, default=None,
                   help="groups bigger than this share of train stay in train (e.g. 0.005)")
    p.add_argument("--train-shards", nargs="*", default=None, help="limit to these train shards, e.g. 00 01")
    args = p.parse_args()

    start = time.perf_counter()
    print("Loading train and test images + metadata ...")
    full_train = load_split("train")
    if args.train_shards:
        full_train = full_train[full_train["shard"].isin(args.train_shards)].reset_index(drop=True)
    full_train["creator_id"] = full_train["creator_id"].fillna("unknown")
    test = load_split("test")

    train, val = group_split(full_train, group_col=args.group_col, val_fraction=args.val_fraction, seed=args.seed,
                              greedy=args.max_group_fraction is not None,
                              max_group_fraction=args.max_group_fraction)

    # --- Leakage checks: these must all be zero ------------------------------
    checks = {
        "shared_ids_train_val": len(set(train["id"]) & set(val["id"])),
        "shared_ids_train_test": len(set(train["id"]) & set(test["id"])),
        "shared_sequences_train_val": len(set(train["sequence"]) & set(val["sequence"])),
        "shared_sequences_train_test": len(set(train["sequence"]) & set(test["sequence"])),
        "shared_sequences_val_test": len(set(val["sequence"]) & set(test["sequence"])),
        "shared_creators_train_val": len(set(train["creator_id"]) & set(val["creator_id"])),
    }
    # Creators may only overlap when we did not group by creator.
    must_be_zero = {k: v for k, v in checks.items() if args.group_col == "creator_id" or "creators" not in k}
    failed = {k: v for k, v in must_be_zero.items() if v}
    if failed:
        print(f"ERROR: leakage checks failed: {failed}")
        return 1

    out_dir = subset_dir(args.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df.to_parquet(out_dir / f"{name}.parquet", index=False)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "osv5m/osv5m (Hugging Face), CC-BY-SA 4.0",
        "split": {"method": f"group_split by {args.group_col}", "val_fraction": args.val_fraction, "seed": args.seed,
                  "max_group_fraction": args.max_group_fraction},
        "train": summarise(train),
        "val": summarise(val),
        "test": summarise(test),
        "countries_in_val_not_in_train": sorted(set(val["country"]) - set(train["country"])),
        "leakage_checks": checks,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {out_dir.relative_to(PROJECT_ROOT).as_posix()}/ in {time.perf_counter() - start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
