"""Fit quadtree geocells on the TRAIN split and save them.

    python scripts/build_geocells.py --max-per-cell 250 --min-per-cell 20

Writes data/processed/geocells/<subset>/q<max>_<min>/ with classes.parquet,
leaves.parquet, config.json and stats.json. stats.json includes the "oracle"
error: the error we would get on val/test if the classifier always picked the
correct cell. No classifier using these cells can beat that floor, which is
the price of discretising the world.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.geo.geocells import Geocells, QuadtreeConfig, oracle_error_km  # noqa: E402

from ml.training.data import DEFAULT_SUBSET, geocell_dir, subset_dir  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max-per-cell", type=int, default=250)
    p.add_argument("--min-per-cell", type=int, default=20)
    p.add_argument("--max-depth", type=int, default=14)
    p.add_argument("--subset", default=DEFAULT_SUBSET)
    args = p.parse_args()

    config = QuadtreeConfig(args.max_per_cell, args.min_per_cell, args.max_depth)
    SUBSET = subset_dir(args.subset)
    train = pd.read_parquet(SUBSET / "train.parquet")
    cells = Geocells.fit(train["latitude"], train["longitude"], train["country"], config)

    out_dir = geocell_dir(f"q{args.max_per_cell}_{args.min_per_cell}", args.subset)
    cells.save(out_dir)

    stats = {"config": config.__dict__, "num_classes": cells.num_classes,
             "images_per_class": cells.classes["count"].describe().round(1).to_dict()}
    for split in ("train", "val", "test"):
        df = train if split == "train" else pd.read_parquet(SUBSET / f"{split}.parquet")
        err = oracle_error_km(cells, df["latitude"], df["longitude"])
        stats[f"oracle_{split}"] = {"median_km": round(float(np.median(err)), 1),
                                    "mean_km": round(float(err.mean()), 1),
                                    "acc@25km": round(float((err <= 25).mean()), 4)}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"saved to {out_dir.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
