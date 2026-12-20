"""Trivial baselines that use no image information at all.

Every real model must beat these, otherwise it has learned nothing from pixels.

  floor_top_cell   always predict the centroid of the most populated geocell
                   (and its country). "Guess the most common place."
  floor_medoid     always predict the training image that minimises the total
                   great-circle distance to all others (the geographic median).
                   This is the single fixed guess with the lowest mean error.

    python scripts/run_floors.py --split val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluation.metrics import geo_metrics  # noqa: E402
from ml.geo.distance import haversine_km  # noqa: E402
from ml.geo.geocells import Geocells  # noqa: E402
from ml.training.data import DEFAULT_SUBSET, geocell_dir, load_split_data  # noqa: E402
from ml.training.records import save_config, save_metrics  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--geocells", default="q250_20")
    p.add_argument("--subset", default=DEFAULT_SUBSET)
    p.add_argument("--prefix", default="")
    args = p.parse_args()

    train = load_split_data("clip_vitb32", "train", args.subset)  # only coordinates are used
    target = load_split_data("clip_vitb32", args.split, args.subset)
    n = len(target)

    cells = Geocells.load(geocell_dir(args.geocells, args.subset))
    top = cells.classes.sort_values("count", ascending=False).iloc[0]
    m = geo_metrics(np.full(n, top["lat"]), np.full(n, top["lon"]), target.lat, target.lon,
                    np.full(n, top["country"], dtype=object), target.country)
    save_config(f"{args.prefix}floor_top_cell", {"method": "always predict most populated geocell", "geocells": args.geocells,
                                   "prediction": {"lat": float(top["lat"]), "lon": float(top["lon"]),
                                                  "country": top["country"]}})
    save_metrics(f"{args.prefix}floor_top_cell", args.split, m)
    print(f"floor_top_cell ({top['country']} {top['lat']:.2f},{top['lon']:.2f}): "
          f"median {m['median_km']:.0f} km, country acc {m['country_acc']:.3f}")

    # Geographic medoid, estimated on a 3,000-image sample of train (exact search is O(N^2)).
    rng = np.random.default_rng(0)
    s = rng.choice(len(train), 3000, replace=False)
    d = haversine_km(train.lat[s][:, None], train.lon[s][:, None], train.lat[s][None, :], train.lon[s][None, :])
    j = s[d.sum(axis=1).argmin()]
    m = geo_metrics(np.full(n, train.lat[j]), np.full(n, train.lon[j]), target.lat, target.lon,
                    np.full(n, train.country[j], dtype=object), target.country)
    save_config(f"{args.prefix}floor_medoid", {"method": "always predict geographic medoid of train (3k sample)",
                                 "prediction": {"lat": float(train.lat[j]), "lon": float(train.lon[j]),
                                                "country": train.country[j]}})
    save_metrics(f"{args.prefix}floor_medoid", args.split, m)
    print(f"floor_medoid ({train.country[j]} {train.lat[j]:.2f},{train.lon[j]:.2f}): "
          f"median {m['median_km']:.0f} km, mean {m['mean_km']:.0f} km, country acc {m['country_acc']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
