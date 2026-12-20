"""Evaluate k-NN retrieval (Approach C) on cached embeddings.

    python scripts/run_knn.py --backbone clip_vitb32 --k 1
    python scripts/run_knn.py --backbone clip_vitb32 --k 20 --method vote --radius-km 100
    python scripts/run_knn.py ... --split test        # final evaluation only

The training split is the reference database; queries come from val or test.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluation.metrics import geo_metrics  # noqa: E402
from ml.models.retrieval import KNNGeolocator  # noqa: E402
from ml.training.data import DEFAULT_SUBSET, load_split_data  # noqa: E402
from ml.training.records import save_config, save_metrics  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="clip_vitb32")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--method", default="nn", choices=["nn", "vote"])
    p.add_argument("--radius-km", type=float, default=100.0)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--subset", default=DEFAULT_SUBSET)
    p.add_argument("--prefix", default="", help="run-name prefix, e.g. v2_")
    args = p.parse_args()

    name = f"{args.prefix}knn_{args.backbone}_k{args.k}_{args.method}"
    if args.method == "vote":
        name += f"_r{args.radius_km:g}_t{args.temperature:g}"

    train = load_split_data(args.backbone, "train", args.subset)
    query = load_split_data(args.backbone, args.split, args.subset)
    knn = KNNGeolocator(train.x, train.lat, train.lon, train.country)

    t0 = time.perf_counter()
    res = knn.predict(query.x, k=args.k, method=args.method, radius_km=args.radius_km, temperature=args.temperature)
    seconds = time.perf_counter() - t0

    m = geo_metrics(res.lat, res.lon, query.lat, query.lon, res.country, query.country)
    m["search_ms_per_image"] = 1000 * seconds / len(query)
    save_config(name, {"approach": "retrieval", **vars(args), "database": "train split"})
    save_metrics(name, args.split, m)
    print(f"{name} [{args.split}] median {m['median_km']:.0f} km | mean {m['mean_km']:.0f} km | "
          f"country {m['country_acc']:.3f} | @25km {m['acc@25km']:.3f} | @750km {m['acc@750km']:.3f} | "
          f"geoscore {m['geoscore']:.0f} | {m['search_ms_per_image']:.3f} ms/img")
    return 0


if __name__ == "__main__":
    sys.exit(main())
