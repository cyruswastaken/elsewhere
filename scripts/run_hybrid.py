"""Evaluate the classify-then-retrieve hybrid (Approach D).

    python scripts/run_hybrid.py --head clip_q100_10_mlp_geo40 --k 50 --temperature 0.05
    python scripts/run_hybrid.py ... --split test      # final evaluation only

--head names a trained run in experiments/ (from scripts/train_head.py).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluation.metrics import geo_metrics  # noqa: E402
from ml.models.hybrid import hybrid_predict  # noqa: E402
from ml.models.retrieval import KNNGeolocator  # noqa: E402
from ml.training.data import DEFAULT_SUBSET, load_split_data  # noqa: E402
from ml.training.records import save_config, save_metrics  # noqa: E402
from scripts.train_head import load_trained  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--head", required=True)
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--split", default="val", choices=["val", "test"])
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg, cells, model = load_trained(args.head, device)
    subset = cfg.get("subset", DEFAULT_SUBSET)
    train = load_split_data(cfg["backbone"], "train", subset)
    query = load_split_data(cfg["backbone"], args.split, subset)
    knn = KNNGeolocator(train.x, train.lat, train.lon, train.country, device)
    train_cells = cells.assign(train.lat, train.lon)

    t0 = time.perf_counter()
    res = hybrid_predict(model, knn, train_cells, query.x, device, k=args.k, temperature=args.temperature)
    seconds = time.perf_counter() - t0

    name = f"hybrid_{args.head}_k{args.k}_t{args.temperature:g}"
    m = geo_metrics(res.lat, res.lon, query.lat, query.lon, res.country, query.country)
    m["ms_per_image"] = 1000 * seconds / len(query)
    save_config(name, {"approach": "hybrid classify-then-retrieve", **vars(args), "backbone": cfg["backbone"],
                       "geocells": cfg["geocells"], "subset": subset})
    save_metrics(name, args.split, m)
    print(f"{name} [{args.split}] median {m['median_km']:.0f} km | mean {m['mean_km']:.0f} km | "
          f"country {m['country_acc']:.3f} | @25km {m['acc@25km']:.3f} | @750km {m['acc@750km']:.3f} | "
          f"geoscore {m['geoscore']:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
