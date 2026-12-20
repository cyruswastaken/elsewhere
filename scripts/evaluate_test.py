"""Final evaluation of a selected model on the test set, with a photographer breakdown.

    python scripts/evaluate_test.py --head v2_clip_q300_30_mlp_geo40
    python scripts/evaluate_test.py --head v2_clip_q100_10_mlp_geo40 --hybrid-k 100
    python scripts/evaluate_test.py --head v2_ft_clip_q300_30 --hybrid-k 100

Besides the usual metrics it reports them separately for test images whose
photographer (creator_id) also appears in the run's TRAINING split ("seen") and
those whose photographer does not ("unseen"). The unseen group is the honest
estimate for photos uploaded by new users (Phase 2 finding D13).

Writes experiments/<name>/metrics_test.json (and _test_seen / _test_unseen).
Only run this for models already chosen on validation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluation.metrics import geo_metrics  # noqa: E402
from ml.models.hybrid import hybrid_predict  # noqa: E402
from ml.models.retrieval import KNNGeolocator  # noqa: E402
from ml.training.classifier import predict_cells  # noqa: E402
from ml.training.data import DEFAULT_SUBSET, load_split_data  # noqa: E402
from ml.training.records import save_config, save_metrics  # noqa: E402
from scripts.train_head import load_trained  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--head", required=True, help="trained run in experiments/")
    p.add_argument("--hybrid-k", type=int, default=0, help="0 = classifier only; >0 = hybrid with k neighbours")
    p.add_argument("--temperature", type=float, default=0.05)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg, cells, model = load_trained(args.head, device)
    subset = cfg.get("subset", DEFAULT_SUBSET)
    backbone = cfg["backbone"]
    train = load_split_data(backbone, "train", subset)
    test = load_split_data(backbone, "test", subset)

    if args.hybrid_k > 0:
        knn = KNNGeolocator(train.x, train.lat, train.lon, train.country, device)
        res = hybrid_predict(model, knn, cells.assign(train.lat, train.lon), test.x, device,
                             k=args.hybrid_k, temperature=args.temperature)
        plat, plon, pcountry = res.lat, res.lon, res.country
        name = f"hybrid_{args.head}_k{args.hybrid_k}_t{args.temperature:g}"
        save_config(name, {"approach": "hybrid classify-then-retrieve", "head": args.head, "k": args.hybrid_k,
                           "temperature": args.temperature, "backbone": backbone, "subset": subset,
                           "geocells": cfg["geocells"]})
    else:
        top, _ = predict_cells(model, test.x, device, top_k=1)
        plat, plon = cells.centroid(top[:, 0])
        pcountry = cells.country(top[:, 0])
        name = args.head

    seen = np.isin(test.creator, np.unique(train.creator))
    results = {}
    for label, mask in [("test", np.ones(len(test), bool)), ("test_seen", seen), ("test_unseen", ~seen)]:
        m = geo_metrics(plat[mask], plon[mask], test.lat[mask], test.lon[mask], pcountry[mask], test.country[mask])
        m["share_of_test"] = float(mask.mean())
        save_metrics(name, label, m)
        results[label] = m
        print(f"{name} [{label}] n={m['n']:,} ({m['share_of_test']:.1%}) median {m['median_km']:.0f} km | "
              f"mean {m['mean_km']:.0f} km | country {m['country_acc']:.3f} | @25km {m['acc@25km']:.3f} | "
              f"@750km {m['acc@750km']:.3f} | geoscore {m['geoscore']:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
