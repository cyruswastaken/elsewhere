"""Save per-image predictions of the selected model for analysis (Phase 4).

    python scripts/predict_split.py --head v2_ftfeat_q100_10_mlp_geo40 --fit-calibration

--fit-calibration fits the confidence temperature on the validation split and
saves it to experiments/<head>/calibration.json (validation only, never test).

Writes experiments/hybrid_<head>_k<k>_t<T>/predictions_<split>.parquet (git-ignored,
regenerate with this script) and prints a summary with region / city accuracy and
best-of-candidates accuracy, which the earlier scripts did not report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.geo.continents import climate_group, continent_of  # noqa: E402
from ml.geo.distance import haversine_km, nearest_distance_km  # noqa: E402
from ml.inference.geolocator import Geolocator  # noqa: E402
from ml.training.data import load_split_data, subset_dir  # noqa: E402
from ml.training.records import run_dir  # noqa: E402


def same(a, b) -> np.ndarray:
    a = pd.Series(a).fillna("").astype(str).to_numpy()
    b = pd.Series(b).fillna("").astype(str).to_numpy()
    return (a == b) & (a != "")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--head", required=True)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--fit-calibration", action="store_true")
    args = p.parse_args()

    geo = Geolocator(args.head, args.k, args.temperature)
    import yaml  # noqa: PLC0415

    subset = yaml.safe_load((run_dir(args.head) / "config.yaml").read_text(encoding="utf-8"))["subset"]
    train_meta = pd.read_parquet(subset_dir(subset) / "train.parquet",
                                 columns=["latitude", "longitude", "creator_id"])
    train_creators = set(train_meta["creator_id"].fillna("?").astype(str))

    if args.fit_calibration:
        val = load_split_data(geo.backbone, "val", subset)
        info = geo.fit_calibration(val.x, val.lat, val.lon, val.country)
        t = info["temperatures"]
        print(f"calibration on val: T cell {t['cell']:.3f}, country {t['country']:.3f}, 750km {t['750km']:.3f} | "
              f"country ECE {info['country_ece']['T=1']:.3f} -> {info['country_ece']['fitted']:.3f} | "
              f"750km ECE {info['750km_ece']['T=1']:.3f} -> {info['750km_ece']['fitted']:.3f}")

    out_dir = run_dir(f"hybrid_{args.head}_k{args.k}_t{args.temperature:g}")
    for split in args.splits:
        data = load_split_data(geo.backbone, split, subset)
        meta = pd.read_parquet(subset_dir(subset) / f"{split}.parquet",
                               columns=["id", "region", "sub-region", "city", "climate"])
        assert (meta["id"].to_numpy() == data.ids).all()
        pr = geo.predict(data.x)

        df = pd.DataFrame({
            "id": data.ids, "lat": data.lat, "lon": data.lon, "country": data.country,
            "region": meta["region"].to_numpy(), "sub_region": meta["sub-region"].to_numpy(),
            "city": meta["city"].to_numpy(), "continent": continent_of(data.country),
            "climate": climate_group(meta["climate"].to_numpy()),
            "creator_seen": np.isin(data.creator, list(train_creators)),
            "pred_lat": pr.lat, "pred_lon": pr.lon, "pred_country": pr.country, "pred_region": pr.region,
            "pred_sub_region": pr.sub_region, "pred_city": pr.city,
            "pred_continent": continent_of(pr.country),
            "p_cell": pr.p_cell, "p_country": pr.p_country, "p_750km": pr.p_750km,
        })
        df["error_km"] = haversine_km(df.pred_lat, df.pred_lon, df.lat, df.lon)
        cand_err = haversine_km(pr.cand_lat, pr.cand_lon, data.lat[:, None], data.lon[:, None])
        df["best_candidate_error_km"] = np.nanmin(cand_err, axis=1)
        df["n_candidates"] = np.isfinite(pr.cand_lat).sum(axis=1)
        for j in range(pr.cand_lat.shape[1]):
            df[f"cand{j + 1}_lat"], df[f"cand{j + 1}_lon"] = pr.cand_lat[:, j], pr.cand_lon[:, j]
            df[f"cand{j + 1}_country"], df[f"cand{j + 1}_p_cell"] = pr.cand_country[:, j], pr.cand_p_cell[:, j]
        df["nearest_train_km"] = nearest_distance_km(df.lat, df.lon, train_meta["latitude"].to_numpy(),
                                                     train_meta["longitude"].to_numpy(), geo.device)
        df["country_ok"] = same(df.country, df.pred_country)
        df["region_ok"] = same(df.region, df.pred_region) & df.country_ok
        df["city_ok"] = same(df.city, df.pred_city) & df.region_ok
        path = out_dir / f"predictions_{split}.parquet"
        df.to_parquet(path, index=False)

        e, b = df.error_km, df.best_candidate_error_km
        print(f"[{split}] n={len(df):,} median {e.median():.0f} km | country {df.country_ok.mean():.3f} | "
              f"region {df.region_ok.mean():.3f} | city {df.city_ok.mean():.3f} | "
              f"@25km {(e <= 25).mean():.3f} | best of {pr.cand_lat.shape[1]}: median {b.median():.0f} km, "
              f"@25km {(b <= 25).mean():.3f}, @750km {(b <= 750).mean():.3f} (top-1 {(e <= 750).mean():.3f}) "
              f"| mean candidates {df.n_candidates.mean():.2f} -> {path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
