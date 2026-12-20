"""Geographic evaluation metrics.

The primary metric is the great-circle error in km between the predicted and
true location. Because errors are heavy-tailed (a wrong continent costs
thousands of km), we report the median alongside the mean and the share of
predictions within fixed distance thresholds:

    1 km    street      25 km   city      200/250 km  region
    750 km  country     2500 km continent

GeoScore is the GeoGuessr-style score used by the OSV-5M paper:
    5000 * exp(-d / 1492.7)  (5000 = perfect, ~0 for the other side of the world)
so our numbers can be compared with the paper's.
"""

from __future__ import annotations

import numpy as np

from ml.geo.distance import haversine_km

THRESHOLDS_KM = (1, 25, 100, 250, 750, 2500)


def geoscore(dist_km) -> np.ndarray:
    return 5000.0 * np.exp(-np.asarray(dist_km, dtype=np.float64) / 1492.7)


def geo_metrics(
    pred_lat,
    pred_lon,
    true_lat,
    true_lon,
    pred_country=None,
    true_country=None,
    thresholds_km: tuple[float, ...] = THRESHOLDS_KM,
) -> dict[str, float]:
    """Compute all distance-based metrics for a batch of predictions.

    Returns a flat dict of plain floats (JSON-serialisable), e.g.
    {"n": 10000, "mean_km": ..., "median_km": ..., "acc@25km": ..., "geoscore": ...,
     "country_acc": ...}
    Accuracies are fractions in [0, 1].
    """
    d = haversine_km(pred_lat, pred_lon, true_lat, true_lon)
    out: dict[str, float] = {
        "n": int(d.size),
        "mean_km": float(d.mean()),
        "median_km": float(np.median(d)),
    }
    for t in thresholds_km:
        out[f"acc@{t:g}km"] = float((d <= t).mean())
    out["geoscore"] = float(geoscore(d).mean())
    if pred_country is not None and true_country is not None:
        pc, tc = np.asarray(pred_country, dtype=object), np.asarray(true_country, dtype=object)
        out["country_acc"] = float((pc == tc).mean())
    return out
