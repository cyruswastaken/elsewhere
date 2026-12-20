"""From image embeddings to a full geolocation answer.

Wraps the selected Phase 3 model (D17): a geocell classifier head plus k-NN
refinement over the training images (the hybrid of ml/models/hybrid.py).

For every image it returns:

* the predicted point and its country / region / sub-region / city. The hybrid
  picks one training image, so these labels are that image's metadata, not a
  separate reverse-geocoding step.
* up to `n_candidates` alternative locations, at least `min_sep_km` apart, in
  the order of their hybrid score.
* calibrated confidences. Each one gets its own temperature, fitted on validation
  so that the reported probability matches how often that event happens
  (ml/evaluation/calibration.py). One shared temperature fitted on the cell labels
  made the country probability under-confident (Phase 4, E13). Validation contains
  only unseen photographers, so the calibration targets photos from new users.
    p_country  probability the predicted country is right, i.e. the summed
               probability of every geocell whose majority country matches
    p_750km    probability the photo lies within 750 km of the prediction
    p_cell     probability of the geocell containing the prediction (and of
               each candidate's cell)

Only embeddings come in here. Loading images and running the encoder is the
caller's job (Phase 5 adds that).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ml.geo.distance import EARTH_RADIUS_KM, latlon_to_xyz
from ml.models.retrieval import KNNGeolocator
from ml.training.data import DEFAULT_SUBSET, load_split_data, subset_dir
from ml.training.records import load_trained, run_dir

CONFIDENCE_RADIUS_KM = 750.0


@dataclass
class GeoPredictions:
    """Predictions for N images; candidate arrays are (N, n_candidates), padded with NaN / None."""
    lat: np.ndarray
    lon: np.ndarray
    country: np.ndarray
    region: np.ndarray
    sub_region: np.ndarray
    city: np.ndarray
    p_cell: np.ndarray
    p_country: np.ndarray
    p_750km: np.ndarray
    cand_lat: np.ndarray
    cand_lon: np.ndarray
    cand_country: np.ndarray
    cand_p_cell: np.ndarray
    neighbour: np.ndarray = field(repr=False)


class Geolocator:
    def __init__(self, head_run: str, k: int = 100, temperature: float = 0.05, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.head_run, self.k, self.temperature = head_run, k, temperature
        cfg, self.cells, self.model = load_trained(head_run, self.device)
        self.backbone = cfg["backbone"]
        subset = cfg.get("subset", DEFAULT_SUBSET)

        train = load_split_data(self.backbone, "train", subset)
        meta = pd.read_parquet(subset_dir(subset) / "train.parquet", columns=["id", "region", "sub-region", "city"])
        assert (meta["id"].to_numpy() == train.ids).all(), "train metadata and embeddings out of order"
        self.train_region = meta["region"].fillna("").astype(str).to_numpy(dtype=object)
        self.train_sub_region = meta["sub-region"].fillna("").astype(str).to_numpy(dtype=object)
        self.train_city = meta["city"].fillna("").astype(str).to_numpy(dtype=object)
        self.knn = KNNGeolocator(train.x, train.lat, train.lon, train.country, self.device)
        self.train_cells = self.cells.assign(train.lat, train.lon)

        cls = self.cells.classes
        self.centroids = torch.from_numpy(latlon_to_xyz(cls["lat"].to_numpy(), cls["lon"].to_numpy())).float().to(self.device)
        cell_country = self.cells.country(np.arange(self.cells.num_classes)).astype(str)
        self.countries, cell_country_idx = np.unique(cell_country, return_inverse=True)
        self.cell_country_idx = torch.from_numpy(cell_country_idx).long().to(self.device)
        self.country_index = {c: i for i, c in enumerate(self.countries)}

        cal = run_dir(head_run) / "calibration.json"
        self.temperatures = {"cell": 1.0, "country": 1.0, "750km": 1.0}
        if cal.exists():
            self.temperatures.update(json.loads(cal.read_text(encoding="utf-8"))["temperatures"])

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def logits(self, x: np.ndarray, batch: int = 4096) -> torch.Tensor:
        """Raw cell logits for all of x, kept on the CPU in float16 (N x C can be large)."""
        out = [self.model(torch.from_numpy(x[s:s + batch]).to(self.device)).half().cpu()
               for s in range(0, len(x), batch)]
        return torch.cat(out)

    def _event_probs(self, logits: torch.Tensor, pred_country_idx: torch.Tensor, pred_xyz: torch.Tensor,
                     t_country: float, t_750: float) -> tuple[torch.Tensor, torch.Tensor]:
        """P(predicted country is right) and P(within 750 km of the prediction) for one batch."""
        p = (logits / t_country).softmax(dim=1)
        by_country = torch.zeros(len(logits), len(self.countries), device=self.device)
        by_country.index_add_(1, self.cell_country_idx, p)
        rows = torch.arange(len(logits), device=self.device)
        known = pred_country_idx >= 0
        p_country = torch.where(known, by_country[rows, pred_country_idx.clamp(min=0)], torch.zeros_like(rows, dtype=p.dtype))
        near = (pred_xyz @ self.centroids.T) >= np.cos(CONFIDENCE_RADIUS_KM / EARTH_RADIUS_KM)
        p_750 = ((logits / t_750).softmax(dim=1) * near).sum(dim=1)
        return p_country, p_750

    def _pred_tensors(self, best: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        ci = torch.tensor([self.country_index.get(str(c), -1) for c in self.knn.country[best]], device=self.device)
        xyz = torch.from_numpy(latlon_to_xyz(self.knn.lat[best], self.knn.lon[best])).float().to(self.device)
        return ci, xyz

    def fit_calibration(self, x_val: np.ndarray, lat_val: np.ndarray, lon_val: np.ndarray,
                        country_val: np.ndarray, batch: int = 2048) -> dict:
        """Fit the three temperatures on validation images and save them next to the head.

        * cell:    minimises the NLL of the true geocell (standard temperature scaling)
        * country: minimises the binary log-loss of "predicted country is right"
        * 750km:   minimises the binary log-loss of "within 750 km"
        The predictions themselves do not depend on any temperature.
        """
        from ml.evaluation.calibration import expected_calibration_error, fit_temperature, nll_at_temperature
        from ml.geo.distance import haversine_km

        pred = self.predict(x_val, n_candidates=1)
        logits = self.logits(x_val).to(self.device)
        labels = torch.from_numpy(self.cells.assign(lat_val, lon_val)).long().to(self.device)
        t_cell, _ = fit_temperature(logits, labels)

        ci, xyz = self._pred_tensors(pred.neighbour)
        ok_country = torch.from_numpy((pred.country.astype(str) == np.asarray(country_val).astype(str))).float()
        ok_750 = torch.from_numpy(haversine_km(pred.lat, pred.lon, lat_val, lon_val) <= CONFIDENCE_RADIUS_KM).float()

        @torch.no_grad()
        def event_probs(t: float) -> tuple[np.ndarray, np.ndarray]:
            pc, p7 = [], []
            for s in range(0, len(logits), batch):
                a, b = self._event_probs(logits[s:s + batch].float(), ci[s:s + batch], xyz[s:s + batch], t, t)
                pc.append(a.cpu()); p7.append(b.cpu())
            return torch.cat(pc).numpy(), torch.cat(p7).numpy()

        def logloss(prob: np.ndarray, ok: torch.Tensor) -> float:
            prob = np.clip(prob, 1e-6, 1 - 1e-6)
            y = ok.numpy()
            return float(-(y * np.log(prob) + (1 - y) * np.log(1 - prob)).mean())

        grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 41))
        scores = {float(g): event_probs(float(g)) for g in grid}
        t_country = min(scores, key=lambda g: logloss(scores[g][0], ok_country))
        t_750 = min(scores, key=lambda g: logloss(scores[g][1], ok_750))
        info = {
            "temperatures": {"cell": t_cell, "country": t_country, "750km": t_750},
            "fitted_on": f"val ({len(x_val):,} images, photographers unseen in training)",
            "cell_nll": {"T=1": nll_at_temperature(logits, labels, 1.0), "fitted": nll_at_temperature(logits, labels, t_cell)},
            "country_ece": {"T=1": expected_calibration_error(scores[min(grid, key=lambda g: abs(g - 1))][0], ok_country.numpy()),
                            "fitted": expected_calibration_error(scores[t_country][0], ok_country.numpy())},
            "750km_ece": {"T=1": expected_calibration_error(scores[min(grid, key=lambda g: abs(g - 1))][1], ok_750.numpy()),
                          "fitted": expected_calibration_error(scores[t_750][1], ok_750.numpy())},
        }
        (run_dir(self.head_run) / "calibration.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        self.temperatures = dict(info["temperatures"])
        return info

    def _candidates(self, idx_sorted: np.ndarray, n: int, min_sep_km: float) -> list[list[int]]:
        """Walk each image's neighbours in score order, keeping ones far enough from those already kept."""
        min_cos = np.cos(min_sep_km / EARTH_RADIUS_KM)
        xyz = latlon_to_xyz(self.knn.lat[idx_sorted], self.knn.lon[idx_sorted])   # (B, k, 3)
        out = []
        for i in range(len(idx_sorted)):
            kept = [0]
            for j in range(1, idx_sorted.shape[1]):
                if len(kept) == n:
                    break
                if (xyz[i, kept] @ xyz[i, j]).max() < min_cos:
                    kept.append(j)
            out.append([idx_sorted[i, j] for j in kept])
        return out

    # ---------------------------------------------------------------- predict
    @torch.no_grad()
    def predict(self, x: np.ndarray, n_candidates: int = 5, min_sep_km: float = 100.0,
                batch: int = 2048) -> GeoPredictions:
        n = len(x)
        res = {key: [] for key in ("best", "p_cell", "p_country", "p_750km", "cand_p_cell")}
        cand = np.full((n, n_candidates), -1, dtype=np.int64)
        for s in range(0, n, batch):
            xb = x[s:s + batch]
            logits = self.model(torch.from_numpy(xb).to(self.device)).float()
            logp = logits.log_softmax(dim=1).cpu().numpy()

            # Hybrid choice (same rule as ml/models/hybrid.py, on uncalibrated log-probs).
            idx, sim = self.knn.search(xb, self.k)
            score = np.take_along_axis(logp, self.train_cells[idx], axis=1) + sim / self.temperature
            idx_sorted = np.take_along_axis(idx, np.argsort(-score, axis=1), axis=1)
            best = idx_sorted[:, 0]
            for i, c in enumerate(self._candidates(idx_sorted, n_candidates, min_sep_km)):
                cand[s + i, :len(c)] = c

            # Calibrated confidences.
            p_cell = (logits / self.temperatures["cell"]).softmax(dim=1)
            cb = cand[s:s + len(xb)]
            cc = torch.from_numpy(self.train_cells[np.where(cb >= 0, cb, 0)]).long().to(self.device)
            pc = p_cell.gather(1, cc).cpu().numpy()
            ci, xyz = self._pred_tensors(best)
            p_country, p_750 = self._event_probs(logits, ci, xyz, self.temperatures["country"], self.temperatures["750km"])
            res["best"].append(best)
            res["p_cell"].append(pc[:, 0])
            res["cand_p_cell"].append(np.where(cb >= 0, pc, np.nan))
            res["p_country"].append(p_country.cpu().numpy())
            res["p_750km"].append(p_750.cpu().numpy())

        best = np.concatenate(res["best"])
        valid = cand >= 0
        safe = np.where(valid, cand, 0)
        return GeoPredictions(
            lat=self.knn.lat[best], lon=self.knn.lon[best], country=self.knn.country[best],
            region=self.train_region[best], sub_region=self.train_sub_region[best], city=self.train_city[best],
            p_cell=np.concatenate(res["p_cell"]), p_country=np.concatenate(res["p_country"]),
            p_750km=np.concatenate(res["p_750km"]),
            cand_lat=np.where(valid, self.knn.lat[safe], np.nan), cand_lon=np.where(valid, self.knn.lon[safe], np.nan),
            cand_country=np.where(valid, self.knn.country[safe], None),
            cand_p_cell=np.concatenate(res["cand_p_cell"]), neighbour=best,
        )
