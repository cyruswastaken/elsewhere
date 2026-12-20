"""Approach C: geolocation by image retrieval (k-nearest neighbours).

Find the training images whose embeddings are most similar to the query and
reuse their known coordinates. No training is needed: the "model" is the
database of training embeddings plus their GPS tags.

Prediction rules
----------------
nn    : coordinates of the single most similar training image.
vote  : look at the top-k neighbours and pick the one that sits in the
        densest *geographic* cluster of neighbours, weighting each neighbour by
        its similarity. Averaging the k coordinates would be wrong when the
        neighbours disagree (Spain vs Argentina -> the Atlantic); voting picks
        the most supported place instead. This is a simple "mode-seeking"
        estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ml.geo.distance import haversine_km


@dataclass
class RetrievalResult:
    lat: np.ndarray
    lon: np.ndarray
    country: np.ndarray
    neighbour_idx: np.ndarray   # (N, k) indices into the training set
    neighbour_sim: np.ndarray   # (N, k) cosine similarities


class KNNGeolocator:
    def __init__(self, x_train: np.ndarray, lat: np.ndarray, lon: np.ndarray, country: np.ndarray,
                 device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.x = torch.from_numpy(x_train).to(self.device, dtype)
        self.lat, self.lon, self.country = lat, lon, country

    @torch.no_grad()
    def search(self, x_query: np.ndarray, k: int, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        """Top-k most similar training rows (exact brute-force cosine search)."""
        idx, sim = [], []
        for s in range(0, len(x_query), chunk):
            q = torch.from_numpy(x_query[s:s + chunk]).to(self.device, self.x.dtype)
            scores = q @ self.x.T
            v, i = scores.topk(k, dim=1)
            idx.append(i.cpu().numpy())
            sim.append(v.float().cpu().numpy())
        return np.concatenate(idx), np.concatenate(sim)

    def predict(self, x_query: np.ndarray, k: int = 1, method: str = "nn",
                radius_km: float = 100.0, temperature: float = 0.05) -> RetrievalResult:
        idx, sim = self.search(x_query, k)
        if method == "nn" or k == 1:
            best = idx[:, 0]
        elif method == "vote":
            n_lat, n_lon = self.lat[idx], self.lon[idx]                      # (N, k)
            # Pairwise distances between the k neighbours of each query: (N, k, k)
            d = haversine_km(n_lat[:, :, None], n_lon[:, :, None], n_lat[:, None, :], n_lon[:, None, :])
            # Similarity weights; a temperature sharpens the influence of the closest matches.
            w = np.exp((sim - sim[:, :1]) / temperature)                     # (N, k), top neighbour = 1
            support = ((d <= radius_km) * w[:, None, :]).sum(axis=2)         # (N, k)
            best = idx[np.arange(len(idx)), support.argmax(axis=1)]
        else:
            raise ValueError(f"unknown method {method!r}")
        return RetrievalResult(self.lat[best], self.lon[best], self.country[best], idx, sim)
