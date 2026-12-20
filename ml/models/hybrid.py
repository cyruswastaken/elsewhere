"""Approach D: classify, then refine with retrieval.

The cell classifier is good at the *coarse* question (which region?), but it
can only answer with a cell centroid, so its precision is capped by the cell
size (the oracle floor). Retrieval can return exact coordinates but is easily
fooled by a single look-alike image from the wrong continent.

Combining them: retrieve the top-k most similar training images, then score
each candidate neighbour j by

    score_j = log P(cell(j) | image)  +  sim(query, j) / T

i.e. "a visually similar image that also lies in a region the classifier
believes in". The best-scoring neighbour's coordinates are the prediction.
If the classifier is confident about a region, look-alikes elsewhere are
suppressed; within that region, the most similar image pins the location.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ml.geo.geocells import Geocells
from ml.models.heads import CellClassifier
from ml.models.retrieval import KNNGeolocator


@dataclass
class HybridResult:
    lat: np.ndarray
    lon: np.ndarray
    country: np.ndarray
    neighbour: np.ndarray  # chosen training index per query


@torch.no_grad()
def cell_log_probs(model: CellClassifier, x: np.ndarray, device: str, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(x), batch):
        out.append(model(torch.from_numpy(x[s:s + batch]).to(device)).log_softmax(dim=1).cpu().numpy())
    return np.concatenate(out)


def hybrid_predict(model: CellClassifier, knn: KNNGeolocator, train_cells: np.ndarray, x: np.ndarray,
                   device: str, k: int = 50, temperature: float = 0.05) -> HybridResult:
    """train_cells: geocell id of every training image (aligned with the knn database)."""
    logp = cell_log_probs(model, x, device)                    # (N, C)
    idx, sim = knn.search(x, k)                                # (N, k)
    neighbour_logp = np.take_along_axis(logp, train_cells[idx], axis=1)
    score = neighbour_logp + sim / temperature
    best = idx[np.arange(len(idx)), score.argmax(axis=1)]
    return HybridResult(knn.lat[best], knn.lon[best], knn.country[best], best)
