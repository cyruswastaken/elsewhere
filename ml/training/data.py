"""Load cached embeddings together with their labels for one split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUBSET_DIR = PROJECT_ROOT / "data" / "processed" / "osv5m_subset"
EMBED_DIR = PROJECT_ROOT / "data" / "processed" / "embeddings"
GEOCELL_DIR = PROJECT_ROOT / "data" / "processed" / "geocells"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


@dataclass
class SplitData:
    name: str
    x: np.ndarray        # (N, D) float32, L2-normalised embeddings
    lat: np.ndarray      # (N,)
    lon: np.ndarray      # (N,)
    country: np.ndarray  # (N,) object
    ids: np.ndarray      # (N,) int64

    def __len__(self) -> int:
        return len(self.ids)


def l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def load_split_data(backbone: str, split: str) -> SplitData:
    """Embeddings (normalised to unit length) + coordinates + country for a split.

    Unit-length vectors make the dot product equal to cosine similarity, the
    standard way to compare CLIP-style embeddings.
    """
    x = np.load(EMBED_DIR / backbone / f"{split}.npy").astype(np.float32)
    ids = np.load(EMBED_DIR / backbone / f"{split}_ids.npy")
    meta = pd.read_parquet(SUBSET_DIR / f"{split}.parquet", columns=["id", "latitude", "longitude", "country"])
    if not np.array_equal(ids, meta["id"].to_numpy()):
        raise RuntimeError(f"embedding rows for {backbone}/{split} are not aligned with the Parquet file")
    return SplitData(split, l2_normalise(x), meta["latitude"].to_numpy(), meta["longitude"].to_numpy(),
                     meta["country"].to_numpy(dtype=object), ids)
