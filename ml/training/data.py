"""Load cached embeddings together with their labels for one split of a subset.

Layout
------
data/processed/<subset>/{train,val,test}.parquet     image lists + metadata (scripts/build_subset.py)
data/processed/embeddings/<backbone>/<origin>_<shard>.npy   one file per downloaded zip shard
data/processed/embeddings/<backbone>/<origin>_<shard>_ids.npy
data/processed/geocells/<subset>/<name>/            (scripts/build_geocells.py)

Embeddings are stored per *shard* (e.g. train_03 = images/train/03), not per
split, and looked up by image id. A new split of the same images (Phase 3's
photographer-grouped split) therefore reuses existing embeddings instead of
re-running the backbone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EMBED_DIR = PROCESSED_DIR / "embeddings"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DEFAULT_SUBSET = "osv5m_subset"


def subset_dir(subset: str = DEFAULT_SUBSET) -> Path:
    return PROCESSED_DIR / subset


def geocell_dir(name: str, subset: str = DEFAULT_SUBSET) -> Path:
    return PROCESSED_DIR / "geocells" / subset / name


def shard_key(path: str) -> str:
    """'images/train/03/03/123.jpg' -> 'train_03' (origin split + shard)."""
    parts = path.split("/")
    return f"{parts[1]}_{parts[2]}"


@dataclass
class SplitData:
    name: str
    x: np.ndarray        # (N, D) float32, L2-normalised embeddings
    lat: np.ndarray      # (N,)
    lon: np.ndarray      # (N,)
    country: np.ndarray  # (N,) object
    ids: np.ndarray      # (N,) int64
    creator: np.ndarray  # (N,) str, photographer id (for shortcut analysis)

    def __len__(self) -> int:
        return len(self.ids)


def l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def load_embeddings(backbone: str, ids: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Gather embeddings for `ids` (whose shard keys are `keys`) from the per-shard cache."""
    out = None
    for key in np.unique(keys):
        feats = np.load(EMBED_DIR / backbone / f"{key}.npy")
        shard_ids = np.load(EMBED_DIR / backbone / f"{key}_ids.npy")
        row_of = pd.Series(np.arange(len(shard_ids)), index=shard_ids)
        want = np.flatnonzero(keys == key)
        rows = row_of.reindex(ids[want]).to_numpy()
        if np.isnan(rows).any():
            raise RuntimeError(f"{backbone}/{key}: {np.isnan(rows).sum()} ids missing from the embedding cache")
        if out is None:
            out = np.empty((len(ids), feats.shape[1]), dtype=np.float32)
        out[want] = feats[rows.astype(np.int64)]
    return out


def load_split_data(backbone: str, split: str, subset: str = DEFAULT_SUBSET) -> SplitData:
    """Embeddings (unit length, so dot product = cosine similarity) + labels for a split."""
    meta = pd.read_parquet(subset_dir(subset) / f"{split}.parquet",
                           columns=["id", "path", "latitude", "longitude", "country", "creator_id"])
    ids = meta["id"].to_numpy()
    keys = meta["path"].map(shard_key).to_numpy()
    x = load_embeddings(backbone, ids, keys)
    return SplitData(split, l2_normalise(x), meta["latitude"].to_numpy(), meta["longitude"].to_numpy(),
                     meta["country"].to_numpy(dtype=object), ids,
                     meta["creator_id"].fillna("?").astype(str).to_numpy())
