"""Access to the locally downloaded OpenStreetView-5M subset.

Two jobs:
  1. `image_index(split)`   - find which images we actually have on disk.
  2. `read_metadata(split)` - read the matching rows from train.csv / test.csv.

train.csv describes all 4.9M training images (2.8 GB), but we only downloaded
~100k of them. Loading the whole file into memory would need several GB of
RAM, so we read it in chunks and keep only rows whose `id` is on disk.

Expected layout (created by scripts/download_subset.py):
    data/raw/osv5m/train.csv
    data/raw/osv5m/test.csv
    data/raw/osv5m/images/<split>/<shard>/<shard>/<id>.jpg
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OSV5M_ROOT = PROJECT_ROOT / "data" / "raw" / "osv5m"
SPLITS = ("train", "test")

# Columns we keep. Deliberately dropped:
#   thumb_original_url  - long URL, not needed (we have the image file)
#   creator_username    - personal identifier; creator_id is enough for grouping
#   quadtree_10_*       - the authors' precomputed cells; we build our own
DEFAULT_COLUMNS = [
    "id", "latitude", "longitude",
    "country", "region", "sub-region", "city",
    "sequence", "creator_id", "captured_at",
    "land_cover", "road_index", "drive_side", "climate", "soil", "dist_sea",
]


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def image_index(split: str, root: Path = OSV5M_ROOT) -> pd.DataFrame:
    """List every downloaded image of a split.

    Returns a DataFrame with columns: id (int64), shard (str), path (str, relative
    to `root` so no absolute filesystem paths leak into outputs).
    """
    _check_split(split)
    split_dir = root / "images" / split
    rows = []
    if split_dir.exists():
        # os.scandir is much faster than Path.glob on folders with 50k files.
        for shard_entry in sorted(os.scandir(split_dir), key=lambda e: e.name):
            if not shard_entry.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(shard_entry.path):
                rel_dir = Path(dirpath).relative_to(root).as_posix()
                for name in filenames:
                    if name.endswith(".jpg"):
                        rows.append((int(name[:-4]), shard_entry.name, f"{rel_dir}/{name}"))
    df = pd.DataFrame(rows, columns=["id", "shard", "path"])
    return df.astype({"id": "int64"})


def read_metadata(
    split: str,
    ids: pd.Series | set[int] | None = None,
    columns: list[str] | None = None,
    root: Path = OSV5M_ROOT,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    """Read rows of <split>.csv, optionally keeping only the given image ids.

    Reads in chunks so memory stays low even for the 2.8 GB train.csv.
    """
    _check_split(split)
    columns = columns or DEFAULT_COLUMNS
    wanted = None if ids is None else set(int(i) for i in ids)
    csv_path = root / f"{split}.csv"

    parts = []
    reader = pd.read_csv(
        csv_path,
        usecols=lambda c: c in set(columns),
        # Text columns are forced to string: some region/city names look numeric
        # in some chunks, which would otherwise give mixed-type columns.
        dtype={
            "id": "int64", "sequence": "string", "creator_id": "string",
            "country": "string", "region": "string", "sub-region": "string", "city": "string",
        },
        chunksize=chunksize,
    )
    for chunk in reader:
        if wanted is not None:
            chunk = chunk[chunk["id"].isin(wanted)]
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    # Keep the column order of `columns` (only those present in this CSV).
    return df[[c for c in columns if c in df.columns]]


def load_split(split: str, root: Path = OSV5M_ROOT, columns: list[str] | None = None) -> pd.DataFrame:
    """Images on disk joined with their metadata (inner join on id)."""
    images = image_index(split, root)
    meta = read_metadata(split, ids=images["id"], columns=columns, root=root)
    return images.merge(meta, on="id", how="inner", validate="one_to_one")
