"""Adaptive quadtree geocells: turning "where?" into a classification problem.

Idea
----
Start with the whole world as one rectangle in (lon, lat). Any rectangle that
holds more than `max_per_cell` training images is split into 4 equal children,
recursively, up to `max_depth`. Dense areas (Western Europe, US cities) end up
with many small cells; empty oceans stay as a few huge ones. The final leaves
tile the whole planet with no gaps or overlaps.

Leaves with at least `min_per_cell` training images become *classes*. Leaves
with too few images would be nearly impossible to learn, so they are not
classes; anything falling in them is labelled with the nearest class instead.

Each class stores:
  * centroid   - spherical mean of its training images (where we predict when
                 the class wins; better than the box centre, which may be sea)
  * country    - most common country among its training images (used to turn
                 a cell prediction into a country prediction)
  * bounds and image count

Only TRAINING coordinates are used to build cells, so nothing about validation
or test leaks into the label space.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ml.geo.distance import haversine_km, latlon_to_xyz, spherical_mean


@dataclass
class QuadtreeConfig:
    max_per_cell: int = 500  # split a cell holding more images than this
    min_per_cell: int = 30   # a leaf needs at least this many images to be a class
    max_depth: int = 14      # depth 14 = cells ~2.2 km wide (lon) at the equator


def _cell_index(lat: np.ndarray, lon: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Integer (ix, iy) of the depth-`depth` grid square containing each point."""
    n = 2**depth
    ix = np.clip(np.floor((lon + 180.0) / 360.0 * n), 0, n - 1).astype(np.int64)
    iy = np.clip(np.floor((lat + 90.0) / 180.0 * n), 0, n - 1).astype(np.int64)
    return ix, iy


def _bounds(depth: int, ix: int, iy: int) -> tuple[float, float, float, float]:
    n = 2**depth
    lon0, lon1 = -180.0 + 360.0 * ix / n, -180.0 + 360.0 * (ix + 1) / n
    lat0, lat1 = -90.0 + 180.0 * iy / n, -90.0 + 180.0 * (iy + 1) / n
    return lat0, lat1, lon0, lon1


class Geocells:
    """A fitted quadtree. Use `Geocells.fit(...)`, then `assign(...)`."""

    def __init__(self, leaves: pd.DataFrame, classes: pd.DataFrame, config: QuadtreeConfig):
        # leaves:  depth, ix, iy, count, class_id (every leaf, tiles the world)
        # classes: class_id, lat, lon, country, count, depth, lat0, lat1, lon0, lon1
        self.leaves = leaves
        self.classes = classes
        self.config = config
        self._lookup = {(int(d), int(x), int(y)): int(c)
                        for d, x, y, c in leaves[["depth", "ix", "iy", "class_id"]].itertuples(index=False)}
        self._max_depth = int(leaves["depth"].max())

    # ------------------------------------------------------------------ build
    @classmethod
    def fit(cls, lat, lon, country=None, config: QuadtreeConfig | None = None) -> "Geocells":
        config = config or QuadtreeConfig()
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        country = None if country is None else np.asarray(country, dtype=object)

        leaf_rows = []      # (depth, ix, iy, point_indices)
        stack = [(0, 0, 0, np.arange(lat.size))]
        while stack:
            depth, ix, iy, idx = stack.pop()
            if idx.size > config.max_per_cell and depth < config.max_depth:
                cix, ciy = _cell_index(lat[idx], lon[idx], depth + 1)
                for dx in (0, 1):
                    for dy in (0, 1):
                        cx, cy = 2 * ix + dx, 2 * iy + dy
                        stack.append((depth + 1, cx, cy, idx[(cix == cx) & (ciy == cy)]))
            else:
                leaf_rows.append((depth, ix, iy, idx))

        # Leaves big enough become classes. Sort for a deterministic class order.
        leaf_rows.sort(key=lambda r: (r[0], r[1], r[2]))
        class_rows, leaf_records = [], []
        for depth, ix, iy, idx in leaf_rows:
            class_id = -1
            if idx.size >= config.min_per_cell:
                class_id = len(class_rows)
                clat, clon = spherical_mean(lat[idx], lon[idx])
                top_country = (pd.Series(country[idx]).mode().iloc[0] if country is not None else None)
                lat0, lat1, lon0, lon1 = _bounds(depth, ix, iy)
                class_rows.append((class_id, clat, clon, top_country, idx.size, depth, lat0, lat1, lon0, lon1))
            leaf_records.append((depth, ix, iy, idx.size, class_id))

        classes = pd.DataFrame(class_rows, columns=["class_id", "lat", "lon", "country", "count",
                                                    "depth", "lat0", "lat1", "lon0", "lon1"])
        leaves = pd.DataFrame(leaf_records, columns=["depth", "ix", "iy", "count", "class_id"])

        # Small/empty leaves -> nearest class (by distance from the leaf centre to class centroids).
        small = leaves["class_id"] < 0
        if small.any():
            b = np.array([_bounds(d, x, y) for d, x, y in leaves.loc[small, ["depth", "ix", "iy"]].itertuples(index=False)])
            centre_lat, centre_lon = (b[:, 0] + b[:, 1]) / 2, (b[:, 2] + b[:, 3]) / 2
            leaves.loc[small, "class_id"] = _nearest_class(centre_lat, centre_lon, classes)
        return cls(leaves, classes, config)

    # ---------------------------------------------------------------- queries
    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def assign(self, lat, lon) -> np.ndarray:
        """Class id for each point (every point on Earth maps to exactly one class)."""
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        out = np.full(lat.shape, -1, dtype=np.int64)
        # Walk down the depths; a point stops at the first leaf that contains it.
        for depth in range(self._max_depth + 1):
            todo = np.flatnonzero(out < 0)
            if todo.size == 0:
                break
            ix, iy = _cell_index(lat[todo], lon[todo], depth)
            found = np.array([self._lookup.get((depth, int(x), int(y)), -1) for x, y in zip(ix, iy)])
            out[todo] = found
        assert (out >= 0).all(), "quadtree leaves must tile the whole world"
        return out

    def centroid(self, class_ids) -> tuple[np.ndarray, np.ndarray]:
        c = self.classes.iloc[np.asarray(class_ids)]
        return c["lat"].to_numpy(), c["lon"].to_numpy()

    def country(self, class_ids) -> np.ndarray:
        return self.classes["country"].to_numpy()[np.asarray(class_ids)]

    # ------------------------------------------------------------- save/load
    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.classes.to_parquet(directory / "classes.parquet", index=False)
        self.leaves.to_parquet(directory / "leaves.parquet", index=False)
        (directory / "config.json").write_text(json.dumps(self.config.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "Geocells":
        directory = Path(directory)
        config = QuadtreeConfig(**json.loads((directory / "config.json").read_text(encoding="utf-8")))
        return cls(pd.read_parquet(directory / "leaves.parquet"), pd.read_parquet(directory / "classes.parquet"), config)


def _nearest_class(lat: np.ndarray, lon: np.ndarray, classes: pd.DataFrame) -> np.ndarray:
    """Index of the closest class centroid for each point (chunked to bound memory)."""
    cxyz = latlon_to_xyz(classes["lat"].to_numpy(), classes["lon"].to_numpy())
    out = np.empty(lat.size, dtype=np.int64)
    for s in range(0, lat.size, 4096):
        pxyz = latlon_to_xyz(lat[s:s + 4096], lon[s:s + 4096])
        # Largest dot product between unit vectors = smallest great-circle distance.
        out[s:s + 4096] = np.argmax(pxyz @ cxyz.T, axis=1)
    return classes["class_id"].to_numpy()[out]


def oracle_error_km(cells: Geocells, lat, lon) -> np.ndarray:
    """Error if the model always picked the correct cell: the floor this cell set imposes."""
    ids = cells.assign(lat, lon)
    clat, clon = cells.centroid(ids)
    return haversine_km(clat, clon, lat, lon)
