"""Distances and coordinate conversions on a spherical Earth.

Why not plain Euclidean distance on (lat, lon)?
    Degrees are not a constant length: one degree of longitude is ~111 km at
    the equator but 0 km at the poles, and longitude wraps around at +/-180
    (179.9 E and 179.9 W are ~22 km apart, not 360 degrees). The Haversine
    formula gives the great-circle distance: the shortest path along the
    Earth's surface, treating the Earth as a sphere. The spherical
    approximation is off by at most ~0.5% versus the true ellipsoid, which is
    negligible at the scales we care about (km to thousands of km).
"""

from __future__ import annotations

import numpy as np

# Mean Earth radius (IUGG), the value most geolocation papers use.
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km between points given in degrees.

    All arguments broadcast with NumPy rules, so you can pass scalars, arrays
    of equal length, or one point against many.

        a = sin^2(dlat/2) + cos(lat1) * cos(lat2) * sin^2(dlon/2)
        d = 2 * R * asin(sqrt(a))
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=np.float64)) for x in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    # clip guards against tiny floating-point overshoot above 1 for antipodal points
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def latlon_to_xyz(lat, lon) -> np.ndarray:
    """Degrees -> unit vectors on the sphere, shape (..., 3).

    Useful for averaging locations: the mean of (lat, lon) pairs breaks across
    the dateline (mean of 179 and -179 is 0, the wrong side of the planet),
    whereas the mean of 3-D unit vectors does not.
    """
    lat, lon = np.radians(np.asarray(lat, dtype=np.float64)), np.radians(np.asarray(lon, dtype=np.float64))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def xyz_to_latlon(xyz) -> tuple[np.ndarray, np.ndarray]:
    """Vectors (any length, shape (..., 3)) -> (lat, lon) in degrees."""
    xyz = np.asarray(xyz, dtype=np.float64)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lat = np.degrees(np.arctan2(z, np.hypot(x, y)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon


def spherical_mean(lat, lon) -> tuple[float, float]:
    """Centre of a set of points on the sphere (dateline-safe)."""
    v = latlon_to_xyz(lat, lon).mean(axis=0)
    mlat, mlon = xyz_to_latlon(v)
    return float(mlat), float(mlon)


def nearest_distance_km(query_lat, query_lon, ref_lat, ref_lon, device: str = "cpu",
                        chunk: int = 4096) -> np.ndarray:
    """Great-circle distance from each query point to its nearest reference point.

    Brute force on unit vectors: the nearest point has the largest dot product,
    and arccos of that dot is the central angle. Used to measure how well the
    training data covers each test location.
    """
    import torch

    ref = torch.from_numpy(latlon_to_xyz(ref_lat, ref_lon)).to(device, torch.float32)
    q = latlon_to_xyz(query_lat, query_lon)
    out = []
    for s in range(0, len(q), chunk):
        dots = torch.from_numpy(q[s:s + chunk]).to(device, torch.float32) @ ref.T
        out.append(dots.max(dim=1).values.clamp(-1, 1).acos().cpu().numpy())
    return np.concatenate(out).astype(np.float64) * EARTH_RADIUS_KM
