"""Tests for distances, metrics and geocells (synthetic data only)."""

import math

import numpy as np
import pytest
from geopy.distance import great_circle

from ml.evaluation.metrics import geo_metrics, geoscore
from ml.geo.distance import EARTH_RADIUS_KM, haversine_km, spherical_mean
from ml.geo.geocells import Geocells, QuadtreeConfig, oracle_error_km

LONDON = (51.5074, -0.1278)
PARIS = (48.8566, 2.3522)
SYDNEY = (-33.8688, 151.2093)


# ---------------------------------------------------------------- distance
def test_zero_distance():
    assert haversine_km(*LONDON, *LONDON) == pytest.approx(0.0, abs=1e-9)


def test_london_paris_known_distance():
    # Published great-circle distance is ~343-344 km.
    assert haversine_km(*LONDON, *PARIS) == pytest.approx(343.5, abs=1.0)


@pytest.mark.parametrize("a,b", [(LONDON, PARIS), (LONDON, SYDNEY), (PARIS, SYDNEY), ((0, 179.9), (0, -179.9))])
def test_matches_geopy(a, b):
    # geopy's great_circle uses a 6371.009 km radius; rescale to ours.
    expected = great_circle(a, b).km * EARTH_RADIUS_KM / 6371.009
    assert haversine_km(*a, *b) == pytest.approx(expected, rel=1e-9)


def test_dateline_wrap_is_short():
    # 0.2 degrees of longitude at the equator, across the dateline.
    assert haversine_km(0, 179.9, 0, -179.9) == pytest.approx(22.24, abs=0.05)


def test_antipodes_half_circumference():
    assert haversine_km(0, 0, 0, 180) == pytest.approx(math.pi * EARTH_RADIUS_KM, rel=1e-9)


def test_symmetric_and_vectorised():
    rng = np.random.default_rng(0)
    lat1, lat2 = rng.uniform(-90, 90, (2, 1000))
    lon1, lon2 = rng.uniform(-180, 180, (2, 1000))
    d = haversine_km(lat1, lon1, lat2, lon2)
    assert d.shape == (1000,)
    np.testing.assert_allclose(d, haversine_km(lat2, lon2, lat1, lon1))
    assert (d >= 0).all() and (d <= math.pi * EARTH_RADIUS_KM + 1e-6).all()


def test_spherical_mean_across_dateline():
    lat, lon = spherical_mean([0, 0], [179, -179])
    assert lat == pytest.approx(0, abs=1e-9)
    assert abs(lon) == pytest.approx(180, abs=1e-9)  # not 0, which a naive mean gives


# ----------------------------------------------------------------- metrics
def test_metrics_on_toy_predictions():
    true_lat, true_lon = np.array([LONDON[0]] * 4), np.array([LONDON[1]] * 4)
    pred = [LONDON, PARIS, SYDNEY, LONDON]
    m = geo_metrics([p[0] for p in pred], [p[1] for p in pred], true_lat, true_lon,
                    pred_country=["GB", "FR", "AU", "FR"], true_country=["GB"] * 4)
    assert m["n"] == 4
    assert m["acc@1km"] == 0.5          # two exact hits
    assert m["acc@750km"] == 0.75       # + Paris
    assert m["country_acc"] == 0.25
    assert m["median_km"] == pytest.approx(haversine_km(*LONDON, *PARIS) / 2)


def test_geoscore_range():
    assert geoscore(0) == pytest.approx(5000)
    assert geoscore(20000) < 1


# ---------------------------------------------------------------- geocells
@pytest.fixture
def clustered_points():
    rng = np.random.default_rng(0)
    # A dense cluster near Paris, a sparse one near Sydney, a few isolated points.
    paris = rng.normal(PARIS, 0.5, size=(3000, 2))
    sydney = rng.normal(SYDNEY, 1.0, size=(300, 2))
    lonely = np.array([[10.0, -150.0], [-60.0, 20.0]])
    pts = np.vstack([paris, sydney, lonely])
    country = ["FR"] * 3000 + ["AU"] * 300 + ["XX"] * 2
    return pts[:, 0], pts[:, 1], np.array(country, dtype=object)


def test_cells_adapt_to_density(clustered_points):
    lat, lon, country = clustered_points
    cells = Geocells.fit(lat, lon, country, QuadtreeConfig(max_per_cell=200, min_per_cell=20))
    fr = (cells.classes["country"] == "FR").sum()
    au = (cells.classes["country"] == "AU").sum()
    assert fr > au >= 1           # dense region gets more cells
    assert "XX" not in set(cells.classes["country"])  # isolated points are too few for a class
    assert cells.classes["count"].min() >= 20


def test_every_point_on_earth_gets_a_class(clustered_points):
    lat, lon, country = clustered_points
    cells = Geocells.fit(lat, lon, country, QuadtreeConfig(max_per_cell=200, min_per_cell=20))
    rng = np.random.default_rng(1)
    q_lat, q_lon = rng.uniform(-90, 90, 5000), rng.uniform(-180, 180, 5000)
    ids = cells.assign(q_lat, q_lon)
    assert ((ids >= 0) & (ids < cells.num_classes)).all()


def test_training_points_land_in_their_own_cell(clustered_points):
    lat, lon, country = clustered_points
    cells = Geocells.fit(lat, lon, country, QuadtreeConfig(max_per_cell=200, min_per_cell=20))
    ids = cells.assign(lat[:3000], lon[:3000])
    assert (cells.country(ids) == "FR").mean() > 0.99
    # Oracle error inside a dense cluster should be small (cells are small there).
    assert np.median(oracle_error_km(cells, lat[:3000], lon[:3000])) < 50


def test_save_load_roundtrip(tmp_path, clustered_points):
    lat, lon, country = clustered_points
    cells = Geocells.fit(lat, lon, country, QuadtreeConfig(max_per_cell=200, min_per_cell=20))
    cells.save(tmp_path)
    loaded = Geocells.load(tmp_path)
    np.testing.assert_array_equal(cells.assign(lat, lon), loaded.assign(lat, lon))
