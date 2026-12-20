"""Tests for the Phase 4 analysis helpers: continents, climate groups, calibration, coverage."""

import numpy as np
import pandas as pd
import torch

from ml.evaluation.calibration import (expected_calibration_error, fit_temperature, nll_at_temperature,
                                       reliability_table, selective_accuracy)
from ml.geo.continents import COUNTRY_TO_CONTINENT, climate_group, continent_of
from ml.geo.distance import haversine_km, nearest_distance_km


def test_continent_lookup():
    out = continent_of(["FR", "BR", "JP", "US", "AU", "ZA", "RU", "TR", "MX", None, "??"])
    assert list(out) == ["Europe", "South America", "Asia", "North America", "Oceania", "Africa",
                         "Europe", "Asia", "North America", "Unknown", "Unknown"]


def test_continent_codes_unique_and_well_formed():
    # Each code appears in exactly one continent list.
    from ml.geo import continents
    codes = [c for s in continents._CONTINENTS.values() for c in s.split()]
    assert len(codes) == len(set(codes)) == len(COUNTRY_TO_CONTINENT)
    assert all(len(c) == 2 and c.isupper() for c in codes)


def test_every_country_in_the_data_has_a_continent():
    from ml.training.data import subset_dir
    path = subset_dir("osv5m_subset_v2") / "test.parquet"
    if not path.exists():
        import pytest
        pytest.skip("processed subset not built")
    countries = pd.read_parquet(path, columns=["country"]).country.dropna().unique()
    assert not set(countries) - set(COUNTRY_TO_CONTINENT)


def test_climate_groups():
    assert list(climate_group([0, 1, 3, 4, 7, 8, 16, 17, 28, 29, 30])) == [
        "Unknown", "A tropical", "A tropical", "B arid", "B arid", "C temperate", "C temperate",
        "D continental", "D continental", "E polar", "E polar"]


def test_temperature_recovers_known_overconfidence():
    # Labels drawn from softmax(z); the model reports 3 * z, i.e. over-confident by T = 3.
    g = torch.Generator().manual_seed(0)
    z = torch.randn(20000, 10, generator=g) * 1.5
    labels = torch.multinomial(z.softmax(1), 1, generator=g).squeeze(1)
    t, _ = fit_temperature(3 * z, labels)
    assert abs(t - 3.0) < 0.3
    assert nll_at_temperature(3 * z, labels, t) < nll_at_temperature(3 * z, labels, 1.0)


def test_reliability_and_ece():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 200_000)
    calibrated = rng.uniform(0, 1, conf.size) < conf
    assert expected_calibration_error(conf, calibrated) < 0.01
    overconfident = rng.uniform(0, 1, conf.size) < conf * 0.5
    assert 0.2 < expected_calibration_error(conf, overconfident) < 0.3
    t = reliability_table(conf, calibrated)
    assert t["count"].sum() == conf.size and len(t) == 10


def test_selective_accuracy_rises_when_confidence_is_informative():
    conf = np.linspace(0, 1, 1000)
    correct = conf > 0.5
    t = selective_accuracy(conf, correct, np.array([1.0, 0.5, 0.2]))
    assert list(t.accuracy) == [0.5, 1.0, 1.0]


def test_nearest_distance_matches_haversine():
    ref_lat, ref_lon = np.array([48.8566, 40.7128, -33.8688]), np.array([2.3522, -74.0060, 151.2093])
    q_lat, q_lon = np.array([51.5074, 35.6762]), np.array([-0.1278, 139.6503])  # London, Tokyo
    d = nearest_distance_km(q_lat, q_lon, ref_lat, ref_lon)
    assert np.allclose(d[0], haversine_km(51.5074, -0.1278, 48.8566, 2.3522), rtol=1e-4)   # London -> Paris
    assert np.allclose(d[1], haversine_km(35.6762, 139.6503, -33.8688, 151.2093), rtol=1e-4)  # Tokyo -> Sydney
