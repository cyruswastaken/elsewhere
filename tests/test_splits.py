"""Tests for ml.datasets.splits.group_split (synthetic data, no dataset needed)."""

import numpy as np
import pandas as pd
import pytest

from ml.datasets.splits import group_split


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    # 2,000 images spread over 700 sequences of uneven size.
    sequences = rng.integers(0, 700, size=2000).astype(str)
    return pd.DataFrame({"id": np.arange(2000), "sequence": sequences})


def test_no_sequence_in_both_splits(frame):
    train, val = group_split(frame, val_fraction=0.2, seed=1)
    assert set(train["sequence"]).isdisjoint(set(val["sequence"]))


def test_every_image_assigned_exactly_once(frame):
    train, val = group_split(frame, val_fraction=0.2, seed=1)
    assert len(train) + len(val) == len(frame)
    assert set(train["id"]) | set(val["id"]) == set(frame["id"])
    assert set(train["id"]).isdisjoint(set(val["id"]))


def test_val_size_close_to_fraction(frame):
    _, val = group_split(frame, val_fraction=0.2, seed=1)
    # Whole groups are moved, so allow a small tolerance.
    assert 0.18 <= len(val) / len(frame) <= 0.20


def test_deterministic_and_independent_of_row_order(frame):
    _, val_a = group_split(frame, seed=7)
    shuffled = frame.sample(frac=1.0, random_state=3)
    _, val_b = group_split(shuffled, seed=7)
    assert set(val_a["id"]) == set(val_b["id"])


def test_different_seed_gives_different_split(frame):
    _, val_a = group_split(frame, seed=1)
    _, val_b = group_split(frame, seed=2)
    assert set(val_a["id"]) != set(val_b["id"])


def test_rejects_bad_fraction(frame):
    with pytest.raises(ValueError):
        group_split(frame, val_fraction=1.5)


def test_greedy_reaches_target_despite_huge_groups():
    # One "photographer" with 40% of all images plus many small ones.
    df = pd.DataFrame({"id": np.arange(1000), "creator": ["big"] * 400 + [f"c{i % 150}" for i in range(600)]})
    train, val = group_split(df, group_col="creator", val_fraction=0.1, seed=0, greedy=True,
                             max_group_fraction=0.05)
    assert "big" in set(train["creator"])          # too large: always kept in train
    assert 0.09 <= len(val) / len(df) <= 0.10
    assert set(train["creator"]).isdisjoint(set(val["creator"]))


def test_default_behaviour_unchanged(frame):
    # Phase 1/2 subsets were built with the prefix rule; it must stay identical.
    _, a = group_split(frame, val_fraction=0.2, seed=1)
    _, b = group_split(frame, val_fraction=0.2, seed=1, greedy=False, max_group_fraction=None)
    assert set(a["id"]) == set(b["id"])
