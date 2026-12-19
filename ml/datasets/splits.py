"""Leakage-free train/validation splitting.

Why group by sequence?
    Mapillary images come in capture sequences: consecutive frames of one drive,
    often metres apart. If one frame lands in train and its neighbour in
    validation, the model can match the scene almost exactly and the validation
    score overestimates real performance. A *group split* sends every image of a
    sequence to the same side, the same rule the official OSV-5M test set uses
    (no sequence is shared between train and test).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def group_split(
    df: pd.DataFrame,
    group_col: str = "sequence",
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `df` into (train, val) so that no group appears in both.

    Groups are shuffled with a fixed seed and assigned to validation until it
    holds about `val_fraction` of the *images* (not of the groups). The result
    is fully deterministic for a given input and seed.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if df[group_col].isna().any():
        raise ValueError(f"column {group_col!r} has missing values; cannot group-split")

    # Sort first so the result does not depend on the input row order.
    sizes = df.groupby(group_col, sort=True).size()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sizes))
    shuffled = sizes.iloc[order]

    # Take groups in shuffled order until the cumulative image count reaches the target.
    target = val_fraction * len(df)
    cumulative = shuffled.cumsum()
    val_groups = set(shuffled.index[cumulative <= target])

    is_val = df[group_col].isin(val_groups)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
