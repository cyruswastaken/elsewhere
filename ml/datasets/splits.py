"""Leakage-free train/validation splitting.

Why group?
    Mapillary images come in capture sequences: consecutive frames of one drive,
    often metres apart. If one frame lands in train and its neighbour in
    validation, the model can match the scene almost exactly and the validation
    score overestimates real performance. A *group split* sends every image of a
    group to the same side.

    Phase 1/2 grouped by `sequence`, matching the official test protocol.
    Phase 3 groups by `creator_id` (photographer): Phase 2 showed the model
    partly recognises photographers (camera, vehicle), so validation must
    contain only photographers the model has never seen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def group_split(
    df: pd.DataFrame,
    group_col: str = "sequence",
    val_fraction: float = 0.1,
    seed: int = 42,
    greedy: bool = False,
    max_group_fraction: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `df` into (train, val) so that no group appears in both.

    Groups are shuffled with a fixed seed and assigned to validation until it
    holds about `val_fraction` of the *images*.

    greedy=False  take the shuffled groups as a prefix and stop at the target
                  (the Phase 1/2 behaviour; fine when groups are small).
    greedy=True   skip any group that would overshoot the target and keep
                  going, so a few huge groups cannot leave validation short.
    max_group_fraction
                  groups larger than this share of all images always stay in
                  train, so validation is spread over many groups instead of
                  being dominated by one prolific photographer.

    The result is deterministic for a given input and seed.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if df[group_col].isna().any():
        raise ValueError(f"column {group_col!r} has missing values; cannot group-split")

    # Sort first so the result does not depend on the input row order.
    sizes = df.groupby(group_col, sort=True).size()
    rng = np.random.default_rng(seed)
    shuffled = sizes.iloc[rng.permutation(len(sizes))]
    target = val_fraction * len(df)

    if not greedy and max_group_fraction is None:
        cumulative = shuffled.cumsum()
        val_groups = set(shuffled.index[cumulative <= target])
    else:
        cap = np.inf if max_group_fraction is None else max_group_fraction * len(df)
        val_groups, total = set(), 0
        for group, size in shuffled.items():
            if size > cap:
                continue
            if total + size <= target:
                val_groups.add(group)
                total += size
            elif not greedy:
                break

    is_val = df[group_col].isin(val_groups)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
