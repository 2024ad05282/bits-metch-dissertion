"""Dev-mode sample: a seeded random sample from every month, so every split exists and the time
structure is kept."""

from __future__ import annotations

import pandas as pd


def dev_sample(df: pd.DataFrame, frac: float, seed: int, month_col: str = "month_idx") -> pd.DataFrame:
    """Sample ``frac`` of the rows of each month (seeded), keeping the original row order."""
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    sampled = df.groupby(month_col, observed=True, group_keys=False).sample(frac=frac,
                                                                            random_state=seed)
    return sampled.sort_index()
