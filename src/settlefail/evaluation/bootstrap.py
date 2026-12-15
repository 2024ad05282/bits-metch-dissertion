"""Day-blocked, month-stratified bootstrap (spec Phase 9).

Settlement days are resampled with replacement within each calendar month of the day, so each
replicate keeps the number of days per month. A replicate is stored as integer day weights
(how often each day was drawn), shape (B, n_days); every metric is then evaluated with row
weights = the weight of the row's day, which equals evaluating the concatenated resample.

The same seed and the same set of days always give the same replicates, so models scored in
different phases are compared on identical resamples (a paired bootstrap).
"""

from __future__ import annotations

import numpy as np


def month_strata(days: np.ndarray) -> np.ndarray:
    """Stratum (calendar month) code for each day; ``days`` is datetime64."""
    months = np.asarray(days).astype("datetime64[M]")
    return np.unique(months, return_inverse=True)[1].astype(np.int32)


def day_weights(strata: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Bootstrap day weights, shape (B, n_days): days drawn with replacement within strata."""
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    W = np.zeros((B, len(strata)), dtype=np.float64)
    for m in np.unique(strata):
        members = np.flatnonzero(strata == m)
        size = len(members)
        draws = rng.integers(0, size, size=(B, size))
        flat = (draws + size * np.arange(B)[:, None]).ravel()
        W[:, members] = np.bincount(flat, minlength=B * size).reshape(B, size)
    return W


def percentile_ci(reps: np.ndarray, ci: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap replicates (NaN replicates are ignored)."""
    reps = np.asarray(reps, dtype=np.float64)
    reps = reps[np.isfinite(reps)]
    if reps.size == 0:
        return float("nan"), float("nan")
    a = (1 - ci) / 2
    lo, hi = np.quantile(reps, [a, 1 - a])
    return float(lo), float(hi)
