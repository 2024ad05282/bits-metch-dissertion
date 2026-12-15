"""Daily top-k capture and top-k precision (spec Phase 9).

Trades are grouped by day (``evaluation.daily_group_col``, settle_date by default). Within each
day the trades are ranked by score and the top ceil(k * n_day) are flagged.

- capture = fails among the flagged / all fails; precision = fails among the flagged / flagged.
- Micro versions pool the days (primary); day-mean versions average the per-day values
  (secondary; capture over days with at least one fail).

Ties at the cut-off are shared fairly: if r of the t trades tied at the cut-off score must be
flagged, each counts r / t, so the result is the expected value under a random tie-break. A
constant score therefore captures ceil(k * n_day) / n_day of each day's fails, the no-skill value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def n_flagged(k: float, n: np.ndarray) -> np.ndarray:
    """ceil(k * n), robust to floating-point error (0.07 * 100 must give 7, not 8)."""
    return np.ceil(np.round(k * np.asarray(n, dtype=np.float64), 9)).astype(np.int64)


@dataclass(frozen=True)
class DailyTopK:
    """Per-day totals for one k: flagged trades, (expected) captured fails and all fails."""

    k: float
    flagged: np.ndarray
    captured: np.ndarray
    fails: np.ndarray

    def summary(self, w: np.ndarray | None = None) -> dict[str, np.ndarray | float]:
        """Micro and day-mean capture and precision; ``w`` holds day weights, shape (n_days,)
        or (B, n_days) for B bootstrap replicates."""
        w = np.ones_like(self.fails, dtype=np.float64) if w is None else np.asarray(w, float)
        has_fail = self.fails > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            day_capture = np.where(has_fail, self.captured / np.maximum(self.fails, 1), 0.0)
            day_precision = self.captured / self.flagged
            out = {
                "capture": (w @ self.captured) / (w @ self.fails),
                "capture_daymean": (w @ day_capture) / (w @ has_fail.astype(float)),
                "precision": (w @ self.captured) / (w @ self.flagged),
                "precision_daymean": (w @ day_precision) / w.sum(axis=-1),
            }
        return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def daily_topk(y: np.ndarray, s: np.ndarray, day: np.ndarray, k: float) -> DailyTopK:
    """Per-day top-k totals. ``day`` holds integer day codes 0..n_days-1 (every code present)."""
    y = np.asarray(y).astype(np.float64)
    s = np.asarray(s, dtype=np.float64)
    day = np.asarray(day)
    n_days = int(day.max()) + 1
    n = np.bincount(day, minlength=n_days)
    if (n == 0).any():
        raise ValueError("Day codes must be dense (0..n_days-1, each present)")
    flag = n_flagged(k, n)
    order = np.lexsort((-s, day))  # by day, then score descending
    starts = np.r_[0, np.cumsum(n)[:-1]]
    cutoff = s[order][starts + flag - 1]  # score of the last flagged trade of each day
    above = s > cutoff[day]
    tied = s == cutoff[day]
    n_above = np.bincount(day, weights=above, minlength=n_days)
    n_tied = np.bincount(day, weights=tied, minlength=n_days)
    fails_above = np.bincount(day, weights=y * above, minlength=n_days)
    fails_tied = np.bincount(day, weights=y * tied, minlength=n_days)
    captured = fails_above + fails_tied * (flag - n_above) / n_tied
    fails = np.bincount(day, weights=y, minlength=n_days)
    return DailyTopK(k, flag.astype(np.float64), captured, fails)
