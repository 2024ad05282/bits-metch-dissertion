"""Statistical tests for model comparisons (spec Phase 9).

- Paired bootstrap: two models evaluated on identical resamples; the difference's percentile CI
  and the two-sided p-value p = 2 * min(P(delta <= 0), P(delta >= 0)), capped at 1.
- Holm-Bonferroni adjustment within a family of comparisons (shared with the audit).
- ROC-AUC differences use fast DeLong (``evaluation.delong``).
- Paired decisions at fixed thresholds: McNemar (exact below 25 discordant pairs).
- Across seeds, months or segments: Wilcoxon signed-rank for two models; Friedman with the
  Nemenyi post-hoc test for more than two (Demsar, 2006).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from settlefail.audit.stats_tests import holm
from settlefail.evaluation.multiclass import mcnemar_test

__all__ = [
    "friedman_nemenyi",
    "holm",
    "holm_family",
    "mcnemar_test",
    "paired_bootstrap_p",
    "wilcoxon_test",
]


def paired_bootstrap_p(delta_reps: np.ndarray) -> float:
    """Two-sided p-value from bootstrap replicates of a paired difference."""
    d = np.asarray(delta_reps, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def holm_family(df: pd.DataFrame, B: int, alpha: float = 0.05) -> pd.DataFrame:
    """Holm adjustment over all rows of ``df`` (one family), in place of any earlier one.

    A bootstrap p of 0 only says p < 1/B, so 1/B enters the adjustment (conservative).
    """
    out = df.copy()
    if out.empty:
        out["p_holm"], out["reject"] = [], []
        return out
    floor = np.where(out["test"] == "paired bootstrap", 1.0 / B, 0.0)
    p = np.maximum(out["p"].astype(float).fillna(1.0).to_numpy(), floor)
    out["p_holm"], out["reject"] = holm(p, alpha)
    return out


def wilcoxon_test(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Wilcoxon signed-rank test of a - b over paired blocks (seeds, months or segments).

    Zero differences are dropped (``zero_method="wilcox"``); with fewer than 6 non-zero pairs a
    two-sided p below 0.05 is impossible, which the caller should say.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    d = a[keep] - b[keep]
    nonzero = int((d != 0).sum())
    out = {
        "blocks": int(keep.sum()),
        "nonzero": nonzero,
        "median_diff": float(np.median(d)) if d.size else float("nan"),
        "a_better": int((d > 0).sum()),
        "b_better": int((d < 0).sum()),
    }
    if nonzero == 0:
        return {**out, "statistic": float("nan"), "p": 1.0}
    res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return {**out, "statistic": float(res.statistic), "p": float(res.pvalue)}


def friedman_nemenyi(scores: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Friedman test over blocks (rows) x models (columns), higher score = better, then the
    Nemenyi post-hoc test on the mean ranks.

    Returns the mean ranks (1 = best), the Friedman statistic and p, the critical difference
    CD = q_alpha * sqrt(k (k + 1) / (6 N)) and a pairwise table with Nemenyi p-values from the
    studentized range distribution (infinite degrees of freedom).
    """
    s = scores.dropna(axis=0, how="any")
    n, k = s.shape
    if k < 3 or n < 2:
        raise ValueError("Friedman needs at least 3 models and 2 complete blocks")
    ranks = s.rank(axis=1, ascending=False, method="average")
    mean_rank = ranks.mean(axis=0)
    stat, p = stats.friedmanchisquare(*[s[c].to_numpy() for c in s.columns])
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    q_alpha = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    pairs = []
    cols = list(s.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            diff = float(mean_rank[a] - mean_rank[b])
            q = np.sqrt(2) * abs(diff) / se
            pairs.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "rank_a": float(mean_rank[a]),
                    "rank_b": float(mean_rank[b]),
                    "rank_diff": diff,
                    "p_nemenyi": float(stats.studentized_range.sf(q, k, np.inf)),
                    "significant": bool(abs(diff) > q_alpha * se),
                }
            )
    return {
        "blocks": int(n),
        "models": cols,
        "mean_rank": {c: float(mean_rank[c]) for c in cols},
        "statistic": float(stat),
        "p": float(p),
        "critical_difference": float(q_alpha * se),
        "pairs": pd.DataFrame(pairs),
    }
