"""Fast DeLong method for ROC-AUC variance and paired AUC comparisons (Sun & Xu, 2014).

``fast_delong`` returns the AUCs of k score vectors on the same labels and their k x k
covariance matrix. Midranks are computed with ``scipy.stats.rankdata`` (average ties), so the
whole computation is O(k n log n).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def fast_delong(scores: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AUCs and their covariance for ``scores`` of shape (k, n) or (n,), binary labels ``y``."""
    s = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    yb = np.asarray(y).astype(bool)
    pos, neg = s[:, yb], s[:, ~yb]
    m, n = pos.shape[1], neg.shape[1]
    if m < 2 or n < 2:
        raise ValueError("DeLong needs at least two positives and two negatives")
    tx = stats.rankdata(pos, axis=1)
    ty = stats.rankdata(neg, axis=1)
    tz = stats.rankdata(np.concatenate([pos, neg], axis=1), axis=1)
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v_pos = (tz[:, :m] - tx) / n  # per positive: share of negatives ranked below it
    v_neg = 1.0 - (tz[:, m:] - ty) / m  # per negative: share of positives ranked above it
    cov = np.atleast_2d(np.cov(v_pos)) / m + np.atleast_2d(np.cov(v_neg)) / n
    return aucs, cov


def auc_ci(score: np.ndarray, y: np.ndarray, ci: float = 0.95) -> dict[str, float]:
    """ROC-AUC with a DeLong normal-approximation confidence interval."""
    aucs, cov = fast_delong(score, y)
    auc, se = float(aucs[0]), float(np.sqrt(max(cov[0, 0], 0.0)))
    z = stats.norm.ppf(0.5 + ci / 2)
    return {
        "auc": auc,
        "se": se,
        "lo": max(0.0, auc - z * se),
        "hi": min(1.0, auc + z * se),
    }


def delong_test(
    score_a: np.ndarray, score_b: np.ndarray, y: np.ndarray, ci: float = 0.95
) -> dict[str, float]:
    """Paired two-sided DeLong test of AUC(a) - AUC(b) on the same rows."""
    aucs, cov = fast_delong(np.vstack([score_a, score_b]), y)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    se = float(np.sqrt(max(var, 0.0)))
    if se == 0:
        p = 1.0 if diff == 0 else 0.0
        z_stat = np.inf if diff else 0.0
    else:
        z_stat = diff / se
        p = float(2 * stats.norm.sf(abs(z_stat)))
    zc = stats.norm.ppf(0.5 + ci / 2)
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": diff,
        "se": se,
        "z": float(z_stat),
        "p": p,
        "lo": diff - zc * se,
        "hi": diff + zc * se,
    }
