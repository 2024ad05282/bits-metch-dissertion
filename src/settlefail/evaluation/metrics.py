"""Binary-classification metrics (definitions in spec Phase 9), with optional sample weights.

Weights let the day-blocked bootstrap evaluate a resample without copying rows: a day drawn
twice gives its trades weight 2 and an undrawn day gives weight 0. With integer weights every
metric here equals the same metric on the explicitly replicated rows (unit-tested against
scikit-learn).

- PR-AUC is average precision, the step-wise sum ``sum_n (R_n - R_{n-1}) P_n`` over the distinct
  score thresholds (``sklearn.metrics.average_precision_score``), not a trapezoid.
- ROC-AUC is the trapezoid area under the ROC curve (ties count one half).
- Recall at precision >= 0.5 is the highest recall among thresholds whose precision is at least
  0.5 (0 when no threshold reaches it).
- A trade is flagged when its score is at least the threshold.
"""

from __future__ import annotations

import numpy as np

THRESHOLD_RULES = ("f1_max", "youden", "precision_50")


def _as_scores(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("Scores must be finite")
    return s


class RankCurve:
    """Scores sorted once (descending), giving the cumulative true- and false-positive counts
    at every distinct threshold for any set of row weights."""

    def __init__(self, y: np.ndarray, s: np.ndarray):
        s = _as_scores(s)
        y = np.asarray(y).astype(bool)
        if y.shape != s.shape:
            raise ValueError("y and s must have the same shape")
        self.order = np.argsort(-s, kind="mergesort")
        self.y_sorted = y[self.order]
        s_sorted = s[self.order]
        # last position of each run of equal scores
        self.ends = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s) - 1]
        self.thresholds = s_sorted[self.ends]

    def counts(self, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(tp, fp) at each distinct threshold; ``w`` is per row, in the original row order."""
        if w is None:
            tp = np.cumsum(self.y_sorted)[self.ends].astype(np.float64)
            return tp, (self.ends + 1) - tp
        return self.counts_sorted(np.asarray(w, dtype=np.float64)[self.order])

    def counts_sorted(self, w_sorted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Like ``counts`` with weights already in the sorted order (used by the bootstrap)."""
        wy = np.where(self.y_sorted, w_sorted, 0.0)
        tp = np.cumsum(wy)[self.ends]
        fp = np.cumsum(w_sorted - wy)[self.ends]
        return tp, fp


# --------------------------------------------------------------------------------------
# ranking metrics from cumulative counts
# --------------------------------------------------------------------------------------
def ap_from_counts(tp: np.ndarray, fp: np.ndarray) -> float:
    pos = tp[-1]
    if pos <= 0:
        return float("nan")
    flagged = tp + fp
    precision = np.divide(tp, flagged, out=np.zeros_like(tp), where=flagged > 0)
    recall = tp / pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc_from_counts(tp: np.ndarray, fp: np.ndarray) -> float:
    pos, neg = tp[-1], fp[-1]
    if pos <= 0 or neg <= 0:
        return float("nan")
    return float(np.trapezoid(np.r_[0.0, tp / pos], np.r_[0.0, fp / neg]))


def recall_at_precision_from_counts(
    tp: np.ndarray, fp: np.ndarray, min_precision: float = 0.5
) -> float:
    pos = tp[-1]
    if pos <= 0:
        return float("nan")
    flagged = tp + fp
    ok = (flagged > 0) & (tp >= min_precision * flagged)
    return float(tp[ok].max() / pos) if ok.any() else 0.0


def pr_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    return ap_from_counts(*RankCurve(y, s).counts(w))


def roc_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    return roc_auc_from_counts(*RankCurve(y, s).counts(w))


def recall_at_precision(
    y: np.ndarray, s: np.ndarray, min_precision: float = 0.5, w: np.ndarray | None = None
) -> float:
    return recall_at_precision_from_counts(*RankCurve(y, s).counts(w), min_precision)


# --------------------------------------------------------------------------------------
# probability metrics
# --------------------------------------------------------------------------------------
def brier(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    s = _as_scores(s)
    return float(np.average((s - np.asarray(y, dtype=np.float64)) ** 2, weights=w))


def ece_bins(s: np.ndarray, n_bins: int = 15, strategy: str = "quantile") -> np.ndarray:
    """Bin index per row, as in ``sklearn.calibration.calibration_curve``.

    ``quantile`` = equal-mass bins (edges at score quantiles; tied scores share a bin, so bins
    can be unequal when many scores tie); ``uniform`` = equal-width bins on [0, 1].
    """
    s = _as_scores(s)
    if strategy == "quantile":
        edges = np.percentile(s, np.linspace(0, 100, n_bins + 1))
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(f"Unknown ECE strategy {strategy!r}")
    return np.searchsorted(edges[1:-1], s, side="right")


def ece(
    y: np.ndarray, s: np.ndarray, bins: np.ndarray, n_bins: int, w: np.ndarray | None = None
) -> float:
    """Expected calibration error: sum over bins of (bin weight share) x |mean score - fail rate|."""
    s = _as_scores(s)
    w = np.ones_like(s) if w is None else np.asarray(w, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = np.bincount(bins, weights=w, minlength=n_bins)
    sum_s = np.bincount(bins, weights=w * s, minlength=n_bins)
    sum_y = np.bincount(bins, weights=w * y, minlength=n_bins)
    return ece_from_sums(n, sum_s, sum_y)


def ece_from_sums(n: np.ndarray, sum_s: np.ndarray, sum_y: np.ndarray) -> float | np.ndarray:
    """ECE from per-bin totals; the last axis is the bin axis (vectorised over replicates)."""
    total = n.sum(axis=-1)
    gap = np.abs(sum_s - sum_y)  # n_b * |mean_s - mean_y|
    with np.errstate(invalid="ignore", divide="ignore"):
        out = gap.sum(axis=-1) / total
    return float(out) if np.ndim(out) == 0 else out


# --------------------------------------------------------------------------------------
# thresholds and confusion-matrix metrics
# --------------------------------------------------------------------------------------
def choose_thresholds(y: np.ndarray, s: np.ndarray, min_precision: float = 0.5) -> dict[str, float]:
    """The three thresholds of ``evaluation.thresholds``, chosen on (y, s).

    - ``f1_max``: maximises F1;
    - ``youden``: maximises Youden's J = TPR - FPR;
    - ``precision_50``: the highest recall among thresholds with precision >= ``min_precision``
      (NaN when none reaches it).

    Ties go to the highest threshold (the fewest flagged trades).
    """
    curve = RankCurve(y, s)
    tp, fp = curve.counts()
    pos, neg = tp[-1], fp[-1]
    if pos == 0 or neg == 0:
        raise ValueError("Thresholds need both classes")
    f1 = 2 * tp / (2 * tp + fp + (pos - tp))
    youden = tp / pos - fp / neg
    ok = tp >= min_precision * (tp + fp)
    out = {
        "f1_max": float(curve.thresholds[np.argmax(f1)]),
        "youden": float(curve.thresholds[np.argmax(youden)]),
        "precision_50": float("nan"),
    }
    if ok.any():
        out["precision_50"] = float(curve.thresholds[np.argmax(np.where(ok, tp, -1.0))])
    return out


def confusion(
    y: np.ndarray, s: np.ndarray, threshold: float, w: np.ndarray | None = None
) -> dict[str, float]:
    """Weighted TP, FP, TN, FN with 'fail' predicted when score >= threshold."""
    y = np.asarray(y).astype(bool)
    flag = _as_scores(s) >= threshold
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    return {
        "tp": float(w[flag & y].sum()),
        "fp": float(w[flag & ~y].sum()),
        "tn": float(w[~flag & ~y].sum()),
        "fn": float(w[~flag & y].sum()),
    }


def threshold_metrics(tp, fp, tn, fn) -> dict[str, np.ndarray | float]:
    """Accuracy, precision, recall, F1, specificity and balanced accuracy (vectorised).

    Precision is NaN (undefined) when nothing is flagged; F1 is 0 when there are no true
    positives.
    """
    tp, fp, tn, fn = (np.asarray(v, dtype=np.float64) for v in (tp, fp, tn, fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = tp / (tp + fn)
        specificity = tn / (tn + fp)
        out = {
            "accuracy": (tp + tn) / (tp + fp + tn + fn),
            "precision": np.where(tp + fp > 0, tp / (tp + fp), np.nan),
            "recall": recall,
            "f1": np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0),
            "specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2,
        }
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}
