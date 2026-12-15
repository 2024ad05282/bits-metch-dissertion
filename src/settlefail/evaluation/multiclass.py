"""Multi-class metrics for the reason model (spec Phase 5), with day-blocked bootstrap support.

All metrics are computed from per-day totals (a 4 x 4 confusion matrix, the summed log loss and
top-label calibration sums per day), so a bootstrap replicate is a matrix product with the day
weights, exactly as in ``evaluation.harness``.

- macro-F1: unweighted mean of the per-class F1 (0 for a class never predicted and absent);
- log loss: mean of -log p(true class), probabilities clipped to [1e-15, 1];
- top-label ECE: calibration of the highest class probability (confidence) against whether
  that class is correct, in 15 equal-mass bins of the confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from settlefail.evaluation.bootstrap import day_weights, percentile_ci
from settlefail.evaluation.metrics import ece_bins, ece_from_sums

EPS = 1e-15


def confusion_counts(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrix (rows = true class, columns = predicted class)."""
    idx = np.asarray(y) * n_classes + np.asarray(pred)
    return np.bincount(idx, minlength=n_classes**2).reshape(n_classes, n_classes).astype(float)


def from_confusion(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Accuracy, macro-F1 and per-class precision, recall and F1 from confusion matrices of
    shape (..., K, K) (vectorised over leading axes)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support = cm.sum(axis=-1)
    predicted = cm.sum(axis=-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        denom = support + predicted
        f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
        accuracy = tp.sum(axis=-1) / cm.sum(axis=(-2, -1))
    return {
        "accuracy": accuracy,
        "macro_f1": f1.mean(axis=-1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def log_loss_terms(y: np.ndarray, proba: np.ndarray) -> np.ndarray:
    p = np.clip(proba[np.arange(len(y)), y], EPS, 1.0)
    return -np.log(p)


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """McNemar's test on paired correctness. Exact binomial test when there are fewer than 25
    discordant pairs, otherwise the chi-square statistic with continuity correction."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())  # a right, b wrong
    n10 = int((~a & b).sum())  # a wrong, b right
    n = n01 + n10
    if n == 0:
        return {"a_only": 0, "b_only": 0, "statistic": 0.0, "p": 1.0, "exact": True}
    if n < 25:
        p = float(stats.binomtest(min(n01, n10), n, 0.5).pvalue)
        return {
            "a_only": n01,
            "b_only": n10,
            "statistic": float(min(n01, n10)),
            "p": p,
            "exact": True,
        }
    stat = (abs(n01 - n10) - 1) ** 2 / n
    return {
        "a_only": n01,
        "b_only": n10,
        "statistic": float(stat),
        "p": float(stats.chi2.sf(stat, 1)),
        "exact": False,
    }


@dataclass
class MultiEval:
    point: dict[str, float] = field(default_factory=dict)
    reps: dict[str, np.ndarray] = field(default_factory=dict)
    confusion: np.ndarray | None = None
    per_class: pd.DataFrame | None = None
    reliability: pd.DataFrame | None = None


def evaluate_multiclass(
    y: np.ndarray,
    proba: np.ndarray,
    day: np.ndarray,
    strata: np.ndarray,
    classes: list[str],
    *,
    B: int,
    seed: int,
    ci: float,
    n_bins: int = 15,
) -> MultiEval:
    """Point metrics, per-class table, top-label reliability and bootstrap CIs."""
    y = np.asarray(y, dtype=np.int64)
    proba = np.asarray(proba, dtype=np.float64)
    k, n_days = len(classes), int(day.max()) + 1
    pred = proba.argmax(axis=1)
    out = MultiEval()
    W = day_weights(strata, B, seed)

    cm_day = (
        np.bincount((day * k + y) * k + pred, minlength=n_days * k * k)
        .reshape(n_days, k * k)
        .astype(float)
    )
    cm = cm_day.sum(0).reshape(k, k)
    cm_reps = (W @ cm_day).reshape(B, k, k)
    point, reps = from_confusion(cm), from_confusion(cm_reps)
    out.confusion = cm
    for m in ("accuracy", "macro_f1"):
        out.point[m] = float(point[m])
        out.reps[m] = reps[m]

    n_day = np.bincount(day, minlength=n_days).astype(float)
    ll_day = np.bincount(day, weights=log_loss_terms(y, proba), minlength=n_days)
    out.point["log_loss"] = float(ll_day.sum() / n_day.sum())
    out.reps["log_loss"] = (W @ ll_day) / (W @ n_day)

    conf = proba.max(axis=1)
    correct = (pred == y).astype(float)
    bins = ece_bins(conf, n_bins, "quantile")
    idx = day * n_bins + bins
    size = n_days * n_bins
    cnt = np.bincount(idx, minlength=size).reshape(n_days, n_bins).astype(float)
    s_conf = np.bincount(idx, weights=conf, minlength=size).reshape(n_days, n_bins)
    s_corr = np.bincount(idx, weights=correct, minlength=size).reshape(n_days, n_bins)
    out.point["top_label_ece"] = float(ece_from_sums(cnt.sum(0), s_conf.sum(0), s_corr.sum(0)))
    out.reps["top_label_ece"] = ece_from_sums(W @ cnt, W @ s_conf, W @ s_corr)
    n_b = cnt.sum(0)
    keep = n_b > 0
    out.reliability = pd.DataFrame(
        {
            "bin": np.flatnonzero(keep),
            "trades": n_b[keep],
            "mean_confidence": s_conf.sum(0)[keep] / n_b[keep],
            "accuracy": s_corr.sum(0)[keep] / n_b[keep],
        }
    )

    rows = []
    for j, c in enumerate(classes):
        row = {"class": c, "support": int(cm[j].sum()), "predicted": int(cm[:, j].sum())}
        for m in ("precision", "recall", "f1"):
            lo, hi = percentile_ci(reps[m][:, j], ci)
            row.update({m: float(point[m][j]), f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(row)
    out.per_class = pd.DataFrame(rows)
    return out
