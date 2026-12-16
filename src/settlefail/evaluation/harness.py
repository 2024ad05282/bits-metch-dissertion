"""Evaluation harness: point metrics, day-blocked bootstrap CIs and paired model comparisons.

Every model in one call is evaluated on the same rows and the same bootstrap replicates, so
differences between models are paired. Metric names (stable, used by tables and reports):

- ``pr_auc``, ``roc_auc``, ``recall_at_p50``, ``brier``, ``ece_mass`` (15 equal-mass bins),
  ``ece_width`` (15 equal-width bins);
- ``top{k}_capture``, ``top{k}_capture_daymean``, ``top{k}_precision``,
  ``top{k}_precision_daymean`` for k in ``evaluation.topk`` (k in percent: top1, top2, top5);
- ``{rule}:{metric}`` for the confusion-matrix metrics at each threshold rule.

ECE bins and thresholds are fixed on the full evaluation set and held fixed in every replicate,
so the CIs describe sampling variation given those choices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from settlefail.data.load import day_codes
from settlefail.evaluation.bootstrap import day_weights, month_strata, percentile_ci
from settlefail.evaluation.delong import delong_test
from settlefail.evaluation.metrics import (
    RankCurve,
    ap_from_counts,
    ece_bins,
    ece_from_sums,
    recall_at_precision_from_counts,
    roc_auc_from_counts,
    threshold_metrics,
)
from settlefail.evaluation.stats import holm, paired_bootstrap_p
from settlefail.evaluation.topk import daily_topk

NO_SKILL = "no_skill"
THRESHOLD_METRICS = ("accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy")


def topk_name(k: float) -> str:
    return f"top{100 * k:g}"


@dataclass(frozen=True)
class EvalSet:
    """Labels and day structure of the rows being scored."""

    y: np.ndarray
    day: np.ndarray  # dense day code per row
    days: np.ndarray  # the unique days (datetime64[D])
    strata: np.ndarray  # calendar-month stratum per day

    @classmethod
    def from_frame(
        cls, df: pd.DataFrame, group_col: str = "settle_date", label: str = "failed"
    ) -> EvalSet:
        codes, uniq = day_codes(df[group_col])
        return cls(df[label].to_numpy(dtype=np.int8), codes, uniq, month_strata(uniq))

    @property
    def n_days(self) -> int:
        return len(self.days)

    def describe(self) -> dict:
        return {
            "rows": int(len(self.y)),
            "fails": int(self.y.sum()),
            "fail_rate": float(self.y.mean()),
            "days": self.n_days,
            "months": int(self.strata.max()) + 1,
        }


@dataclass
class ModelEval:
    point: dict[str, float] = field(default_factory=dict)
    reps: dict[str, np.ndarray] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    counts: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class EvalResult:
    models: dict[str, ModelEval]
    scores: dict[str, np.ndarray]
    es: EvalSet
    B: int
    ci: float
    seed: int


def _day_sum(day: np.ndarray, n_days: int, values: np.ndarray) -> np.ndarray:
    return np.bincount(day, weights=values, minlength=n_days)


def evaluate_model(
    s: np.ndarray,
    es: EvalSet,
    W: np.ndarray,
    topk: list[float],
    n_bins: int,
    thresholds: dict[str, float],
) -> ModelEval:
    """Point estimates and bootstrap replicates (day weights ``W``) for one score vector."""
    out = ModelEval(thresholds=dict(thresholds))
    y = es.y.astype(np.float64)
    s = np.asarray(s, dtype=np.float64)
    n_days, B = es.n_days, W.shape[0]

    # ranking metrics need the row order: one pass over the sorted scores per replicate
    curve = RankCurve(es.y, s)
    tp, fp = curve.counts()
    out.point.update(
        pr_auc=ap_from_counts(tp, fp),
        roc_auc=roc_auc_from_counts(tp, fp),
        recall_at_p50=recall_at_precision_from_counts(tp, fp, 0.5),
    )
    day_sorted = es.day[curve.order]
    reps = np.empty((3, B))
    for b in range(B):
        tpb, fpb = curve.counts_sorted(W[b, day_sorted])
        reps[:, b] = (
            ap_from_counts(tpb, fpb),
            roc_auc_from_counts(tpb, fpb),
            recall_at_precision_from_counts(tpb, fpb, 0.5),
        )
    out.reps.update(pr_auc=reps[0], roc_auc=reps[1], recall_at_p50=reps[2])

    # everything else is a sum over days, so replicates are matrix products with W
    n_day = np.bincount(es.day, minlength=n_days).astype(np.float64)
    se_day = _day_sum(es.day, n_days, (s - y) ** 2)
    out.point["brier"] = float(se_day.sum() / n_day.sum())
    out.reps["brier"] = (W @ se_day) / (W @ n_day)

    for name, strategy in (("ece_mass", "quantile"), ("ece_width", "uniform")):
        idx = es.day * n_bins + ece_bins(s, n_bins, strategy)
        size = n_days * n_bins
        cnt = np.bincount(idx, minlength=size).reshape(n_days, n_bins).astype(np.float64)
        sum_s = np.bincount(idx, weights=s, minlength=size).reshape(n_days, n_bins)
        sum_y = np.bincount(idx, weights=y, minlength=size).reshape(n_days, n_bins)
        out.point[name] = ece_from_sums(cnt.sum(0), sum_s.sum(0), sum_y.sum(0))
        out.reps[name] = ece_from_sums(W @ cnt, W @ sum_s, W @ sum_y)

    for k in topk:
        daily = daily_topk(es.y, s, es.day, k)
        for key, value in daily.summary().items():
            out.point[f"{topk_name(k)}_{key}"] = value
        for key, value in daily.summary(W).items():
            out.reps[f"{topk_name(k)}_{key}"] = value

    yb = es.y.astype(bool)
    for rule, t in thresholds.items():
        if np.isnan(t):  # undefined (no threshold reaches the rule); +inf flags nothing
            for m in THRESHOLD_METRICS:
                out.point[f"{rule}:{m}"] = float("nan")
                out.reps[f"{rule}:{m}"] = np.full(B, np.nan)
            out.counts[rule] = dict.fromkeys(("tp", "fp", "tn", "fn"), float("nan"))
            continue
        flag = s >= t
        per_day = {
            "tp": _day_sum(es.day, n_days, (flag & yb).astype(float)),
            "fp": _day_sum(es.day, n_days, (flag & ~yb).astype(float)),
            "tn": _day_sum(es.day, n_days, (~flag & ~yb).astype(float)),
            "fn": _day_sum(es.day, n_days, (~flag & yb).astype(float)),
        }
        out.counts[rule] = {k: float(v.sum()) for k, v in per_day.items()}
        point = threshold_metrics(**out.counts[rule])
        rep = threshold_metrics(**{k: W @ v for k, v in per_day.items()})
        for m in THRESHOLD_METRICS:
            out.point[f"{rule}:{m}"] = point[m]
            out.reps[f"{rule}:{m}"] = rep[m]
    return out


def evaluate(
    scores: dict[str, np.ndarray],
    es: EvalSet,
    *,
    B: int,
    seed: int,
    ci: float,
    topk: list[float],
    n_bins: int,
    thresholds: dict[str, dict[str, float]],
) -> EvalResult:
    """Evaluate several score vectors on the same rows and the same bootstrap replicates."""
    W = day_weights(es.strata, B, seed)
    models = {
        name: evaluate_model(s, es, W, topk, n_bins, thresholds.get(name, {}))
        for name, s in scores.items()
    }
    return EvalResult(models, scores, es, B, ci, seed)


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
def metrics_table(result: EvalResult) -> pd.DataFrame:
    """Long table: model, metric, estimate, lo, hi (threshold metrics excluded)."""
    rows = []
    for model, ev in result.models.items():
        for metric, est in ev.point.items():
            if ":" in metric:
                continue
            lo, hi = percentile_ci(ev.reps[metric], result.ci)
            rows.append({"model": model, "metric": metric, "estimate": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def threshold_table(result: EvalResult) -> pd.DataFrame:
    """One row per model and threshold rule: threshold, counts and metrics with CIs."""
    rows = []
    for model, ev in result.models.items():
        for rule, t in ev.thresholds.items():
            row = {"model": model, "rule": rule, "threshold": t, **ev.counts[rule]}
            for m in THRESHOLD_METRICS:
                lo, hi = percentile_ci(ev.reps[f"{rule}:{m}"], result.ci)
                row.update({m: ev.point[f"{rule}:{m}"], f"{m}_lo": lo, f"{m}_hi": hi})
            rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(
    result: EvalResult,
    pairs: list[tuple[str, str]],
    metrics: list[str],
    alpha: float = 0.05,
    delong: bool = True,
) -> pd.DataFrame:
    """Paired differences (a - b) with bootstrap CIs and p-values, plus (``delong``) a DeLong
    row for ROC-AUC; Holm adjustment over all rows of the table (one family)."""
    rows = []
    for a, b in pairs:
        ea, eb = result.models[a], result.models[b]
        for metric in metrics:
            delta = ea.reps[metric] - eb.reps[metric]
            lo, hi = percentile_ci(delta, result.ci)
            rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "metric": metric,
                    "test": "paired bootstrap",
                    "a": ea.point[metric],
                    "b": eb.point[metric],
                    "diff": ea.point[metric] - eb.point[metric],
                    "lo": lo,
                    "hi": hi,
                    "p": paired_bootstrap_p(delta),
                }
            )
        if delong and b != NO_SKILL and a != NO_SKILL:
            d = delong_test(result.scores[a], result.scores[b], result.es.y, result.ci)
            rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "metric": "roc_auc",
                    "test": "DeLong",
                    "a": d["auc_a"],
                    "b": d["auc_b"],
                    "diff": d["diff"],
                    "lo": d["lo"],
                    "hi": d["hi"],
                    "p": d["p"],
                }
            )
    df = pd.DataFrame(rows)
    if len(df):
        # a bootstrap p of 0 only says p < 1/B: use 1/B in the adjustment (conservative)
        floor = np.where(df["test"] == "paired bootstrap", 1.0 / result.B, 0.0)
        p_adj_in = np.maximum(df["p"].fillna(1.0).to_numpy(), floor)
        df["p_holm"], df["reject"] = holm(p_adj_in, alpha)
    return df


def pr_curve_points(y: np.ndarray, s: np.ndarray, max_points: int = 400) -> pd.DataFrame:
    """Precision-recall curve at the distinct thresholds, thinned to about ``max_points``."""
    tp, fp = RankCurve(y, s).counts()
    keep = np.unique(np.r_[np.linspace(0, len(tp) - 1, max_points).astype(int), len(tp) - 1])
    tp, fp = tp[keep], fp[keep]
    return pd.DataFrame({"recall": tp / tp[-1], "precision": tp / (tp + fp)})
