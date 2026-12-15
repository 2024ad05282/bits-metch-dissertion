"""Phase 4/9 metric definitions, checked against scikit-learn and brute force."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from settlefail.evaluation.bootstrap import day_weights, month_strata, percentile_ci
from settlefail.evaluation.harness import EvalSet, evaluate, evaluate_model
from settlefail.evaluation.metrics import (
    brier,
    choose_thresholds,
    confusion,
    ece,
    ece_bins,
    pr_auc,
    recall_at_precision,
    roc_auc,
    threshold_metrics,
)
from settlefail.evaluation.stats import paired_bootstrap_p
from settlefail.evaluation.topk import daily_topk, n_flagged


def _data(n: int = 3000, seed: int = 0, ties: bool = True):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.08).astype(np.int8)
    s = rng.random(n) + 0.6 * y
    if ties:
        s = np.round(s, 2)  # many tied scores
    return y, s


@pytest.mark.parametrize("ties", [True, False])
def test_ranking_metrics_match_sklearn(ties) -> None:
    y, s = _data(ties=ties)
    assert pr_auc(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_integer_weights_equal_replicated_rows() -> None:
    y, s = _data(n=800)
    w = np.random.default_rng(1).integers(0, 4, len(y)).astype(float)
    rep = np.repeat(np.arange(len(y)), w.astype(int))
    assert pr_auc(y, s, w) == pytest.approx(average_precision_score(y[rep], s[rep]), abs=1e-12)
    assert roc_auc(y, s, w) == pytest.approx(roc_auc_score(y[rep], s[rep]), abs=1e-12)
    assert brier(y, s / 2, w) == pytest.approx(brier_score_loss(y[rep], s[rep] / 2), abs=1e-12)
    assert recall_at_precision(y, s, 0.5, w) == recall_at_precision(y[rep], s[rep], 0.5)


def _brute_thresholds(y, s):
    best = {"f1_max": (-1, None), "youden": (-2, None), "precision_50": (-1, None)}
    pos, neg = y.sum(), (1 - y).sum()
    for t in sorted(set(s), reverse=True):  # highest threshold first: ties keep it
        flag = s >= t
        tp, fp = (flag & (y == 1)).sum(), (flag & (y == 0)).sum()
        f1 = 2 * tp / (2 * tp + fp + (pos - tp))
        j = tp / pos - fp / neg
        if f1 > best["f1_max"][0]:
            best["f1_max"] = (f1, t)
        if j > best["youden"][0]:
            best["youden"] = (j, t)
        if tp >= 0.5 * (tp + fp) and tp / pos > best["precision_50"][0]:
            best["precision_50"] = (tp / pos, t)
    return {k: v[1] for k, v in best.items()}, best["precision_50"][0]


def test_thresholds_and_recall_at_precision_match_brute_force() -> None:
    y, s = _data(n=600, seed=3)
    expected, rec50 = _brute_thresholds(y, s)
    got = choose_thresholds(y, s)
    for rule in ("f1_max", "youden", "precision_50"):
        assert got[rule] == pytest.approx(expected[rule])
    assert recall_at_precision(y, s, 0.5) == pytest.approx(max(rec50, 0.0))


def test_precision_50_undefined_when_never_reached() -> None:
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0])
    s = np.array([0.1, 0.9, 0.8, 0.7, 0.2, 0.3, 0.4, 0.5])  # fails ranked last
    assert math.isnan(choose_thresholds(y, s)["precision_50"])
    assert recall_at_precision(y, s, 0.5) == 0.0


def test_threshold_metrics_and_no_skill_row() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.1])
    c = confusion(y, s, 0.5)
    assert c == {"tp": 1, "fp": 1, "tn": 3, "fn": 1}
    m = threshold_metrics(**c)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["specificity"] == 0.75 and m["balanced_accuracy"] == 0.625
    none = threshold_metrics(**confusion(y, s, math.inf))  # "always predict no-fail"
    assert math.isnan(none["precision"]) and none["recall"] == 0 and none["f1"] == 0
    assert none["accuracy"] == pytest.approx(4 / 6)


@pytest.mark.parametrize("strategy", ["quantile", "uniform"])
def test_ece_matches_calibration_curve(strategy) -> None:
    rng = np.random.default_rng(5)
    s = rng.beta(1, 12, 5000)
    y = (rng.random(5000) < s * 1.3).astype(int)
    bins = ece_bins(s, 15, strategy)
    frac, mean = calibration_curve(y, s, n_bins=15, strategy=strategy)
    counts = np.bincount(bins, minlength=15)
    counts = counts[counts > 0]
    expected = np.sum(counts / counts.sum() * np.abs(frac - mean))
    assert ece(y, s, bins, 15) == pytest.approx(expected, abs=1e-12)


def test_n_flagged_is_robust_to_float_error() -> None:
    assert list(n_flagged(0.07, np.array([100, 1, 150]))) == [7, 1, 11]


def test_topk_ties_are_shared_and_constant_score_is_no_skill() -> None:
    # one day, 10 trades, top 20% = 2 flagged
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.array([0.9, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    d = daily_topk(y, s, np.zeros(10, dtype=int), 0.2)
    # trade 0 is flagged; one of the three tied at 0.5 (one of them a fail) is flagged
    assert d.captured[0] == pytest.approx(1 + 1 / 3)
    out = d.summary()
    assert out["capture"] == pytest.approx((4 / 3) / 3)
    assert out["precision"] == pytest.approx((4 / 3) / 2)
    const = daily_topk(y, np.ones(10), np.zeros(10, dtype=int), 0.2).summary()
    assert const["capture"] == pytest.approx(0.2)


def test_topk_brute_force_on_several_days() -> None:
    rng = np.random.default_rng(7)
    day = np.repeat(np.arange(6), [40, 55, 61, 30, 80, 47])
    y = (rng.random(len(day)) < 0.1).astype(int)
    s = rng.random(len(day)) + 0.5 * y  # no ties
    d = daily_topk(y, s, day, 0.05)
    cap = flagged = 0
    for k in range(6):
        idx = np.flatnonzero(day == k)
        top = idx[np.argsort(-s[idx])][: math.ceil(0.05 * len(idx))]
        cap += y[top].sum()
        flagged += len(top)
    out = d.summary()
    assert out["capture"] == pytest.approx(cap / y.sum())
    assert out["precision"] == pytest.approx(cap / flagged)


def test_day_weights_resample_within_months() -> None:
    days = np.array(
        ["2025-01-02", "2025-01-03", "2025-01-06", "2025-02-03", "2025-02-04"],
        dtype="datetime64[D]",
    )
    strata = month_strata(days)
    assert list(strata) == [0, 0, 0, 1, 1]
    W = day_weights(strata, B=500, seed=3)
    assert (W[:, :3].sum(axis=1) == 3).all() and (W[:, 3:].sum(axis=1) == 2).all()
    assert np.array_equal(W, day_weights(strata, B=500, seed=3))  # seeded
    assert W.mean() == pytest.approx(1.0, abs=0.05)


def test_bootstrap_replicate_equals_metric_on_the_resampled_rows() -> None:
    rng = np.random.default_rng(11)
    day = np.sort(rng.integers(0, 12, 900))
    days = np.datetime64("2025-03-03") + np.arange(12) + np.repeat([0, 30], 6)
    es = EvalSet((rng.random(900) < 0.1).astype(np.int8), day, days, month_strata(days))
    s = (rng.random(900) + 0.4 * es.y) / 1.4  # probabilities in [0, 1]
    W = day_weights(es.strata, B=3, seed=0)
    ev = evaluate_model(s, es, W, [0.05], 15, {"f1_max": 0.6})
    rows = np.concatenate([np.repeat(np.flatnonzero(day == d), int(W[1, d])) for d in range(12)])
    assert ev.reps["pr_auc"][1] == pytest.approx(average_precision_score(es.y[rows], s[rows]))
    assert ev.reps["roc_auc"][1] == pytest.approx(roc_auc_score(es.y[rows], s[rows]))
    assert ev.reps["brier"][1] == pytest.approx(brier_score_loss(es.y[rows], s[rows]))
    flag = s[rows] >= 0.6
    tp = (flag & (es.y[rows] == 1)).sum()
    assert ev.reps["f1_max:precision"][1] == pytest.approx(tp / flag.sum())


def test_paired_bootstrap_p_and_percentile_ci() -> None:
    assert paired_bootstrap_p(np.array([0.1, 0.2, 0.3, -0.1])) == pytest.approx(0.5)
    assert paired_bootstrap_p(np.ones(100)) == 0.0
    assert paired_bootstrap_p(np.r_[np.ones(50), -np.ones(50)]) == 1.0
    lo, hi = percentile_ci(np.arange(1001, dtype=float), 0.95)
    assert (lo, hi) == pytest.approx((25.0, 975.0))


def test_evaluate_pairs_models_on_identical_resamples() -> None:
    rng = np.random.default_rng(2)
    day = np.sort(rng.integers(0, 20, 2000))
    days = np.datetime64("2025-05-01") + np.arange(20)
    es = EvalSet((rng.random(2000) < 0.1).astype(np.int8), day, days, month_strata(days))
    s = rng.random(2000) + 0.5 * es.y
    res = evaluate(
        {"a": s, "b": s.copy()}, es, B=50, seed=0, ci=0.95, topk=[0.02], n_bins=15, thresholds={}
    )
    assert np.array_equal(res.models["a"].reps["pr_auc"], res.models["b"].reps["pr_auc"])
