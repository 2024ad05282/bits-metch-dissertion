"""Phase 5: multi-class metrics (against scikit-learn / statsmodels) and a reason-model smoke test."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from statsmodels.stats.contingency_tables import mcnemar

import settlefail.models.reason as reason
from settlefail.config import Config
from settlefail.data.load import SPLITS, split_path
from settlefail.evaluation.bootstrap import day_weights, month_strata
from settlefail.evaluation.multiclass import (
    confusion_counts,
    evaluate_multiclass,
    from_confusion,
    log_loss_terms,
    mcnemar_test,
)
from settlefail.evaluation.report import build_reason_report
from settlefail.features.preprocess import FeatureSpec, Preprocessor, get_model_inputs


def _probs(n: int = 700, k: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k))
    logits[np.arange(n), y] += 1.0
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return y, p


def test_confusion_metrics_match_sklearn() -> None:
    y, p = _probs()
    pred = p.argmax(1)
    out = from_confusion(confusion_counts(y, pred, 4))
    assert out["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert out["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert out["precision"] == pytest.approx(precision_score(y, pred, average=None))
    assert out["recall"] == pytest.approx(recall_score(y, pred, average=None))
    assert log_loss_terms(y, p).mean() == pytest.approx(log_loss(y, p, labels=range(4)))


def test_absent_class_gets_f1_zero() -> None:
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    out = from_confusion(confusion_counts(y, pred, 3))
    assert out["f1"][2] == 0.0
    assert out["macro_f1"] == pytest.approx(
        f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)
    )


@pytest.mark.parametrize("n_disc", [10, 60])
def test_mcnemar_matches_statsmodels(n_disc) -> None:
    rng = np.random.default_rng(n_disc)
    a = rng.random(500) < 0.7
    b = a.copy()
    flip = rng.choice(500, n_disc, replace=False)
    b[flip] = ~b[flip]
    got = mcnemar_test(a, b)
    table = [[(a & b).sum(), (a & ~b).sum()], [(~a & b).sum(), (~a & ~b).sum()]]
    ref = mcnemar(table, exact=n_disc < 25, correction=True)
    assert got["exact"] == (n_disc < 25)
    assert got["p"] == pytest.approx(ref.pvalue)


def test_multiclass_bootstrap_replicate_equals_resampled_rows() -> None:
    y, p = _probs(n=600, seed=4)
    rng = np.random.default_rng(1)
    day = np.sort(rng.integers(0, 10, 600))
    days = np.datetime64("2025-03-03") + np.arange(10) + np.repeat([0, 31], 5)
    strata = month_strata(days)
    ev = evaluate_multiclass(y, p, day, strata, list("abcd"), B=3, seed=0, ci=0.95)
    W = day_weights(strata, 3, 0)
    rows = np.concatenate([np.repeat(np.flatnonzero(day == d), int(W[2, d])) for d in range(10)])
    assert ev.reps["macro_f1"][2] == pytest.approx(
        f1_score(y[rows], p[rows].argmax(1), average="macro", labels=range(4))
    )
    assert ev.reps["log_loss"][2] == pytest.approx(log_loss(y[rows], p[rows], labels=range(4)))
    assert ev.point["accuracy"] == pytest.approx(accuracy_score(y, p.argmax(1)))
    assert len(ev.per_class) == 4 and ev.reliability["trades"].sum() == 600


def test_reason_model_runs_and_scores_every_trade(tmp_path, dev_cfg, make_trades) -> None:
    data = dev_cfg.to_dict()
    data["reason"].update(optuna_trials=2, max_estimators=20, early_stopping_rounds=5)
    data["xgb"]["device"] = "cpu"
    data["logreg"]["C_grid"] = [0.1, 1.0]
    data["evaluation"]["bootstrap_B"] = 20
    cfg = Config(data, root=tmp_path)
    starts = {
        "train": "2024-01-02",
        "val_tune": "2025-05-01",
        "val_cal": "2025-07-01",
        "test": "2025-09-01",
    }
    frames = {}
    for i, split in enumerate(SPLITS):
        frames[split] = make_trades(n=1500, seed=i, start=starts[split])
        path = split_path(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        frames[split].to_parquet(path, index=False)
    cfg.models_dir.mkdir(parents=True)
    pre = Preprocessor(FeatureSpec.from_config(cfg)).fit(get_model_inputs(frames["train"], cfg))
    joblib.dump(pre, cfg.models_dir / "preprocessor.joblib")

    summary = reason.run_reason(cfg)
    assert summary["selected"] in ("lr", "xgb")
    classes = cfg["targets"]["reason_classes"]
    for split in ("val_cal", "test"):
        out = pd.read_parquet(reason.score_path(cfg, split))
        assert len(out) == 1500  # every trade, not only failed ones
        cols = [f"p_reason_{c}" for c in classes]
        assert np.allclose(out[cols].sum(axis=1), 1.0)
        for m in ("lr", "xgb"):
            assert np.allclose(out[[f"{c}_{m}" for c in cols]].sum(axis=1), 1.0)
        assert not {"failed", "fail_reason", "scenario_mask"} & set(out.columns)
    text = build_reason_report(cfg).read_text(encoding="utf-8")
    for n in range(1, 6):
        assert f"\n## {n}. " in text
