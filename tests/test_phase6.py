"""Phase 6: calibration (Platt, isotonic, day-blocked cross-fitting) and TreeSHAP explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from scipy.special import expit

from settlefail.config import Config
from settlefail.data.load import SPLITS, split_path
from settlefail.evaluation.report import build_calibration_report
from settlefail.features.preprocess import FeatureSpec
from settlefail.models import baselines, phase6
from settlefail.models.calibration import Isotonic, Platt, cross_fit, day_folds, logit
from settlefail.models.explain import aggregation_matrix, shap_by_feature, top_features


def test_platt_recovers_a_known_logit_line() -> None:
    rng = np.random.default_rng(0)
    p_raw = rng.uniform(0.01, 0.9, 200_000)
    y = rng.random(len(p_raw)) < expit(0.6 * logit(p_raw) - 1.5)
    cal = Platt().fit(p_raw, y)
    assert cal.a == pytest.approx(0.6, abs=0.03)
    assert cal.b == pytest.approx(-1.5, abs=0.03)


def test_isotonic_is_monotone_and_never_0_or_1() -> None:
    rng = np.random.default_rng(1)
    p = rng.random(2000)
    y = rng.random(2000) < p**3
    out = Isotonic().fit(p, y).predict(np.sort(p))
    assert (np.diff(out) >= 0).all()
    assert out.min() > 0 and out.max() < 1


def test_day_folds_keep_days_whole_and_balanced() -> None:
    day = np.repeat(np.arange(23), 50)
    folds = day_folds(day, 5, seed=3)
    for d in range(23):
        assert len(set(folds[day == d])) == 1
    days_per_fold = np.bincount(folds[::50], minlength=5)
    assert days_per_fold.max() - days_per_fold.min() <= 1


def test_cross_fit_never_uses_a_fold_to_calibrate_itself() -> None:
    rng = np.random.default_rng(2)
    p = rng.random(1000)
    y = (rng.random(1000) < 0.2).astype(float)
    folds = np.repeat(np.arange(5), 200)
    y_leak = y.copy()
    y_leak[folds == 0] = 1.0  # change only fold 0's labels
    a, b = cross_fit(p, y, folds, "platt"), cross_fit(p, y_leak, folds, "platt")
    assert np.allclose(a[folds == 0], b[folds == 0])  # fold 0 is scored without its labels
    assert not np.allclose(a[folds == 1], b[folds == 1])


def test_aggregation_sums_onehot_columns_per_feature() -> None:
    M = aggregation_matrix(["x", "c", "c", "c", "z"], ["x", "c", "z"])
    contrib = np.array([[1.0, 0.5, -0.25, 0.0, 2.0]])
    assert np.allclose(contrib @ M, [[1.0, 0.25, 2.0]])


def test_shap_by_feature_adds_up_to_the_margin_and_top_features_order() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(500, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 2] > 0.5).astype(float)
    booster = xgb.train(
        {"objective": "binary:logistic", "max_depth": 3, "verbosity": 0}, xgb.DMatrix(X, y), 20
    )
    shap, bias = shap_by_feature(booster, X, ["a", "b", "b", "c"], ["a", "b", "c"])
    margin = booster.predict(xgb.DMatrix(X), output_margin=True)
    assert np.allclose(shap.sum(1) + bias, margin, atol=1e-4)
    raw = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": pd.Categorical(["u"] * 500)})
    top = top_features(shap, raw, ["a", "b", "c"], top_n=2)
    i = int(np.argmax(np.abs(shap[:, 0])))
    first = int(np.argmax(np.abs(shap[i])))
    assert top.loc[i, "shap_top1_feature"] == ["a", "b", "c"][first]
    assert top.loc[i, "shap_top1_contrib"] == pytest.approx(shap[i, first])
    assert abs(top["shap_top1_contrib"]).ge(abs(top["shap_top2_contrib"])).all()


def test_calibrate_and_explain_run_on_synthetic_splits(tmp_path, dev_cfg, make_trades) -> None:
    data = dev_cfg.to_dict()
    data["xgb"].update(optuna_trials=2, max_estimators=30, early_stopping_rounds=5, device="cpu")
    data["logreg"]["C_grid"] = [0.1]
    data["evaluation"]["bootstrap_B"] = 20
    data["explain"]["beeswarm_sample_rows"] = 300
    cfg = Config(data, root=tmp_path)
    starts = {
        "train": "2024-01-02",
        "val_tune": "2025-05-01",
        "val_cal": "2025-07-01",
        "test": "2025-09-01",
    }
    for i, split in enumerate(SPLITS):
        path = split_path(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        make_trades(n=900, seed=i, start=starts[split]).to_parquet(path, index=False)
    baselines.run_baselines(cfg)

    summary = phase6.run_calibration(cfg)
    assert set(summary["selected"].values()) <= {"platt", "isotonic"}
    cal = pd.read_parquet(phase6.calibrated_path(cfg))
    assert len(cal) == 900 and cal[["p_fail_lr", "p_fail_xgb"]].stack().between(0, 1).all()
    assert (cfg.models_dir / "thresholds.json").exists()

    ex = phase6.run_explain(cfg)
    assert max(ex["max_additivity_error"].values()) < 1e-3
    for split in ("val_cal", "test"):
        top = pd.read_parquet(phase6.shap_path(cfg, split))
        assert len(top) == 900
        assert set(top["shap_top1_feature"]) <= set(FeatureSpec.from_config(cfg).features)
    text = build_calibration_report(cfg).read_text(encoding="utf-8")
    for n in range(1, 5):
        assert f"\n## {n}. " in text
