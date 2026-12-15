"""Smoke test: Phase 4 (preprocessor, both baselines, evaluation, report) on synthetic splits."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

import settlefail.models.baselines as baselines
from settlefail.config import Config
from settlefail.data.load import SPLITS, split_path
from settlefail.evaluation.report import build_results_report


def test_baselines_run_end_to_end_without_touching_test(
    tmp_path, dev_cfg, make_trades, monkeypatch
) -> None:
    data = dev_cfg.to_dict()
    data["xgb"].update(optuna_trials=2, max_estimators=30, early_stopping_rounds=5, device="cpu")
    data["logreg"]["C_grid"] = [0.1, 1.0]
    data["evaluation"]["bootstrap_B"] = 20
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
        make_trades(n=800, seed=i, start=starts[split]).to_parquet(path, index=False)

    loaded = []
    real_load = baselines.load_split

    def spy(cfg_, split, *args, **kwargs):
        loaded.append(split)
        return real_load(cfg_, split, *args, **kwargs)

    monkeypatch.setattr(baselines, "load_split", spy)
    summary = baselines.run_baselines(cfg)
    assert "test" not in loaded  # rule 4: test is scored only after the freeze

    for split in ("val_tune", "val_cal"):
        scores = pd.read_parquet(baselines.score_path(cfg, split))
        assert list(scores.columns) == ["trade_id", "p_fail_lr", "p_fail_xgb"]
        assert len(scores) == 800
        assert scores[["p_fail_lr", "p_fail_xgb"]].stack().between(0, 1).all()
    assert not baselines.score_path(cfg, "test").exists()

    pre = joblib.load(cfg.models_dir / "preprocessor.joblib")
    forbidden = set(cfg["features"]["forbidden"])
    assert set(pre.source_features("xgb")) <= set(pre.spec.features)
    assert not forbidden & set(pre.source_features("lr"))
    assert summary["design_columns"]["xgb"] == len(pre.feature_names("xgb"))
    assert summary["xgb"]["device"] == "cpu"
    assert summary["headline"]["no_skill"] == np.float64(summary["val_cal"]["fail_rate"])

    metrics = pd.read_csv(cfg.tables_dir / "baselines_val_cal_metrics.csv")
    assert set(metrics["model"]) == {"no_skill", "lr", "xgb"}
    assert (metrics["lo"] <= metrics["estimate"] + 1e-9).all()

    text = build_results_report(cfg).read_text(encoding="utf-8")
    for n in range(1, 5):
        assert f"\n## {n}. " in text
    for name in ("baselines_lr_c_curve", "baselines_xgb_optuna_history", "baselines_pr_curves"):
        assert (cfg.figures_dir / f"{name}.png").exists()
