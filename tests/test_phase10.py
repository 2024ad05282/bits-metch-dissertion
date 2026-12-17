"""Phase 10: the study experiments end to end on a synthetic pipeline with a fake TabPFN API (no
tokens are used, no real data is touched): the lock guard, the budget check, the daily-limit stop
and resume, equal data, time-respecting drift contexts, job reuse and the report."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import settlefail.evaluation.phase9 as p9
import settlefail.models.tabpfn as tp
from settlefail.cli import app
from settlefail.config import Config
from settlefail.evaluation.summary import build_summary_report
from settlefail.experiments import MODULES, ORDER, drift, run_experiment
from settlefail.experiments import cold_start as cs
from settlefail.experiments import common as c
from settlefail.experiments import learning_curve as lc
from settlefail.experiments.report import build_study_report
from test_phase9 import FakeAPI, _patch, build_pipeline  # tests/ is on sys.path

EXPERIMENTS = {
    "seeds": [0, 1],
    "learning_curve_sizes": [100, 300],
    "tabpfn_seeds": {300: [0]},
    "failure_rates": [0.3, 0.1],
    "failure_sweep_size": 150,
    "cold_start_col": "asset_class",
    "cold_start_rows": [0, 10, 20],
    "cold_start_base_rows": 150,
    "cold_start_seeds": [0],
    "drift_context_rows": 200,
    "context_selection": [[200, 0.3]],
    "threshold_rows": 300,
    "xgb_trials": 2,
    "approved_tokens": 10**9,
}


@pytest.fixture(scope="module")
def final_root(tmp_path_factory, dev_cfg) -> Config:
    """The synthetic Phase 4-8 pipeline after the one-time test run (fake API)."""
    cfg = build_pipeline(tmp_path_factory.mktemp("phase10"), dev_cfg, experiments=EXPERIMENTS)
    with pytest.MonkeyPatch.context() as mp:
        _patch(mp, FakeAPI(cfg, [], allow_test=True))
        assert p9.run_final(cfg, require_freeze=False)["complete"]
    return cfg


def _copy(cfg: Config, tmp_path, **experiments) -> Config:
    root = tmp_path / "root"
    shutil.copytree(cfg.root, root)
    data = cfg.to_dict()
    data["experiments"] = {**data["experiments"], **experiments}
    return Config(data, root=root)


@pytest.fixture
def cfg10(final_root, tmp_path) -> Config:
    return _copy(final_root, tmp_path)


def _scores(events: list) -> int:
    return sum(e[0] == "score" for e in events)


def test_cli_rejects_an_unknown_experiment() -> None:
    res = CliRunner().invoke(app, ["experiment", "nonsense", "--config", "configs/dev.yaml"])
    assert res.exit_code == 2


def test_every_experiment_refuses_before_the_test_run(cfg10) -> None:
    p9.lock_path(cfg10).unlink()
    for name in MODULES:
        with pytest.raises(p9.LockError, match="evaluate --final"):
            run_experiment(cfg10, name)
    assert not c.study_dir(cfg10).exists()


def test_the_budget_check_stops_before_any_call(final_root, tmp_path, monkeypatch) -> None:
    cfg = _copy(final_root, tmp_path, approved_tokens=1500)  # the sweep has 4 jobs of 1000
    events: list = []
    _patch(monkeypatch, FakeAPI(cfg, events, allow_test=True))
    with pytest.raises(tp.TabPFNCheckpoint, match="Checkpoint 6"):
        run_experiment(cfg, "failure-rate")
    assert [e[0] for e in events] == ["quote"]  # priced for free, nothing scored


def test_the_daily_limit_stops_and_a_rerun_resumes(cfg10, monkeypatch) -> None:
    events: list = []
    _patch(monkeypatch, FakeAPI(cfg10, events, allow_test=True))
    monkeypatch.setattr(tp, "tokens_logged_today", lambda cfg_: 1000 * _scores(events))
    cfg10["tabpfn_runtime"] = {**cfg10["tabpfn_runtime"], "daily_limit_tokens": 2500}
    first = run_experiment(cfg10, "failure-rate")
    assert not first["complete"] and first["stopped"]["reason"] == "daily_limit"
    assert _scores(events) == 2 and not c.summary_path(cfg10, "failure-rate").exists()
    cfg10["tabpfn_runtime"] = {**cfg10["tabpfn_runtime"], "daily_limit_tokens": 10**9}
    again = run_experiment(cfg10, "failure-rate")
    assert again["complete"] and _scores(events) == 4  # the first two jobs were reused
    assert c.spent_tokens(cfg10) == 4000


def test_study_end_to_end_with_a_fake_api(cfg10, monkeypatch) -> None:
    cfg = cfg10
    events: list = []
    api = FakeAPI(cfg, events, allow_test=True)
    _patch(monkeypatch, api)
    runs, new_calls = {}, {}
    for name in ORDER:
        api.train_contexts = name != "drift"  # drift contexts take in later known outcomes
        before = _scores(events)
        runs[name] = run_experiment(cfg, name)
        new_calls[name] = _scores(events) - before
        assert runs[name]["complete"], name
        assert c.summary_path(cfg, name).exists()
        assert (cfg.figures_dir / f"{c.figure_name(name)}.png").exists(), name
    study = c.load_study(cfg)

    # learning curve: equal data, fewer TabPFN seeds where configured, the full-train point
    m = pd.read_csv(cfg.tables_dir / "study_learning_curve_metrics.csv")
    pr = m[m["metric"] == "pr_auc"].set_index(["model", "size"])
    assert pr.loc[("tabpfn", 300), "seeds"] == 1 and pr.loc[("xgb", 300), "seeds"] == 2
    assert pr.loc[("tabpfn", 100), "seeds"] == 2
    n_train = len(study.y_train)
    assert {"lr", "xgb", "tabpfn"} == set(m.loc[m["size"] == n_train, "model"])
    jobs = pd.read_csv(cfg.tables_dir / "study_learning_curve_jobs.csv")
    assert sorted(jobs["context_rows"]) == [100, 100, 300]
    for k in (100, 300):
        rows = lc.rows_for(study, k, 0)
        assert len(np.unique(rows)) == k
        assert study.y_train[rows].sum() == round(k * study.pi)  # natural fail rate
    comp = pd.read_csv(cfg.tables_dir / "study_learning_curve_comparisons.csv")
    tx = comp[(comp["model_a"] == "tabpfn") & (comp["model_b"] == "xgb")]
    assert set(tx["size"]) == {100, 300, n_train} and tx["p_holm"].notna().all()
    assert set(tx.loc[tx["size"] == 300, "seeds"]) == {1}  # common seeds only

    # failure-rate sweep: exact shares
    fr = runs["failure-rate"]
    for key, share in fr["actual_shares"].items():
        rate = float(key.split("|")[0])
        assert share == pytest.approx(round(150 * rate) / 150)

    # cold start: the class is out of the base, the additions are nested rows of the class
    col = cfg["experiments"]["cold_start_col"]
    cls_col = study.train[col].astype(str).to_numpy()
    for j, cls in enumerate(cs.classes(study)):
        base, order = cs.rows_for(study, j, cls, 0)
        assert not (cls_col[base] == cls).any() and (cls_col[order] == cls).all()
        assert len(order) == 20 and len(base) == 150
    cold_jobs = pd.read_csv(cfg.tables_dir / "study_cold_start_jobs.csv")
    assert set(cold_jobs["context_rows"]) == {150, 160, 170}

    # drift: every context is known before its month starts; the rolling one takes in test rows
    pool = drift.load_pool(cfg)
    ctx = drift.contexts(study, pool)
    starts = drift.month_starts(study)
    for month, rows in ctx.items():
        assert len(rows) == 200
        assert pool["settle_date"].iloc[rows].max() < starts[month]
    later = [mo for mo in ctx if mo != min(ctx)]
    assert later and any((pool["split"].iloc[ctx[mo]] == "test").any() for mo in later)
    dcomp = pd.read_csv(cfg.tables_dir / "study_drift_comparisons.csv")
    assert {"equal data", "same model, other data"} == set(dcomp["data"])

    # context selection reuses the learning-curve and sweep jobs: only its own jobs are new
    assert new_calls["context-selection"] == 2  # [[200, 0.3]] x seeds 0, 1
    st = pd.read_csv(cfg.tables_dir / "study_context_selection_strategies.csv")
    assert {"full_train", "natural_100", "natural_300", "enriched_150_0.3", "enriched_200_0.3"} <= (
        set(st["strategy"])
    )
    assert runs["calibration"]["models"] and new_calls["calibration"] == 0
    assert c.spent_tokens(cfg) == 1000 * sum(new_calls.values())

    summary = build_summary_report(cfg).read_text(encoding="utf-8")
    for heading in ("## 2. Headline comparison on test", "### O2", "## 5. Index of figures"):
        assert heading in summary
    assert "D-001" in summary or "decisions.md` (0 entries)" in summary
    text = build_study_report(cfg).read_text(encoding="utf-8")
    for heading in ("## 1. Setup", "## 2. Learning curve", "## 5. Drift", "## 9. Draft"):
        assert heading in text
    assert "DRAFT for the student" in text and "not run yet" not in text
