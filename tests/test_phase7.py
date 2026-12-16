"""Phase 7: context strategies, prior correction, the job cache and guards, and an end-to-end run
of ``tabpfn-score`` against a fake API (no tokens are used)."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import settlefail.models.phase7 as p7
import settlefail.models.tabpfn as tp
from settlefail.config import Config
from settlefail.data.load import SPLITS, split_path
from settlefail.evaluation.report import build_results_report
from settlefail.features.preprocess import FeatureSpec, get_model_inputs
from settlefail.models import baselines, phase6
from settlefail.models.context import (
    allocate,
    failure_enriched,
    nearest_neighbour,
    prior_correct,
)


# --------------------------------------------------------------------------------------
# context strategies
# --------------------------------------------------------------------------------------
def test_prior_correction_is_identity_at_the_same_rate_and_inverts() -> None:
    p = np.linspace(0.001, 0.999, 50)
    assert np.allclose(prior_correct(p, 0.03, 0.03), p)
    there = prior_correct(p, pi=0.03, pi_c=0.3)
    assert (there < p).all()  # an enriched context overstates P(fail)
    assert np.allclose(prior_correct(there, pi=0.3, pi_c=0.03), p)
    assert (np.diff(there) > 0).all()  # monotone: the ranking is unchanged


def test_allocate_is_proportional_and_exact() -> None:
    take = allocate(np.array([500, 300, 200]), 7)
    assert take.sum() == 7 and (take <= np.array([500, 300, 200])).all()
    assert list(allocate(np.array([10, 10]), 4)) == [2, 2]


def test_failure_enriched_hits_the_rate_and_stays_stratified() -> None:
    rng = np.random.default_rng(0)
    n = 10_000
    y = np.zeros(n, dtype=np.int8)
    y[rng.choice(n, 500, replace=False)] = 1
    strata = rng.integers(0, 4, n)
    ctx = failure_enriched(y, strata, 1000, 0.3, np.random.default_rng(1))
    assert ctx is not None and len(ctx.rows) == 1000 and len(set(ctx.rows)) == 1000
    assert y[ctx.rows].sum() == 300
    fails = np.flatnonzero(y == 1)
    expected = 300 * np.bincount(strata[fails], minlength=4) / len(fails)
    got = np.bincount(strata[ctx.rows[y[ctx.rows] == 1]], minlength=4)
    assert np.all(np.abs(got - expected) <= 1)
    assert failure_enriched(y, strata, 1000, 0.6, np.random.default_rng(1)) is None


def test_nearest_neighbour_contexts_are_topped_up_and_record_the_natural_share() -> None:
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(5000, 6)).astype(np.float32)
    y = (rng.random(5000) < 0.03).astype(np.int8)
    labels, ctxs = nearest_neighbour(Z, y, Z[:400], 200, 3, 0.10, seed=0)
    assert len(labels) == 400 and {c.cluster for c in ctxs} == set(np.unique(labels))
    for c in ctxs:
        assert len(c.rows) == 200 and len(set(c.rows)) == 200
        assert y[c.rows].mean() >= 0.10
        assert c.meta["natural_fail_share"] <= y[c.rows].mean()
        assert c.meta["scored_rows"] == int((labels == c.cluster).sum())


def test_radius_method_takes_both_classes_from_one_radius() -> None:
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(20_000, 5)).astype(np.float32)
    y = (rng.random(20_000) < 0.01).astype(np.int8)
    labels, ctxs = nearest_neighbour(Z, y, Z[:300], 500, 2, 0.10, seed=1, method="radius")
    for c in ctxs:
        assert len(c.rows) == 500 and len(set(c.rows)) == 500
        assert y[c.rows].sum() == 50  # ceil(0.10 * 500) nearest fails
        centre = Z[:300][labels == c.cluster].mean(0)
        dist = ((Z[c.rows] - centre) ** 2).sum(1)
        # the non-fails are spread over the same ball as the fails, not packed at the centre
        assert np.median(dist[y[c.rows] == 0]) > 0.5 * np.median(dist[y[c.rows] == 1])
        m = c.meta
        assert m["method"] == "radius" and m["ball_fails"] >= 50
        assert m["natural_fail_share"] == pytest.approx(m["ball_fails"] / m["ball_rows"])
    with pytest.raises(ValueError):
        nearest_neighbour(Z, y, Z[:300], 500, 2, 0.10, seed=1, method="other")


# --------------------------------------------------------------------------------------
# wrapper guards
# --------------------------------------------------------------------------------------
def _cfg(tmp_path, dev_cfg) -> Config:
    return Config(dev_cfg.to_dict(), root=tmp_path)


def test_tokens_logged_today_counts_only_today_utc(tmp_path, dev_cfg) -> None:
    cfg = _cfg(tmp_path, dev_cfg)
    now = datetime(2026, 12, 15, 18, 0, tzinfo=UTC)
    rows = [
        [now.isoformat(), "dev", "a", "predict", 10, 20, 1.0, 5000],
        [(now - timedelta(days=1)).isoformat(), "dev", "b", "predict", 10, 20, 1.0, 7000],
        [now.isoformat(), "dev", "c", "fit", 10, 20, 1.0, ""],
    ]
    for folder in ("outputs/dev", "outputs"):
        path = tmp_path / folder / "tabpfn_usage.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=tp.USAGE_COLUMNS).to_csv(path, index=False)
    assert tp.tokens_logged_today(cfg, now=now) == 10_000  # both modes, today only


def test_score_job_reuses_a_finished_job_without_calling_the_api(
    tmp_path, dev_cfg, make_trades, monkeypatch
) -> None:
    cfg = _cfg(tmp_path, dev_cfg)
    X = get_model_inputs(make_trades(n=40), cfg)
    y = np.arange(40) % 2
    name = tp.job_name(cfg, "lbl", X, y, X)
    assert name != tp.job_name(cfg, "lbl", X, 1 - y, X)  # the labels are part of the key
    out = tp.job_dir(cfg, name)
    out.mkdir(parents=True)
    pd.DataFrame({"p_0": np.full(40, 0.8), "p_1": np.full(40, 0.2)}).to_parquet(
        out / "proba.parquet", index=False
    )
    (out / "result.json").write_text(json.dumps({"status": "ok", "job": name}), "utf-8")

    def no_api(*a, **k):
        raise AssertionError("the API must not be called for a finished job")

    monkeypatch.setattr(tp, "run_worker", no_api)
    p, result = tp.score_job(cfg, "lbl", X, y, X)
    assert result["reused"] and np.allclose(p, 0.2)


def test_score_job_never_retries_a_large_job_after_a_failed_predict(
    tmp_path, dev_cfg, make_trades, monkeypatch
) -> None:
    cfg = _cfg(tmp_path, dev_cfg)
    X = get_model_inputs(make_trades(n=20), cfg)
    calls = []

    def failing_worker(cfg_, out):
        calls.append(out)
        result = {
            "job": out.name,
            "status": "error",
            "message": "ReadTimeout: the read operation timed out",
            "predict_started": True,
            "estimate": {"tokens": 3_000_000},
            "calls": [],
        }
        (out / "result.json").write_text(json.dumps(result), "utf-8")
        return result

    monkeypatch.setattr(tp, "run_worker", failing_worker)
    with pytest.raises(tp.TabPFNCheckpoint) as exc:
        tp.score_job(cfg, "big", X, np.arange(20) % 2, X)
    assert exc.value.status == "charged_unknown" and len(calls) == 1


# --------------------------------------------------------------------------------------
# end to end with a fake API
# --------------------------------------------------------------------------------------
STARTS = {
    "train": "2024-01-02",
    "val_tune": "2025-05-01",
    "val_cal": "2025-07-01",
    "test": "2025-09-01",
}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory, dev_cfg):
    """Synthetic splits whose label depends on one feature, plus Phase 4 and 6 outputs."""
    from conftest import synthetic_trades  # tests/ is on sys.path (pytest prepend mode)

    root = tmp_path_factory.mktemp("phase7")
    data = dev_cfg.to_dict()
    data["xgb"].update(optuna_trials=2, max_estimators=30, early_stopping_rounds=5, device="cpu")
    data["logreg"]["C_grid"] = [0.1]
    data["evaluation"]["bootstrap_B"] = 20
    data["tabpfn"].update(context_sizes=[100, 300], nn_clusters=2)
    data["tabpfn_runtime"].update(
        timing_context_rows=200,
        timing_score_rows=50,
        val_tune_sample_rows=600,
        nn_context_sizes=[100],
        retries=0,
    )
    cfg = Config(data, root=root)
    for i, split in enumerate(SPLITS):
        df = synthetic_trades(dev_cfg, n=900, seed=i, start=STARTS[split])
        noise = np.random.default_rng(10 + i).normal(0, 1.5, len(df))
        df["failed"] = (df["ssi_age_days"].fillna(0).to_numpy() + noise > 7).astype(np.int8)
        path = split_path(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    baselines.run_baselines(cfg)
    phase6.run_calibration(cfg)
    return cfg


@pytest.fixture
def cfg7(prepared, tmp_path) -> Config:
    root = tmp_path / "root"
    shutil.copytree(prepared.root, root)
    return Config(prepared.to_dict(), root=root)


def _row_hashes(df: pd.DataFrame) -> set[int]:
    return set(pd.util.hash_pandas_object(df, index=False).to_numpy().tolist())


class FakeAPI:
    """Stands in for the worker: quotes every job at ``tokens`` and scores with a fixed rule
    (the full-train context gets uninformative scores, every other context informative ones)."""

    def __init__(self, cfg: Config, tokens: int = 1000, limit: int = 10**9) -> None:
        self.tokens, self.limit = tokens, limit
        X_train = get_model_inputs(pd.read_parquet(split_path(cfg, "train")), cfg)
        self.n_train = len(X_train)
        self.train = _row_hashes(X_train)
        self.val = set()
        for s in ("val_tune", "val_cal"):
            self.val |= _row_hashes(get_model_inputs(pd.read_parquet(split_path(cfg, s)), cfg))
        self.test = _row_hashes(get_model_inputs(pd.read_parquet(split_path(cfg, "test")), cfg))
        self.features = FeatureSpec.from_config(cfg).features
        self.scored: list[str] = []
        self.quotes = 0

    @staticmethod
    def rule(X: pd.DataFrame) -> np.ndarray:
        z = X["ssi_age_days"].fillna(0).to_numpy(dtype=np.float64)
        return np.clip(1 / (1 + np.exp(-(z - 7))), 1e-4, 1 - 1e-4)

    def __call__(self, cfg_, out):
        job = json.loads((out / "job.json").read_text(encoding="utf-8"))
        now = datetime.now(UTC).isoformat(timespec="seconds")
        if job.get("quote_only"):
            self.quotes += 1
            result = {
                "job": job["name"],
                "status": "ok",
                "calls": [],
                "quotes": [{**q, "tokens": self.tokens} for q in job["quotes"]],
                "usage_before": {"used": 0, "limit": self.limit},
            }
        else:
            X_ctx = pd.read_parquet(out / "X_ctx.parquet")
            X_score = pd.read_parquet(out / "X_score.parquet")
            assert tuple(X_ctx.columns) == self.features == tuple(X_score.columns)
            assert _row_hashes(X_ctx) <= self.train  # contexts come from train rows only
            scored = _row_hashes(X_score)
            assert scored <= self.val and not scored & self.test  # never a test row
            if len(X_ctx) == self.n_train:
                p = np.random.default_rng(len(X_score)).uniform(0.05, 0.15, len(X_score))
            else:
                p = self.rule(X_score)
            pd.DataFrame({"p_0": 1 - p, "p_1": p}).to_parquet(out / "proba.parquet", index=False)
            calls = [
                {"call": c, "rows": n, "features": 20, "seconds": 0.5, "at": now}
                for c, n in (("fit", len(X_ctx)), ("predict", len(X_score)))
            ]
            result = {
                "job": job["name"],
                "status": "ok",
                "versions": {"tabpfn-client": "0.11.2"},
                "estimate": {"tokens": self.tokens, "pricing_version": "test"},
                "calls": calls,
                "tokens_used": self.tokens,
                "finished_at": now,
                "local": {"wall_seconds": 1.0, "worker_peak_mem_mb": 50.0},
            }
            self.scored.append(job["name"])
        (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return result


def _patch(monkeypatch, api: FakeAPI) -> list[str]:
    loaded: list[str] = []
    real_load = p7.load_split

    def spy(cfg_, split, *args, **kwargs):
        loaded.append(split)
        return real_load(cfg_, split, *args, **kwargs)

    monkeypatch.setattr(p7, "load_split", spy)
    monkeypatch.setattr(tp, "env_status", lambda root, env: {"token_set": True})
    monkeypatch.setattr(tp, "worker_python", lambda cfg_: cfg_.root / "python")
    monkeypatch.setattr(tp, "run_worker", api)
    return loaded


def test_tabpfn_score_end_to_end_with_a_fake_api(cfg7, monkeypatch) -> None:
    cfg = cfg7
    api = FakeAPI(cfg)
    loaded = _patch(monkeypatch, api)

    summary = p7.run_tabpfn(cfg)

    assert "test" not in loaded  # rule 4
    assert summary["complete"] and summary["stopped"] is None
    assert summary["best_strategy"] not in (None, p7.FULL)  # full_train got noise scores
    assert summary["best_on_val_cal"] == "done"
    n_scored = len(api.scored)
    assert any(name.startswith(p7.VAL_CAL_PREFIX) for name in api.scored)

    vt = pd.read_parquet(p7.score_path(cfg, "val_tune_sample"))
    assert len(vt) == 600 and vt.drop(columns="trade_id").stack().between(0, 1).all()
    # failure-enriched scores are prior-corrected from the context's fail share to the train rate
    jobs = pd.read_csv(cfg.tables_dir / "tabpfn_jobs.csv")
    fe = jobs[jobs["strategy"] == "failure_enriched"].iloc[0]
    vt_rows = pd.read_parquet(split_path(cfg, "val_tune")).set_index("trade_id")
    X = get_model_inputs(vt_rows.loc[vt["trade_id"]].reset_index(), cfg)
    pi = summary["train"]["fail_rate"]
    expected = prior_correct(FakeAPI.rule(X), pi=pi, pi_c=fe["context_fail_share"])
    assert np.allclose(vt[f"p_fail_{fe['group']}"], expected)

    vc = pd.read_parquet(p7.score_path(cfg, "val_cal"))
    assert len(vc) == 900
    for col in ("p_fail_tabpfn_raw", "p_fail_tabpfn", "p_fail_tabpfn_best"):
        assert vc[col].between(0, 1).all()
    cal = pd.read_parquet(phase6.calibrated_path(cfg))
    assert np.array_equal(vc["fold"], cal["fold"])  # the same day folds as Phase 6
    comps = pd.read_csv(cfg.tables_dir / "tabpfn_val_cal_comparisons.csv")
    assert set(comps["data"]) == {"equal data", "practical"}
    assert set(comps.loc[comps["model_a"] == "tabpfn", "model_b"]) == {"xgb", "lr"}
    for name in ("tabpfn_strategies_val_tune", "tabpfn_val_cal_pr_curves", "tabpfn_reliability"):
        assert (cfg.figures_dir / f"{name}.png").exists()

    text = build_results_report(cfg).read_text(encoding="utf-8")
    for heading in ("## 5. TabPFN (Phase 7)", "### 5.2", "### 5.3", "### 5.4", "### 5.5"):
        assert heading in text
    assert "Partial run" not in text

    # a second run reuses every finished job: no API call at all
    api.quotes = 0
    again = p7.run_tabpfn(cfg)
    assert len(api.scored) == n_scored and api.quotes == 0
    assert again["tokens"]["charged_this_run"] == 0 and again["complete"]


def test_daily_limit_stops_before_any_paid_call(cfg7, monkeypatch) -> None:
    cfg = cfg7
    api = FakeAPI(cfg, tokens=1000)
    _patch(monkeypatch, api)
    daily = int(cfg["tabpfn_runtime"]["daily_limit_tokens"])
    path = cfg.outputs_dir / "tabpfn_usage.csv"
    now = datetime.now(UTC).isoformat(timespec="seconds")
    pd.DataFrame(
        [[now, "dev", "earlier", "predict", 1, 20, 1.0, daily - 500]], columns=tp.USAGE_COLUMNS
    ).to_csv(path, index=False)

    summary = p7.run_tabpfn(cfg)

    assert api.scored == [] and api.quotes == 1  # quoted (free), nothing scored
    assert not summary["complete"] and summary["stopped"]["reason"] == "daily_limit"
    assert summary["val_cal"] is None
    text = build_results_report(cfg).read_text(encoding="utf-8")
    assert "Partial run" in text and "## 5. TabPFN (Phase 7)" in text


def test_plan_above_the_quota_share_is_checkpoint_6(cfg7, monkeypatch) -> None:
    cfg = cfg7
    api = FakeAPI(cfg, tokens=10**6, limit=2 * 10**6)  # far above half of what is left
    _patch(monkeypatch, api)
    with pytest.raises(tp.TabPFNCheckpoint) as exc:
        p7.run_tabpfn(cfg)
    assert exc.value.status == "plan_over_budget" and api.scored == []
    assert (cfg.tables_dir / "tabpfn_jobs.csv").exists()  # the plan is saved for the student
