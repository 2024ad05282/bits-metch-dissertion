"""Phase 7 smoke-test plumbing: worker helpers and the job hand-over, without calling the API."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import settlefail.models.tabpfn as tp
from settlefail.config import Config
from settlefail.data.load import SPLITS, split_path
from settlefail.features.preprocess import FeatureSpec, get_model_inputs
from settlefail.models import tabpfn_worker as worker

USAGE = (
    "Currently, you have used 120000 of the allowed limit of 5000000 credits. "
    "The limit will reset at 2026-12-17T00:00:00Z."
)


def test_parse_usage_reads_used_and_limit() -> None:
    assert worker.parse_usage(USAGE) == {"used": 120000, "limit": 5000000}
    unlimited = USAGE.replace("5000000", "Unlimited")
    assert worker.parse_usage(unlimited) == {"used": 120000, "limit": None}
    assert worker.parse_usage("something else") == {"used": None, "limit": None}


def test_budget_check_is_three_valued() -> None:
    usage = {"used": 1_000_000, "limit": 5_000_000}  # 4,000,000 remaining
    assert worker.budget_ok(2_000_000, usage, 0.5) is True
    assert worker.budget_ok(2_000_001, usage, 0.5) is False
    assert worker.budget_ok(None, usage, 0.5) is None
    assert worker.budget_ok(10, {"used": None, "limit": None}, 0.5) is None
    assert worker.budget_ok(10**12, {"used": 5, "limit": None}, 0.5) is True


def test_redact_and_auth_detection() -> None:
    secret = "abc123secret"
    assert secret not in worker.redact(f"bad token {secret} sent", secret)
    assert worker.redact("no secret here", "") == "no secret here"
    assert worker.looks_like_auth_error("HTTPStatusError: 401 Unauthorized")
    assert not worker.looks_like_auth_error("TimeoutError: read timed out")


@pytest.fixture
def splits_cfg(tmp_path, dev_cfg, make_trades) -> Config:
    cfg = Config(dev_cfg.to_dict(), root=tmp_path)
    starts = {
        "train": "2024-01-02",
        "val_tune": "2025-05-01",
        "val_cal": "2025-07-01",
        "test": "2025-09-01",
    }
    for i, split in enumerate(SPLITS):
        path = split_path(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        make_trades(n=600, seed=i, start=starts[split]).to_parquet(path, index=False)
    return cfg


def test_write_job_rejects_anything_but_the_20_features(splits_cfg) -> None:
    df = pd.read_parquet(split_path(splits_cfg, "train"))
    X = get_model_inputs(df, splits_cfg)
    with pytest.raises(ValueError):
        tp.write_job(splits_cfg, "bad", df, np.zeros(len(df)), X)  # raw frame with ids and labels
    with pytest.raises(ValueError):
        tp.write_job(splits_cfg, "bad", X.iloc[:, ::-1], np.zeros(len(X)), X)  # wrong order


def test_smoke_hands_over_only_model_features(splits_cfg, monkeypatch) -> None:
    cfg = splits_cfg
    loaded: list[str] = []
    real_load = tp.load_split

    def spy(cfg_, split, *args, **kwargs):
        loaded.append(split)
        return real_load(cfg_, split, *args, **kwargs)

    def fake_worker(cfg_, out):
        n = len(pd.read_parquet(out / "X_score.parquet"))
        p = np.linspace(0.01, 0.9, n)
        pd.DataFrame({"p_0": 1 - p, "p_1": p}).to_parquet(out / "proba.parquet", index=False)
        result = {
            "job": "smoke",
            "status": "ok",
            "versions": {"tabpfn-client": "0.11.2"},
            "calls": [
                {"call": "fit", "rows": 200, "features": 20, "seconds": 1.0, "at": "t0"},
                {"call": "predict", "rows": n, "features": 20, "seconds": 2.0, "at": "t1"},
            ],
            "tokens_used": 10000,
        }
        (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    monkeypatch.setattr(tp, "load_split", spy)
    monkeypatch.setattr(tp, "env_status", lambda root, env: {"token_set": True})
    monkeypatch.setattr(tp, "worker_python", lambda cfg_: cfg_.root / "python")
    monkeypatch.setattr(tp, "run_worker", fake_worker)

    summary = tp.run_smoke(cfg)

    assert "test" not in loaded and "val_cal" not in loaded
    out = tp.job_dir(cfg, "smoke")
    spec = FeatureSpec.from_config(cfg)
    forbidden = set(cfg["features"]["forbidden"]) | {"trade_id", cfg["targets"]["binary"]}
    for name in ("X_ctx.parquet", "X_score.parquet"):
        cols = list(pd.read_parquet(out / name).columns)
        assert tuple(cols) == spec.features
        assert not forbidden & set(cols)
    assert list(pd.read_parquet(out / "y_ctx.parquet").columns) == ["y"]
    job = json.loads((out / "job.json").read_text(encoding="utf-8"))
    assert job["model_path"] == cfg["tabpfn"]["model_path"]
    assert job["model_version"] == "v4"
    assert job["categorical_indices"] == list(range(len(spec.categorical)))
    assert all(summary["checks"].values())
    usage = pd.read_csv(cfg.outputs_dir / "tabpfn_usage.csv")
    assert list(usage.columns) == tp.USAGE_COLUMNS
    assert list(usage["call"]) == ["fit", "predict"]


def test_checkpoint_statuses_stop_the_run() -> None:
    for status in ("no_token", "auth_failed", "over_budget"):
        with pytest.raises(tp.TabPFNCheckpoint):
            tp.raise_for_checkpoint({"status": status, "message": "x"}, "TABPFN_ACCESS_TOKEN")
    with pytest.raises(RuntimeError):
        tp.raise_for_checkpoint({"status": "error", "message": "x"}, "TABPFN_ACCESS_TOKEN")


def test_quote_plan_uses_full_split_sizes(splits_cfg) -> None:
    cfg = splits_cfg
    for s in SPLITS:
        dst = split_path(cfg, s, mode="full")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(split_path(cfg, s).read_bytes())
    assert tp.full_split_rows(cfg) == {s: 600 for s in SPLITS}
    plan = {q["scenario"]: q for q in tp.quote_plan(cfg)}
    assert plan["full_train -> val_cal"]["train_rows"] == 600
    assert plan["full_train context alone (1 row scored)"]["test_rows"] == 1
    assert plan["cached full_train -> val_tune + val_cal"]["test_rows"] == 1200
    assert plan["cached full_train -> val_tune + val_cal"]["operation"] == "cache_predict"
    assert all(q["test_rows"] > 0 and q["n_estimators"] > 0 for q in plan.values())
