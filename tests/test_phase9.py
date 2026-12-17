"""Phase 9: the new statistics, the evaluation harness on val_cal (dry run), the freeze and lock
rules of the one-time test run, ``evaluate --final`` end to end against a fake API (no tokens are
used, and no real test data is touched), and the Stage 2 contract."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

import settlefail.evaluation.phase9 as p9
import settlefail.models.phase7 as p7
import settlefail.models.tabpfn as tp
from settlefail.config import Config
from settlefail.data.load import LABEL_COLUMNS, SPLITS, split_path
from settlefail.evaluation import stage2
from settlefail.evaluation.report import build_results_report
from settlefail.evaluation.stats import friedman_nemenyi, holm_family, wilcoxon_test
from settlefail.features.preprocess import get_model_inputs
from settlefail.models import baselines, phase6, reason, routing


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------
def test_wilcoxon_drops_zero_differences_and_is_symmetric() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0.3, 0.05, 12)
    b = a - rng.normal(0.02, 0.01, 12)
    b[:3] = a[:3]  # three ties, e.g. segments where the routed model equals XGBoost
    r = wilcoxon_test(a, b)
    assert r["blocks"] == 12 and r["nonzero"] == 9
    assert r["p"] == pytest.approx(sps.wilcoxon(a[3:] - b[3:]).pvalue)
    assert wilcoxon_test(b, a)["p"] == pytest.approx(r["p"])
    assert wilcoxon_test(a, a)["p"] == 1.0


def test_friedman_nemenyi_ranks_and_critical_difference() -> None:
    rng = np.random.default_rng(1)
    n = 10
    base = rng.uniform(0.2, 0.4, n)
    scores = pd.DataFrame({"a": base + 0.05, "b": base + rng.normal(0, 0.01, n), "c": base - 0.05})
    r = friedman_nemenyi(scores)
    assert r["mean_rank"] == {"a": 1.0, "b": 2.0, "c": 3.0}
    # Demsar (2006): q_0.05 = 2.343 for three models, CD = q * sqrt(k (k + 1) / (6 N))
    assert r["critical_difference"] == pytest.approx(2.343 * np.sqrt(12 / (6 * n)), abs=1e-3)
    expected = sps.friedmanchisquare(*[scores[c] for c in scores]).statistic
    assert r["statistic"] == pytest.approx(expected)
    pairs = r["pairs"].set_index(["model_a", "model_b"])
    assert pairs.loc[("a", "c"), "significant"] and pairs.loc[("a", "c"), "p_nemenyi"] < 0.05
    assert not pairs.loc[("a", "b"), "significant"]  # rank difference 1 < CD
    with pytest.raises(ValueError):
        friedman_nemenyi(scores[["a", "b"]])


def test_holm_family_floors_a_zero_bootstrap_p_at_one_over_B() -> None:
    df = pd.DataFrame(
        {"test": ["paired bootstrap", "paired bootstrap", "DeLong"], "p": [0.0, 0.5, 0.01]}
    )
    out = holm_family(df, B=100)
    # adjusted inputs 0.01 (floor 1/B), 0.5, 0.01 -> Holm 0.03, 0.5, 0.03
    assert out["p_holm"].tolist() == pytest.approx([0.03, 0.5, 0.03])
    mc = holm_family(pd.DataFrame({"test": ["McNemar"], "p": [0.0]}), B=100)
    assert mc["p_holm"].iloc[0] == 0.0  # an exact p is not floored


# --------------------------------------------------------------------------------------
# a synthetic Stage 1 pipeline (Phases 4-8) with a fake TabPFN API
# --------------------------------------------------------------------------------------
STARTS = {
    "train": "2024-01-02",
    "val_tune": "2025-05-01",
    "val_cal": "2025-07-01",
    "test": "2025-09-01",
}
COLD_CPTY = 99  # never in train (train counterparties are 0-19)
N_COLD = 60
SAMPLE = 300


def _hashes(df: pd.DataFrame) -> set[int]:
    return set(pd.util.hash_pandas_object(df, index=False).to_numpy().tolist())


class FakeAPI:
    """Stands in for the TabPFN worker: contexts must come from train rows (unless
    ``train_contexts`` is off: the Phase 10 drift contexts), and test rows may be scored only when
    ``allow_test`` is set. The full-train context gets uninformative scores, smaller contexts
    informative ones. Every call is appended to ``events``."""

    def __init__(
        self, cfg: Config, events: list, allow_test: bool = False, train_contexts: bool = True
    ) -> None:
        self.events, self.allow_test, self.tokens = events, allow_test, 1000
        self.train_contexts = train_contexts
        X_train = get_model_inputs(pd.read_parquet(split_path(cfg, "train")), cfg)
        self.n_train, self.train = len(X_train), _hashes(X_train)
        self.test = _hashes(get_model_inputs(pd.read_parquet(split_path(cfg, "test")), cfg))

    @staticmethod
    def rule(X: pd.DataFrame) -> np.ndarray:
        z = X["ssi_age_days"].fillna(0).to_numpy(dtype=np.float64)
        return np.clip(1 / (1 + np.exp(-(z - 7))), 1e-4, 1 - 1e-4)

    def __call__(self, cfg_, out):
        job = json.loads((out / "job.json").read_text(encoding="utf-8"))
        now = datetime.now(UTC).isoformat(timespec="seconds")
        if job.get("quote_only"):
            self.events.append(("quote", job["name"]))
            result = {
                "job": job["name"],
                "status": "ok",
                "calls": [],
                "quotes": [{**q, "tokens": self.tokens} for q in job["quotes"]],
                "usage_before": {"used": 0, "limit": 10**9},
            }
        else:
            X_ctx = pd.read_parquet(out / "X_ctx.parquet")
            X_score = pd.read_parquet(out / "X_score.parquet")
            assert not self.train_contexts or _hashes(X_ctx) <= self.train  # train rows only
            touches_test = bool(_hashes(X_score) & self.test)
            assert self.allow_test or not touches_test
            self.events.append(("score", job["name"], touches_test))
            if len(X_ctx) == self.n_train:
                p = np.random.default_rng(len(X_score)).uniform(0.05, 0.15, len(X_score))
            else:
                p = self.rule(X_score)
            pd.DataFrame({"p_0": 1 - p, "p_1": p}).to_parquet(out / "proba.parquet", index=False)
            result = {
                "job": job["name"],
                "status": "ok",
                "versions": {"tabpfn-client": "0.11.2"},
                "estimate": {"tokens": self.tokens, "pricing_version": "test"},
                "calls": [
                    {"call": c, "rows": n, "features": 20, "seconds": 0.5, "at": now}
                    for c, n in (("fit", len(X_ctx)), ("predict", len(X_score)))
                ],
                "tokens_used": self.tokens,
                "finished_at": now,
                "local": {"wall_seconds": 1.0, "worker_peak_mem_mb": 50.0},
            }
        (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return result


def _patch(mp: pytest.MonkeyPatch, api: FakeAPI) -> None:
    mp.setattr(tp, "env_status", lambda root, env: {"token_set": True})
    mp.setattr(tp, "worker_python", lambda cfg_: cfg_.root / "python")
    mp.setattr(tp, "run_worker", api)


def _spy_labels(mp: pytest.MonkeyPatch, events: list) -> list[str]:
    """Record every split Phase 9 loads, and every label read with whether the lock existed."""
    loaded: list[str] = []
    real = p9.load_split

    def spy(cfg_, split, columns=None, labels=True, mode=None):
        loaded.append(split)
        if labels and (columns is None or set(columns) & set(LABEL_COLUMNS)):
            events.append(("labels", split, p9.lock_path(cfg_).exists()))
        return real(cfg_, split, columns=columns, labels=labels, mode=mode)

    mp.setattr(p9, "load_split", spy)
    return loaded


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, dev_cfg) -> Config:
    return build_pipeline(tmp_path_factory.mktemp("phase9"), dev_cfg)


def build_pipeline(root, dev_cfg: Config, **overrides) -> Config:
    """Synthetic splits whose label depends on one feature; Phases 4-8 run on them, with the
    fake API for TabPFN. Two test segments are routed to TabPFN, one of them cold start.
    ``overrides`` replace whole config sections (e.g. ``experiments`` for Phase 10)."""
    from conftest import synthetic_trades  # tests/ is on sys.path (pytest prepend mode)

    data = dev_cfg.to_dict()
    data["xgb"].update(optuna_trials=2, max_estimators=30, early_stopping_rounds=5, device="cpu")
    data["reason"].update(optuna_trials=2, max_estimators=20, early_stopping_rounds=5)
    data["logreg"]["C_grid"] = [0.1]
    data["evaluation"]["bootstrap_B"] = 20
    data["explain"]["beeswarm_sample_rows"] = 300
    data["tabpfn"].update(context_sizes=[100, 300], nn_clusters=2, eval_sample_rows=SAMPLE)
    data["tabpfn_runtime"].update(
        timing_context_rows=200,
        timing_score_rows=50,
        val_tune_sample_rows=600,
        nn_context_sizes=[100],
        retries=0,
    )
    for section, values in overrides.items():
        data[section] = {**data.get(section, {}), **values}
    cfg = Config(data, root=root)
    classes = cfg["targets"]["reason_classes"]
    for i, split in enumerate(SPLITS):
        df = synthetic_trades(dev_cfg, n=900, seed=i, start=STARTS[split])
        rng = np.random.default_rng(10 + i)
        z = df["ssi_age_days"].fillna(0).to_numpy() + rng.normal(0, 1.5, len(df))
        df["failed"] = (z > 7).astype(np.int8)
        df["fail_reason"] = pd.Categorical(
            np.where(df["failed"] == 1, rng.choice(classes, len(df)), None), categories=classes
        )
        if split in ("val_cal", "test"):
            df.loc[df.index[-N_COLD:], "cpty_id"] = COLD_CPTY
        path = split_path(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    baselines.run_baselines(cfg)
    reason.run_reason(cfg)
    phase6.run_calibration(cfg)
    phase6.run_explain(cfg)
    with pytest.MonkeyPatch.context() as mp:
        _patch(mp, FakeAPI(cfg, []))
        assert p7.run_tabpfn(cfg)["complete"]
    routing.run_routing(cfg)
    # the routing rule itself is tested in test_routing.py; fix two routes here
    path = cfg.models_dir / "routing.json"
    rules = json.loads(path.read_text(encoding="utf-8"))
    other = sorted(s for s in rules["routes"] if s != routing.COLD)[0]
    rules["routes"] = dict.fromkeys(rules["routes"], "xgb") | {
        routing.COLD: "tabpfn",
        other: "tabpfn",
    }
    path.write_text(json.dumps(rules), encoding="utf-8")
    return cfg


@pytest.fixture
def cfg9(pipeline, tmp_path) -> Config:
    root = tmp_path / "root"
    shutil.copytree(pipeline.root, root)
    return Config(pipeline.to_dict(), root=root)


# --------------------------------------------------------------------------------------
# the harness on val_cal
# --------------------------------------------------------------------------------------
def test_evaluate_runs_on_val_cal_and_never_loads_test(cfg9, monkeypatch) -> None:
    cfg = cfg9
    loaded = _spy_labels(monkeypatch, [])
    s = p9.run_validation(cfg)

    assert "test" not in loaded  # rule 4: the dry run never touches the test set
    assert max(s["rescoring_check"].values()) < 1e-5  # the saved models reproduce Phase 4
    assert s["rows"] == 900 and s["sample"]["all_rows"]
    for name in (
        "sample_metrics",
        "sample_thresholds",
        "sample_comparisons",
        "full_metrics",
        "full_comparisons",
        "mcnemar",
        "by_month",
        "by_month_comparisons",
        "by_segment",
        "segment_tests",
        "reason_metrics",
        "reason_confusion",
        "reliability",
        "pr_curve",
    ):
        assert (cfg.tables_dir / f"evaluate_val_cal_{name}.csv").exists(), name
    comps = pd.read_csv(cfg.tables_dir / "evaluate_val_cal_sample_comparisons.csv")
    assert set(comps["family"]) == {
        "ranking, raw scores",
        "routing, calibrated scores",
        "probabilities, calibrated scores",
        "fixed thresholds, calibrated scores",
    }
    ranking = comps[comps["family"] == "ranking, raw scores"]
    assert {("tabpfn", "xgb"), ("tabpfn", "lr"), ("xgb", "lr")} <= set(
        zip(ranking["model_a"], ranking["model_b"], strict=True)
    )
    assert "DeLong" in set(ranking["test"])
    # the val_cal thresholds are applied unchanged
    thr = pd.read_csv(cfg.tables_dir / "evaluate_val_cal_sample_thresholds.csv")
    saved = json.loads((cfg.models_dir / "thresholds.json").read_text("utf-8"))["thresholds"]
    got = thr[thr["model"] == "xgb_cal"].set_index("rule")["threshold"]
    for rule, value in saved["xgb"].items():
        if value is not None:
            assert got[rule] == pytest.approx(value, abs=6e-5)  # the CSV keeps 4 decimals
    for name in ("pr_curves", "reliability", "by_month", "segments"):
        assert (cfg.figures_dir / f"evaluate_val_cal_{name}.png").exists()
    text = build_results_report(cfg).read_text(encoding="utf-8")
    assert "## 7. Evaluation harness (Phase 9): dry run on val_cal" in text
    assert "Stage 1 results (validation only)" in text


# --------------------------------------------------------------------------------------
# freeze and lock
# --------------------------------------------------------------------------------------
def test_final_needs_the_freeze_tag(cfg9) -> None:
    with pytest.raises(p9.LockError, match="stage1-freeze"):
        p9.run_final(cfg9)  # the temporary root is no git repository: no tag
    assert not p9.lock_path(cfg9).exists()


def test_freeze_tag_must_be_in_the_history_of_head(cfg9, monkeypatch) -> None:
    status = {"tag_commit": "abc", "head": "def", "dirty": False, "head_contains_tag": False}
    monkeypatch.setattr(p9, "freeze_status", lambda cfg: status)
    with pytest.raises(p9.LockError, match="history of HEAD"):
        p9.check_final_allowed(cfg9)
    status["head_contains_tag"] = True
    assert p9.check_final_allowed(cfg9)["previous"] is None


def test_final_quote_prices_the_test_jobs_without_scoring(cfg9, monkeypatch) -> None:
    events: list = []
    _patch(monkeypatch, FakeAPI(cfg9, events, allow_test=True))
    s = p9.run_final(cfg9, quote_only=True)
    info = s["tabpfn"]
    assert [e[0] for e in events] == ["quote"]  # free: only row counts are sent
    assert info["sample_rows"] == SAMPLE and info["tabpfn_rows"] > SAMPLE
    assert info["budget"]["quoted_tokens"] == 1000 * info["budget"]["pending_jobs"]
    assert not p9.lock_path(cfg9).exists() and not p9.test_scores_path(cfg9).exists()


def test_final_end_to_end_with_a_fake_api(cfg9, monkeypatch) -> None:
    cfg = cfg9
    events: list = []
    _patch(monkeypatch, FakeAPI(cfg, events, allow_test=True))
    _spy_labels(monkeypatch, events)

    s = p9.run_final(cfg, require_freeze=False)

    assert s["complete"]
    last_call = max(i for i, e in enumerate(events) if e[0] == "score")
    reads = [i for i, e in enumerate(events) if e[0] == "labels" and e[1] == "test"]
    assert reads and min(reads) > last_call  # test labels only after every API call
    assert all(events[i][2] for i in reads)  # ... and only once the lock was written
    assert any(e[0] == "score" and e[2] for e in events)  # TabPFN did score test rows
    lock = json.loads(p9.lock_path(cfg).read_text(encoding="utf-8"))
    assert lock["status"] == "complete" and lock["config_hash"] == cfg.hash()

    out = pd.read_parquet(p9.test_scores_path(cfg))
    test = pd.read_parquet(split_path(cfg, "test"))
    assert np.array_equal(out["trade_id"], test["trade_id"])
    assert not set(LABEL_COLUMNS) & set(out.columns)
    rules = json.loads((cfg.models_dir / "routing.json").read_text(encoding="utf-8"))
    routed = out["segment"].map(rules["routes"]).fillna(rules["default"]).eq("tabpfn")
    assert routed.any() and not routed.all()
    assert np.array_equal(out["model_used"].eq("tabpfn"), routed)
    assert out["cold_start"].sum() == N_COLD and routed[out["cold_start"]].all()
    # TabPFN scored exactly the comparison sample and the routed segments
    assert out["in_sample"].sum() == SAMPLE
    assert np.array_equal(out["tabpfn_scored"], out["in_sample"] | routed)
    assert out.loc[out["tabpfn_scored"], "p_fail_tabpfn"].notna().all()
    assert out.loc[~out["tabpfn_scored"], "p_fail_tabpfn"].isna().all()
    assert out.loc[~out["in_sample"], "p_fail_tabpfn_best"].isna().all()
    assert np.allclose(
        out["p_fail_final"], np.where(routed, out["p_fail_tabpfn"], out["p_fail_xgb"])
    )
    # the sample takes the same fraction of trades from every settlement day
    day = test["settle_date"].to_numpy()
    per_day = out.groupby(day)["in_sample"].agg(["sum", "size"])
    assert (per_day["sum"] - per_day["size"] * SAMPLE / len(out)).abs().max() <= 1
    assert s["tabpfn"]["best_context_check"] in (
        "identical to the Phase 7 val_cal context",
        "re-clustered on the test comparison sample",
    )
    assert s["sample"]["rows"] == SAMPLE and not s["sample"]["all_rows"]
    for name in ("sample_metrics", "full_metrics", "mcnemar", "by_month", "by_segment"):
        assert (cfg.tables_dir / f"final_test_{name}.csv").exists(), name
    mc = pd.read_csv(cfg.tables_dir / "final_test_mcnemar.csv")
    assert set(mc["scope"]) == {"comparison sample", "all trades"}
    text = build_results_report(cfg).read_text(encoding="utf-8")
    assert "Stage 1 results (validation and the one-time test evaluation)" in text
    for heading in ("## 7. Test results", "### 7.2", "### 7.6", "### 7.10"):
        assert heading in text

    # a second run refuses; --force needs a reason, which goes to decisions.md
    with pytest.raises(p9.LockError, match="already evaluated"):
        p9.run_final(cfg, require_freeze=False)
    with pytest.raises(p9.LockError, match="--reason"):
        p9.run_final(cfg, force=True, require_freeze=False)
    n_calls = sum(e[0] == "score" for e in events)
    why = "A figure label was wrong; tables rebuilt from the same frozen models."
    again = p9.run_final(cfg, force=True, reason_text=why, require_freeze=False)
    assert again["complete"] and sum(e[0] == "score" for e in events) == n_calls  # all reused
    log_text = (cfg.root / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert why in log_text and "evaluate --final --force" in log_text
    lock = json.loads(p9.lock_path(cfg).read_text(encoding="utf-8"))
    assert lock["forced"] and lock["decision"].startswith("D-")


# --------------------------------------------------------------------------------------
# Stage 2 contract
# --------------------------------------------------------------------------------------
def test_stage2_contract_before_and_after_the_test_run(cfg9, monkeypatch) -> None:
    cfg = cfg9
    first = stage2.export(cfg)  # before the test run: val_cal only
    assert list(first["splits"]) == ["val_cal"] and not first["test_exported"]
    assert stage2.validate_contract(cfg) == []
    with pytest.raises(p9.LockError):
        stage2.export(cfg, splits=("test",))
    vc = pd.read_parquet(stage2.scores_path(cfg, "val_cal"))
    cal = pd.read_parquet(phase6.calibrated_path(cfg))
    assert np.allclose(vc["p_fail_xgb"], cal["p_fail_xgb"])  # the out-of-fold scores
    assert not set(LABEL_COLUMNS) & set(vc.columns)
    meta = stage2.file_metadata(stage2.labels_path(cfg, "val_cal"))
    assert meta["purpose"].startswith("EVALUATION ONLY")
    assert stage2.contract_doc_path(cfg).exists()

    broken = vc.copy()
    broken["p_reason_other"] += 0.1
    stage2.write_parquet(broken, stage2.scores_path(cfg, "val_cal"), {"split": "val_cal"})
    assert any("sum to 1" in p for p in stage2.validate_contract(cfg))
    vc.drop(columns="p_fail_tabpfn").to_parquet(stage2.scores_path(cfg, "val_cal"))
    assert any("columns differ" in p for p in stage2.validate_contract(cfg))

    _patch(monkeypatch, FakeAPI(cfg, [], allow_test=True))
    p9.run_final(cfg, require_freeze=False)
    out = stage2.export(cfg)
    assert out["test_exported"] and set(out["splits"]) == {"val_cal", "test"}
    assert stage2.validate_contract(cfg) == []
    st = pd.read_parquet(stage2.scores_path(cfg, "test"))
    assert st["p_fail_tabpfn"].isna().any() and st["p_fail_final"].notna().all()
    schema = json.loads(stage2.schema_path(cfg).read_text(encoding="utf-8"))
    cols = [c["name"] for c in schema["files"]["scores_{split}.parquet"]["columns"]]
    assert cols == list(st.columns)
    assert schema["splits"]["test"]["rows"] == 900
