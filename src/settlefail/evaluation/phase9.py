"""Phase 9 (``evaluate``): the evaluation harness on val_cal, and the one-time test evaluation.

``evaluate`` runs every Phase 9 table on val_cal from the saved scores of Phases 4-8: a dry run of
the exact code that later meets the test set. It also scores val_cal again with the saved models
and checks that the result reproduces the Phase 4 scores, so the test scoring path is verified
before it is used. Thresholds, calibrators and the routing rule were fitted on val_cal, so these
val_cal numbers are in-sample (optimistic) where they depend on them.

``evaluate --final`` is the one-time test run (rule 4), allowed only after the ``stage1-freeze``
tag:

1. **Score test without labels.** Logistic regression and XGBoost score every test trade; the
   Phase 6 calibrators (refitted on all of val_cal) calibrate them. TabPFN, through the API with
   the frozen contexts, scores a fixed uniform comparison sample (``tabpfn.eval_sample_rows``
   trades, seeded, the same fraction from every settlement day) together with every trade of the
   segments that ``models/routing.json`` sends to TabPFN, in one call; the best selected context
   of Phase 7 scores the comparison sample. The Phase 7 calibrators calibrate TabPFN and the
   routing rule gives ``p_fail_final``. Nothing in this step reads a label, so a run cut short by
   the daily API limit is simply repeated later (finished jobs are reused).
2. **Lock.** ``TEST_EVALUATED.lock`` is written just before the first label is read. A second run
   refuses unless ``--force`` comes with a reason, which is appended to ``docs/decisions.md``.
3. **Evaluate.** On the comparison sample: every model and every metric (raw scores for the
   head-to-head ranking comparison, as in Phase 7; calibrated scores for probabilities, the fixed
   thresholds and routing). On the full test set: logistic regression, XGBoost and the routed
   model. The val_cal thresholds are applied unchanged. Also: results per test month and per
   segment, McNemar tests at the fixed thresholds, Friedman/Nemenyi and Wilcoxon tests across
   segments, and the reason model on the failed test trades.
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from settlefail.config import Config
from settlefail.data.load import day_codes, load_split
from settlefail.eda import plots
from settlefail.evaluation.bootstrap import day_weights, month_strata, percentile_ci
from settlefail.evaluation.harness import (
    NO_SKILL,
    EvalSet,
    comparison_table,
    evaluate,
    metrics_table,
    pr_curve_points,
    threshold_table,
    topk_name,
)
from settlefail.evaluation.metrics import THRESHOLD_RULES
from settlefail.evaluation.multiclass import evaluate_multiclass, mcnemar_test
from settlefail.evaluation.stats import (
    friedman_nemenyi,
    holm_family,
    paired_bootstrap_p,
    wilcoxon_test,
)
from settlefail.features.preprocess import FeatureSpec, get_model_inputs
from settlefail.models import baselines, phase6, phase7, reason, routing
from settlefail.models.context import full_train, nearest_neighbour, stratified_sample
from settlefail.models.xgb import predict as xgb_predict
from settlefail.utils.io import ensure_dir, read_json, save_figure, save_table, write_json
from settlefail.utils.system import git_info, run_cmd

log = logging.getLogger(__name__)

LOCK = "TEST_EVALUATED.lock"
FREEZE_TAG = "stage1-freeze"
TEST_PREFIX = "test__"
SAMPLE_SEED = 90  # the comparison sample is drawn with rng([project seed, 90])
THRESHOLD_COMPARE = (
    "f1_max:f1",
    "f1_max:precision",
    "f1_max:recall",
    "precision_50:precision",
    "precision_50:recall",
    "youden:balanced_accuracy",
)


class LockError(RuntimeError):
    """The one-time test evaluation may not run: not frozen yet, or already run."""


# --------------------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------------------
def eval_dir(cfg: Config) -> Path:
    return cfg.outputs_dir / "evaluation"


def summary_path(cfg: Config, split: str) -> Path:
    return eval_dir(cfg) / f"evaluation_{split}.json"


def lock_path(cfg: Config) -> Path:
    return cfg.outputs_dir / LOCK


def test_scores_path(cfg: Config) -> Path:
    return cfg.scores_dir / "final_test.parquet"


def prefix(split: str) -> str:
    """Table and figure prefix: ``final_test`` for the test run, else ``evaluate_val_cal``."""
    return "final_test" if split == "test" else f"evaluate_{split}"


def _topk(cfg: Config) -> list[float]:
    return [float(k) for k in cfg["evaluation"]["topk"]]


def ranking_metrics(cfg: Config) -> list[str]:
    topk = _topk(cfg)
    return [
        "pr_auc",  # ROC-AUC is compared with DeLong (added by comparison_table)
        "recall_at_p50",
        *[f"{topk_name(k)}_capture" for k in topk],
        *[f"{topk_name(k)}_precision" for k in topk],
    ]


# --------------------------------------------------------------------------------------
# scores
# --------------------------------------------------------------------------------------
@dataclass
class SplitScores:
    """Every score vector of one split, aligned with ``frame`` (one row per trade).

    ``raw``: ``lr``, ``xgb`` (all rows), ``tabpfn`` (NaN where TabPFN did not score) and
    ``tabpfn_best`` (NaN outside the comparison sample). ``cal``: ``lr_cal``, ``xgb_cal``,
    ``tabpfn_cal``, ``tabpfn_best_cal`` (same coverage as the raw ones) and ``routed``.
    """

    split: str
    frame: pd.DataFrame  # trade_id, trade_date, day column, month_idx, segment, flags
    raw: dict[str, np.ndarray]
    cal: dict[str, np.ndarray]
    model_used: np.ndarray
    train_rate: float
    methods: dict[str, str] = field(default_factory=dict)  # calibration method per model
    tabpfn: dict = field(default_factory=dict)

    @property
    def sample(self) -> np.ndarray:
        return self.frame["in_sample"].to_numpy(dtype=bool)


def train_rate(cfg: Config) -> float:
    target = cfg["targets"]["binary"]
    return float(load_split(cfg, "train", columns=[target])[target].mean())


def saved_thresholds(cfg: Config) -> dict[str, dict[str, float]]:
    """The val_cal thresholds of every calibrated model (Phases 6-8), applied unchanged."""
    m = cfg.models_dir
    base = read_json(m / "thresholds.json")["thresholds"]
    tab = read_json(m / "tabpfn_calibration.json")
    rules = read_json(m / "routing.json")
    out = {
        "lr_cal": base["lr"],
        "xgb_cal": base["xgb"],
        "tabpfn_cal": tab["tabpfn"]["thresholds"],
        "routed": rules["thresholds"],
    }
    if "tabpfn_best" in tab:
        out["tabpfn_best_cal"] = tab["tabpfn_best"]["thresholds"]
    clean = {
        k: {r: float("nan") if v is None else float(v) for r, v in d.items()}
        for k, d in out.items()
    }
    clean[NO_SKILL] = dict.fromkeys(THRESHOLD_RULES, float("inf"))  # never flags a trade
    return clean


def calibration_methods(cfg: Config) -> dict[str, str]:
    m = cfg.models_dir
    base = joblib.load(m / "calibrators.joblib")
    tab = read_json(m / "tabpfn_calibration.json")
    out = {k: v["method"] for k, v in base.items()}
    out.update({k: v["method"] for k, v in tab.items() if isinstance(v, dict) and "method" in v})
    return out


def _require(paths: list[tuple[Path, str]]) -> None:
    for path, command in paths:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `{command}` first")


def val_cal_scores(cfg: Config) -> SplitScores:
    """The saved val_cal scores of Phases 4-8 (calibrated ones are out-of-fold)."""
    group = cfg["evaluation"]["daily_group_col"]
    files = {
        "raw": (baselines.score_path(cfg, "val_cal"), "train-baselines"),
        "cal": (phase6.calibrated_path(cfg), "calibrate"),
        "tab": (phase7.score_path(cfg, "val_cal"), "tabpfn-score"),
        "routed": (routing.score_path(cfg), "route"),
    }
    _require(list(files.values()))
    vc = load_split(
        cfg, "val_cal", columns=["trade_id", "trade_date", group, "month_idx"], labels=False
    )
    ids = vc["trade_id"].to_numpy()
    frames = {}
    for key, (path, command) in files.items():
        df = pd.read_parquet(path)
        if not np.array_equal(df["trade_id"].to_numpy(), ids):
            raise ValueError(f"{path.name} does not line up with val_cal: rerun `{command}`")
        frames[key] = df
    tab, rt = frames["tab"], frames["routed"]

    def col(df: pd.DataFrame, name: str) -> np.ndarray:
        return df[name].to_numpy(dtype=np.float64)

    raw = {
        "lr": col(frames["raw"], "p_fail_lr"),
        "xgb": col(frames["raw"], "p_fail_xgb"),
        "tabpfn": col(tab, "p_fail_tabpfn_raw"),
    }
    cal = {
        "lr_cal": col(frames["cal"], "p_fail_lr"),
        "xgb_cal": col(frames["cal"], "p_fail_xgb"),
        "tabpfn_cal": col(tab, "p_fail_tabpfn"),
    }
    if "p_fail_tabpfn_best" in tab:
        raw["tabpfn_best"] = col(tab, "p_fail_tabpfn_best_raw")
        cal["tabpfn_best_cal"] = col(tab, "p_fail_tabpfn_best")
    cal["routed"] = col(rt, "p_fail_final")
    frame = pd.DataFrame(
        {
            "trade_id": ids,
            "trade_date": vc["trade_date"].to_numpy(),
            group: vc[group].to_numpy(),
            "month_idx": vc["month_idx"].to_numpy(),
            "segment": rt["segment"].to_numpy(),
            "cold_start": rt["cold_start"].to_numpy(dtype=bool),
            "in_sample": True,  # TabPFN scored all of val_cal
            "tabpfn_scored": True,
        }
    )
    return SplitScores(
        "val_cal",
        frame,
        raw,
        cal,
        rt["model_used"].to_numpy(dtype=str),
        train_rate(cfg),
        methods=calibration_methods(cfg),
    )


def local_models(cfg: Config) -> dict:
    """The frozen Phase 4 models (scored on the CPU) and the Phase 6 calibrators."""
    m = cfg.models_dir
    _require(
        [
            (m / "preprocessor.joblib", "train-baselines"),
            (m / "logreg.joblib", "train-baselines"),
            (m / "xgb.ubj", "train-baselines"),
            (m / "calibrators.joblib", "calibrate"),
        ]
    )
    booster = xgb.Booster()
    booster.load_model(m / "xgb.ubj")
    booster.set_param({"device": "cpu"})
    return {
        "pre": joblib.load(m / "preprocessor.joblib"),
        "lr": joblib.load(m / "logreg.joblib"),
        "xgb": booster,
        "cal": joblib.load(m / "calibrators.joblib"),
    }


def local_scores(models: dict, X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Raw P(fail) of logistic regression and XGBoost (inputs from ``get_model_inputs``)."""
    pre = models["pre"]
    return {
        "lr": models["lr"].predict_proba(pre.transform(X, "lr"))[:, 1].astype(np.float64),
        "xgb": xgb_predict(models["xgb"], pre.transform(X, "xgb")),
    }


def check_rescoring(cfg: Config, tol: float = 1e-5) -> dict[str, float]:
    """Score val_cal again with the saved models through the test code path: it must reproduce
    the Phase 4 scores (largest absolute difference per model is returned)."""
    feats = list(FeatureSpec.from_config(cfg).features)
    vc = load_split(cfg, "val_cal", columns=["trade_id", *feats], labels=False)
    p = local_scores(local_models(cfg), get_model_inputs(vc, cfg))
    saved = pd.read_parquet(baselines.score_path(cfg, "val_cal"))
    if not np.array_equal(saved["trade_id"].to_numpy(), vc["trade_id"].to_numpy()):
        raise ValueError(
            "Phase 4 val_cal scores do not line up with val_cal: rerun train-baselines"
        )
    diff = {
        m: float(np.max(np.abs(p[m] - saved[f"p_fail_{m}"].to_numpy(dtype=np.float64))))
        for m in ("lr", "xgb")
    }
    if max(diff.values()) > tol:
        raise RuntimeError(f"The saved models do not reproduce the Phase 4 val_cal scores: {diff}")
    return diff


def comparison_sample(cfg: Config, day: np.ndarray) -> np.ndarray:
    """Positions of the fixed uniform comparison sample: seeded, with the same fraction of
    trades from every settlement day (largest-remainder allocation, as in Phase 7)."""
    n = min(int(cfg["tabpfn"]["eval_sample_rows"]), len(day))
    rng = np.random.default_rng([cfg.seed, SAMPLE_SEED])
    return stratified_sample(day, np.arange(len(day)), n, rng)


def apply_routing(cfg: Config, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Segment per trade and whether ``models/routing.json`` sends it to TabPFN."""
    rules = read_json(cfg.models_dir / "routing.json")
    seen = np.asarray(rules["train_counterparties"])
    seg = routing.segment_labels(df, list(rules["segment_cols"]), seen)
    route = pd.Series(seg).map(rules["routes"]).fillna(rules["default"]).to_numpy(dtype=str)
    return seg, route == "tabpfn"


# --------------------------------------------------------------------------------------
# TabPFN on test (label-free)
# --------------------------------------------------------------------------------------
def _family(name: str) -> str:
    for fam in ("nearest_neighbour", "failure_enriched", "random"):
        if name.startswith(fam):
            return fam
    raise ValueError(f"Unknown TabPFN strategy {name!r}")


def check_best_context(cfg: Config, best: str, X_ctx: pd.DataFrame, y_ctx: np.ndarray) -> str:
    """Compare the rebuilt best context with the rows Phase 7 sent for val_cal."""
    jobs_csv = cfg.tables_dir / "tabpfn_jobs.csv"
    if not jobs_csv.exists():
        return "not checked: tables/tabpfn_jobs.csv not found"
    jt = pd.read_csv(jobs_csv)
    hit = jt[jt["group"] == f"{phase7.VAL_CAL_PREFIX}{best}"]
    if hit.empty:
        return "not checked: no Phase 7 val_cal job for this context"
    folder = phase7.tp.job_dir(cfg, str(hit["folder"].iloc[0]))
    if not (folder / "X_ctx.parquet").exists():
        return "not checked: the Phase 7 job folder is missing"
    saved_X = pd.read_parquet(folder / "X_ctx.parquet")
    saved_y = pd.read_parquet(folder / "y_ctx.parquet")["y"].to_numpy()
    same = len(saved_X) == len(X_ctx) and np.array_equal(saved_y, np.asarray(y_ctx))
    if same:
        try:
            pd.testing.assert_frame_equal(
                saved_X.reset_index(drop=True),
                X_ctx.reset_index(drop=True),
                check_dtype=False,
                check_categorical=False,
                check_exact=True,
            )
        except AssertionError:
            same = False
    if not same:
        raise RuntimeError(
            f"The rebuilt context {best} differs from the one Phase 7 scored val_cal with "
            f"({folder}): the frozen context cannot be reproduced"
        )
    return "identical to the Phase 7 val_cal context"


def plan_test_jobs(
    cfg: Config, X: pd.DataFrame, sample_rows: np.ndarray, union_rows: np.ndarray
) -> tuple[list[phase7.Job], phase7.Phase7Data, dict]:
    """The TabPFN jobs of the test run: the full-train context on sample + routed rows, and the
    best selected context of Phase 7 on the sample. Contexts come from train rows only."""
    target = cfg["targets"]["binary"]
    group = cfg["evaluation"]["daily_group_col"]
    feats = list(FeatureSpec.from_config(cfg).features)
    train = load_split(cfg, "train", columns=[*feats, target, "month_idx"])
    strata = (
        train.groupby(["month_idx", "asset_class"], observed=True, sort=True).ngroup().to_numpy()
    )
    empty = pd.DataFrame(columns=["trade_id", group, target])
    d = phase7.Phase7Data(
        X_train=get_model_inputs(train, cfg),
        y_train=train[target].to_numpy(dtype=np.int8),
        strata=strata,
        vt=empty,
        vc=empty,
        X={
            "test_union": X.iloc[union_rows].reset_index(drop=True),
            "test_sample": X.iloc[sample_rows].reset_index(drop=True),
        },
        vt_rows=0,
    )
    n_train = len(d.y_train)
    jobs = [
        phase7.Job(
            f"{TEST_PREFIX}{phase7.FULL}",
            phase7.FULL,
            full_train(n_train),
            "test_union",
            np.arange(len(union_rows)),
        )
    ]
    best = read_json(phase7.summary_path(cfg)).get("best_strategy")
    info = {"best_strategy": best, "best_context_check": None}
    if best and best != phase7.FULL:
        fam = _family(best)
        if fam == "nearest_neighbour":
            # a nearest-neighbour context depends on the rows it scores: cluster the sample
            k = int(best.rsplit("_", 1)[1])
            pre = joblib.load(cfg.models_dir / "preprocessor.joblib")
            rcfg = cfg["tabpfn_runtime"]
            labels, ctxs = nearest_neighbour(
                pre.transform(d.X_train, "lr").astype(np.float32),
                d.y_train,
                pre.transform(d.X["test_sample"], "lr").astype(np.float32),
                k,
                int(cfg["tabpfn"]["nn_clusters"]),
                float(rcfg["nn_min_fail_share"]),
                cfg.seed,
                rcfg.get("nn_method", "topup"),
            )
            jobs += [
                phase7.Job(
                    f"{TEST_PREFIX}{c.name}_c{c.cluster:02d}",
                    fam,
                    c,
                    "test_sample",
                    np.flatnonzero(labels == c.cluster),
                )
                for c in ctxs
            ]
            info["best_context_check"] = "re-clustered on the test comparison sample"
        else:
            # the same code and seeds as Phase 7 rebuild the same rows
            data = cfg.to_dict()
            data["tabpfn"]["strategies"] = [phase7.FULL, fam]
            planned, _ = phase7.plan_jobs(Config(data, source=cfg.source, root=cfg.root), d, None)
            ctx = next(j.context for j in planned if j.group == best)
            jobs.append(
                phase7.Job(
                    f"{TEST_PREFIX}{best}", fam, ctx, "test_sample", np.arange(len(sample_rows))
                )
            )
            info["best_context_check"] = check_best_context(
                cfg, best, d.X_train.iloc[ctx.rows], d.y_train[ctx.rows]
            )
    return jobs, d, info


def budget_info(cfg: Config, jobs: list[phase7.Job], usage: dict) -> dict:
    total = sum(j.quote or 0 for j in jobs)
    used, limit = usage.get("used"), usage.get("limit")
    remaining = None if used is None or limit is None else max(limit - used, 0)
    fraction = float(cfg["tabpfn"]["quota_ask_fraction"])
    return {
        "pending_jobs": len(jobs),
        "quoted_tokens": total,
        "used": used,
        "limit": limit,
        "remaining": remaining,
        "ask_above": None if remaining is None else fraction * remaining,
        "daily_limit": int(cfg["tabpfn_runtime"]["daily_limit_tokens"]),
        "logged_today": phase7.tp.tokens_logged_today(cfg),
    }


def score_test(cfg: Config, *, quote_only: bool = False) -> tuple[SplitScores | None, dict]:
    """Score every test trade without reading a label (see the module docstring).

    Returns ``(None, info)`` when ``quote_only`` or when the API run stopped early.
    """
    m = cfg.models_dir
    _require(
        [
            (m / "routing.json", "route"),
            (m / "tabpfn_calibrators.joblib", "tabpfn-score"),
            (m / "tabpfn_calibration.json", "tabpfn-score"),
            (phase7.summary_path(cfg), "tabpfn-score"),
            (m / "thresholds.json", "calibrate"),
        ]
    )
    models = local_models(cfg)
    group = cfg["evaluation"]["daily_group_col"]
    feats = list(FeatureSpec.from_config(cfg).features)
    cols = list(
        dict.fromkeys(
            ["trade_id", "trade_date", group, "month_idx", "cpty_id"]
            + list(cfg["routing"]["segment_cols"])
            + feats
        )
    )
    test = load_split(cfg, "test", columns=cols, labels=False).reset_index(drop=True)
    X = get_model_inputs(test, cfg)
    day, _ = day_codes(test[group])
    sample_rows = comparison_sample(cfg, day)
    seg, to_tab = apply_routing(cfg, test)
    in_sample = np.zeros(len(test), dtype=bool)
    in_sample[sample_rows] = True
    union_rows = np.flatnonzero(in_sample | to_tab)
    log.info(
        "Test: %d trades; comparison sample %d; routed to TabPFN %d; TabPFN scores %d",
        len(test),
        len(sample_rows),
        int(to_tab.sum()),
        len(union_rows),
    )

    jobs, d, info = plan_test_jobs(cfg, X, sample_rows, union_rows)
    phase7.resolve(cfg, jobs, d)
    pending = [j for j in jobs if j.status == "planned"]
    info.update(
        test_rows=len(test),
        sample_rows=len(sample_rows),
        routed_rows=int(to_tab.sum()),
        tabpfn_rows=len(union_rows),
        reused_jobs=len(jobs) - len(pending),
    )
    stopped = None
    if pending:
        usage = phase7.quote(cfg, pending, "quotes_phase9")
        info["usage"] = usage
        info["budget"] = budget_info(cfg, pending, usage)
        save_table(phase7.job_table(jobs, d), "final_test_tabpfn_jobs", cfg.tables_dir)
        if quote_only:
            info["jobs"] = phase7.job_table(jobs, d)
            return None, info
        phase7.check_budget(cfg, pending, usage)
        stopped = phase7.run_jobs(cfg, phase7.run_order(jobs), d)
    elif quote_only:
        info["jobs"] = phase7.job_table(jobs, d)
        return None, info
    jt = phase7.job_table(jobs, d)
    save_table(jt, "final_test_tabpfn_jobs", cfg.tables_dir)
    info["jobs_table"] = "final_test_tabpfn_jobs"
    info["tokens_charged"] = int(sum(j.tokens_charged() or 0 for j in jobs if j.p is not None))
    info["tokens_this_run"] = int(sum(j.tokens_charged() or 0 for j in jobs if j.status == "done"))
    head = jobs[0]
    info["headline_finished_at"] = head.result.get("finished_at")
    info["versions"] = head.result.get("versions")
    info["pricing_version"] = (head.result.get("estimate") or {}).get("pricing_version")
    if stopped is not None or any(j.p is None for j in jobs):
        info["stopped"] = stopped or {"reason": "unfinished", "message": "some jobs unfinished"}
        return None, info

    # ---- assemble -------------------------------------------------------------------------
    raw_local = local_scores(models, X)
    cal_local = {
        f"{k}_cal": models["cal"][k]["calibrator"].predict(raw_local[k]) for k in ("lr", "xgb")
    }
    n = len(test)
    p_tab = np.full(n, np.nan)
    p_tab[union_rows] = head.p
    best_jobs = jobs[1:]
    raw = {**raw_local, "tabpfn": p_tab}
    if best_jobs:
        p_best = np.full(n, np.nan)
        p_best[sample_rows] = phase7.assemble(best_jobs, d, len(sample_rows))
        raw["tabpfn_best"] = p_best
    tcal = joblib.load(m / "tabpfn_calibrators.joblib")

    def calibrate(name: str, p: np.ndarray) -> np.ndarray:
        out = np.full_like(p, np.nan)
        ok = np.isfinite(p)
        out[ok] = tcal[name]["calibrator"].predict(p[ok])
        return out

    cal = {**cal_local, "tabpfn_cal": calibrate("tabpfn", p_tab)}
    if "tabpfn_best" in raw:
        cal["tabpfn_best_cal"] = calibrate("tabpfn_best", raw["tabpfn_best"])
    p_final = np.where(to_tab, cal["tabpfn_cal"], cal["xgb_cal"])
    if not np.isfinite(p_final).all():
        raise RuntimeError("A routed trade has no TabPFN score")
    cal["routed"] = p_final
    model_used = np.where(to_tab, "tabpfn", "xgb")
    frame = pd.DataFrame(
        {
            "trade_id": test["trade_id"].to_numpy(),
            "trade_date": test["trade_date"].to_numpy(),
            group: test[group].to_numpy(),
            "month_idx": test["month_idx"].to_numpy(),
            "segment": seg,
            "cold_start": seg == routing.COLD,
            "in_sample": in_sample,
            "tabpfn_scored": np.isfinite(p_tab),
        }
    )
    out = frame[["trade_id", "segment", "cold_start", "in_sample", "tabpfn_scored"]].copy()
    out["model_used"] = model_used
    for k, v in raw.items():
        out[f"p_fail_{k}_raw"] = v
    for k, v in cal.items():
        out["p_fail_final" if k == "routed" else f"p_fail_{k.removesuffix('_cal')}"] = v
    ensure_dir(cfg.scores_dir)
    out.to_parquet(test_scores_path(cfg), index=False)
    sc = SplitScores(
        "test",
        frame,
        raw,
        cal,
        model_used,
        train_rate(cfg),
        methods=calibration_methods(cfg),
        tabpfn=info,
    )
    return sc, info


# --------------------------------------------------------------------------------------
# freeze and lock
# --------------------------------------------------------------------------------------
def freeze_status(cfg: Config) -> dict:
    """Whether the ``stage1-freeze`` tag exists and is in the history of HEAD."""
    tag = run_cmd(
        ["git", "rev-parse", "-q", "--verify", f"refs/tags/{FREEZE_TAG}^{{commit}}"], cwd=cfg.root
    )
    info = git_info(cfg.root)
    contains = False
    if tag:
        res = subprocess.run(
            ["git", "merge-base", "--is-ancestor", tag, "HEAD"],
            cwd=cfg.root,
            capture_output=True,
            check=False,
        )
        contains = res.returncode == 0
    return {
        "tag": FREEZE_TAG,
        "tag_commit": tag or None,
        "head": info["git_hash"],
        "dirty": info["git_dirty"],
        "head_contains_tag": contains,
    }


def check_final_allowed(
    cfg: Config, force: bool = False, reason: str | None = None, require_freeze: bool = True
) -> dict:
    """Refuse the test run before the freeze, or a second run without ``--force`` and a reason."""
    freeze = freeze_status(cfg)
    if require_freeze and not (freeze["tag_commit"] and freeze["head_contains_tag"]):
        raise LockError(
            f"The tag `{FREEZE_TAG}` is not in the history of HEAD: commit Phases 4-8 and tag "
            f"them (`git tag {FREEZE_TAG}`) before the one-time test run (spec Phase 9)."
        )
    path = lock_path(cfg)
    previous = read_json(path) if path.exists() else None
    if previous and not force:
        raise LockError(
            f"The test set was already evaluated ({previous.get('timestamp')}, status "
            f"{previous.get('status')}, git {str(previous.get('git_hash'))[:12]}); see {path}. "
            'A second run needs --force --reason "...", and the reason is appended to '
            "docs/decisions.md."
        )
    if previous and not (reason and reason.strip()):
        raise LockError('--force needs --reason "..." (it is appended to docs/decisions.md)')
    return {"freeze": freeze, "previous": previous}


def write_lock(cfg: Config, status: str, freeze: dict, **extra) -> dict:
    lock = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": status,
        "git_hash": freeze["head"],
        "git_dirty": freeze["dirty"],
        "freeze_tag": FREEZE_TAG,
        "freeze_commit": freeze["tag_commit"],
        "config": cfg.source.name if cfg.source else None,
        "config_hash": cfg.hash(),
        "mode": cfg.mode,
        **extra,
    }
    write_json(lock, lock_path(cfg))
    return lock


def append_force_decision(cfg: Config, reason: str, previous: dict) -> str:
    """Record a forced second test run in docs/decisions.md; returns the decision id."""
    path = cfg.root / "docs" / "decisions.md"
    text = path.read_text(encoding="utf-8") if path.exists() else "# Decision log\n"
    nums = [int(n) for n in re.findall(r"^### D-(\d+)", text, flags=re.MULTILINE)]
    ident = f"D-{max(nums, default=0) + 1:03d}"
    today = datetime.now(UTC).date().isoformat()
    entry = (
        f"\n### {ident} · {today} · Phase 9 · Test evaluation run again "
        "(`evaluate --final --force`)\n"
        f"- **Decision:** the one-time test evaluation was run a second time ({cfg.mode} mode).\n"
        f"- **Previous run:** {previous.get('timestamp')}, status {previous.get('status')}, "
        f"git {previous.get('git_hash')}.\n"
        f"- **Reason:** {reason.strip()}\n"
    )
    ensure_dir(path.parent)
    path.write_text(text.rstrip("\n") + "\n" + entry, encoding="utf-8")
    return ident


def load_labels(cfg: Config, split: str, ids: np.ndarray) -> pd.DataFrame:
    target, why = cfg["targets"]["binary"], cfg["targets"]["reason"]
    lab = load_split(cfg, split, columns=["trade_id", target, why])
    if not np.array_equal(lab["trade_id"].to_numpy(), ids):
        raise ValueError(f"{split} labels do not line up with the scores")
    return lab.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------
def _data_label(a: str) -> str:
    return "practical" if a.startswith("tabpfn_best") else "equal data"


def _families(result, groups: list[tuple[str, list, list, bool]], alpha: float) -> pd.DataFrame:
    parts = []
    for family, pairs, metrics, delong in groups:
        pairs = [(a, b) for a, b in pairs if a in result.models and b in result.models]
        if not pairs:
            continue
        part = comparison_table(result, pairs, metrics, alpha, delong).assign(family=family)
        parts.append(part)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["data"] = [_data_label(a) for a in out["model_a"]]
    return out


def mcnemar_rows(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    thresholds: dict[str, dict[str, float]],
    pairs: list[tuple[str, str]],
    scope: str,
) -> list[dict]:
    """McNemar on paired correctness of the fixed-threshold decisions."""
    rows = []
    yb = np.asarray(y).astype(bool)
    for a, b in pairs:
        if a not in scores or b not in scores:
            continue
        for rule in THRESHOLD_RULES:
            ta, tb = thresholds[a][rule], thresholds[b][rule]
            if not (np.isfinite(ta) and np.isfinite(tb)):
                continue
            ca = (scores[a] >= ta) == yb
            cb = (scores[b] >= tb) == yb
            r = mcnemar_test(ca, cb)
            rows.append(
                {
                    "scope": scope,
                    "model_a": a,
                    "model_b": b,
                    "rule": rule,
                    "accuracy_a": float(ca.mean()),
                    "accuracy_b": float(cb.mean()),
                    "a_right_b_wrong": r["a_only"],
                    "a_wrong_b_right": r["b_only"],
                    "statistic": r["statistic"],
                    "exact": r["exact"],
                    "p": r["p"],
                }
            )
    return rows


def by_month(
    cfg: Config,
    frame: pd.DataFrame,
    scores: dict[str, np.ndarray],
    models: list[str],
    pairs: list[tuple[str, str]],
    scope: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PR-AUC, top-1% capture and precision and Brier per month (``month_idx``), with
    day-blocked CIs inside the month, and paired PR-AUC differences."""
    ev = cfg["evaluation"]
    target, group = cfg["targets"]["binary"], ev["daily_group_col"]
    k1 = _topk(cfg)[0]
    names = ["pr_auc", f"{topk_name(k1)}_capture", f"{topk_name(k1)}_precision", "brier"]
    rows, comps = [], []
    for month in sorted(frame["month_idx"].unique()):
        sub = (frame["month_idx"] == month).to_numpy()
        part = frame[sub]
        es = EvalSet.from_frame(part, group, target)
        if es.y.sum() == 0:
            continue
        res = evaluate(
            {m: scores[m][sub] for m in models},
            es,
            B=int(ev["bootstrap_B"]),
            seed=cfg.seed,
            ci=float(ev["ci"]),
            topk=[k1],
            n_bins=int(ev["ece_bins"]),
            thresholds={},
        )
        period = pd.Timestamp(part["trade_date"].min()).strftime("%Y-%m")
        for model in models:
            for metric in names:
                lo, hi = percentile_ci(res.models[model].reps[metric], res.ci)
                rows.append(
                    {
                        "scope": scope,
                        "month_idx": int(month),
                        "period": period,
                        "rows": int(len(es.y)),
                        "fails": int(es.y.sum()),
                        "model": model,
                        "metric": metric,
                        "estimate": res.models[model].point[metric],
                        "lo": lo,
                        "hi": hi,
                    }
                )
        if pairs:
            c = comparison_table(res, pairs, ["pr_auc"], float(ev["alpha"]), delong=False)
            comps.append(c.assign(scope=scope, month_idx=int(month), period=period))
    comp = pd.concat(comps, ignore_index=True) if comps else pd.DataFrame()
    return pd.DataFrame(rows), comp


def by_segment(
    cfg: Config, frame: pd.DataFrame, y: np.ndarray, cal: dict[str, np.ndarray], route: dict
) -> pd.DataFrame:
    """Per segment (all trades, calibrated scores): PR-AUC of each model and, where TabPFN
    scored every trade of the segment, the paired difference TabPFN - XGBoost with its CI."""
    ev = cfg["evaluation"]
    group = ev["daily_group_col"]
    es = EvalSet.from_frame(frame.assign(_y=y), group, "_y")
    W = day_weights(es.strata, int(ev["bootstrap_B"]), cfg.seed)
    ci = float(ev["ci"])
    seg = frame["segment"].to_numpy()
    rows = []
    for s in sorted(set(seg)):
        m = seg == s
        ys = es.y[m]
        row = {
            "segment": s,
            "route": route.get(s, "xgb"),
            "rows": int(m.sum()),
            "fails": int(ys.sum()),
            "fail_rate": float(ys.mean()),
        }
        if 0 < ys.sum() < len(ys):
            reps = {}
            for model in ("lr_cal", "xgb_cal", "routed", "tabpfn_cal"):
                s_m = cal[model][m]
                if not np.isfinite(s_m).all():
                    continue
                row[f"pr_auc_{model}"], reps[model] = routing.pr_auc_boot(ys, s_m, es.day[m], W)
            if "tabpfn_cal" in reps:
                delta = reps["tabpfn_cal"] - reps["xgb_cal"]
                lo, hi = percentile_ci(delta, ci)
                row.update(
                    diff_tabpfn_xgb=row["pr_auc_tabpfn_cal"] - row["pr_auc_xgb_cal"],
                    diff_lo=lo,
                    diff_hi=hi,
                    p=paired_bootstrap_p(delta),
                )
        rows.append(row)
    table = pd.DataFrame(rows)
    for col in (
        "pr_auc_lr_cal",
        "pr_auc_xgb_cal",
        "pr_auc_routed",
        "pr_auc_tabpfn_cal",
        "diff_tabpfn_xgb",
        "diff_lo",
        "diff_hi",
        "p",
    ):
        if col not in table:
            table[col] = np.nan
    return table


def segment_tests(table: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Friedman + Nemenyi (LR, XGBoost, routed) and Wilcoxon tests across segments."""
    rows, nemenyi = [], pd.DataFrame()
    blocks = table.dropna(subset=["pr_auc_lr_cal", "pr_auc_xgb_cal", "pr_auc_routed"])
    if len(blocks) >= 2:
        fr = friedman_nemenyi(
            blocks[["pr_auc_lr_cal", "pr_auc_xgb_cal", "pr_auc_routed"]].rename(
                columns=lambda c: c.removeprefix("pr_auc_")
            ),
            alpha,
        )
        rows.append(
            {
                "test": "Friedman",
                "models": "lr_cal, xgb_cal, routed",
                "blocks": fr["blocks"],
                "statistic": fr["statistic"],
                "p": fr["p"],
                "detail": "mean rank (1 = best): "
                + ", ".join(f"{k} {v:.2f}" for k, v in fr["mean_rank"].items())
                + f"; Nemenyi critical difference {fr['critical_difference']:.2f}",
            }
        )
        nemenyi = fr["pairs"]
    for a, b, label in (
        ("pr_auc_xgb_cal", "pr_auc_lr_cal", "xgb_cal vs lr_cal"),
        ("pr_auc_tabpfn_cal", "pr_auc_xgb_cal", "tabpfn_cal vs xgb_cal"),
        ("pr_auc_routed", "pr_auc_xgb_cal", "routed vs xgb_cal"),
    ):
        pair = table.dropna(subset=[a, b])
        if len(pair) < 2:
            continue
        w = wilcoxon_test(pair[a].to_numpy(), pair[b].to_numpy())
        rows.append(
            {
                "test": "Wilcoxon signed-rank",
                "models": label,
                "blocks": w["blocks"],
                "statistic": w["statistic"],
                "p": w["p"],
                "detail": f"{w['nonzero']} non-zero differences; median difference "
                f"{w['median_diff']:+.4f}; first model higher in {w['a_better']}, "
                f"lower in {w['b_better']}",
            }
        )
    return pd.DataFrame(rows), nemenyi


def reason_evaluation(cfg: Config, sc: SplitScores, labels: pd.DataFrame) -> dict:
    """The reason model on the failed trades of the split (features-only P(reason))."""
    ev = cfg["evaluation"]
    target, why = cfg["targets"]["binary"], cfg["targets"]["reason"]
    classes = list(cfg["targets"]["reason_classes"])
    group = ev["daily_group_col"]
    path = reason.score_path(cfg, sc.split)
    summary_file = cfg.outputs_dir / "reason" / "reason_summary.json"
    if not path.exists() or not summary_file.exists():
        return {}
    rs = pd.read_parquet(path)
    if not np.array_equal(rs["trade_id"].to_numpy(), sc.frame["trade_id"].to_numpy()):
        raise ValueError(f"{path.name} does not line up with {sc.split}: rerun train-reason")
    fails = labels[target].to_numpy() == 1
    y = reason.reason_codes(labels.loc[fails, why], classes)
    codes, days = day_codes(sc.frame.loc[fails, group])
    strata = month_strata(days)
    s = read_json(summary_file)
    prior = np.array([s["train_class_shares"][c] for c in classes])
    probas = {reason.PRIOR: np.tile(prior, (int(fails.sum()), 1))}
    for m in reason.MODELS:
        probas[m] = rs.loc[fails, [f"p_reason_{c}_{m}" for c in classes]].to_numpy(np.float64)
    B, ci = int(ev["bootstrap_B"]), float(ev["ci"])
    evals = {
        m: evaluate_multiclass(
            y, p, codes, strata, classes, B=B, seed=cfg.seed, ci=ci, n_bins=int(ev["ece_bins"])
        )
        for m, p in probas.items()
    }
    P, tables = prefix(sc.split), cfg.tables_dir
    rows = []
    for m, e in evals.items():
        for metric, est in e.point.items():
            lo, hi = percentile_ci(e.reps[metric], ci)
            rows.append({"model": m, "metric": metric, "estimate": est, "lo": lo, "hi": hi})
    save_table(pd.DataFrame(rows), f"{P}_reason_metrics", tables)
    per_class = pd.concat(
        [evals[m].per_class.assign(model=m) for m in reason.MODELS], ignore_index=True
    )
    save_table(
        per_class[["model", *evals["lr"].per_class.columns]], f"{P}_reason_per_class", tables
    )
    cm_rows = [
        {"model": m, "true": c, **{f"pred_{d}": int(cm[i, j]) for j, d in enumerate(classes)}}
        for m in reason.MODELS
        for cm in [evals[m].confusion]
        for i, c in enumerate(classes)
    ]
    save_table(pd.DataFrame(cm_rows), f"{P}_reason_confusion", tables)
    diffs = []
    for metric in ("macro_f1", "log_loss", "accuracy"):
        delta = evals["xgb"].reps[metric] - evals["lr"].reps[metric]
        lo, hi = percentile_ci(delta, ci)
        diffs.append(
            {
                "metric": metric,
                "diff_xgb_minus_lr": evals["xgb"].point[metric] - evals["lr"].point[metric],
                "lo": lo,
                "hi": hi,
                "p": paired_bootstrap_p(delta),
            }
        )
    save_table(pd.DataFrame(diffs), f"{P}_reason_differences", tables)
    mc = mcnemar_test(probas["xgb"].argmax(1) == y, probas["lr"].argmax(1) == y)
    return {
        "failed_trades": int(fails.sum()),
        "selected": s.get("selected"),
        "macro_f1": {m: e.point["macro_f1"] for m, e in evals.items()},
        "log_loss": {m: e.point["log_loss"] for m, e in evals.items()},
        "mcnemar_xgb_vs_lr": mc,
    }


def run_evaluation(cfg: Config, sc: SplitScores, labels: pd.DataFrame) -> dict:
    """Every Phase 9 table for one split (val_cal dry run or the one-time test run)."""
    ev = cfg["evaluation"]
    B, ci, alpha = int(ev["bootstrap_B"]), float(ev["ci"]), float(ev["alpha"])
    topk, n_bins = _topk(cfg), int(ev["ece_bins"])
    target, group = cfg["targets"]["binary"], ev["daily_group_col"]
    P, tables, figures = prefix(sc.split), cfg.tables_dir, cfg.figures_dir
    frame = sc.frame.assign(**{target: labels[target].to_numpy(dtype=np.int8)})
    y_all = frame[target].to_numpy()
    thresholds = saved_thresholds(cfg)
    rank = ranking_metrics(cfg)
    S = sc.sample

    # ---- the comparison sample: every model ---------------------------------------------
    es_s = EvalSet.from_frame(frame[S], group, target)
    raw_s = {NO_SKILL: np.full(int(S.sum()), sc.train_rate)}
    raw_s.update({m: v[S] for m, v in sc.raw.items()})
    cal_s = {m: v[S] for m, v in sc.cal.items()}
    for name, v in {**raw_s, **cal_s}.items():
        if not np.isfinite(v).all():
            raise RuntimeError(f"{name} has no score for some comparison-sample trades")
    log.info("Evaluating %d score vectors on %d trades (B=%d)", len(raw_s) + len(cal_s), S.sum(), B)
    res_s = evaluate(
        {**raw_s, **cal_s},
        es_s,
        B=B,
        seed=cfg.seed,
        ci=ci,
        topk=topk,
        n_bins=n_bins,
        thresholds={m: thresholds[m] for m in (NO_SKILL, *cal_s) if m in thresholds},
    )
    best = "tabpfn_best" in sc.raw
    # decisions at the fixed val_cal thresholds: against XGBoost and against LR
    cal_pairs = [
        ("tabpfn_cal", "xgb_cal"),
        ("tabpfn_cal", "lr_cal"),
        ("xgb_cal", "lr_cal"),
        ("routed", "xgb_cal"),
        ("routed", "lr_cal"),
        *([("tabpfn_best_cal", "xgb_cal")] if best else []),
    ]
    comps_s = _families(
        res_s,
        [
            (
                "ranking, raw scores",
                [("tabpfn", "xgb"), ("tabpfn", "lr"), ("xgb", "lr")]
                + ([("tabpfn_best", "xgb")] if best else []),
                rank,
                True,
            ),
            (
                "routing, calibrated scores",
                [("routed", "xgb_cal"), ("routed", "tabpfn_cal"), ("routed", "lr_cal")],
                [*rank, "brier"],
                True,
            ),
            (
                "probabilities, calibrated scores",
                [("tabpfn_cal", "xgb_cal"), ("tabpfn_cal", "lr_cal"), ("xgb_cal", "lr_cal")]
                + ([("tabpfn_best_cal", "xgb_cal")] if best else []),
                ["brier"],
                False,
            ),
            ("fixed thresholds, calibrated scores", cal_pairs, list(THRESHOLD_COMPARE), False),
        ],
        alpha,
    )
    save_table(metrics_table(res_s), f"{P}_sample_metrics", tables)
    save_table(threshold_table(res_s), f"{P}_sample_thresholds", tables)
    save_table(comps_s, f"{P}_sample_comparisons", tables)

    # ---- every trade: logistic regression, XGBoost and the routed model ------------------
    full_models = {
        NO_SKILL: np.full(len(frame), sc.train_rate),
        "lr": sc.raw["lr"],
        "xgb": sc.raw["xgb"],
        "lr_cal": sc.cal["lr_cal"],
        "xgb_cal": sc.cal["xgb_cal"],
        "routed": sc.cal["routed"],
    }
    es_f = EvalSet.from_frame(frame, group, target)
    res_f = evaluate(
        full_models,
        es_f,
        B=B,
        seed=cfg.seed,
        ci=ci,
        topk=topk,
        n_bins=n_bins,
        thresholds={m: thresholds[m] for m in (NO_SKILL, "lr_cal", "xgb_cal", "routed")},
    )
    comps_f = _families(
        res_f,
        [
            ("ranking, raw scores", [("xgb", "lr")], rank, True),
            (
                "routing, calibrated scores",
                [("routed", "xgb_cal"), ("routed", "lr_cal")],
                [*rank, "brier"],
                True,
            ),
            ("probabilities, calibrated scores", [("xgb_cal", "lr_cal")], ["brier"], False),
            (
                "fixed thresholds, calibrated scores",
                [("xgb_cal", "lr_cal"), ("routed", "xgb_cal"), ("routed", "lr_cal")],
                list(THRESHOLD_COMPARE),
                False,
            ),
        ],
        alpha,
    )
    save_table(metrics_table(res_f), f"{P}_full_metrics", tables)
    save_table(threshold_table(res_f), f"{P}_full_thresholds", tables)
    save_table(comps_f, f"{P}_full_comparisons", tables)

    # ---- McNemar at the fixed thresholds --------------------------------------------------
    mc_rows = mcnemar_rows(es_s.y, cal_s, thresholds, cal_pairs, "comparison sample")
    if not S.all():  # on val_cal the comparison sample is every trade: no duplicate rows
        mc_rows += mcnemar_rows(
            y_all,
            {k: full_models[k] for k in ("lr_cal", "xgb_cal", "routed")},
            thresholds,
            [("xgb_cal", "lr_cal"), ("routed", "xgb_cal"), ("routed", "lr_cal")],
            "all trades",
        )
    mc = pd.DataFrame(mc_rows).assign(test="McNemar")
    mc = holm_family(mc, B, alpha) if len(mc) else mc
    save_table(mc, f"{P}_mcnemar", tables)

    # ---- per month and per segment --------------------------------------------------------
    sample_models = ["lr", "xgb", "tabpfn", *(["tabpfn_best"] if best else [])]
    m_s, c_s = by_month(
        cfg,
        frame[S].reset_index(drop=True),
        {m: sc.raw[m][S] for m in sample_models},
        sample_models,
        [("tabpfn", "xgb"), *([("tabpfn_best", "xgb")] if best else [])],
        "comparison sample, raw scores",
    )
    m_f, c_f = by_month(
        cfg,
        frame,
        {m: full_models[m] for m in ("lr_cal", "xgb_cal", "routed")},
        ["lr_cal", "xgb_cal", "routed"],
        [("routed", "xgb_cal"), ("xgb_cal", "lr_cal")],
        "all trades, calibrated scores",
    )
    month_metrics = pd.concat([m_s, m_f], ignore_index=True)
    month_comps = pd.concat([c_s, c_f], ignore_index=True)
    if len(month_comps):
        month_comps = holm_family(month_comps, B, alpha)
    save_table(month_metrics, f"{P}_by_month", tables)
    save_table(month_comps, f"{P}_by_month_comparisons", tables)

    rules = read_json(cfg.models_dir / "routing.json")
    seg_table = by_segment(cfg, frame, y_all, sc.cal, rules["routes"])
    save_table(seg_table, f"{P}_by_segment", tables)
    seg_tests, nemenyi = segment_tests(seg_table, alpha)
    save_table(seg_tests, f"{P}_segment_tests", tables)
    save_table(nemenyi, f"{P}_segment_nemenyi", tables)

    # ---- curves, reliability, reason model ------------------------------------------------
    curve_models = ["lr", "xgb", "tabpfn", *(["tabpfn_best"] if best else [])]
    pr_points = pd.concat(
        [pr_curve_points(es_s.y, raw_s[m]).assign(model=m) for m in curve_models],
        ignore_index=True,
    )[["model", "recall", "precision"]]
    save_table(pr_points, f"{P}_pr_curve", tables)
    rel_models = ("lr", "xgb", "tabpfn")
    rel = phase6.reliability_table(
        es_s.y,
        {f"{m}_raw": raw_s[m] for m in rel_models},
        {m: cal_s[f"{m}_cal"] for m in rel_models},
        n_bins,
        models=rel_models,
    )
    save_table(rel, f"{P}_reliability", tables)
    where = "the test comparison sample" if sc.split == "test" else "val_cal"
    _fig_pr(
        pr_points,
        float(es_s.y.mean()),
        figures,
        f"{P}_pr_curves",
        f"Precision-recall curves on {where} (raw scores)",
    )
    phase6._fig_reliability(
        rel,
        {m: sc.methods.get(m, "?") for m in rel_models},
        figures,
        models=rel_models,
        name=f"{P}_reliability",
        title=f"Reliability on {where}: 15 equal-mass bins, raw and calibrated",
        cal_label=(
            "calibrated ({method}, fitted on val_cal)"
            if sc.split == "test"
            else "calibrated ({method}, out-of-fold)"
        ),
    )
    _fig_by_month(month_metrics, figures, f"{P}_by_month", sc.split)
    _fig_segment_diffs(seg_table, ci, figures, f"{P}_segments", sc.split)
    reason_summary = reason_evaluation(cfg, sc, labels)

    # ---- summary ----------------------------------------------------------------------------
    def point(res, model: str, metric: str) -> float:
        return float(res.models[model].point[metric])

    routed_share = float((sc.model_used == "tabpfn").mean())
    seg_tabpfn = seg_table.loc[seg_table["route"] == "tabpfn", "segment"].tolist()
    return {
        "split": sc.split,
        "mode": cfg.mode,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": int(len(frame)),
        "fails": int(y_all.sum()),
        "fail_rate": float(y_all.mean()),
        "days": es_f.n_days,
        "settle_months": int(es_f.strata.max()) + 1,
        "trade_months": sorted(int(m) for m in frame["month_idx"].unique()),
        "train_fail_rate": sc.train_rate,
        "sample": {
            "rows": int(S.sum()),
            "fails": int(es_s.y.sum()),
            "fail_rate": float(es_s.y.mean()),
            "days": es_s.n_days,
            "all_rows": bool(S.all()),
            "seed": [cfg.seed, SAMPLE_SEED],
        },
        "tabpfn_scored_rows": int(frame["tabpfn_scored"].sum()),
        "routing": {
            "trades_to_tabpfn": int((sc.model_used == "tabpfn").sum()),
            "share_to_tabpfn": routed_share,
            "segments_to_tabpfn": seg_tabpfn,
            "N": rules["N"],
        },
        "calibration_methods": sc.methods,
        "best_context": best,
        "bootstrap_B": B,
        "ci": ci,
        "alpha": alpha,
        "pr_auc": {
            "sample": {m: point(res_s, m, "pr_auc") for m in res_s.models},
            "full": {m: point(res_f, m, "pr_auc") for m in res_f.models},
        },
        "top1_capture": {
            "sample": {m: point(res_s, m, f"{topk_name(topk[0])}_capture") for m in res_s.models},
            "full": {m: point(res_f, m, f"{topk_name(topk[0])}_capture") for m in res_f.models},
        },
        "brier": {
            "sample": {m: point(res_s, m, "brier") for m in res_s.models},
            "full": {m: point(res_f, m, "brier") for m in res_f.models},
        },
        "reason": reason_summary,
        "thresholds_source": "chosen on val_cal (Phases 6-8) and applied unchanged",
    }


# --------------------------------------------------------------------------------------
# runners
# --------------------------------------------------------------------------------------
def run_validation(cfg: Config) -> dict:
    """``evaluate``: the whole Phase 9 evaluation on val_cal (no test row is read)."""
    sc = val_cal_scores(cfg)
    rescoring = check_rescoring(cfg)
    log.info("Rescoring check: the saved models reproduce Phase 4 (max diff %s)", rescoring)
    labels = load_labels(cfg, "val_cal", sc.frame["trade_id"].to_numpy())
    summary = run_evaluation(cfg, sc, labels)
    summary["rescoring_check"] = rescoring
    write_json(summary, summary_path(cfg, "val_cal"))
    return summary


def run_final(
    cfg: Config,
    *,
    force: bool = False,
    reason_text: str | None = None,
    quote_only: bool = False,
    require_freeze: bool = True,
) -> dict:
    """``evaluate --final``: the one-time test evaluation (see the module docstring)."""
    gate = None
    if not quote_only:
        gate = check_final_allowed(cfg, force, reason_text, require_freeze)
    sc, info = score_test(cfg, quote_only=quote_only)
    if quote_only:
        return {"quote_only": True, "tabpfn": info}
    if sc is None:
        return {"complete": False, "tabpfn": info, "stopped": info.get("stopped")}
    decision = None
    if gate["previous"]:
        decision = append_force_decision(cfg, reason_text or "", gate["previous"])
    lock_extra = {
        "forced": bool(gate["previous"]),
        "force_reason": reason_text if gate["previous"] else None,
        "decision": decision,
    }
    write_lock(cfg, "started", gate["freeze"], **lock_extra)
    labels = load_labels(cfg, "test", sc.frame["trade_id"].to_numpy())
    summary = run_evaluation(cfg, sc, labels)
    lock = write_lock(
        cfg,
        "complete",
        gate["freeze"],
        **lock_extra,
        pr_auc_sample=summary["pr_auc"]["sample"],
        pr_auc_full=summary["pr_auc"]["full"],
    )
    tab = {k: v for k, v in info.items() if k != "jobs"}
    summary.update(complete=True, lock=lock, tabpfn=tab)
    write_json(summary, summary_path(cfg, "test"))
    return summary


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def _fig_pr(points: pd.DataFrame, fail_rate: float, out: Path, name: str, title: str) -> None:
    fig, ax = plots.new_figure(5.2, 4.2)
    for m in dict.fromkeys(points["model"]):
        part = points[points["model"] == m]
        ax.plot(
            part["recall"],
            part["precision"],
            color=plots.MODEL_COLORS[m],
            linestyle=plots.MODEL_LINESTYLES.get(m, "-"),
            linewidth=1.6,
            label=plots.MODEL_LABELS[m],
        )
    ax.axhline(fail_rate, color=plots.INK_2, linewidth=0.9)
    ax.annotate(
        f"no-skill = fail rate ({100 * fail_rate:.2f}%)",
        xy=(0.5, fail_rate),
        xycoords=("axes fraction", "data"),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        fontsize=7,
        color=plots.INK_2,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=False)
    save_figure(fig, name, out)


MONTH_PANELS = (
    ("comparison sample, raw scores", "Comparison sample, raw scores"),
    ("all trades, calibrated scores", "All trades, calibrated scores"),
)


def _fig_by_month(metrics: pd.DataFrame, out: Path, name: str, split: str) -> None:
    """PR-AUC per month with CIs: one panel per scope, one dot per model (the best selected
    context has an open marker: same hue as TabPFN)."""
    pr = metrics[metrics["metric"] == "pr_auc"]
    if pr.empty:
        return
    where = "test" if split == "test" else "val_cal"
    fig, axes = plots.new_figure(10.0, 4.2, ncols=2, squeeze=False, sharey=True)
    for ax, (scope, title) in zip(axes[0], MONTH_PANELS, strict=True):
        part = pr[pr["scope"] == scope]
        months = sorted(part["month_idx"].unique())
        x = np.arange(len(months))
        models = list(dict.fromkeys(part["model"]))
        width = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            rows = part[part["model"] == m].set_index("month_idx").loc[months]
            base = m.removesuffix("_cal")
            color = plots.MODEL_COLORS[base]
            err = np.vstack([rows["estimate"] - rows["lo"], rows["hi"] - rows["estimate"]])
            ax.errorbar(
                x - 0.4 + width * (i + 0.5),
                rows["estimate"],
                yerr=np.clip(err, 0, None),
                fmt="o",
                markersize=6,
                color=color,
                markerfacecolor="white" if base == "tabpfn_best" else color,
                markeredgewidth=1.4,
                ecolor=color,
                elinewidth=1.2,
                capsize=0,
                label=plots.MODEL_LABELS[base],
            )
        periods = part.drop_duplicates("month_idx").set_index("month_idx").loc[months, "period"]
        ax.set_xticks(x, [f"{p}\n(month {m})" for m, p in zip(months, periods, strict=True)])
        ax.set_xlim(-0.6, len(months) - 0.4)
        ax.set_title(f"{title} ({where})", pad=26)
        ax.grid(axis="x", visible=False)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=min(len(models), 4),
            frameon=False,
            fontsize=7,
        )
    axes[0][0].set_ylabel("PR-AUC per month, with 95% CI")
    fig.tight_layout()
    save_figure(fig, name, out)


def _fig_segment_diffs(table: pd.DataFrame, ci: float, out: Path, name: str, split: str) -> None:
    t = table.dropna(subset=["diff_tabpfn_xgb"]).sort_values("diff_tabpfn_xgb", ascending=False)
    if t.empty:
        return
    fig, ax = plots.new_figure(7.0, 0.3 * len(t) + 1.8)
    yy = np.arange(len(t))
    colors = [plots.MODEL_COLORS["tabpfn" if r == "tabpfn" else "xgb"] for r in t["route"]]
    ax.barh(yy, t["diff_tabpfn_xgb"], height=0.6, color=colors, edgecolor="white", linewidth=1)
    err = np.vstack([t["diff_tabpfn_xgb"] - t["diff_lo"], t["diff_hi"] - t["diff_tabpfn_xgb"]])
    ax.errorbar(
        t["diff_tabpfn_xgb"],
        yy,
        xerr=np.clip(err, 0, None),
        fmt="none",
        ecolor=plots.INK,
        elinewidth=0.8,
    )
    ax.axvline(0, color=plots.INK_2, linewidth=0.9)
    ax.set_yticks(
        yy,
        [
            f"{s} ({f:,} fail{'' if f == 1 else 's'})"
            for s, f in zip(t["segment"], t["fails"], strict=True)
        ],
    )
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=plots.MODEL_COLORS[m], label=f"routed to {plots.MODEL_LABELS[m]}")
        for m in ("tabpfn", "xgb")
        if (t["route"] == m).any()
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.set_xlabel(
        f"PR-AUC difference, TabPFN - XGBoost, with {100 * ci:.0f}% CI (calibrated scores)"
    )
    where = "test (segments fully scored by TabPFN)" if split == "test" else "val_cal"
    ax.set_title(f"Per-segment PR-AUC difference on {where}", pad=24)
    save_figure(fig, name, out)
