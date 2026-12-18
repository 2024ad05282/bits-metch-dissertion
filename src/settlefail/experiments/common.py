"""Phase 10 (``experiment <name>``): the machinery shared by the study experiments.

- **Evaluation set.** Every experiment evaluates on the Phase 9 comparison sample of test
  (``tabpfn.eval_sample_rows`` trades, the same fraction from every settlement day): the rows of
  the head-to-head comparisons. So the study runs only after the one-time test evaluation (the
  lock says "complete"). Nothing is tuned or selected on test: hyperparameters come from
  val_tune, thresholds from a uniform val_cal subsample.
- **Seeds.** ``experiments.seeds`` (0-4); fewer for the TabPFN learning-curve sizes the budget
  could not pay five times (``experiments.tabpfn_seeds``) and for cold start
  (``experiments.cold_start_seeds``), as the student chose at checkpoint 6 (D-035).
- **Equal data.** In the learning curve, the failure-rate sweep and cold start, LR's and
  XGBoost's training rows are exactly TabPFN's context rows; each model's preprocessor is
  fitted on those rows too.
- **TabPFN jobs** use the Phase 7 machinery: every pending job is priced first (free); the run
  stops before a job would pass the daily limit; finished jobs are reused from disk (also across
  experiments), so a stopped run resumes for free. All Phase 10 jobs together must stay within
  ``experiments.approved_tokens``, otherwise checkpoint 6.
- **Statistics.** The day-blocked, month-stratified bootstrap of Phase 9, with the same
  replicates for every score vector. A result "over seeds" is the mean over the seeds, taken
  inside every replicate, so its CI covers the test sampling of the seed-averaged result;
  paired differences use the same replicates; Holm over each experiment's table. An experiment
  listed in ``experiments.bootstrap_B`` uses that many replicates instead of
  ``evaluation.bootstrap_B`` (the learning curve and drift: B = 10,000, D-039).
- **Analysis only** (``experiment <name> --analysis-only``, ``analysis_only()``): the tables are
  recomputed from the saved predictions; a model fit missing from the cache or a TabPFN job not
  finished on disk stops the run (``StudyError``) instead of fitting or calling the API.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from settlefail.config import Config
from settlefail.data.load import day_codes, load_split
from settlefail.evaluation import phase9
from settlefail.evaluation.bootstrap import percentile_ci
from settlefail.evaluation.harness import EvalSet, evaluate
from settlefail.evaluation.metrics import choose_thresholds
from settlefail.evaluation.stats import holm_family, paired_bootstrap_p
from settlefail.features.preprocess import FeatureSpec, Preprocessor, get_model_inputs
from settlefail.models import logreg, phase7
from settlefail.models import tabpfn as tp
from settlefail.models import xgb as xgbmod
from settlefail.models.context import Context, failure_enriched, stratified_sample
from settlefail.utils.io import ensure_dir, read_json, save_table, write_json

log = logging.getLogger(__name__)

EXPERIMENTS = (
    "learning-curve",
    "failure-rate",
    "cold-start",
    "drift",
    "context-selection",
    "calibration",
)
API_EXPERIMENTS = EXPERIMENTS[:5]
CODES = {name: i + 1 for i, name in enumerate(EXPERIMENTS)}
JOB_PREFIX = "p10_"  # every Phase 10 API job label starts with this (budget ledger)
VC_SEED = 91  # the val_cal threshold subsample


class StudyError(RuntimeError):
    """A Phase 10 experiment cannot run (missing inputs or an impossible setting)."""


_ANALYSIS_ONLY: ContextVar[bool] = ContextVar("analysis_only", default=False)


@contextmanager
def analysis_only() -> Iterator[None]:
    """Inside this block no model is fitted and no API call is made: every fit must come from
    the cache and every TabPFN job must be finished on disk, otherwise ``StudyError``; any other
    would-be API call raises ``tp.ApiBlocked`` (saved identical price quotes are reused)."""
    token = _ANALYSIS_ONLY.set(True)
    try:
        with tp.api_blocked("Analysis only"):
            yield
    finally:
        _ANALYSIS_ONLY.reset(token)


def experiment_cfg(cfg: Config, exp: str) -> Config:
    """``cfg`` with ``evaluation.bootstrap_B`` replaced by ``experiments.bootstrap_B[exp]``, if set
    (D-039: more replicates where a Holm family is large)."""
    B = (cfg["experiments"].get("bootstrap_B") or {}).get(exp)
    if not B or int(B) == int(cfg["evaluation"]["bootstrap_B"]):
        return cfg
    data = cfg.to_dict()
    data["evaluation"]["bootstrap_B"] = int(B)
    return Config(data, source=cfg.source, root=cfg.root)


def input_files(cfg: Config) -> list[Path]:
    """The data and score files every experiment reads (those that exist), for the manifest."""
    from settlefail.data.load import split_path
    from settlefail.models import baselines

    paths = [split_path(cfg, s) for s in ("train", "val_tune", "val_cal", "test")]
    paths += [phase9.test_scores_path(cfg), phase9.lock_path(cfg)]
    paths += [baselines.score_path(cfg, "val_cal"), phase7.score_path(cfg, "val_cal")]
    return [p for p in paths if p.exists()]


# --------------------------------------------------------------------------------------
# paths and names
# --------------------------------------------------------------------------------------
def slug(exp: str) -> str:
    return exp.replace("-", "_")


def study_dir(cfg: Config) -> Path:
    return cfg.outputs_dir / "study"


def summary_path(cfg: Config, exp: str) -> Path:
    return study_dir(cfg) / f"{slug(exp)}.json"


def scores_path(cfg: Config, exp: str, part: str = "test") -> Path:
    return study_dir(cfg) / f"{slug(exp)}_scores_{part}.parquet"


def table_name(exp: str, what: str) -> str:
    return f"study_{slug(exp)}_{what}"


def figure_name(exp: str, what: str = "") -> str:
    return f"study_{slug(exp)}" + (f"_{what}" if what else "")


def require_test_evaluated(cfg: Config) -> dict:
    """The study evaluates on test rows, so the one-time test run must be complete."""
    path = phase9.lock_path(cfg)
    lock = read_json(path) if path.exists() else {}
    if lock.get("status") != "complete":
        raise phase9.LockError(
            "Phase 10 evaluates on the Phase 9 comparison sample of test, so it needs the "
            "one-time test evaluation first (`evaluate --final`, checkpoint 4)."
        )
    return lock


def rng_for(cfg: Config, exp: str, seed: int, *keys: float) -> np.random.Generator:
    """An independent, reproducible stream per experiment, seed and setting."""
    ints = [int(round(1000 * k)) if isinstance(k, float) else int(k) for k in keys]
    return np.random.default_rng([cfg.seed, 1000 + CODES[exp], int(seed), *ints])


def _settings(cfg: Config) -> tuple[int, float, float, list[float], int]:
    ev = cfg["evaluation"]
    topk = [float(k) for k in ev["topk"]]
    return int(ev["bootstrap_B"]), float(ev["ci"]), float(ev["alpha"]), topk, int(ev["ece_bins"])


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
@dataclass
class Study:
    """Train, val_tune, the val_cal threshold subsample and the test comparison sample."""

    cfg: Config
    train: pd.DataFrame  # ids, dates, month, features and label
    X_train: pd.DataFrame
    y_train: np.ndarray
    strata: np.ndarray  # month x asset_class code per train row
    X_vt: pd.DataFrame
    y_vt: np.ndarray
    vc: pd.DataFrame  # the val_cal threshold subsample (ids, day, label)
    X_vc: pd.DataFrame
    y_vc: np.ndarray
    sample: pd.DataFrame  # the comparison sample (ids, dates, month, features, label)
    X_test: pd.DataFrame
    y_test: np.ndarray
    phase9: pd.DataFrame  # Phase 9 scores of the sample rows (raw and calibrated)

    @property
    def pi(self) -> float:
        return float(self.y_train.mean())

    def eval_set(self, rows: np.ndarray | None = None) -> EvalSet:
        group, target = self.cfg["evaluation"]["daily_group_col"], self.cfg["targets"]["binary"]
        df = self.sample if rows is None else self.sample.iloc[rows]
        return EvalSet.from_frame(df, group, target)


def study_columns(cfg: Config) -> list[str]:
    feats = list(FeatureSpec.from_config(cfg).features)
    group, target = cfg["evaluation"]["daily_group_col"], cfg["targets"]["binary"]
    return list(dict.fromkeys(["trade_id", "trade_date", group, "month_idx", *feats, target]))


def load_study(cfg: Config) -> Study:
    """Everything an experiment evaluates on; refuses before the one-time test run."""
    require_test_evaluated(cfg)
    target, group = cfg["targets"]["binary"], cfg["evaluation"]["daily_group_col"]
    cols = study_columns(cfg)
    train = load_split(cfg, "train", columns=cols).reset_index(drop=True)
    strata = (
        train.groupby(["month_idx", "asset_class"], observed=True, sort=True).ngroup().to_numpy()
    )
    vt = load_split(cfg, "val_tune", columns=cols).reset_index(drop=True)
    vc_all = load_split(cfg, "val_cal", columns=cols).reset_index(drop=True)
    n_vc = min(int(cfg["experiments"]["threshold_rows"]), len(vc_all))
    day_vc, _ = day_codes(vc_all[group])
    rows_vc = stratified_sample(
        day_vc, np.arange(len(vc_all)), n_vc, np.random.default_rng([cfg.seed, VC_SEED])
    )
    vc = vc_all.iloc[rows_vc].reset_index(drop=True)
    test = load_split(cfg, "test", columns=cols).reset_index(drop=True)
    day, _ = day_codes(test[group])
    sample = test.iloc[phase9.comparison_sample(cfg, day)].reset_index(drop=True)
    p9 = pd.read_parquet(phase9.test_scores_path(cfg))
    p9s = p9[p9["in_sample"]].reset_index(drop=True)
    if not np.array_equal(p9s["trade_id"].to_numpy(), sample["trade_id"].to_numpy()):
        raise StudyError("The comparison sample differs from the one of the Phase 9 test run")
    log.info(
        "Study data: train %d rows; val_tune %d; val_cal threshold subsample %d; test "
        "comparison sample %d (%d fails)",
        len(train),
        len(vt),
        len(vc),
        len(sample),
        int(sample[target].sum()),
    )
    return Study(
        cfg=cfg,
        train=train,
        X_train=get_model_inputs(train, cfg),
        y_train=train[target].to_numpy(dtype=np.int8),
        strata=strata,
        X_vt=get_model_inputs(vt, cfg),
        y_vt=vt[target].to_numpy(dtype=np.int8),
        vc=vc[["trade_id", group, target]],
        X_vc=get_model_inputs(vc, cfg),
        y_vc=vc[target].to_numpy(dtype=np.int8),
        sample=sample,
        X_test=get_model_inputs(sample, cfg),
        y_test=sample[target].to_numpy(dtype=np.int8),
        phase9=p9s,
    )


def draw(y: np.ndarray, strata: np.ndarray, k: int, rate: float, rng) -> np.ndarray:
    """``k`` row positions with a fail share of ``rate`` (rounded), fails and non-fails each
    spread proportionally over ``strata`` (month x asset class)."""
    ctx = failure_enriched(y, strata, int(k), float(rate), rng)
    if ctx is None:
        raise StudyError(f"Cannot draw {k:,} rows at a fail share of {rate:g} from {len(y):,}")
    return ctx.rows


# --------------------------------------------------------------------------------------
# LR and XGBoost on exactly the given rows (cached on disk)
# --------------------------------------------------------------------------------------
@dataclass
class Fit:
    """Scores of one locally trained model on every frame it was asked to score."""

    scores: dict[str, np.ndarray]
    info: dict


def _frame_hash(*objs) -> bytes:
    h = hashlib.sha256()
    for obj in objs:
        if isinstance(obj, pd.DataFrame):
            h.update(pd.util.hash_pandas_object(obj, index=False).to_numpy().tobytes())
        else:
            h.update(np.ascontiguousarray(obj).tobytes())
    return h.digest()


def _cache_file(cfg: Config, exp: str, label: str, key: str) -> Path:
    return study_dir(cfg) / "cache" / slug(exp) / f"{label}__{key}.npz"


def fit_local(
    study: Study,
    exp: str,
    label: str,
    model: str,
    rows: np.ndarray,
    frames: dict[str, pd.DataFrame],
    seed: int,
    *,
    pool: tuple[pd.DataFrame, np.ndarray] | None = None,
    tune: tuple[pd.DataFrame, np.ndarray] | None = None,
    params: dict | None = None,
    weighting: bool = True,
) -> Fit:
    """Train ``model`` ("lr" or "xgb") on exactly ``rows`` of the pool (train by default) and
    score ``frames``.

    - LR: C from ``logreg.C_grid`` by PR-AUC on ``tune`` (val_tune by default).
    - XGBoost: a light seeded TPE search (``experiments.xgb_trials`` trials, the spec's space)
      with early stopping on ``tune``; or, with ``params``, those settings refitted for their
      ``n_rounds`` (no search, no early stopping).

    The preprocessor is fitted on the same rows. Results are cached by content.
    """
    cfg = study.cfg
    X_pool, y_pool = pool if pool is not None else (study.X_train, study.y_train)
    X_tune, y_tune = tune if tune is not None else (study.X_vt, study.y_vt)
    X_fit = X_pool.iloc[rows].reset_index(drop=True)
    y_fit = np.asarray(y_pool)[rows]
    exp_cfg = cfg["experiments"]
    setting = {
        "model": model,
        "seed": int(seed),
        "weighting": weighting,
        "params": params,
        "C_grid": cfg["logreg"]["C_grid"] if model == "lr" else None,
        "trials": int(exp_cfg["xgb_trials"]) if model == "xgb" and params is None else None,
        "max_rounds": int(cfg["xgb"]["max_estimators"]),
        "early_stopping": int(cfg["xgb"]["early_stopping_rounds"]),
        "frames": sorted(frames),
    }
    h = hashlib.sha256(json.dumps(setting, sort_keys=True, default=str).encode())
    h.update(_frame_hash(X_fit, y_fit))
    if params is None:
        h.update(_frame_hash(X_tune, np.asarray(y_tune)))
    for name in sorted(frames):
        h.update(_frame_hash(frames[name]))
    path = _cache_file(cfg, exp, label, h.hexdigest()[:16])
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            scores = {k.removeprefix("s_"): z[k] for k in z.files if k.startswith("s_")}
            info = json.loads(str(z["info"]))
        return Fit(scores, {**info, "reused": True})
    if _ANALYSIS_ONLY.get():
        raise StudyError(
            f"Analysis only: no saved fit for {exp} / {label} ({path.name}); nothing was fitted"
        )

    pre = Preprocessor(FeatureSpec.from_config(cfg)).fit(X_fit)
    t0 = time.perf_counter()
    if model == "lr":
        lr_model, hist = logreg.tune_logreg(
            pre.transform(X_fit, "lr"),
            y_fit,
            pre.transform(X_tune, "lr"),
            np.asarray(y_tune),
            [float(c) for c in cfg["logreg"]["C_grid"]],
            int(cfg["logreg"]["max_iter"]),
            int(seed),
        )
        chosen = hist.loc[hist["selected"]].iloc[0]
        info = {"C": float(chosen["C"]), "val_tune_pr_auc": float(chosen["val_tune_pr_auc"])}

        def predict(X: pd.DataFrame) -> np.ndarray:
            return lr_model.predict_proba(pre.transform(X, "lr"))[:, 1].astype(np.float64)

    elif model == "xgb":
        device = xgbmod.resolve_device(cfg["xgb"]["device"])
        if params is None:
            res = xgbmod.tune_xgb(
                pre.transform(X_fit, "xgb"),
                y_fit,
                pre.transform(X_tune, "xgb"),
                np.asarray(y_tune),
                n_trials=int(exp_cfg["xgb_trials"]),
                max_rounds=int(cfg["xgb"]["max_estimators"]),
                early_stopping=int(cfg["xgb"]["early_stopping_rounds"]),
                device=device,
                seed=int(seed),
                weighting=weighting,
            )
            booster = res.booster
            info = {k: v for k, v in res.best_params.items() if k not in ("device", "verbosity")}
        else:
            fixed = {k: v for k, v in params.items() if k in XGB_PARAM_KEYS}
            booster = xgb.train(
                {**xgbmod.base_params(device, int(seed)), **fixed},
                xgb.QuantileDMatrix(pre.transform(X_fit, "xgb"), label=y_fit),
                num_boost_round=int(params["n_rounds"]),
            )
            booster.set_param({"device": "cpu"})
            info = {**fixed, "n_rounds": int(params["n_rounds"]), "fixed_settings": True}

        def predict(X: pd.DataFrame) -> np.ndarray:
            return xgbmod.predict(booster, pre.transform(X, "xgb"))

    else:
        raise ValueError(f"Unknown local model {model!r}")
    info.update(
        model=model,
        rows=int(len(rows)),
        fails=int(y_fit.sum()),
        fit_seconds=time.perf_counter() - t0,
        reused=False,
    )
    scores = {name: predict(X) for name, X in frames.items()}
    ensure_dir(path.parent)
    np.savez(path, info=json.dumps(info, default=float), **{f"s_{k}": v for k, v in scores.items()})
    return Fit(scores, info)


XGB_PARAM_KEYS = (
    "max_depth",
    "learning_rate",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
    "gamma",
    "scale_pos_weight",
)


def xgb_settings(info: dict) -> dict:
    """The tree settings and number of rounds of a fitted or saved XGBoost model."""
    return {k: info[k] for k in (*XGB_PARAM_KEYS, "n_rounds") if k in info}


# --------------------------------------------------------------------------------------
# TabPFN jobs
# --------------------------------------------------------------------------------------
def api_data(X_pool: pd.DataFrame, y_pool: np.ndarray, frames: dict[str, pd.DataFrame]):
    """A Phase 7 data object whose "train" frame is the pool contexts are drawn from."""
    empty = pd.DataFrame(columns=["trade_id", "settle_date", "failed"])
    return phase7.Phase7Data(
        X_train=X_pool,
        y_train=np.asarray(y_pool, dtype=np.int8),
        strata=np.zeros(len(y_pool), dtype=np.int32),
        vt=empty,
        vc=empty,
        X=frames,
        vt_rows=0,
    )


def api_job(
    label: str, strategy: str, rows: np.ndarray, target: str, n_score: int, rate=None
) -> phase7.Job:
    if not label.startswith(JOB_PREFIX):
        label = JOB_PREFIX + label
    ctx = Context(label, strategy, np.asarray(rows), len(rows), rate=rate)
    return phase7.Job(label, strategy, ctx, target, np.arange(n_score))


def spent_tokens(cfg: Config) -> int:
    """Tokens charged so far by every finished Phase 10 job (all experiments)."""
    base = cfg.outputs_dir / "tabpfn" / "jobs"
    total = 0
    for res in base.glob(f"{JOB_PREFIX}*/result.json") if base.exists() else []:
        r = json.loads(res.read_text(encoding="utf-8"))
        if r.get("status") == "ok":
            total += int(r.get("tokens_used") or (r.get("estimate") or {}).get("tokens") or 0)
    return total


@dataclass
class ApiRun:
    jobs: list[phase7.Job]
    data: phase7.Phase7Data
    info: dict = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return all(j.p is not None for j in self.jobs)

    def p(self, label: str) -> np.ndarray:
        name = label if label.startswith(JOB_PREFIX) else JOB_PREFIX + label
        for j in self.jobs:
            if j.label == name:
                if j.p is None:
                    raise StudyError(f"TabPFN job {name} has no scores yet")
                return j.p
        raise KeyError(name)


def run_api(
    cfg: Config, exp: str, jobs: list[phase7.Job], data, *, quote_only: bool = False
) -> ApiRun:
    """Price, check and run the experiment's TabPFN jobs (finished ones are reused)."""
    run = ApiRun(jobs, data)
    phase7.resolve(cfg, jobs, data)
    pending = [j for j in jobs if j.status == "planned"]
    info = {"jobs": len(jobs), "reused": len(jobs) - len(pending), "pending": len(pending)}
    run.info = info
    if pending and _ANALYSIS_ONLY.get():
        names = ", ".join(j.label for j in pending[:5])
        raise StudyError(
            f"Analysis only: {len(pending)} TabPFN job(s) of {exp} are not finished on disk "
            f"({names}); no API call was made"
        )
    if pending:
        usage = phase7.quote(cfg, pending, f"quotes_study_{slug(exp)}")
        budget = phase9.budget_info(cfg, pending, usage)
        spent, approved = spent_tokens(cfg), int(cfg["experiments"]["approved_tokens"])
        budget.update(study_spent=spent, approved=approved)
        info["budget"] = budget
        info["quotes"] = {j.name: int(j.quote or 0) for j in pending}  # to count shared jobs once
        if not quote_only:
            quoted = int(budget["quoted_tokens"])
            if spent + quoted > approved:
                raise tp.TabPFNCheckpoint(
                    f"Checkpoint 6: {exp} needs {quoted:,} more tokens; Phase 10 has used "
                    f"{spent:,} of the {approved:,} the student approved. Ask the student.",
                    "plan_over_budget",
                )
            remaining = budget.get("remaining")
            if remaining is not None and quoted > remaining:
                raise tp.TabPFNCheckpoint(
                    f"Checkpoint 6: {exp} is quoted at {quoted:,} tokens, more than the "
                    f"{remaining:,} left on the account.",
                    "plan_over_budget",
                )
            info["stopped"] = phase7.run_jobs(cfg, phase7.run_order(jobs), data)
    if not quote_only:
        save_table(job_table(exp, jobs, data), table_name(exp, "jobs"), cfg.tables_dir)
    info["tokens_charged"] = int(sum(j.tokens_charged() or 0 for j in jobs if j.p is not None))
    return run


def job_table(exp: str, jobs: list[phase7.Job], d) -> pd.DataFrame:
    rows = []
    for j in jobs:
        calls = {c["call"]: c for c in j.result.get("calls", [])}
        fit, pred = calls.get("fit", {}), calls.get("predict", {})
        rows.append(
            {
                "experiment": exp,
                "job": j.label.removeprefix(JOB_PREFIX),
                "strategy": j.strategy,
                "scored": j.target,
                "context_rows": len(j.context.rows),
                "context_fails": int(d.y_train[j.context.rows].sum()),
                "context_fail_share": float(d.y_train[j.context.rows].mean()),
                "scored_rows": len(j.score_rows),
                "status": j.status if j.p is not None else "pending",
                "quoted_tokens": j.tokens_quoted(),
                "tokens_used": j.result.get("tokens_used"),
                "fit_seconds": fit.get("seconds"),
                "predict_seconds": pred.get("seconds"),
                "finished_at": j.result.get("finished_at"),
                "folder": j.name,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# evaluation over seeds
# --------------------------------------------------------------------------------------
@dataclass
class Agg:
    """A result averaged over seeds: point, bootstrap replicates and each seed's point."""

    point: dict[str, float]
    reps: dict[str, np.ndarray]
    per_seed: dict[int, dict[str, float]]

    @property
    def seeds(self) -> list[int]:
        return sorted(self.per_seed)


def _nanmean(stack: np.ndarray, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(stack, axis=axis)


def vector_name(group: str, seed: int) -> str:
    return f"{group}|s{seed}"


def evaluate_vectors(
    cfg: Config,
    es: EvalSet,
    groups: dict[str, dict[int, np.ndarray]],
    *,
    thresholds: dict[str, dict[int, dict[str, float]]] | None = None,
    topk: list[float] | None = None,
):
    """Evaluate every (group, seed) score vector on the same bootstrap replicates."""
    B, ci, _, default_topk, n_bins = _settings(cfg)
    vectors, thr = {}, {}
    for g, by_seed in groups.items():
        for s, v in by_seed.items():
            vectors[vector_name(g, s)] = np.asarray(v, dtype=np.float64)
            if thresholds and g in thresholds and s in thresholds[g]:
                thr[vector_name(g, s)] = thresholds[g][s]
    log.info("Evaluating %d score vectors on %d trades (B=%d)", len(vectors), len(es.y), B)
    return evaluate(
        vectors,
        es,
        B=B,
        seed=cfg.seed,
        ci=ci,
        topk=default_topk if topk is None else topk,
        n_bins=n_bins,
        thresholds=thr,
    )


def aggregate(res, group: str, seeds: list[int]) -> Agg:
    """The mean over ``seeds`` of one group's results, replicate by replicate."""
    evs = {s: res.models[vector_name(group, s)] for s in seeds}
    keys = list(next(iter(evs.values())).point)
    point = {k: float(_nanmean(np.array([e.point[k] for e in evs.values()]))) for k in keys}
    reps = {k: _nanmean(np.vstack([e.reps[k] for e in evs.values()])) for k in keys}
    return Agg(point, reps, {s: dict(e.point) for s, e in evs.items()})


def evaluate_groups(
    cfg: Config,
    es: EvalSet,
    groups: dict[str, dict[int, np.ndarray]],
    *,
    thresholds: dict[str, dict[int, dict[str, float]]] | None = None,
    topk: list[float] | None = None,
) -> dict[str, Agg]:
    """Evaluate every group over all its seeds (see ``evaluate_vectors`` and ``aggregate``)."""
    res = evaluate_vectors(cfg, es, groups, thresholds=thresholds, topk=topk)
    return {g: aggregate(res, g, sorted(by_seed)) for g, by_seed in groups.items()}


def metric_rows(aggs: dict[str, Agg], metrics: list[str], ci: float, **extra) -> list[dict]:
    rows = []
    for g, a in aggs.items():
        for m in metrics:
            if m not in a.point:
                continue
            lo, hi = percentile_ci(a.reps[m], ci)
            per = np.array([p.get(m, np.nan) for p in a.per_seed.values()], dtype=float)
            per = per[np.isfinite(per)]
            rows.append(
                {
                    "group": g,
                    **extra,
                    "metric": m,
                    "seeds": len(a.per_seed),
                    "estimate": a.point[m],
                    "lo": lo,
                    "hi": hi,
                    "sd_over_seeds": float(np.nanstd(per, ddof=1)) if len(per) > 1 else np.nan,
                }
            )
    return rows


def diff_row(a: Agg, b: Agg, metric: str, ci: float, **labels) -> dict:
    delta = a.reps[metric] - b.reps[metric]
    lo, hi = percentile_ci(delta, ci)
    return {
        **labels,
        "metric": metric,
        "test": "paired bootstrap",
        "a": a.point[metric],
        "b": b.point[metric],
        "diff": a.point[metric] - b.point[metric],
        "lo": lo,
        "hi": hi,
        "p": paired_bootstrap_p(delta),
    }


def holm(df: pd.DataFrame, cfg: Config, by: str | None = None) -> pd.DataFrame:
    """Holm's adjustment over ``df`` as one family, or within each value of column ``by``."""
    B, _, alpha, _, _ = _settings(cfg)
    if not len(df):
        return df
    if by is None:
        return holm_family(df, B, alpha)
    parts = [holm_family(part, B, alpha) for _, part in df.groupby(by, sort=False)]
    return pd.concat(parts).loc[df.index]


def holm_planned_and_grouped(df: pd.DataFrame, cfg: Config, by: str) -> pd.DataFrame:
    """Holm over the whole table, the planned family (D-036), as ``p_holm`` / ``reject`` (the
    primary result, D-039); beside it Holm within each value of ``by`` (D-038) as
    ``p_holm_d038`` / ``reject_d038``. A larger family never gives a smaller adjusted p."""
    out = holm(df, cfg)
    if not len(out):
        return out.assign(p_holm_d038=[], reject_d038=[])
    grouped = holm(df, cfg, by=by)
    out["p_holm_d038"] = grouped["p_holm"].to_numpy()
    out["reject_d038"] = grouped["reject"].to_numpy()
    return out


def thresholds_from(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    """The three val_cal rules, chosen on the threshold subsample (raw scores; rank-based)."""
    return choose_thresholds(np.asarray(y), np.asarray(s, dtype=np.float64))


def save_summary(cfg: Config, exp: str, summary: dict) -> Path:
    path = summary_path(cfg, exp)
    write_json({"experiment": exp, **summary}, path)
    return path


def ci_settings(cfg: Config) -> tuple[int, float, float]:
    B, ci, alpha, _, _ = _settings(cfg)
    return B, ci, alpha
