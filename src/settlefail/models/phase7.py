"""Phase 7 runner (``tabpfn-score``): TabPFN on the validation splits, with context selection.

1. **Plan.** Every context comes from train rows only, and every frame sent to the API comes
   from ``get_model_inputs()``. The jobs (one ``fit`` and one ``predict`` call each):
   - a timing test (a random context of ``timing_context_rows`` rows scoring
     ``timing_score_rows`` val_tune rows), run before the first full-train call;
   - the headline: all train rows as one context, scoring the val_tune sample and all of val_cal
     in one call. TabPFN scores each row from the context alone, so sharing a call changes no
     score, and the 2-million-row context is paid for once instead of twice (D-029);
   - the selected-context strategies (random, failure-enriched, nearest-neighbour), scoring the
     val_tune sample.
2. **Price and check.** Pending jobs are priced with ``estimate_cost`` (free). If the total is
   above ``quota_ask_fraction`` of the remaining quota, the run stops at checkpoint 6.
3. **Run.** The timing test, then the headline, then the cheapest jobs first. Finished jobs are
   reused from disk. A run cut short by the daily limit keeps what it has: run the command again
   after 00:00 UTC to continue.
4. **val_tune.** Each strategy is compared with ``full_train`` (paired day-blocked bootstrap,
   Holm). If a selected context has a higher PR-AUC than ``full_train``, it is also scored on
   val_cal as the "best selected context" (a practical comparison).
5. **val_cal.** TabPFN against XGBoost and logistic regression on raw scores (equal data: the
   same train rows), then TabPFN calibrated exactly as in Phase 6 (the same day folds, Platt vs
   isotonic by out-of-fold Brier) and compared on calibrated scores.

Test is never loaded here (rule 4).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.data.load import day_codes, load_split
from settlefail.eda import plots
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
from settlefail.evaluation.metrics import choose_thresholds
from settlefail.features.preprocess import FeatureSpec, Preprocessor, get_model_inputs
from settlefail.models import baselines, phase6
from settlefail.models import tabpfn as tp
from settlefail.models.calibration import METHODS, brier, cross_fit, day_folds, make_calibrator
from settlefail.models.context import (
    Context,
    failure_enriched,
    full_train,
    nearest_neighbour,
    prior_correct,
    random_context,
    stratified_sample,
)
from settlefail.utils.io import ensure_dir, save_figure, save_table, write_json

log = logging.getLogger(__name__)

FULL = "full_train"
TIMING = "timing_test"
BEST = "tabpfn_best"
VAL_CAL_PREFIX = "val_cal__"
SCORED = {
    "vt": "val_tune sample",
    "vc": "val_cal",
    "vt+vc": "val_tune sample + val_cal",
    # Phase 9 (one-time test run): the same job machinery, label-free test rows
    "test_union": "test comparison sample + routed segments",
    "test_sample": "test comparison sample",
}


def summary_path(cfg: Config) -> Path:
    return cfg.outputs_dir / "tabpfn" / "tabpfn_summary.json"


def score_path(cfg: Config, split: str) -> Path:
    return cfg.scores_dir / f"tabpfn_{split}.parquet"


def _topk(cfg: Config) -> list[float]:
    return [float(k) for k in cfg["evaluation"]["topk"]]


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
@dataclass
class Phase7Data:
    X_train: pd.DataFrame
    y_train: np.ndarray
    strata: np.ndarray  # month x asset_class, for the failure-enriched samples
    vt: pd.DataFrame  # the val_tune sample: trade_id, day column, label
    vc: pd.DataFrame  # all of val_cal: trade_id, day column, label
    X: dict[str, pd.DataFrame]  # model inputs of the scored frames: vt, vc and vt+vc
    vt_rows: int  # val_tune rows before sampling

    @property
    def pi(self) -> float:
        return float(self.y_train.mean())

    @property
    def n_vt(self) -> int:
        return len(self.vt)


def load_data(cfg: Config) -> Phase7Data:
    """Train, a uniform sample of val_tune and all of val_cal. Test is not read."""
    target = cfg["targets"]["binary"]
    group = cfg["evaluation"]["daily_group_col"]
    feats = list(FeatureSpec.from_config(cfg).features)
    train = load_split(cfg, "train", columns=[*feats, target, "month_idx"])
    keep = ["trade_id", group, target, *feats]
    vt_all = load_split(cfg, "val_tune", columns=keep)
    vc = load_split(cfg, "val_cal", columns=keep).reset_index(drop=True)
    n = int(cfg["tabpfn_runtime"]["val_tune_sample_rows"])
    if n < len(vt_all):
        # uniform, with the same fraction of trades from every settlement day (rule 5)
        day, _ = day_codes(vt_all[group])
        rows = stratified_sample(
            day, np.arange(len(vt_all)), n, np.random.default_rng([cfg.seed, 1])
        )
        vt = vt_all.iloc[rows].reset_index(drop=True)
    else:
        vt = vt_all.reset_index(drop=True)
    X_vt, X_vc = get_model_inputs(vt, cfg), get_model_inputs(vc, cfg)
    strata = (
        train.groupby(["month_idx", "asset_class"], observed=True, sort=True).ngroup().to_numpy()
    )
    return Phase7Data(
        X_train=get_model_inputs(train, cfg),
        y_train=train[target].to_numpy(dtype=np.int8),
        strata=strata,
        vt=vt[["trade_id", group, target]],
        vc=vc[["trade_id", group, target]],
        X={"vt": X_vt, "vc": X_vc, "vt+vc": pd.concat([X_vt, X_vc], ignore_index=True)},
        vt_rows=len(vt_all),
    )


def standardised(cfg: Config, d: Phase7Data, which: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Features in the Phase 4 logistic-regression space, fitted on train only: median
    imputation, missing indicators, standardised numeric features, one-hot categoricals."""
    pre: Preprocessor = joblib.load(cfg.models_dir / "preprocessor.joblib")
    out = {"train": pre.transform(d.X_train, "lr").astype(np.float32)}
    for w in which:
        out[w] = pre.transform(d.X[w], "lr").astype(np.float32)
    return out


# --------------------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------------------
@dataclass
class Job:
    """One API job (a ``fit`` and a ``predict`` call): a context of train rows, rows to score."""

    label: str
    strategy: str  # timing_test | full_train | random | failure_enriched | nearest_neighbour
    context: Context
    target: str  # the scored frame: "vt", "vc" or "vt+vc"
    score_rows: np.ndarray  # positions in that frame
    name: str = ""  # label + job key: the folder under outputs/tabpfn/jobs
    quote: int | None = None
    status: str = "planned"  # planned | done | reused
    p: np.ndarray | None = None
    result: dict = field(default_factory=dict)

    @property
    def group(self) -> str:
        """The strategy entry the job belongs to (nearest-neighbour clusters share one)."""
        return self.context.name

    def tokens_quoted(self) -> int | None:
        if self.quote is not None:
            return self.quote
        return (self.result.get("estimate") or {}).get("tokens")

    def tokens_charged(self) -> int | None:
        used = self.result.get("tokens_used")
        if used is not None:
            return int(used)
        return (self.result.get("estimate") or {}).get("tokens") if self.p is not None else None


def frames(job: Job, d: Phase7Data) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    rows = job.context.rows
    whole = len(rows) == len(d.X_train)
    X_ctx = d.X_train if whole else d.X_train.iloc[rows].reset_index(drop=True)
    X_score = d.X[job.target].iloc[job.score_rows].reset_index(drop=True)
    return X_ctx, d.y_train[rows], X_score


def _skip(name: str, family: str, k: int, reason: str) -> dict:
    return {"strategy": name, "family": family, "context_rows": k, "reason": reason}


def plan_jobs(
    cfg: Config, d: Phase7Data, Z: dict[str, np.ndarray] | None
) -> tuple[list[Job], list[dict]]:
    """The val_tune jobs in plan order, and the strategy entries skipped, with the reason."""
    tcfg, rcfg, seed = cfg["tabpfn"], cfg["tabpfn_runtime"], cfg.seed
    n_train, n_vt, n_vc = len(d.y_train), d.n_vt, len(d.vc)
    n_fails = int(d.y_train.sum())
    max_rows = tcfg.get("max_context_rows")
    if max_rows and n_train > int(max_rows):
        raise NotImplementedError(
            f"The train set ({n_train:,} rows) is above max_context_rows ({int(max_rows):,}): "
            "the chunk ensemble of the spec's equal-data rule would be needed."
        )
    jobs: list[Job] = []
    skipped: list[dict] = []

    k = min(int(rcfg["timing_context_rows"]), n_train)
    rows = random_context(n_train, k, np.random.default_rng([seed, 2])).rows
    m = min(int(rcfg["timing_score_rows"]), n_vt)
    score = np.sort(np.random.default_rng([seed, 3]).choice(n_vt, size=m, replace=False))
    jobs.append(Job(TIMING, TIMING, Context(TIMING, TIMING, rows, k), "vt", score))
    jobs.append(Job(FULL, FULL, full_train(n_train), "vt+vc", np.arange(n_vt + n_vc)))

    strategies = set(tcfg["strategies"])
    every_vt = np.arange(n_vt)
    sizes = [int(s) for s in tcfg["context_sizes"]]
    too_big = f"context not smaller than train ({n_train:,} rows)"
    if "random" in strategies:
        for k in sizes:
            if k >= n_train:
                skipped.append(_skip(f"random_{k}", "random", k, too_big))
                continue
            ctx = random_context(n_train, k, np.random.default_rng([seed, 10, k]))
            jobs.append(Job(ctx.name, "random", ctx, "vt", every_vt))
    if "failure_enriched" in strategies:
        for k in sizes:
            for rate in (float(r) for r in tcfg["enrichment_rates"]):
                name = f"failure_enriched_{k}_{rate:g}"
                if k >= n_train:
                    skipped.append(_skip(name, "failure_enriched", k, too_big))
                    continue
                rng = np.random.default_rng([seed, 20, k, round(1000 * rate)])
                ctx = failure_enriched(d.y_train, d.strata, k, rate, rng)
                if ctx is None:
                    need = int(round(k * rate))
                    reason = f"needs {need:,} fails; train has {n_fails:,}"
                    skipped.append(_skip(name, "failure_enriched", k, reason))
                    continue
                jobs.append(Job(ctx.name, "failure_enriched", ctx, "vt", every_vt))
    if "nearest_neighbour" in strategies:
        for k in (int(s) for s in rcfg["nn_context_sizes"]):
            if k >= n_train:
                skipped.append(_skip(f"nearest_neighbour_{k}", "nearest_neighbour", k, too_big))
                continue
            labels, ctxs = nearest_neighbour(
                Z["train"],
                d.y_train,
                Z["vt"],
                k,
                int(tcfg["nn_clusters"]),
                float(rcfg["nn_min_fail_share"]),
                seed,
                rcfg.get("nn_method", "topup"),
            )
            for c in ctxs:
                label = f"{c.name}_c{c.cluster:02d}"
                jobs.append(
                    Job(label, "nearest_neighbour", c, "vt", np.flatnonzero(labels == c.cluster))
                )
    return jobs, skipped


def resolve(cfg: Config, jobs: list[Job], d: Phase7Data) -> None:
    """Give every job its name (label + key) and load the finished ones from disk."""
    for job in jobs:
        job.name = tp.job_name(cfg, job.label, *frames(job, d))
        hit = tp.finished(cfg, job.name)
        if hit is not None:
            job.p, job.result = hit
            job.status = "reused"


def quote(cfg: Config, jobs: list[Job], name: str) -> dict:
    """Price ``jobs`` with ``estimate_cost`` (free: only row and column counts are sent)."""
    n_est = int(cfg["tabpfn"]["n_estimators"])
    shapes = [
        {
            "scenario": j.label,
            "train_rows": len(j.context.rows),
            "test_rows": len(j.score_rows),
            "n_estimators": n_est,
        }
        for j in jobs
    ]
    quotes, usage = tp.quote_shapes(cfg, shapes, name=name)
    for j, q in zip(jobs, quotes, strict=True):
        j.quote = int(q["tokens"])
    return usage


def check_budget(cfg: Config, jobs: list[Job], usage: dict) -> dict:
    """Checkpoint 6 when the quoted total is above ``quota_ask_fraction`` of what is left."""
    total = sum(j.quote or 0 for j in jobs)
    used, limit = usage.get("used"), usage.get("limit")
    remaining = None if used is None or limit is None else max(limit - used, 0)
    fraction = float(cfg["tabpfn"]["quota_ask_fraction"])
    info = {
        "pending_jobs": len(jobs),
        "quoted_tokens": total,
        "used": used,
        "limit": limit,
        "remaining": remaining,
        "ask_above": None if remaining is None else fraction * remaining,
    }
    if remaining is not None and total > fraction * remaining:
        raise tp.TabPFNCheckpoint(
            f"Checkpoint 6: the {len(jobs)} pending TabPFN jobs are quoted at {total:,} tokens, "
            f"more than {fraction:.0%} of the remaining quota ({remaining:,} of {limit:,}). "
            "The plan is in tables/tabpfn_jobs.csv. Reduce it in the config or confirm.",
            "plan_over_budget",
        )
    return info


def run_order(jobs: list[Job]) -> list[Job]:
    """The timing test, then the headline, then the cheapest jobs first."""
    head = [j for j in jobs if j.strategy in (TIMING, FULL)]
    rest = [j for j in jobs if j.strategy not in (TIMING, FULL)]
    rest.sort(key=lambda j: j.quote if j.quote is not None else len(j.context.rows))
    return head + rest


def check_timing(job: Job) -> None:
    used, quoted = job.result.get("tokens_used"), job.quote
    if used is not None and quoted is not None and used > 1.1 * quoted:
        raise tp.TabPFNCheckpoint(
            f"Checkpoint 6: the timing test was charged {used:,} tokens but quoted {quoted:,}. "
            "The quotes cannot be trusted for the larger jobs, so nothing else was sent.",
            "quote_mismatch",
        )


def run_jobs(cfg: Config, jobs: list[Job], d: Phase7Data) -> dict | None:
    """Run the planned jobs in order. Returns a stop record when the daily limit or a quota
    refusal ends the run early (finished jobs are kept); other checkpoints are raised."""
    daily = int(cfg["tabpfn_runtime"]["daily_limit_tokens"])
    for job in jobs:
        if job.status != "planned":
            continue
        today = tp.tokens_logged_today(cfg)
        if job.quote is not None and today + job.quote > daily:
            return {
                "reason": "daily_limit",
                "job": job.label,
                "message": f"job {job.label} is quoted at {job.quote:,} tokens and this project "
                f"has logged {today:,} tokens since 00:00 UTC; together above the daily limit "
                f"of {daily:,}. Run the command again after 00:00 UTC (05:30 IST).",
            }
        X_ctx, y_ctx, X_score = frames(job, d)
        log.info(
            "TabPFN job %s: context %d rows (%d fails), %d rows to score, quoted %s tokens",
            job.label,
            len(y_ctx),
            int(y_ctx.sum()),
            len(X_score),
            f"{job.quote:,}" if job.quote is not None else "?",
        )
        try:
            job.p, job.result = tp.score_job(
                cfg, job.label, X_ctx, y_ctx, X_score, name=job.name, strategy=job.strategy
            )
        except tp.TabPFNCheckpoint as exc:
            if exc.status == "quota":
                return {"reason": "quota", "job": job.label, "message": str(exc)}
            raise
        job.status = "reused" if job.result.get("reused") else "done"
        log.info(
            "TabPFN job %s: %s, %s tokens",
            job.label,
            job.status,
            f"{job.tokens_charged():,}" if job.tokens_charged() is not None else "?",
        )
        if job.strategy == TIMING:
            check_timing(job)
    return None


# --------------------------------------------------------------------------------------
# scores
# --------------------------------------------------------------------------------------
def correction(job: Job, d: Phase7Data) -> tuple[float, float] | None:
    """(context fail share, target share) of the job's prior correction, or ``None``."""
    share = job.context.fail_share(d.y_train)
    if job.strategy == "failure_enriched":
        return share, d.pi
    if job.strategy == "nearest_neighbour" and job.context.meta.get("topped_up_fails", 0) > 0:
        # undo only the top-up; half a fail keeps an all-settled neighbourhood above zero
        natural = max(float(job.context.meta["natural_fail_share"]), 0.5 / job.context.size)
        return share, natural
    return None


def assemble(jobs: list[Job], d: Phase7Data, n_rows: int) -> np.ndarray:
    """One prior-corrected score vector from a strategy's jobs (one per cluster or one)."""
    out = np.full(n_rows, np.nan)
    for j in jobs:
        p = j.p
        c = correction(j, d)
        if c is not None:
            p = prior_correct(p, pi=c[1], pi_c=c[0])
        out[j.score_rows] = p
    if not np.isfinite(out).all():
        raise RuntimeError("Some rows were not scored by any job")
    return out


def strategy_groups(jobs: list[Job]) -> dict[str, list[Job]]:
    groups: dict[str, list[Job]] = {}
    for j in jobs:
        if j.strategy != TIMING and j.target != "vc":
            groups.setdefault(j.group, []).append(j)
    return groups


def val_tune_scores(jobs: list[Job], d: Phase7Data) -> tuple[dict[str, np.ndarray], list[str]]:
    """Prior-corrected val_tune-sample scores per finished strategy, and the pending ones."""
    scores, pending = {}, []
    for name, group in strategy_groups(jobs).items():
        if any(j.p is None for j in group):
            pending.append(name)
        elif name == FULL:
            scores[name] = group[0].p[: d.n_vt]
        else:
            scores[name] = assemble(group, d, d.n_vt)
    return scores, pending


def best_jobs(cfg: Config, d: Phase7Data, best: str, jobs: list[Job], Z: dict | None) -> list[Job]:
    """The best selected context applied to val_cal (nearest-neighbour clusters val_cal)."""
    group = strategy_groups(jobs)[best]
    family = group[0].strategy
    if family != "nearest_neighbour":
        return [
            Job(f"{VAL_CAL_PREFIX}{best}", family, group[0].context, "vc", np.arange(len(d.vc)))
        ]
    rcfg = cfg["tabpfn_runtime"]
    labels, ctxs = nearest_neighbour(
        Z["train"],
        d.y_train,
        Z["vc"],
        group[0].context.size,
        int(cfg["tabpfn"]["nn_clusters"]),
        float(rcfg["nn_min_fail_share"]),
        cfg.seed,
        rcfg.get("nn_method", "topup"),
    )
    return [
        Job(
            f"{VAL_CAL_PREFIX}{c.name}_c{c.cluster:02d}",
            family,
            c,
            "vc",
            np.flatnonzero(labels == c.cluster),
        )
        for c in ctxs
    ]


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------
def evaluate_val_tune(
    cfg: Config, d: Phase7Data, scores: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = cfg["evaluation"]
    es = EvalSet.from_frame(d.vt, ev["daily_group_col"], cfg["targets"]["binary"])
    result = evaluate(
        scores,
        es,
        B=int(ev["bootstrap_B"]),
        seed=cfg.seed,
        ci=float(ev["ci"]),
        topk=_topk(cfg),
        n_bins=int(ev["ece_bins"]),
        thresholds={},
    )
    pairs = [(s, FULL) for s in scores if s != FULL]
    comps = comparison_table(result, pairs, ["pr_auc"], float(ev["alpha"]))
    return metrics_table(result), comps


def strategy_table(
    cfg: Config,
    jobs: list[Job],
    d: Phase7Data,
    metrics: pd.DataFrame,
    comps: pd.DataFrame,
    skipped: list[dict],
) -> pd.DataFrame:
    """One row per strategy: context, cost, val_tune metrics and the difference to full_train."""
    k1 = f"{topk_name(_topk(cfg)[0])}_capture"
    point = metrics.set_index(["model", "metric"]) if len(metrics) else None
    rows = []
    for name, group in strategy_groups(jobs).items():
        shares = [j.context.fail_share(d.y_train) for j in group]
        corrected = [correction(j, d) is not None for j in group]
        charged = [j.tokens_charged() for j in group]
        row = {
            "strategy": name,
            "family": group[0].strategy,
            "context_rows": len(group[0].context.rows),
            "contexts": len(group),
            "fail_share_min": min(shares),
            "fail_share_max": max(shares),
            "prior_corrected_contexts": int(sum(corrected)),
            "tokens": sum(c for c in charged if c is not None),
            "status": "done" if all(j.p is not None for j in group) else "pending",
        }
        if point is not None and (name, "pr_auc") in point.index:
            pr = point.loc[(name, "pr_auc")]
            row.update(
                pr_auc=pr["estimate"],
                pr_auc_lo=pr["lo"],
                pr_auc_hi=pr["hi"],
                roc_auc=point.loc[(name, "roc_auc"), "estimate"],
                topk1_capture=point.loc[(name, k1), "estimate"],
                brier=point.loc[(name, "brier"), "estimate"],
            )
        if len(comps):
            c = comps[
                (comps["model_a"] == name)
                & (comps["metric"] == "pr_auc")
                & (comps["test"] == "paired bootstrap")
            ]
            if len(c):
                c = c.iloc[0]
                row.update(
                    diff_vs_full=c["diff"],
                    diff_lo=c["lo"],
                    diff_hi=c["hi"],
                    p=c["p"],
                    p_holm=c["p_holm"],
                )
        rows.append(row)
    for s in skipped:
        rows.append(
            {
                "strategy": s["strategy"],
                "family": s["family"],
                "context_rows": s["context_rows"],
                "contexts": 0,
                "status": f"skipped: {s['reason']}",
            }
        )
    return pd.DataFrame(rows)


def calibrate(p: np.ndarray, y: np.ndarray, folds: np.ndarray, methods: list[str]) -> dict:
    """Phase 6 procedure: OOF scores per method, selection by OOF Brier, refit on all rows."""
    oof = {m: cross_fit(p, y, folds, m) for m in methods}
    scores = {m: brier(y, s) for m, s in oof.items()}
    selected = min(scores, key=scores.get)
    return {
        "oof": oof,
        "oof_brier": scores,
        "selected": selected,
        "calibrator": make_calibrator(selected).fit(p, y),
    }


def evaluate_val_cal(
    cfg: Config, d: Phase7Data, p_tab: np.ndarray, p_best: np.ndarray | None
) -> dict:
    """Raw and calibrated comparison of TabPFN with XGBoost and logistic regression."""
    ev, ccfg = cfg["evaluation"], cfg["calibration"]
    tables = cfg.tables_dir
    es = EvalSet.from_frame(d.vc, ev["daily_group_col"], cfg["targets"]["binary"])
    ids = d.vc["trade_id"].to_numpy()
    raw = pd.read_parquet(baselines.score_path(cfg, "val_cal"))
    cal = pd.read_parquet(phase6.calibrated_path(cfg))
    for frame, command in ((raw, "train-baselines"), (cal, "calibrate")):
        if not np.array_equal(frame["trade_id"].to_numpy(), ids):
            raise ValueError(f"Saved val_cal scores do not line up with val_cal: rerun {command}")
    y = es.y.astype(np.float64)
    folds = day_folds(es.day, int(ccfg["folds"]), cfg.seed)
    if not np.array_equal(folds, cal["fold"].to_numpy()):
        raise ValueError("The day folds differ from Phase 6: rerun calibrate")
    methods = [m for m in ccfg["methods"] if m in METHODS]

    tab = {"tabpfn": p_tab, **({BEST: p_best} if p_best is not None else {})}
    calib = {m: calibrate(p, y, folds, methods) for m, p in tab.items()}
    raw_scores = {
        NO_SKILL: np.full(len(y), d.pi),
        "lr": raw["p_fail_lr"].to_numpy(dtype=np.float64),
        "xgb": raw["p_fail_xgb"].to_numpy(dtype=np.float64),
        **tab,
    }
    cal_scores = {
        "lr_cal": cal["p_fail_lr"].to_numpy(dtype=np.float64),
        "xgb_cal": cal["p_fail_xgb"].to_numpy(dtype=np.float64),
        **{f"{m}_cal": c["oof"][c["selected"]] for m, c in calib.items()},
    }
    thresholds = {name: choose_thresholds(es.y, s) for name, s in cal_scores.items()}
    topk = _topk(cfg)
    B = int(ev["bootstrap_B"])
    log.info("Bootstrap on val_cal: B=%d, %d score vectors", B, len(raw_scores) + len(cal_scores))
    result = evaluate(
        {**raw_scores, **cal_scores},
        es,
        B=B,
        seed=cfg.seed,
        ci=float(ev["ci"]),
        topk=topk,
        n_bins=int(ev["ece_bins"]),
        thresholds=thresholds,
    )
    compare = [
        "pr_auc",  # ROC-AUC is compared with DeLong (added by comparison_table)
        "recall_at_p50",
        *[f"{topk_name(k)}_capture" for k in topk],
        *[f"{topk_name(k)}_precision" for k in topk],
    ]
    pairs = [("tabpfn", "xgb"), ("tabpfn", "lr"), *([(BEST, "xgb")] if p_best is not None else [])]
    alpha = float(ev["alpha"])
    comps = pd.concat(
        [
            comparison_table(result, pairs, compare, alpha).assign(scores="raw"),
            comparison_table(
                result, [(f"{a}_cal", f"{b}_cal") for a, b in pairs], ["brier"], alpha, False
            ).assign(scores="calibrated (OOF)"),
        ],
        ignore_index=True,
    )
    comps["data"] = np.where(comps["model_a"].str.startswith(BEST), "practical", "equal data")
    save_table(metrics_table(result), "tabpfn_val_cal_metrics", tables)
    save_table(threshold_table(result), "tabpfn_val_cal_thresholds", tables)
    save_table(comps, "tabpfn_val_cal_comparisons", tables)
    selection = pd.DataFrame(
        [
            {"model": m, "method": method, "oof_brier": c["oof_brier"][method]}
            | {"selected": method == c["selected"]}
            for m, c in calib.items()
            for method in methods
        ]
    )
    save_table(selection, "tabpfn_calibration_selection", tables, digits=6)
    pr_points = pd.concat(
        [pr_curve_points(es.y, raw_scores[m]).assign(model=m) for m in ("lr", "xgb", *tab)],
        ignore_index=True,
    )[["model", "recall", "precision"]]
    save_table(pr_points, "tabpfn_val_cal_pr_curve", tables)
    rel = phase6.reliability_table(
        es.y,
        {f"{m}_raw": p for m, p in tab.items()},
        {m: c["oof"][c["selected"]] for m, c in calib.items()},
        int(ev["ece_bins"]),
        models=tuple(tab),
    )
    save_table(rel, "tabpfn_reliability", tables)
    _fig_pr_curves(pr_points, float(es.y.mean()), cfg.figures_dir)
    phase6._fig_reliability(
        rel,
        {m: c["selected"] for m, c in calib.items()},
        cfg.figures_dir,
        models=tuple(tab),
        name="tabpfn_reliability",
        title="TabPFN reliability on val_cal: 15 equal-mass bins, before and after calibration",
    )

    out = pd.DataFrame({"trade_id": ids, "fold": folds})
    for m, c in calib.items():
        col = "p_fail_tabpfn" if m == "tabpfn" else "p_fail_tabpfn_best"
        out[f"{col}_raw"] = tab[m]
        out[col] = c["oof"][c["selected"]]
        for method in methods:
            out[f"{col}_{method}"] = c["oof"][method]
    out.to_parquet(score_path(cfg, "val_cal"), index=False)
    joblib.dump(
        {m: {"method": c["selected"], "calibrator": c["calibrator"]} for m, c in calib.items()},
        cfg.models_dir / "tabpfn_calibrators.joblib",
    )
    params = {}
    for m, c in calib.items():
        entry = {"method": c["selected"], "oof_brier": c["oof_brier"]}
        if c["selected"] == "platt":
            entry["platt"] = {"a": c["calibrator"].a, "b": c["calibrator"].b}
        entry["thresholds"] = thresholds[f"{m}_cal"]
        params[m] = entry
    write_json(
        {"source": "val_cal OOF calibrated scores (Phase 6 procedure)", **params},
        cfg.models_dir / "tabpfn_calibration.json",
    )
    pr = {name: float(result.models[name].point["pr_auc"]) for name in (*raw_scores, *cal_scores)}
    return {
        "rows": int(len(y)),
        "fails": int(es.y.sum()),
        "days": es.n_days,
        "selected": {m: c["selected"] for m, c in calib.items()},
        "oof_brier": {m: c["oof_brier"] for m, c in calib.items()},
        "pr_auc": pr,
        "brier": {name: float(result.models[name].point["brier"]) for name in cal_scores},
    }


def job_table(jobs: list[Job], d: Phase7Data) -> pd.DataFrame:
    """Every API job: context, rows scored, quote, charge and timings."""
    rows = []
    for j in jobs:
        calls = {c["call"]: c for c in j.result.get("calls", [])}
        fit, pred = calls.get("fit", {}), calls.get("predict", {})
        local = j.result.get("local", {})
        rows.append(
            {
                "job": j.label,
                "strategy": j.strategy,
                "group": (
                    f"{VAL_CAL_PREFIX}{j.group}"
                    if j.target == "vc"
                    else f"test__{j.group}"
                    if j.target.startswith("test")
                    else j.group
                ),
                "scored": SCORED[j.target],
                "context_rows": len(j.context.rows),
                "context_fail_share": j.context.fail_share(d.y_train),
                "scored_rows": len(j.score_rows),
                "status": j.status if j.p is not None else "pending",
                "quoted_tokens": j.tokens_quoted(),
                "tokens_used": j.result.get("tokens_used"),
                "fit_seconds": fit.get("seconds"),
                "predict_seconds": pred.get("seconds"),
                "predict_ms_per_1000": (
                    1e6 * pred["seconds"] / len(j.score_rows) if pred else None
                ),
                "worker_seconds": local.get("wall_seconds"),
                "worker_peak_mem_mb": local.get("worker_peak_mem_mb"),
                "finished_at": j.result.get("finished_at"),
                "folder": j.name,
            }
        )
    return pd.DataFrame(rows)


def timing_summary(jobs: list[Job], n_train: int) -> dict | None:
    """The timing test and what it predicts for the headline job (rough: fit time is taken to
    grow with the context rows, predict time with the quoted tokens)."""
    t = next(j for j in jobs if j.strategy == TIMING)
    h = next(j for j in jobs if j.strategy == FULL)
    if t.p is None:
        return None
    calls = {c["call"]: c for c in t.result.get("calls", [])}
    out = {
        "context_rows": len(t.context.rows),
        "scored_rows": len(t.score_rows),
        "fit_seconds": calls["fit"]["seconds"],
        "predict_seconds": calls["predict"]["seconds"],
        "quoted_tokens": t.tokens_quoted(),
        "tokens_used": t.result.get("tokens_used"),
    }
    tq, hq = t.tokens_quoted(), h.tokens_quoted()
    if tq and hq:
        out["headline_extrapolated"] = {
            "fit_seconds": out["fit_seconds"] * n_train / out["context_rows"],
            "predict_seconds": out["predict_seconds"] * hq / tq,
            "tokens": hq,
        }
    if h.p is not None:
        hc = {c["call"]: c for c in h.result.get("calls", [])}
        out["headline_actual"] = {
            "fit_seconds": hc["fit"]["seconds"],
            "predict_seconds": hc["predict"]["seconds"],
            "tokens": h.tokens_charged(),
        }
    return out


# --------------------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------------------
def run_tabpfn(cfg: Config) -> dict:
    tcfg = cfg["tabpfn"]
    tables, figures = cfg.tables_dir, cfg.figures_dir
    for path, command in (
        (cfg.models_dir / "preprocessor.joblib", "train-baselines"),
        (baselines.score_path(cfg, "val_cal"), "train-baselines"),
        (phase6.calibrated_path(cfg), "calibrate"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `{command}` first")
    tp.worker_python(cfg)  # fail early if the TabPFN environment is missing
    ensure_dir(cfg.scores_dir)

    d = load_data(cfg)
    need_z = "nearest_neighbour" in tcfg["strategies"]
    Z = standardised(cfg, d, ("vt",)) if need_z else None
    jobs, skipped = plan_jobs(cfg, d, Z)
    resolve(cfg, jobs, d)
    pending = [j for j in jobs if j.status == "planned"]
    log.info(
        "TabPFN plan: %d jobs (%d finished earlier), %d strategy entries skipped",
        len(jobs),
        len(jobs) - len(pending),
        len(skipped),
    )
    budget, usage, stopped = None, {}, None
    if pending:
        usage = quote(cfg, pending, "quotes_phase7")
        save_table(job_table(jobs, d), "tabpfn_jobs", tables)
        budget = check_budget(cfg, pending, usage)
        log.info(
            "Pending jobs quoted at %s tokens in total; account usage %s of %s",
            f"{budget['quoted_tokens']:,}",
            usage.get("used"),
            usage.get("limit"),
        )
        stopped = run_jobs(cfg, run_order(jobs), d)

    # ---- val_tune: strategies against full_train ------------------------------------------
    scores, pending_strategies = val_tune_scores(jobs, d)
    best, extra = None, []
    if FULL in scores:
        metrics_vt, comps_vt = evaluate_val_tune(cfg, d, scores)
        save_table(metrics_vt, "tabpfn_val_tune_metrics", tables)
        save_table(comps_vt, "tabpfn_val_tune_comparisons", tables)
        table = strategy_table(cfg, jobs, d, metrics_vt, comps_vt, skipped)
        save_table(table, "tabpfn_val_tune_strategies", tables)
        _fig_strategies(table, figures)
        sample = pd.DataFrame({"trade_id": d.vt["trade_id"].to_numpy()})
        for name, s in scores.items():
            sample[f"p_fail_{name}"] = s
        sample.to_parquet(score_path(cfg, "val_tune_sample"), index=False)
        if not pending_strategies and stopped is None:
            pr = metrics_vt.query("metric == 'pr_auc'").set_index("model")["estimate"]
            best = str(pr.loc[list(scores)].idxmax())
            if best != FULL:
                if strategy_groups(jobs)[best][0].strategy == "nearest_neighbour":
                    Z = {**(Z or {}), **standardised(cfg, d, ("vc",))}
                extra = best_jobs(cfg, d, best, jobs, Z)
                resolve(cfg, extra, d)
                todo = [j for j in extra if j.status == "planned"]
                if todo:
                    usage = quote(cfg, todo, "quotes_phase7_best")
                    check_budget(cfg, todo, usage)
                    stopped = run_jobs(cfg, run_order(extra), d)

    # ---- val_cal: TabPFN vs XGBoost and LR ---------------------------------------------------
    headline = next(j for j in jobs if j.strategy == FULL)
    val_cal = None
    if headline.p is not None:
        p_best = None
        if extra and all(j.p is not None for j in extra):
            p_best = assemble(extra, d, len(d.vc))
        val_cal = evaluate_val_cal(cfg, d, headline.p[d.n_vt :], p_best)

    all_jobs = jobs + extra
    save_table(job_table(all_jobs, d), "tabpfn_jobs", tables)
    done = [j for j in all_jobs if j.p is not None]
    source = headline if headline.p is not None else (done[0] if done else None)
    result = source.result if source is not None else {}
    complete = len(done) == len(all_jobs) and not pending_strategies and stopped is None
    summary = {
        "mode": cfg.mode,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "complete": complete,
        "stopped": stopped,
        "model_path": tcfg["model_path"],
        "n_estimators": int(tcfg["n_estimators"]),
        "random_state": cfg.seed,
        "versions": result.get("versions"),
        "pricing_version": (result.get("estimate") or {}).get("pricing_version"),
        "headline_finished_at": headline.result.get("finished_at"),
        "max_context_rows": tcfg.get("max_context_rows"),
        "train": {
            "rows": int(len(d.y_train)),
            "fails": int(d.y_train.sum()),
            "fail_rate": d.pi,
        },
        "val_tune_sample": {
            "rows": d.n_vt,
            "of": d.vt_rows,
            "fails": int(d.vt[cfg["targets"]["binary"]].sum()),
            "sampled": d.n_vt < d.vt_rows,
        },
        "strategies": {
            "configured": list(tcfg["strategies"]),
            "context_sizes": [int(k) for k in tcfg["context_sizes"]],
            "nn_context_sizes": [int(k) for k in cfg["tabpfn_runtime"]["nn_context_sizes"]],
            "nn_clusters": int(tcfg["nn_clusters"]),
            "nn_min_fail_share": float(cfg["tabpfn_runtime"]["nn_min_fail_share"]),
            "nn_method": cfg["tabpfn_runtime"].get("nn_method", "topup"),
            "enrichment_rates": [float(r) for r in tcfg["enrichment_rates"]],
            "pending": pending_strategies,
            "skipped": skipped,
        },
        "jobs": {
            "total": len(all_jobs),
            "finished": len(done),
            "run_now": sum(j.status == "done" for j in all_jobs),
            "pending": [j.label for j in all_jobs if j.p is None],
        },
        "tokens": {
            "charged_all_jobs": sum(j.tokens_charged() or 0 for j in done),
            "charged_this_run": sum(
                j.tokens_charged() or 0 for j in all_jobs if j.status == "done"
            ),
            "quoted_pending": sum(j.tokens_quoted() or 0 for j in all_jobs if j.p is None),
        },
        "usage": usage,
        "budget": budget,
        "timing_test": timing_summary(jobs, len(d.y_train)),
        "best_strategy": best,
        "best_on_val_cal": (
            None
            if best is None
            else "not needed: full_train is the best"
            if best == FULL
            else "done"
            if extra and all(j.p is not None for j in extra)
            else "pending"
        ),
        "val_cal": val_cal,
        "bootstrap_B": int(cfg["evaluation"]["bootstrap_B"]),
        "ci": float(cfg["evaluation"]["ci"]),
    }
    write_json(summary, summary_path(cfg))
    if stopped is not None:
        log.warning("TabPFN run stopped early (%s): %s", stopped["reason"], stopped["message"])
    return summary


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def strategy_label(name: str, context_rows: int | None = None) -> str:
    """Readable strategy name: random_10000 -> random 10,000."""
    if name == FULL:
        return f"full_train ({context_rows:,} rows)" if context_rows else "full_train"
    family, _, rest = name.partition("_")
    if name.startswith("failure_enriched_"):
        k, rate = name.removeprefix("failure_enriched_").split("_")
        return f"failure-enriched {int(k):,}, {100 * float(rate):g}% fails"
    if name.startswith("nearest_neighbour_"):
        return f"nearest-neighbour {int(name.removeprefix('nearest_neighbour_')):,}"
    return f"{family} {int(rest):,}" if rest.isdigit() else name


def _fig_strategies(table: pd.DataFrame, out: Path) -> None:
    if "pr_auc" not in table:
        return
    done = table[table["pr_auc"].notna()].reset_index(drop=True)
    labels = [
        strategy_label(s, int(n))
        for s, n in zip(done["strategy"], done["context_rows"], strict=True)
    ]
    fig, ax = plots.new_figure(6.8, 0.34 * len(done) + 1.6)
    plots.hbar_ci(
        ax,
        labels,
        done["pr_auc"].to_numpy(),
        done["pr_auc_lo"].to_numpy(),
        done["pr_auc_hi"].to_numpy(),
        color=plots.MODEL_COLORS["tabpfn"],
    )
    plots.add_headroom(ax, len(done))
    full = float(done.loc[done["strategy"] == FULL, "pr_auc"].iloc[0])
    plots.reference_line(ax, full, f"full_train {full:.3f}", axis="x")
    ax.set_xlabel("PR-AUC on the val_tune sample, 95% CI (prior-corrected where enriched)")
    ax.set_title("TabPFN context strategies vs the whole train set as context")
    save_figure(fig, "tabpfn_strategies_val_tune", out)


def _fig_pr_curves(points: pd.DataFrame, fail_rate: float, out: Path) -> None:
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
    ax.set_title("Precision-recall curves on val_cal (raw scores)")
    ax.legend(loc="upper right", frameon=False)
    save_figure(fig, "tabpfn_val_cal_pr_curves", out)
