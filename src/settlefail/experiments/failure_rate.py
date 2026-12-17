"""Phase 10, failure-rate sweep (equal data): does the training fail share matter?

For each fail share r in ``experiments.failure_rates`` and each seed, ``failure_sweep_size`` train
rows are drawn with exactly that share of fails (non-fails subsampled; both classes spread over
month x asset class). XGBoost (light TPE search on val_tune, ``scale_pos_weight`` kept at 1 so
the share itself is the treatment) trains on those rows; TabPFN gets the same rows as context.
Both are evaluated on the natural-rate test comparison sample: PR-AUC, and the Brier score after
the spec's prior correction from r back to the train fail rate (the raw Brier is kept too).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.eda import plots
from settlefail.experiments import common as c
from settlefail.models.context import prior_correct
from settlefail.utils.io import save_figure, save_table

log = logging.getLogger(__name__)

EXP = "failure-rate"
MODELS = ("xgb", "tabpfn")


def rates(cfg: Config) -> list[float]:
    return [float(r) for r in cfg["experiments"]["failure_rates"]]


def size(cfg: Config) -> int:
    return int(cfg["experiments"]["failure_sweep_size"])


def seeds(cfg: Config) -> list[int]:
    return [int(s) for s in cfg["experiments"]["seeds"]]


def rows_for(study: c.Study, rate: float, seed: int) -> np.ndarray:
    k = size(study.cfg)
    return c.draw(study.y_train, study.strata, k, rate, c.rng_for(study.cfg, EXP, seed, rate, k))


def label(rate: float, seed: int, k: int) -> str:
    return f"fr_enriched_{k}_{rate:g}_s{seed}"


def tabpfn_plan(study: c.Study):
    frames = {"test": study.X_test}
    data = c.api_data(study.X_train, study.y_train, frames)
    k = size(study.cfg)
    jobs = [
        c.api_job(
            label(r, s, k),
            "failure_enriched",
            rows_for(study, r, s),
            "test",
            len(study.y_test),
            rate=r,
        )  # fmt: skip
        for r in rates(study.cfg)
        for s in seeds(study.cfg)
    ]
    return jobs, data


def run(cfg: Config, *, quote_only: bool = False) -> dict:
    study = c.load_study(cfg)
    jobs, data = tabpfn_plan(study)
    api = c.run_api(cfg, EXP, jobs, data, quote_only=quote_only)
    if quote_only:
        return {"quote_only": True, "tabpfn": api.info}
    if not api.complete:
        return {"complete": False, "tabpfn": api.info, "stopped": api.info.get("stopped")}

    k, pi = size(cfg), study.pi
    raw: dict[str, dict[int, np.ndarray]] = {}
    corrected: dict[str, dict[int, np.ndarray]] = {}
    shares = {}
    for r in rates(cfg):
        for s in seeds(cfg):
            rows = rows_for(study, r, s)
            share = float(study.y_train[rows].mean())
            shares[(r, s)] = share
            fit = c.fit_local(
                study, EXP, f"xgb_{k}_{r:g}_s{s}", "xgb", rows, {"test": study.X_test}, s,
                weighting=False,
            )  # fmt: skip
            for model, p in (("xgb", fit.scores["test"]), ("tabpfn", api.p(label(r, s, k)))):
                g = f"{model}@{r:g}"
                raw.setdefault(g, {})[s] = p
                corrected.setdefault(g, {})[s] = prior_correct(p, pi=pi, pi_c=share)
        log.info("Failure-rate sweep: share %g done", r)

    es = study.eval_set()
    groups = {f"{g}|raw": v for g, v in raw.items()} | {
        f"{g}|corrected": v for g, v in corrected.items()
    }
    aggs = c.evaluate_groups(cfg, es, groups, topk=[0.01])
    B, ci, _ = c.ci_settings(cfg)
    rows = []
    for g, a in aggs.items():
        name, scores = g.split("|")
        model, rate = name.split("@")
        for r in c.metric_rows({g: a}, ["pr_auc", "brier", "ece_mass", "top1_capture"], ci):
            r.pop("group")
            rows.append({"model": model, "fail_share": float(rate), "scores": scores, **r})
    metrics = pd.DataFrame(rows).sort_values(["metric", "scores", "model", "fail_share"])
    save_table(metrics, c.table_name(EXP, "metrics"), cfg.tables_dir)

    comps = []
    for r in rates(cfg):
        for m, scores in (("pr_auc", "raw"), ("brier", "corrected")):
            a = aggs[f"tabpfn@{r:g}|{scores}"]
            b = aggs[f"xgb@{r:g}|{scores}"]
            comps.append(
                c.diff_row(
                    a,
                    b,
                    m,
                    ci,
                    fail_share=r,
                    scores=scores,
                    model_a="tabpfn",
                    model_b="xgb",
                    data="equal data",
                )  # fmt: skip
            )
    comps = c.holm(pd.DataFrame(comps), cfg)
    save_table(comps, c.table_name(EXP, "comparisons"), cfg.tables_dir)
    _figure(cfg, metrics, pi)
    summary = {
        "complete": True,
        "size": k,
        "rates": rates(cfg),
        "seeds": seeds(cfg),
        "train_fail_rate": pi,
        "actual_shares": {f"{r:g}|{s}": v for (r, s), v in shares.items()},
        "bootstrap_B": B,
        "tabpfn": {kk: v for kk, v in api.info.items() if kk != "stopped"},
    }
    c.save_summary(cfg, EXP, summary)
    return summary


def _figure(cfg: Config, metrics: pd.DataFrame, pi: float) -> None:
    panels = [("pr_auc", "raw", "PR-AUC"), ("brier", "corrected", "Brier after prior correction")]
    fig, axes = plots.new_figure(8.5, 3.6, ncols=2)
    for ax, (m, scores, title) in zip(axes, panels, strict=True):
        part = metrics[(metrics["metric"] == m) & (metrics["scores"] == scores)]
        for i, model in enumerate(MODELS):
            d = part[part["model"] == model].sort_values("fail_share")
            x = np.arange(len(d)) + (i - 0.5) * 0.12
            ax.errorbar(
                x,
                d["estimate"],
                yerr=[d["estimate"] - d["lo"], d["hi"] - d["estimate"]],
                fmt="o-",
                color=plots.MODEL_COLORS[model],
                markersize=5,
                linewidth=1.6,
                elinewidth=1,
                capsize=2,
                label=plots.MODEL_LABELS[model],
            )
            ax.set_xticks(np.arange(len(d)), [f"{100 * v:g}%" for v in d["fail_share"]])
        ax.set_title(title)
        ax.set_xlabel(f"fail share of the {size(cfg):,} training rows (test: natural rate)")
    axes[0].set_ylabel("test comparison sample, mean over seeds (95% CI)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.22), ncols=2)
    fig.tight_layout()
    save_figure(fig, c.figure_name(EXP), cfg.figures_dir)
