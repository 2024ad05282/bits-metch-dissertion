"""Phase 10, context selection: can a smaller TabPFN context match the full one, at lower cost?

Strategies (all contexts from train rows only), each with its seeds, against ``full_train`` (the
Phase 9 headline scores on the same comparison sample):

- **natural, k rows:** the learning-curve contexts (natural fail rate);
- **failure-enriched, k rows at share r:** the failure-rate sweep contexts, plus the strategies
  in ``experiments.context_selection`` (the Phase 7 winner, 100,000 rows at 30% fails); scores
  are prior-corrected back to the train fail rate (spec), which does not change the ranking;
- **best selected context** (Phase 7's choice on val_tune, its own seed): the Phase 9 scores.

Nearest-neighbour contexts are not rerun on test: on val_tune they scored far below every other
strategy (D-031). Jobs shared with the learning curve and the sweep are reused, not paid again.
The cost column is the free quote for scoring the 100,000-trade sample with that context size;
the latency columns are the measured API fit and predict times of the jobs.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.eda import plots
from settlefail.experiments import common as c
from settlefail.experiments import failure_rate as fr
from settlefail.experiments import learning_curve as lc
from settlefail.models import phase7
from settlefail.models import tabpfn as tp
from settlefail.models.context import prior_correct
from settlefail.utils.io import read_json, save_figure, save_table

log = logging.getLogger(__name__)

EXP = "context-selection"
FULL = "full_train"
BEST = "best_selected"


def extra(cfg: Config) -> list[tuple[int, float]]:
    return [(int(k), float(r)) for k, r in cfg["experiments"]["context_selection"]]


def seeds(cfg: Config) -> list[int]:
    return [int(s) for s in cfg["experiments"]["seeds"]]


def rows_for(study: c.Study, k: int, rate: float, seed: int) -> np.ndarray:
    rng = c.rng_for(study.cfg, EXP, seed, k, rate)
    return c.draw(study.y_train, study.strata, k, rate, rng)


def tabpfn_plan(study: c.Study):
    lc_jobs, _ = lc.tabpfn_plan(study)
    fr_jobs, _ = fr.tabpfn_plan(study)
    frames = {
        "lc": pd.concat([study.X_test, study.X_vc], ignore_index=True),
        "test": study.X_test,
    }
    n = len(study.y_test)
    own = [
        c.api_job(
            f"cs_enriched_{k}_{r:g}_s{s}",
            "failure_enriched",
            rows_for(study, k, r, s),
            "test",
            n,
            rate=r,
        )  # fmt: skip
        for k, r in extra(study.cfg)
        if k < len(study.y_train)
        for s in seeds(study.cfg)
    ]
    return [*lc_jobs, *fr_jobs, *own], c.api_data(study.X_train, study.y_train, frames)


def run(cfg: Config, *, quote_only: bool = False) -> dict:
    study = c.load_study(cfg)
    jobs, data = tabpfn_plan(study)
    api = c.run_api(cfg, EXP, jobs, data, quote_only=quote_only)
    if quote_only:
        return {"quote_only": True, "tabpfn": api.info}
    if not api.complete:
        return {"complete": False, "tabpfn": api.info, "stopped": api.info.get("stopped")}

    n, pi = len(study.y_test), study.pi
    table = c.job_table(EXP, api.jobs, api.data).set_index("job")
    groups: dict[str, dict[int, np.ndarray]] = {}
    meta: dict[str, dict] = {}

    def add(name: str, family: str, k: int, rate: float | None, s: int, p, job: str | None):
        groups.setdefault(name, {})[s] = p
        m = meta.setdefault(name, {"family": family, "context_rows": k, "fail_share": rate,
                                   "jobs": []})  # fmt: skip
        if job is not None:
            m["jobs"].append(job)

    for k in lc.sizes(cfg, len(study.y_train)):
        for s in lc.tabpfn_seeds(cfg, k):
            job = f"lc_natural_{k}_s{s}"
            add(f"natural_{k}", "natural", k, None, s, api.p(job)[:n], job)
    k_fr = fr.size(cfg)
    for r in fr.rates(cfg):
        for s in fr.seeds(cfg):
            job = fr.label(r, s, k_fr)
            share = float(api.data.y_train[_ctx(api, job)].mean())
            add(f"enriched_{k_fr}_{r:g}", "failure_enriched", k_fr, r, s,
                prior_correct(api.p(job), pi=pi, pi_c=share), job)  # fmt: skip
    for k, r in extra(cfg):
        if k >= len(study.y_train):
            continue
        for s in seeds(cfg):
            job = f"cs_enriched_{k}_{r:g}_s{s}"
            share = float(api.data.y_train[_ctx(api, job)].mean())
            add(f"enriched_{k}_{r:g}", "failure_enriched", k, r, s,
                prior_correct(api.p(job), pi=pi, pi_c=share), job)  # fmt: skip
    p9 = study.phase9
    n_train = len(study.y_train)
    add(FULL, FULL, n_train, None, 0, p9["p_fail_tabpfn_raw"].to_numpy(), None)
    best = read_json(phase7.summary_path(cfg)).get("best_strategy")
    if best and best != FULL and p9["p_fail_tabpfn_best_raw"].notna().all():
        k_best = next(int(t) for t in best.split("_") if t.isdigit())
        add(BEST, f"best selected (Phase 7: {best})", k_best, None, 0,
            p9["p_fail_tabpfn_best_raw"].to_numpy(), None)  # fmt: skip

    aggs = c.evaluate_groups(cfg, study.eval_set(), groups, topk=[0.01])
    B, ci, _ = c.ci_settings(cfg)
    # free quotes: the cost of scoring the comparison sample with each context size
    sizes = sorted({int(m["context_rows"]) for m in meta.values()})
    quotes, _ = tp.quote_shapes(
        cfg,
        [
            {
                "scenario": f"context {k}",
                "train_rows": k,
                "test_rows": n,
                "n_estimators": int(cfg["tabpfn"]["n_estimators"]),
            }  # fmt: skip
            for k in sizes
        ],
        name="quotes_study_context_cost",
    )
    cost = {int(q["train_rows"]): int(q["tokens"]) for q in quotes}
    rows = []
    for name, a in aggs.items():
        m = meta[name]
        jt = table.loc[[j.removeprefix(c.JOB_PREFIX) for j in m["jobs"]]] if m["jobs"] else None
        row = {
            "strategy": name,
            "family": m["family"],
            "context_rows": m["context_rows"],
            "fail_share": m["fail_share"] if m["fail_share"] is not None else np.nan,
            "seeds": len(a.per_seed),
            "tokens_to_score_sample": cost.get(int(m["context_rows"])),
            "fit_seconds": float(jt["fit_seconds"].mean()) if jt is not None else np.nan,
            "predict_seconds": float(jt["predict_seconds"].mean()) if jt is not None else np.nan,
        }
        for metric in ("pr_auc", "top1_capture", "brier"):
            lo, hi = c.percentile_ci(a.reps[metric], ci)
            row.update({metric: a.point[metric], f"{metric}_lo": lo, f"{metric}_hi": hi})
        rows.append(row)
    strategies = pd.DataFrame(rows).sort_values(["family", "context_rows", "fail_share"])
    save_table(strategies, c.table_name(EXP, "strategies"), cfg.tables_dir)

    comps = [
        c.diff_row(
            a, aggs[FULL], metric, ci, strategy=name, model_a=name, model_b=FULL, data="practical"
        )  # fmt: skip
        for name, a in aggs.items()
        if name != FULL
        for metric in ("pr_auc", "top1_capture")
    ]
    comps = c.holm(pd.DataFrame(comps), cfg)
    save_table(comps, c.table_name(EXP, "comparisons"), cfg.tables_dir)
    _figure(cfg, strategies)
    summary = {
        "complete": True,
        "strategies": list(aggs),
        "seeds": seeds(cfg),
        "bootstrap_B": B,
        "tabpfn": {k: v for k, v in api.info.items() if k != "stopped"},
    }
    c.save_summary(cfg, EXP, summary)
    return summary


def _ctx(api: c.ApiRun, label: str) -> np.ndarray:
    name = label if label.startswith(c.JOB_PREFIX) else c.JOB_PREFIX + label
    return next(j.context.rows for j in api.jobs if j.label == name)


def _figure(cfg: Config, s: pd.DataFrame) -> None:
    fig, axes = plots.new_figure(10.5, 4.0, ncols=2)
    full = s[s["strategy"] == FULL].iloc[0]
    styles = {
        "natural": (plots.MODEL_COLORS["tabpfn"], "o", "natural fail rate"),
        0.03: (plots.BLUE_RAMP[2], "s", "3% fails"),
        0.1: (plots.BLUE_RAMP[4], "s", "10% fails"),
        0.3: (plots.BLUE_RAMP[6], "s", "30% fails"),
    }
    for ax, xcol, xlabel in (
        (axes[0], "context_rows", "context rows"),
        (axes[1], "tokens_to_score_sample", "tokens to score the 100,000-trade sample (quote)"),
    ):
        ax.axhspan(full["pr_auc_lo"], full["pr_auc_hi"], color=plots.NEUTRAL, zorder=0)
        ax.axhline(full["pr_auc"], color=plots.INK_2, linewidth=0.9)
        ax.annotate("full_train context: line = PR-AUC, grey band = its 95% CI",
                    xy=(0.98, 0.03), xycoords="axes fraction", ha="right", va="bottom",
                    fontsize=7, color=plots.INK_2)  # fmt: skip
        for key, (color, marker, label) in styles.items():
            if key == "natural":
                d = s[s["family"] == "natural"]
            else:
                d = s[(s["family"] == "failure_enriched") & np.isclose(s["fail_share"], key)]
            d = d.sort_values(xcol)
            if d.empty:
                continue
            ax.errorbar(
                d[xcol],
                d["pr_auc"],
                yerr=[d["pr_auc"] - d["pr_auc_lo"], d["pr_auc_hi"] - d["pr_auc"]],
                fmt=marker + "-",
                color=color,
                markersize=5,
                linewidth=1.4,
                elinewidth=0.9,
                capsize=2,
                label=label,
            )
        best = s[s["strategy"] == BEST]
        if len(best) and xcol == "context_rows":
            ax.plot(best[xcol], best["pr_auc"], marker="D", markersize=6, linestyle="none",
                    markerfacecolor="white", color=plots.INK_2, label="best selected (Phase 7 seed)")  # fmt: skip
        plots.plain_log_axis(ax, "x", formatter=plots.compact_number)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("PR-AUC, test comparison sample (95% CI)")
    axes[0].set_title("PR-AUC vs context size")
    axes[1].set_title("PR-AUC vs API cost")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 1.1), ncols=5,
               frameon=False)  # fmt: skip
    fig.tight_layout()
    save_figure(fig, c.figure_name(EXP), cfg.figures_dir)
