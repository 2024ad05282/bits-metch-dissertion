"""Phase 10, cold start (equal data): a segment the models have (almost) never seen.

For each class of ``experiments.cold_start_col`` (asset class), that class is held out of train.
Each seed draws a base of ``cold_start_base_rows`` rows from the other classes (natural fail
rate) and a random order of the held-out class's train rows; the first 0, 100, 200 and 500 of
them are added back (nested: the 200 contain the 100). XGBoost and TabPFN see exactly the same
rows: XGBoost's settings come from a light TPE search on val_tune without the held-out class
(with the base rows only), then are refitted on base + added rows; TabPFN gets base + added rows
as its context. Both are evaluated on the held-out class's trades in the test comparison sample.

The frozen full-train models (which saw the class in train) are shown as a reference.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.eda import plots
from settlefail.experiments import common as c
from settlefail.utils.io import save_figure, save_table

log = logging.getLogger(__name__)

EXP = "cold-start"
MODELS = ("xgb", "tabpfn")


def settings(cfg: Config) -> tuple[str, list[int], list[int], int]:
    e = cfg["experiments"]
    col = str(e["cold_start_col"])
    added = sorted(int(a) for a in e["cold_start_rows"])
    seeds = [int(s) for s in e.get("cold_start_seeds", e["seeds"])]
    return col, added, seeds, int(e["cold_start_base_rows"])


def classes(study: c.Study) -> list[str]:
    col = settings(study.cfg)[0]
    present = set(study.sample[col].astype(str))
    return [v for v in sorted(study.train[col].astype(str).unique()) if v in present]


def rows_for(study: c.Study, j: int, cls: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(base rows, ordered held-out rows) for class number ``j`` and ``seed``."""
    col, added, _, base_n = settings(study.cfg)
    is_cls = study.train[col].astype(str).to_numpy() == cls
    out = np.flatnonzero(~is_cls)
    y_out = study.y_train[out]
    rng = c.rng_for(study.cfg, EXP, seed, j)
    base = out[c.draw(y_out, study.strata[out], base_n, float(y_out.mean()), rng)]
    held = np.flatnonzero(is_cls)
    if max(added) > len(held):
        raise c.StudyError(f"{cls}: only {len(held):,} train rows, cannot add {max(added)}")
    order = rng.permutation(held)[: max(added)]
    return base, order


def label(cls: str, a: int, seed: int) -> str:
    return f"cold_{cls}_{a}_s{seed}"


def tabpfn_plan(study: c.Study):
    col, added, seeds, _ = settings(study.cfg)
    frames, jobs = {}, []
    for j, cls in enumerate(classes(study)):
        target = f"cold_{cls}"
        mask = study.sample[col].astype(str).to_numpy() == cls
        frames[target] = study.X_test[mask].reset_index(drop=True)
        for s in seeds:
            base, order = rows_for(study, j, cls, s)
            for a in added:
                rows = np.sort(np.concatenate([base, order[:a]]))
                jobs.append(
                    c.api_job(label(cls, a, s), "cold_start", rows, target, int(mask.sum()))
                )
    return jobs, c.api_data(study.X_train, study.y_train, frames)


def run(cfg: Config, *, quote_only: bool = False) -> dict:
    study = c.load_study(cfg)
    jobs, data = tabpfn_plan(study)
    api = c.run_api(cfg, EXP, jobs, data, quote_only=quote_only)
    if quote_only:
        return {"quote_only": True, "tabpfn": api.info}
    if not api.complete:
        return {"complete": False, "tabpfn": api.info, "stopped": api.info.get("stopped")}

    col, added, seeds, base_n = settings(cfg)
    B, ci, _ = c.ci_settings(cfg)
    vt_col = study.X_vt[col].astype(str).to_numpy()
    metric_rows, comps, counts = [], [], []
    for j, cls in enumerate(classes(study)):
        mask = study.sample[col].astype(str).to_numpy() == cls
        X_seg = study.X_test[mask].reset_index(drop=True)
        tune = (study.X_vt[vt_col != cls].reset_index(drop=True), study.y_vt[vt_col != cls])
        groups: dict[str, dict[int, np.ndarray]] = {}
        for s in seeds:
            base, order = rows_for(study, j, cls, s)
            tuned = c.fit_local(
                study, EXP, f"xgb_{cls}_0_s{s}", "xgb", base, {"seg": X_seg}, s, tune=tune
            )
            for a in added:
                rows = np.sort(np.concatenate([base, order[:a]]))
                fit = (
                    tuned
                    if a == 0
                    else c.fit_local(
                        study,
                        EXP,
                        f"xgb_{cls}_{a}_s{s}",
                        "xgb",
                        rows,
                        {"seg": X_seg},
                        s,
                        params=c.xgb_settings(tuned.info),
                    )  # fmt: skip
                )
                groups.setdefault(f"xgb@{a}", {})[s] = fit.scores["seg"]
                groups.setdefault(f"tabpfn@{a}", {})[s] = api.p(label(cls, a, s))
                if s == seeds[0]:
                    counts.append(
                        {
                            "class": cls,
                            "rows_added": a,
                            "fails_added_seed0": int(study.y_train[order[:a]].sum()),
                        }
                    )
        p9 = study.phase9[mask]
        groups["xgb@full"] = {0: p9["p_fail_xgb_raw"].to_numpy()}
        groups["tabpfn@full"] = {0: p9["p_fail_tabpfn_raw"].to_numpy()}
        es = study.eval_set(np.flatnonzero(mask))
        aggs = c.evaluate_groups(cfg, es, groups, topk=[])
        for g, a in aggs.items():
            model, added_rows = g.split("@")
            for r in c.metric_rows({g: a}, ["pr_auc", "roc_auc", "brier"], ci):
                r.pop("group")
                metric_rows.append(
                    {
                        "class": cls,
                        "model": model,
                        "rows_added": added_rows,
                        "test_trades": int(mask.sum()),
                        "test_fails": int(study.y_test[mask].sum()),
                        **r,
                    }
                )
        for a in added:
            comps.append(
                c.diff_row(
                    aggs[f"tabpfn@{a}"],
                    aggs[f"xgb@{a}"],
                    "pr_auc",
                    ci,
                    **{
                        "class": cls,
                        "rows_added": a,
                        "model_a": "tabpfn",
                        "model_b": "xgb",
                        "seeds": len(seeds),
                        "data": "equal data",
                    },
                )  # fmt: skip
            )
        log.info("Cold start: %s done", cls)

    metrics = pd.DataFrame(metric_rows)
    save_table(metrics, c.table_name(EXP, "metrics"), cfg.tables_dir)
    comps = c.holm(pd.DataFrame(comps), cfg)
    save_table(comps, c.table_name(EXP, "comparisons"), cfg.tables_dir)
    save_table(pd.DataFrame(counts), c.table_name(EXP, "added_fails"), cfg.tables_dir)
    _figure(cfg, metrics, added)
    summary = {
        "complete": True,
        "column": col,
        "classes": classes(study),
        "rows_added": added,
        "base_rows": base_n,
        "seeds": seeds,
        "bootstrap_B": B,
        "tabpfn": {k: v for k, v in api.info.items() if k != "stopped"},
    }
    c.save_summary(cfg, EXP, summary)
    return summary


def _figure(cfg: Config, metrics: pd.DataFrame, added: list[int]) -> None:
    pr = metrics[metrics["metric"] == "pr_auc"]
    cls_list = list(dict.fromkeys(pr["class"]))
    n = len(cls_list)
    fig, axes = plots.new_figure(2.6 * n, 3.4, ncols=n, sharey=True, squeeze=False)
    x = np.arange(len(added))
    for ax, cls in zip(axes[0], cls_list, strict=True):
        part = pr[pr["class"] == cls]
        for model in MODELS:
            d = part[(part["model"] == model) & (part["rows_added"] != "full")].copy()
            d["a"] = d["rows_added"].astype(int)
            d = d.sort_values("a")
            color = plots.MODEL_COLORS[model]
            ax.fill_between(x, d["lo"], d["hi"], color=color, alpha=0.15, linewidth=0)
            ax.plot(x, d["estimate"], color=color, marker="o", markersize=4, linewidth=1.8,
                    label=f"{plots.MODEL_LABELS[model]} (equal data)")  # fmt: skip
            full = part[(part["model"] == model) & (part["rows_added"] == "full")]
            if len(full):
                ax.axhline(float(full["estimate"].iloc[0]), color=color, linewidth=0.9,
                           linestyle=(0, (4, 2)), label=f"{plots.MODEL_LABELS[model]}, full train")  # fmt: skip
        ax.set_xticks(x, [str(a) for a in added])
        ax.set_title(f"{cls} held out")
        ax.set_xlabel("rows of the class added back")
    axes[0][0].set_ylabel("PR-AUC on the class (test sample)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 1.08), ncols=4,
               frameon=False)  # fmt: skip
    fig.tight_layout()
    save_figure(fig, c.figure_name(EXP), cfg.figures_dir)
