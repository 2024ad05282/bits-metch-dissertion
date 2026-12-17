"""Phase 10, calibration: Brier and ECE before and after calibration, per model, on test.

No new model and no API call: the raw and calibrated scores of the one-time test run (Phase 9)
on the comparison sample. Each model's calibrator was chosen and fitted on val_cal (Phase 6
procedure: Platt vs isotonic by out-of-fold Brier). Differences calibrated - raw use the same
bootstrap replicates (paired); Holm over the family. Reliability diagrams use 15 equal-mass bins.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.eda import plots
from settlefail.evaluation import phase9
from settlefail.experiments import common as c
from settlefail.utils.io import save_figure, save_table

log = logging.getLogger(__name__)

EXP = "calibration"
MODELS = ("lr", "xgb", "tabpfn", "tabpfn_best")
METRICS = ("brier", "ece_mass", "ece_width", "pr_auc")


def run(cfg: Config, *, quote_only: bool = False) -> dict:
    if quote_only:
        return {"quote_only": True, "tabpfn": {"jobs": 0, "pending": 0}}
    study = c.load_study(cfg)
    p9 = study.phase9
    methods = phase9.calibration_methods(cfg)
    models = [m for m in MODELS if p9[f"p_fail_{m}_raw"].notna().all()]
    groups = {}
    for m in models:
        groups[f"{m}|raw"] = {0: p9[f"p_fail_{m}_raw"].to_numpy()}
        groups[f"{m}|calibrated"] = {0: p9[f"p_fail_{m}"].to_numpy()}
    aggs = c.evaluate_groups(cfg, study.eval_set(), groups, topk=[])
    B, ci, _ = c.ci_settings(cfg)
    rows = []
    for g, a in aggs.items():
        model, scores = g.split("|")
        for r in c.metric_rows({g: a}, list(METRICS), ci):
            r.pop("group")
            rows.append({"model": model, "scores": scores, "method": methods.get(model), **r})
    metrics = pd.DataFrame(rows)
    save_table(metrics, c.table_name(EXP, "metrics"), cfg.tables_dir)
    comps = c.holm(
        pd.DataFrame(
            [
                c.diff_row(
                    aggs[f"{m}|calibrated"],
                    aggs[f"{m}|raw"],
                    metric,
                    ci,
                    model=m,
                    method=methods.get(m),
                    model_a="calibrated",
                    model_b="raw",
                )  # fmt: skip
                for m in models
                for metric in ("brier", "ece_mass")
            ]
        ),
        cfg,
    )
    save_table(comps, c.table_name(EXP, "comparisons"), cfg.tables_dir)
    bins = int(cfg["evaluation"]["ece_bins"])
    rel = pd.DataFrame(
        [
            {"model": m, "scores": kind, **pt}
            for m in models
            for kind, col in (("raw", f"p_fail_{m}_raw"), ("calibrated", f"p_fail_{m}"))
            for pt in _reliability(study.y_test, p9[col].to_numpy(), bins)
        ]
    )
    save_table(rel, c.table_name(EXP, "reliability"), cfg.tables_dir)
    _figure(cfg, rel, models, methods)
    summary = {"complete": True, "models": models, "methods": methods, "bootstrap_B": B}
    c.save_summary(cfg, EXP, summary)
    return summary


def _reliability(y: np.ndarray, p: np.ndarray, bins: int) -> list[dict]:
    """Equal-mass bins: mean score, observed fail rate and size per bin."""
    order = np.argsort(p, kind="stable")
    out = []
    for i, part in enumerate(np.array_split(order, bins)):
        if len(part):
            out.append(
                {
                    "bin": i,
                    "mean_score": float(p[part].mean()),
                    "fail_rate": float(y[part].mean()),
                    "trades": int(len(part)),
                }
            )
    return out


def _figure(cfg: Config, rel: pd.DataFrame, models: list[str], methods: dict) -> None:
    n = len(models)
    fig, axes = plots.new_figure(3.0 * n, 3.4, ncols=n, squeeze=False)
    for ax, m in zip(axes[0], models, strict=True):
        part = rel[rel["model"] == m]
        top = float(max(part["mean_score"].max(), part["fail_rate"].max())) * 1.05
        ax.plot([0, top], [0, top], color=plots.INK_2, linewidth=0.9)
        for kind, style in (("raw", (0, (4, 2))), ("calibrated", "-")):
            d = part[part["scores"] == kind]
            ax.plot(d["mean_score"], d["fail_rate"], color=plots.MODEL_COLORS[m], linestyle=style,
                    marker="o", markersize=3.5, linewidth=1.6, label=kind)  # fmt: skip
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(f"{plots.MODEL_LABELS[m]}\n({methods.get(m, '?')} calibration)")
        ax.set_xlabel("mean predicted P(fail)")
        ax.legend(loc="upper left", handlelength=3.2)
    axes[0][0].set_ylabel("observed fail rate (test sample)")
    fig.tight_layout()
    save_figure(fig, c.figure_name(EXP), cfg.figures_dir)
