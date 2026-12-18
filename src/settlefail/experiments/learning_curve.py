"""Phase 10, learning curve (equal data): PR-AUC, top-k and threshold metrics vs train size.

For each size k in ``experiments.learning_curve_sizes`` and each seed, k train rows are drawn at
the natural fail rate (fails and non-fails each spread over month x asset class). Logistic
regression (C on val_tune), XGBoost (a light TPE search on val_tune) and TabPFN (those rows as
its context) see exactly the same rows. The full train set is the last point: the frozen
Phase 4 models and the Phase 9 headline TabPFN scores (no new API call).

Every model's thresholds are chosen on the same uniform val_cal subsample (raw scores; the rules
are rank-based) and applied unchanged to the test comparison sample. TabPFN scores the sample and
the subsample in one call per context. TabPFN uses fewer seeds where the budget required it
(``experiments.tabpfn_seeds``); its comparisons with LR and XGBoost use the common seeds only.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from settlefail.config import Config
from settlefail.eda import plots
from settlefail.experiments import common as c
from settlefail.models import baselines, phase7
from settlefail.utils.io import save_figure, save_table

log = logging.getLogger(__name__)

EXP = "learning-curve"
MODELS = ("lr", "xgb", "tabpfn")
FULL = "full"
METRICS = [
    "pr_auc",
    "roc_auc",
    "top1_capture",
    "top1_precision",
    "top2_capture",
    "top5_capture",
    "brier",
    "f1_max:f1",
    "f1_max:precision",
    "f1_max:recall",
    "youden:balanced_accuracy",
    "precision_50:precision",
    "precision_50:recall",
]
COMPARE = ["pr_auc", "top1_capture", "f1_max:f1"]
PAIRS = [("tabpfn", "xgb"), ("tabpfn", "lr"), ("xgb", "lr")]


def sizes(cfg: Config, n_train: int) -> list[int]:
    return [int(k) for k in cfg["experiments"]["learning_curve_sizes"] if int(k) < n_train]


def seeds(cfg: Config) -> list[int]:
    return [int(s) for s in cfg["experiments"]["seeds"]]


def tabpfn_seeds(cfg: Config, k: int) -> list[int]:
    by_size = cfg["experiments"].get("tabpfn_seeds") or {}
    chosen = by_size.get(k, by_size.get(str(k)))
    return [int(s) for s in chosen] if chosen else seeds(cfg)


def rows_for(study: c.Study, k: int, seed: int) -> np.ndarray:
    rng = c.rng_for(study.cfg, EXP, seed, k)
    return c.draw(study.y_train, study.strata, k, study.pi, rng)


def tabpfn_plan(study: c.Study):
    """The TabPFN jobs: one context per size and TabPFN seed, scoring sample + subsample."""
    frames = {"lc": pd.concat([study.X_test, study.X_vc], ignore_index=True)}
    data = c.api_data(study.X_train, study.y_train, frames)
    n = len(frames["lc"])
    jobs = [
        c.api_job(f"lc_natural_{k}_s{s}", "natural", rows_for(study, k, s), "lc", n)
        for k in sizes(study.cfg, len(study.y_train))
        for s in tabpfn_seeds(study.cfg, k)
    ]
    return jobs, data


def full_point(study: c.Study) -> tuple[dict, dict]:
    """Test-sample and val_cal-subsample raw scores of the frozen full-train models."""
    cfg = study.cfg
    p9 = study.phase9
    test = {
        "lr": p9["p_fail_lr_raw"].to_numpy(),
        "xgb": p9["p_fail_xgb_raw"].to_numpy(),
        "tabpfn": p9["p_fail_tabpfn_raw"].to_numpy(),
    }
    ids = study.vc["trade_id"].to_numpy()
    base = pd.read_parquet(baselines.score_path(cfg, "val_cal")).set_index("trade_id")
    tab = pd.read_parquet(phase7.score_path(cfg, "val_cal")).set_index("trade_id")
    vc = {
        "lr": base.loc[ids, "p_fail_lr"].to_numpy(),
        "xgb": base.loc[ids, "p_fail_xgb"].to_numpy(),
        "tabpfn": tab.loc[ids, "p_fail_tabpfn_raw"].to_numpy(),
    }
    return test, vc


def local_fits(study: c.Study) -> tuple[dict, dict, list[dict]]:
    """LR and XGBoost on every size and seed (cached on disk): test scores, val_cal thresholds
    and fit times."""
    cfg = study.cfg
    frames = {"test": study.X_test, "vc": study.X_vc}
    test_scores: dict[str, dict[int, np.ndarray]] = {}
    thresholds: dict[str, dict[int, dict]] = {}
    effort = []
    for k in sizes(cfg, len(study.y_train)):
        for s in seeds(cfg):
            rows = rows_for(study, k, s)
            for model in ("lr", "xgb"):
                fit = c.fit_local(study, EXP, f"{model}_{k}_s{s}", model, rows, frames, s)
                g = f"{model}@{k}"
                test_scores.setdefault(g, {})[s] = fit.scores["test"]
                thresholds.setdefault(g, {})[s] = c.thresholds_from(study.y_vc, fit.scores["vc"])
                effort.append(
                    {
                        "model": model,
                        "size": k,
                        "seed": s,
                        "seconds": fit.info["fit_seconds"],
                        "reused": fit.info.get("reused", False),
                        "settings": _settings_text(model, fit.info),
                    }
                )
            log.info("Learning curve: size %d, seed %d done (LR, XGBoost)", k, s)
    return test_scores, thresholds, effort


def run(cfg: Config, *, quote_only: bool = False) -> dict:
    study = c.load_study(cfg)
    jobs, data = tabpfn_plan(study)
    api = c.run_api(cfg, EXP, jobs, data, quote_only=quote_only)
    if quote_only:
        return {"quote_only": True, "tabpfn": api.info}
    # the local fits run even when the daily limit stopped the API jobs: the next run reuses them
    test_scores, thresholds, effort = local_fits(study)
    if not api.complete:
        return {"complete": False, "tabpfn": api.info, "stopped": api.info.get("stopped")}

    n_test, n_train = len(study.y_test), len(study.y_train)
    ks = sizes(cfg, n_train)
    for k in ks:
        for s in tabpfn_seeds(cfg, k):
            p = api.p(f"lc_natural_{k}_s{s}")
            g = f"tabpfn@{k}"
            test_scores.setdefault(g, {})[s] = p[:n_test]
            thresholds.setdefault(g, {})[s] = c.thresholds_from(study.y_vc, p[n_test:])
    full_test, full_vc = full_point(study)
    for m in MODELS:
        g = f"{m}@{FULL}"
        test_scores[g] = {0: full_test[m]}
        thresholds[g] = {0: c.thresholds_from(study.y_vc, full_vc[m])}

    es = study.eval_set()
    res = c.evaluate_vectors(cfg, es, test_scores, thresholds=thresholds)
    B, ci, _ = c.ci_settings(cfg)
    aggs = {g: c.aggregate(res, g, sorted(v)) for g, v in test_scores.items()}

    # ---- tables ---------------------------------------------------------------------------
    rows = []
    for g, a in aggs.items():
        model, size = g.split("@")
        for r in c.metric_rows({g: a}, METRICS, ci):
            r.pop("group")
            rows.append(
                {
                    "model": model,
                    "size": n_train if size == FULL else int(size),
                    "point": "full train" if size == FULL else "sample",
                    **r,
                }
            )
    metrics = pd.DataFrame(rows).sort_values(["metric", "model", "size"], kind="stable")
    save_table(metrics, c.table_name(EXP, "metrics"), cfg.tables_dir)

    comps = []
    for size in [*ks, FULL]:
        tab_seeds = sorted(test_scores[f"tabpfn@{size}"])
        for a, b in PAIRS:
            common = sorted(set(test_scores[f"{a}@{size}"]) & set(test_scores[f"{b}@{size}"]))
            if a == "tabpfn" or b == "tabpfn":
                common = [s for s in common if s in tab_seeds]
            if not common:
                continue
            agg_a = c.aggregate(res, f"{a}@{size}", common)
            agg_b = c.aggregate(res, f"{b}@{size}", common)
            for m in COMPARE:
                comps.append(
                    c.diff_row(
                        agg_a,
                        agg_b,
                        m,
                        ci,
                        size=n_train if size == FULL else int(size),
                        model_a=a,
                        model_b=b,
                        seeds=len(common),
                        data="equal data",
                        family=f"{a} vs {b}",
                    )
                )
    # primary: Holm over the whole table, as planned (D-036), with B = experiments.bootstrap_B
    # replicates so that the 1/B floor no longer blocks a family of 54 (D-039); beside it the
    # D-038 grouping, one family per model pair
    comps = c.holm_planned_and_grouped(pd.DataFrame(comps), cfg, by="family")
    save_table(comps, c.table_name(EXP, "comparisons"), cfg.tables_dir)

    from settlefail.evaluation.stats import wilcoxon_test

    wil = []
    for k in ks:
        common = sorted(set(test_scores[f"tabpfn@{k}"]) & set(test_scores[f"xgb@{k}"]))
        if len(common) < 2:
            continue
        a = [res.models[c.vector_name(f"tabpfn@{k}", s)].point["pr_auc"] for s in common]
        b = [res.models[c.vector_name(f"xgb@{k}", s)].point["pr_auc"] for s in common]
        wil.append({"size": k, "seeds": len(common), **wilcoxon_test(np.array(a), np.array(b))})
    save_table(pd.DataFrame(wil), c.table_name(EXP, "wilcoxon"), cfg.tables_dir)

    eff = pd.DataFrame(effort)
    api_rows = c.job_table(EXP, api.jobs, api.data)
    for _, j in api_rows.iterrows():
        k = int(j["context_rows"])
        eff = pd.concat(
            [
                eff,
                pd.DataFrame(
                    [
                        {
                            "model": "tabpfn",
                            "size": k,
                            "seed": int(str(j["job"]).rsplit("_s", 1)[1]),
                            "seconds": (j["fit_seconds"] or 0) + (j["predict_seconds"] or 0),
                            "reused": j["status"] == "reused",
                            "settings": f"{int(j['tokens_used'] or 0):,} tokens",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    save_table(eff, c.table_name(EXP, "effort"), cfg.tables_dir)

    _figure(cfg, metrics, n_train)
    scores = pd.DataFrame(
        {
            c.vector_name(g, s): v.astype(np.float32)
            for g, d in test_scores.items()
            for s, v in d.items()
        }
    )
    scores.insert(0, "trade_id", study.sample["trade_id"].to_numpy())
    c.ensure_dir(c.study_dir(cfg))
    scores.to_parquet(c.scores_path(cfg, EXP), index=False)
    summary = {
        "complete": True,
        "sizes": ks,
        "full_size": n_train,
        "seeds": seeds(cfg),
        "tabpfn_seeds": {str(k): tabpfn_seeds(cfg, k) for k in ks},
        "threshold_rows": int(len(study.y_vc)),
        "sample_rows": n_test,
        "bootstrap_B": B,
        "tabpfn": {k: v for k, v in api.info.items() if k != "stopped"},
        "pr_auc": {g: a.point["pr_auc"] for g, a in aggs.items()},
    }
    c.save_summary(cfg, EXP, summary)
    return summary


def _settings_text(model: str, info: dict) -> str:
    if model == "lr":
        return f"C={info['C']:g}"
    return f"depth {int(info['max_depth'])}, {int(info['n_rounds'])} rounds"


def _figure(cfg: Config, metrics: pd.DataFrame, n_train: int) -> None:
    panels = [
        ("pr_auc", "PR-AUC"),
        ("top1_capture", "Top-1% capture"),
        ("f1_max:f1", "F1 at the F1-max threshold"),
    ]
    fig, axes = plots.new_figure(11.5, 3.8, ncols=3)
    for ax, (m, title) in zip(axes, panels, strict=True):
        part = metrics[metrics["metric"] == m]
        for model in MODELS:
            d = part[part["model"] == model].sort_values("size")
            if d.empty:
                continue
            color = plots.MODEL_COLORS[model]
            ax.fill_between(d["size"], d["lo"], d["hi"], color=color, alpha=0.15, linewidth=0)
            ax.plot(d["size"], d["estimate"], color=color, marker="o", markersize=4, linewidth=1.8,
                    label=plots.MODEL_LABELS[model])  # fmt: skip
        plots.plain_log_axis(ax, "x", formatter=plots.compact_number)
        ax.set_title(title)
        ax.set_xlabel("training rows (= TabPFN context rows)")
    axes[0].set_ylabel("test comparison sample, mean over seeds (95% CI)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.2), ncols=3)
    fig.tight_layout()
    save_figure(fig, c.figure_name(EXP), cfg.figures_dir)
