"""Phase 4: preprocessing and the binary baselines (logistic regression and tuned XGBoost).

``run_baselines`` fits the preprocessor on train, tunes both models on val_tune, scores val_tune
and val_cal (raw, uncalibrated scores; test is scored only after the freeze), evaluates val_cal
with day-blocked bootstrap CIs and saves models, scores, tables, figures and a summary JSON.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from settlefail.config import Config
from settlefail.data.load import load_split
from settlefail.eda import plots
from settlefail.evaluation.harness import (
    NO_SKILL,
    EvalSet,
    comparison_table,
    evaluate,
    evaluate_model,
    metrics_table,
    pr_curve_points,
    threshold_table,
    topk_name,
)
from settlefail.evaluation.metrics import THRESHOLD_RULES, choose_thresholds
from settlefail.evaluation.timing import measure
from settlefail.features.preprocess import FeatureSpec, Preprocessor, get_model_inputs
from settlefail.models.logreg import tune_logreg
from settlefail.models.xgb import SEARCH_SPACE, predict, resolve_device, tune_xgb
from settlefail.utils.io import ensure_dir, save_figure, save_table, write_json
from settlefail.utils.seed import set_global_seed

log = logging.getLogger(__name__)

SCORED_SPLITS = ("val_tune", "val_cal")
MODELS = ("lr", "xgb")


def score_path(cfg: Config, split: str) -> Path:
    return cfg.scores_dir / f"baselines_{split}.parquet"


def run_baselines(cfg: Config) -> dict:
    seed = cfg.seed
    set_global_seed(seed)
    ev_cfg = cfg["evaluation"]
    tables, figures = cfg.tables_dir, cfg.figures_dir
    ensure_dir(cfg.models_dir)
    ensure_dir(cfg.scores_dir)

    # ---- data and preprocessor (fitted on train only) ----------------------------------
    frames = {s: load_split(cfg, s) for s in ("train", *SCORED_SPLITS)}
    raw = {s: get_model_inputs(df, cfg) for s, df in frames.items()}
    y = {s: df[cfg["targets"]["binary"]].to_numpy(dtype=np.int8) for s, df in frames.items()}
    pre = Preprocessor(FeatureSpec.from_config(cfg)).fit(raw["train"])
    joblib.dump(pre, cfg.models_dir / "preprocessor.joblib")
    write_json(pre.describe(), cfg.models_dir / "preprocessor.json")
    mats = {s: {k: pre.transform(raw[s], k) for k in MODELS} for s in frames}
    log.info(
        "Design matrices: lr %d columns, xgb %d columns; train %d rows (%d fails)",
        mats["train"]["lr"].shape[1],
        mats["train"]["xgb"].shape[1],
        len(y["train"]),
        int(y["train"].sum()),
    )

    # ---- logistic regression -------------------------------------------------------------
    lr_cfg = cfg["logreg"]
    with measure() as lr_tune:
        lr_model, lr_hist = tune_logreg(
            mats["train"]["lr"],
            y["train"],
            mats["val_tune"]["lr"],
            y["val_tune"],
            lr_cfg["C_grid"],
            lr_cfg["max_iter"],
            seed,
        )
    joblib.dump(lr_model, cfg.models_dir / "logreg.joblib")
    save_table(lr_hist, "baselines_lr_tuning", tables)

    # ---- XGBoost ---------------------------------------------------------------------------
    x_cfg = cfg["xgb"]
    device = resolve_device(str(x_cfg.get("device", "auto")))
    with measure() as xgb_tune:
        xres = tune_xgb(
            mats["train"]["xgb"],
            y["train"],
            mats["val_tune"]["xgb"],
            y["val_tune"],
            n_trials=int(x_cfg["optuna_trials"]),
            max_rounds=int(x_cfg["max_estimators"]),
            early_stopping=int(x_cfg["early_stopping_rounds"]),
            device=device,
            seed=seed,
        )
    xres.booster.save_model(cfg.models_dir / "xgb.ubj")
    write_json(
        {**xres.best_params, "pos_weight_option": xres.pos_weight, "search_space": SEARCH_SPACE},
        cfg.models_dir / "xgb_best_params.json",
    )
    save_table(xres.trials, "baselines_xgb_trials", tables)
    save_table(xres.curve, "baselines_xgb_learning_curve", tables)

    # ---- scoring (raw scores; timing covers preprocessing + prediction) ----------------
    scores: dict[str, dict[str, np.ndarray]] = {}
    latency = {}
    for split in SCORED_SPLITS:
        X = get_model_inputs(frames[split], cfg)
        with measure() as t_lr:
            p_lr = lr_model.predict_proba(pre.transform(X, "lr"))[:, 1]
        with measure() as t_xgb:
            p_xgb = predict(xres.booster, pre.transform(X, "xgb"))
        scores[split] = {"lr": p_lr.astype(np.float64), "xgb": p_xgb}
        latency[split] = {"lr": t_lr, "xgb": t_xgb}
        pd.DataFrame(
            {
                "trade_id": frames[split]["trade_id"].to_numpy(),
                "p_fail_lr": p_lr,
                "p_fail_xgb": p_xgb,
            }
        ).to_parquet(score_path(cfg, split), index=False)

    # ---- evaluation ------------------------------------------------------------------------
    train_rate = float(y["train"].mean())
    group_col = ev_cfg["daily_group_col"]
    topk = [float(k) for k in ev_cfg["topk"]]
    n_bins = int(ev_cfg["ece_bins"])

    es_tune = EvalSet.from_frame(frames["val_tune"], group_col)
    ones = np.ones((1, es_tune.n_days))
    tune_rows = []
    for name, s in {
        NO_SKILL: np.full(len(es_tune.y), train_rate),
        **scores["val_tune"],
    }.items():
        point = evaluate_model(s, es_tune, ones, topk, n_bins, {}).point
        tune_rows += [{"model": name, "metric": m, "estimate": v} for m, v in point.items()]
    save_table(pd.DataFrame(tune_rows), "baselines_val_tune_metrics", tables)

    es = EvalSet.from_frame(frames["val_cal"], group_col)
    score_map = {NO_SKILL: np.full(len(es.y), train_rate), **scores["val_cal"]}
    thresholds = {m: choose_thresholds(es.y, scores["val_cal"][m]) for m in MODELS}
    thresholds[NO_SKILL] = dict.fromkeys(THRESHOLD_RULES, float("inf"))  # never flags
    B = int(ev_cfg["bootstrap_B"])
    log.info("Bootstrap on val_cal: B=%d, %d days in %d months", B, es.n_days, es.strata.max() + 1)
    result = evaluate(
        score_map,
        es,
        B=B,
        seed=seed,
        ci=float(ev_cfg["ci"]),
        topk=topk,
        n_bins=n_bins,
        thresholds=thresholds,
    )
    metrics = metrics_table(result)
    thresh = threshold_table(result)
    compare_metrics = [
        "pr_auc",  # ROC-AUC is compared with DeLong (added by comparison_table)
        "recall_at_p50",
        *[f"{topk_name(k)}_capture" for k in topk],
        *[f"{topk_name(k)}_precision" for k in topk],
    ]
    comparisons = comparison_table(result, [("xgb", "lr")], compare_metrics, float(ev_cfg["alpha"]))
    save_table(metrics, "baselines_val_cal_metrics", tables)
    save_table(thresh, "baselines_val_cal_thresholds", tables)
    save_table(comparisons, "baselines_val_cal_comparisons", tables)
    pr_points = pd.concat(
        [pr_curve_points(es.y, scores["val_cal"][m]).assign(model=m) for m in MODELS],
        ignore_index=True,
    )[["model", "recall", "precision"]]
    save_table(pr_points, "baselines_val_cal_pr_curve", tables)

    compute = pd.DataFrame(
        [
            {
                "model": "lr",
                "device": "cpu",
                "fits": len(lr_hist),
                "tuning_seconds": lr_tune["seconds"],
                "selected_fit_seconds": float(
                    lr_hist.loc[lr_hist["selected"], "fit_seconds"].iloc[0]
                ),
                "tuning_peak_mem_mb": lr_tune["peak_mem_mb"],
            },
            {
                "model": "xgb",
                "device": device,
                "fits": len(xres.trials),
                "tuning_seconds": xgb_tune["seconds"],
                "selected_fit_seconds": float(
                    xres.trials.loc[xres.trials["selected"], "seconds"].iloc[0]
                ),
                "tuning_peak_mem_mb": xgb_tune["peak_mem_mb"],
            },
        ]
    )
    n_cal = len(es.y)
    compute["score_ms_per_1000"] = [
        1e6 * latency["val_cal"][m]["seconds"] / n_cal for m in compute["model"]
    ]
    compute["score_peak_mem_mb"] = [latency["val_cal"][m]["peak_mem_mb"] for m in compute["model"]]
    save_table(compute, "baselines_compute", tables)

    # ---- figures ----------------------------------------------------------------------------
    _fig_lr_curve(lr_hist, figures)
    _fig_optuna_history(xres.trials, xres.pos_weight, figures)
    _fig_learning_curve(xres.curve, int(xres.best_params["n_rounds"]), figures)
    _fig_pr_curves(pr_points, float(es.y.mean()), figures)
    _fig_topk(metrics, topk, figures)

    summary = {
        "mode": cfg.mode,
        "seed": seed,
        "rows": {s: int(len(v)) for s, v in y.items()},
        "fails": {s: int(v.sum()) for s, v in y.items()},
        "train_fail_rate": train_rate,
        "design_columns": {k: int(mats["train"][k].shape[1]) for k in MODELS},
        "missing_indicators": pre.indicators_,
        "lr": {
            "C": float(lr_hist.loc[lr_hist["selected"], "C"].iloc[0]),
            "C_grid": [float(c) for c in lr_cfg["C_grid"]],
            "all_converged": bool(lr_hist["converged"].all()),
        },
        "xgb": {
            **xres.best_params,
            "pos_weight_option": xres.pos_weight,
            "n_trials": int(x_cfg["optuna_trials"]),
            "max_rounds": int(x_cfg["max_estimators"]),
            "early_stopping_rounds": int(x_cfg["early_stopping_rounds"]),
        },
        "val_cal": {**es.describe(), "bootstrap_B": B, "ci": float(ev_cfg["ci"])},
        "thresholds": thresholds,
        "headline": {
            m: float(metrics.query("model == @m and metric == 'pr_auc'")["estimate"].iloc[0])
            for m in (NO_SKILL, *MODELS)
        },
    }
    write_json(summary, cfg.outputs_dir / "baselines" / "baselines_summary.json")
    return summary


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def _fig_lr_curve(hist: pd.DataFrame, out: Path) -> None:
    fig, ax = plots.new_figure(6.0, 3.2)
    ax.plot(
        hist["C"],
        hist["val_tune_pr_auc"],
        color=plots.MODEL_COLORS["lr"],
        marker="o",
        markersize=5,
    )
    sel = hist[hist["selected"]].iloc[0]
    ax.annotate(
        f"selected C = {sel['C']:g}",
        xy=(sel["C"], sel["val_tune_pr_auc"]),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color=plots.INK,
    )
    lo, hi = hist["val_tune_pr_auc"].min(), hist["val_tune_pr_auc"].max()
    pad = max(hi - lo, 1e-3)
    ax.set_ylim(lo - 0.3 * pad, hi + 0.6 * pad)
    plots.plain_log_axis(ax, "x")
    ax.set_xlabel("C (inverse regularisation strength, log scale)")
    ax.set_ylabel("val_tune PR-AUC")
    ax.set_title("Logistic regression: val_tune PR-AUC across the C grid")
    save_figure(fig, "baselines_lr_c_curve", out)


def _fig_optuna_history(trials: pd.DataFrame, pos_weight: float, out: Path) -> None:
    fig, ax = plots.new_figure(6.5, 3.4)
    color = plots.MODEL_COLORS["xgb"]
    x = trials["trial"] + 1
    weighted = np.isclose(trials["scale_pos_weight"], pos_weight)
    ax.scatter(
        x[weighted],
        trials.loc[weighted, "val_tune_pr_auc"],
        s=22,
        color=color,
        zorder=3,
        label=f"trial, scale_pos_weight = n_neg/n_pos ({pos_weight:.1f})",
    )
    ax.scatter(
        x[~weighted],
        trials.loc[~weighted, "val_tune_pr_auc"],
        s=22,
        facecolor="white",
        edgecolor=color,
        linewidth=1.2,
        zorder=3,
        label="trial, scale_pos_weight = 1",
    )
    ax.step(
        x,
        trials["val_tune_pr_auc"].cummax(),
        where="post",
        color=plots.INK_2,
        linewidth=1.2,
        label="best so far",
    )
    ax.set_xlabel("Optuna trial")
    ax.set_ylabel("val_tune PR-AUC")
    ax.set_title("XGBoost: TPE search history on val_tune", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False)
    save_figure(fig, "baselines_xgb_optuna_history", out)


def _fig_learning_curve(curve: pd.DataFrame, best_round: int, out: Path) -> None:
    fig, ax = plots.new_figure(6.0, 3.2)
    ax.plot(
        curve["round"], curve["val_tune_aucpr_xgb"], color=plots.MODEL_COLORS["xgb"], linewidth=1.2
    )
    plots.reference_line(ax, best_round, f"best round {best_round}", axis="x")
    ax.set_xlabel("Boosting round")
    ax.set_ylabel("val_tune AUCPR (XGBoost's eval metric)")
    ax.set_title("XGBoost: early-stopping curve of the selected trial")
    save_figure(fig, "baselines_xgb_learning_curve", out)


def _fig_pr_curves(points: pd.DataFrame, fail_rate: float, out: Path) -> None:
    fig, ax = plots.new_figure(5.2, 4.2)
    for m in MODELS:
        part = points[points["model"] == m]
        ax.plot(
            part["recall"],
            part["precision"],
            color=plots.MODEL_COLORS[m],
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
    save_figure(fig, "baselines_pr_curves", out)


def _fig_topk(metrics: pd.DataFrame, topk: list[float], out: Path) -> None:
    fig, ax = plots.new_figure(6.0, 3.4)
    order = (NO_SKILL, *MODELS)
    labels = [f"top {100 * k:g}% per day" for k in topk]
    series, errors, colors = {}, {}, {}
    for m in order:
        rows = metrics[metrics["model"] == m].set_index("metric")
        names = [f"{topk_name(k)}_capture" for k in topk]
        key = plots.MODEL_LABELS[m]
        series[key] = rows.loc[names, "estimate"].to_numpy()
        errors[key] = (rows.loc[names, "lo"].to_numpy(), rows.loc[names, "hi"].to_numpy())
        colors[key] = plots.MODEL_COLORS[m]
    plots.grouped_hbars(ax, labels, series, colors, errors)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_xlabel("Share of the day's fails captured (micro), 95% CI")
    ax.set_title("Top-k capture on val_cal", pad=22)
    save_figure(fig, "baselines_topk_capture", out)
