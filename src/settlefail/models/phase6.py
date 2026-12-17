"""Phase 6 runners: ``calibrate`` (val_cal cross-fitted calibration, thresholds, joint
probabilities) and ``explain`` (TreeSHAP top-3 features for val_cal and test)."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from settlefail.config import Config
from settlefail.data.load import load_split
from settlefail.eda import plots
from settlefail.evaluation.harness import EvalSet, evaluate, metrics_table, threshold_table
from settlefail.evaluation.metrics import choose_thresholds, ece_bins
from settlefail.evaluation.timing import measure
from settlefail.features.preprocess import Preprocessor, get_model_inputs
from settlefail.models import baselines, reason
from settlefail.models.calibration import METHODS, brier, cross_fit, day_folds, make_calibrator
from settlefail.models.explain import shap_by_feature, top_features
from settlefail.models.xgb import resolve_device
from settlefail.utils.io import ensure_dir, save_figure, save_table, write_json

log = logging.getLogger(__name__)

MODELS = ("lr", "xgb")
JOINT_MODEL = "xgb"  # P(fail) used for the joint P(fail) x P(reason | fail)


def calibrated_path(cfg: Config) -> Path:
    return cfg.scores_dir / "calibrated_val_cal.parquet"


def shap_path(cfg: Config, split: str, full: bool = False) -> Path:
    return cfg.scores_dir / f"shap_{'full_' if full else ''}{split}.parquet"


# --------------------------------------------------------------------------------------
# calibrate
# --------------------------------------------------------------------------------------
def run_calibration(cfg: Config) -> dict:
    seed = cfg.seed
    ev_cfg, c_cfg = cfg["evaluation"], cfg["calibration"]
    tables, figures = cfg.tables_dir, cfg.figures_dir
    target = cfg["targets"]["binary"]
    vc = load_split(cfg, "val_cal", columns=["trade_id", target, ev_cfg["daily_group_col"]])
    raw = pd.read_parquet(baselines.score_path(cfg, "val_cal"))
    if not np.array_equal(raw["trade_id"].to_numpy(), vc["trade_id"].to_numpy()):
        raise ValueError("Baseline scores do not line up with val_cal: rerun train-baselines")
    es = EvalSet.from_frame(vc, ev_cfg["daily_group_col"], target)
    y = es.y.astype(np.float64)
    n_folds = int(c_cfg["folds"])
    methods = [m for m in c_cfg["methods"] if m in METHODS]
    folds = day_folds(es.day, n_folds, seed)

    oof: dict[str, dict[str, np.ndarray]] = {}
    rows, calibrators, selected = [], {}, {}
    for m in MODELS:
        p = raw[f"p_fail_{m}"].to_numpy(dtype=np.float64)
        oof[m] = {method: cross_fit(p, y, folds, method) for method in methods}
        scores = {method: brier(y, s) for method, s in oof[m].items()}
        selected[m] = min(scores, key=scores.get)
        calibrators[m] = {
            "method": selected[m],
            "calibrator": make_calibrator(selected[m]).fit(p, y),  # refit on all val_cal
        }
        for method in methods:
            rows.append(
                {
                    "model": m,
                    "method": method,
                    "oof_brier": scores[method],
                    "selected": method == selected[m],
                }
            )
        log.info("Calibration %s: OOF Brier %s -> %s", m, scores, selected[m])
    joblib.dump(calibrators, cfg.models_dir / "calibrators.joblib")
    # 6 decimals: the OOF Brier scores of the two methods differ only in the 5th-6th decimal
    save_table(pd.DataFrame(rows), "calibration_selection", tables, digits=6)

    # metrics before / after (OOF), same bootstrap replicates as Phase 4
    variants = {}
    for m in MODELS:
        variants[f"{m}_raw"] = raw[f"p_fail_{m}"].to_numpy(dtype=np.float64)
        for method in methods:
            variants[f"{m}_{method}"] = oof[m][method]
    calibrated = {m: oof[m][selected[m]] for m in MODELS}
    thresholds = {m: choose_thresholds(es.y, calibrated[m]) for m in MODELS}
    result = evaluate(
        {**variants, **{f"{m}_calibrated": calibrated[m] for m in MODELS}},
        es,
        B=int(ev_cfg["bootstrap_B"]),
        seed=seed,
        ci=float(ev_cfg["ci"]),
        topk=[float(k) for k in ev_cfg["topk"]],
        n_bins=int(ev_cfg["ece_bins"]),
        thresholds={f"{m}_calibrated": thresholds[m] for m in MODELS},
    )
    metrics = metrics_table(result)
    metrics = metrics[~metrics["model"].str.endswith("_calibrated")]
    save_table(metrics, "calibration_val_cal_metrics", tables)
    thr = threshold_table(result)
    thr["model"] = thr["model"].str.replace("_calibrated", "", regex=False)
    save_table(thr, "calibration_val_cal_thresholds", tables)
    write_json(
        {"source": "val_cal OOF calibrated scores", "thresholds": thresholds},
        cfg.models_dir / "thresholds.json",
    )

    rel = reliability_table(es.y, variants, calibrated, int(ev_cfg["ece_bins"]))
    save_table(rel, "calibration_reliability", tables)
    _fig_reliability(rel, selected, figures)

    # calibrated val_cal scores (+ joint probabilities with the calibrated P(fail))
    out = pd.DataFrame({"trade_id": vc["trade_id"].to_numpy(), "fold": folds})
    for m in MODELS:
        out[f"p_fail_{m}"] = calibrated[m]
        for method in methods:
            out[f"p_fail_{m}_{method}"] = oof[m][method]
    reason_file = reason.score_path(cfg, "val_cal")
    classes = list(cfg["targets"]["reason_classes"])
    if reason_file.exists():
        rs = pd.read_parquet(reason_file)
        if not np.array_equal(rs["trade_id"].to_numpy(), out["trade_id"].to_numpy()):
            raise ValueError("Reason scores do not line up with val_cal: rerun train-reason")
        for c in classes:
            out[f"p_reason_{c}"] = rs[f"p_reason_{c}"].to_numpy()
            out[f"p_joint_{c}"] = out[f"p_fail_{JOINT_MODEL}"] * out[f"p_reason_{c}"]
    out.to_parquet(calibrated_path(cfg), index=False)

    summary = {
        "mode": cfg.mode,
        "folds": n_folds,
        "fold_assignment": "settlement days assigned at random (seeded) to balanced folds",
        "days": es.n_days,
        "rows": int(len(y)),
        "methods": methods,
        "selected": selected,
        "platt_params": {
            m: {"a": calibrators[m]["calibrator"].a, "b": calibrators[m]["calibrator"].b}
            for m in MODELS
            if selected[m] == "platt"
        },
        "thresholds": thresholds,
        "joint_model": JOINT_MODEL if reason_file.exists() else None,
        "bootstrap_B": int(ev_cfg["bootstrap_B"]),
    }
    write_json(summary, cfg.outputs_dir / "calibration" / "calibration_summary.json")
    return summary


def reliability_table(
    y: np.ndarray,
    variants: dict[str, np.ndarray],
    calibrated: dict[str, np.ndarray],
    n_bins: int,
    models: tuple[str, ...] = MODELS,
) -> pd.DataFrame:
    """Equal-mass reliability points for each model's raw and selected calibrated scores."""
    rows = []
    for m in models:
        for kind, s in (("raw", variants[f"{m}_raw"]), ("calibrated", calibrated[m])):
            bins = ece_bins(s, n_bins, "quantile")
            for b in np.unique(bins):
                hit = bins == b
                rows.append(
                    {
                        "model": m,
                        "scores": kind,
                        "bin": int(b),
                        "trades": int(hit.sum()),
                        "mean_predicted": float(s[hit].mean()),
                        "fail_rate": float(y[hit].mean()),
                    }
                )
    return pd.DataFrame(rows)


def _fig_reliability(
    rel: pd.DataFrame,
    selected: dict[str, str],
    out,
    models: tuple[str, ...] = MODELS,
    name: str = "calibration_reliability",
    title: str = "Reliability on val_cal: 15 equal-mass bins, before and after calibration",
    cal_label: str = "calibrated ({method}, out-of-fold)",
) -> None:
    fig, axes = plots.new_figure(4.5 * len(models), 4.2, ncols=len(models), squeeze=False)
    for i, (ax, m) in enumerate(zip(axes[0], models, strict=True)):
        part = rel[rel["model"] == m]
        lo = 1e-3  # bins below 0.1% are left out of the log-scale plot (kept in the table)
        ax.plot([lo, 1], [lo, 1], color=plots.INK_2, linewidth=0.9)
        for kind, color, face in (
            ("raw", plots.NO_SKILL_GREY, "white"),
            ("calibrated", plots.MODEL_COLORS[m], plots.MODEL_COLORS[m]),
        ):
            pts = part[
                (part["scores"] == kind)
                & (part["fail_rate"] >= lo)
                & (part["mean_predicted"] >= lo)
            ]
            label = "raw" if kind == "raw" else cal_label.format(method=selected[m])
            ax.plot(
                pts["mean_predicted"],
                pts["fail_rate"],
                color=color,
                linestyle=plots.MODEL_LINESTYLES.get(m, "-") if kind == "calibrated" else "-",
                linewidth=1.4,
                marker="o",
                markersize=4.5,
                markerfacecolor=face,
                label=label,
            )
        plots.plain_log_axis(ax, "x", subs=(1.0, 2.0, 5.0))
        plots.plain_log_axis(ax, "y", subs=(1.0, 2.0, 5.0))
        ax.set_xlim(lo, 1)
        ax.set_ylim(lo, 1)
        ax.set_xlabel("Mean predicted P(fail) in bin (log scale)")
        ax.set_ylabel("Observed fail rate in bin (log scale)" if i == 0 else "")
        ax.set_title(plots.MODEL_LABELS[m])
        ax.legend(loc="upper left", frameon=False)
        ax.annotate(
            "perfect calibration",
            xy=(0.55, 0.42),
            xycoords="axes fraction",
            rotation=45,
            fontsize=7,
            color=plots.INK_2,
        )
    fig.suptitle(
        title,
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, name, out)


# --------------------------------------------------------------------------------------
# explain
# --------------------------------------------------------------------------------------
def run_explain(cfg: Config) -> dict:
    seed = cfg.seed
    tables, figures = cfg.tables_dir, cfg.figures_dir
    ensure_dir(cfg.scores_dir)
    pre: Preprocessor = joblib.load(cfg.models_dir / "preprocessor.joblib")
    booster = xgb.Booster()
    booster.load_model(cfg.models_dir / "xgb.ubj")
    device = resolve_device(str(cfg["xgb"].get("device", "auto")))
    booster.set_param({"device": device})
    features = list(pre.spec.features)
    source = pre.source_features("xgb")
    top_n = int(cfg["explain"]["top_n"])

    timing, additivity, frames_out = {}, {}, {}
    for split in ("val_cal", "test"):
        df = load_split(cfg, split, labels=split != "test")
        raw = get_model_inputs(df, cfg)
        X = pre.transform(raw, "xgb")
        with measure() as t:
            shap, bias = shap_by_feature(booster, X, source, features)
        timing[split] = {"rows": len(df), "seconds": t["seconds"]}
        margin = booster.predict(xgb.DMatrix(X), output_margin=True)
        additivity[split] = float(np.abs(shap.sum(1) + bias - margin).max())
        top = top_features(shap, raw, features, top_n)
        top.insert(0, "trade_id", df["trade_id"].to_numpy())
        top.to_parquet(shap_path(cfg, split), index=False)
        full = pd.DataFrame(shap, columns=[f"shap_{f}" for f in features])
        full.insert(0, "trade_id", df["trade_id"].to_numpy())
        full["shap_bias"] = bias
        full.to_parquet(shap_path(cfg, split, full=True), index=False)
        frames_out[split] = (raw, shap, top, margin)
        log.info(
            "SHAP %s: %d rows in %.1f s (max additivity error %.2g)",
            split,
            len(df),
            t["seconds"],
            additivity[split],
        )

    raw, shap, top, margin = frames_out["val_cal"]
    importance = pd.DataFrame(
        {
            "feature": features,
            "mean_abs_shap": np.abs(shap).mean(0),
            "mean_shap": shap.mean(0),
            "share_top1": [(top["shap_top1_feature"] == f).mean() for f in features],
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    save_table(importance, "explain_global_importance", tables)
    _fig_importance(importance, figures)

    n_sample = min(int(cfg["explain"]["beeswarm_sample_rows"]), len(shap))
    sample = np.sort(np.random.default_rng(seed).choice(len(shap), n_sample, replace=False))
    _fig_beeswarm(shap[sample], raw.iloc[sample], importance["feature"].tolist(), pre, figures)

    # the five highest-risk val_cal trades, as worked examples
    p = 1 / (1 + np.exp(-margin))
    best = np.argsort(-p)[:5]
    ex = top.iloc[best].copy()
    ex.insert(1, "p_fail_xgb_raw", p[best])
    save_table(ex.reset_index(drop=True), "explain_examples", tables)

    summary = {
        "mode": cfg.mode,
        "device": device,
        "top_n": top_n,
        "timing": timing,
        "max_additivity_error": additivity,
        "beeswarm_rows": n_sample,
        "units": "log-odds (raw margin) of the uncalibrated XGBoost model",
    }
    write_json(summary, cfg.outputs_dir / "explain" / "explain_summary.json")
    return summary


def _fig_importance(importance: pd.DataFrame, out) -> None:
    fig, ax = plots.new_figure(6.5, 5.0)
    plots.hbar_ci(
        ax,
        importance["feature"].tolist(),
        importance["mean_abs_shap"].to_numpy(),
        color=plots.MODEL_COLORS["xgb"],
    )
    ax.set_xlabel("Mean |SHAP| on val_cal (log-odds units)")
    ax.set_title("XGBoost: global feature importance (TreeSHAP)")
    save_figure(fig, "explain_global_importance", out)


def _fig_beeswarm(shap: np.ndarray, raw: pd.DataFrame, order: list[str], pre, out) -> None:
    feats = list(pre.spec.features)
    fig, ax = plots.new_figure(7.0, 6.0)
    cmap = plots.LinearSegmentedColormap.from_list("value", plots.BLUE_RAMP[1:])
    rng = np.random.default_rng(0)
    for row, f in enumerate(order):
        v = shap[:, feats.index(f)]
        jitter = rng.uniform(-0.32, 0.32, len(v))
        if f in pre.spec.categorical:
            colors = plots.NO_SKILL_GREY
        else:
            vals = raw[f].to_numpy(dtype=np.float64, na_value=np.nan)
            rank = pd.Series(vals).rank(pct=True).to_numpy()
            colors = np.where(
                np.isnan(rank)[:, None],
                np.array([[0.75, 0.75, 0.75, 1.0]]),
                cmap(np.nan_to_num(rank)),
            )
        ax.scatter(v, row + jitter, s=3, c=colors, linewidths=0, alpha=0.8, rasterized=True)
    ax.axvline(0, color=plots.INK_2, linewidth=0.8)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SHAP value (log-odds units; > 0 raises P(fail))")
    ax.set_title("XGBoost: per-trade SHAP values on a uniform val_cal sample")
    sm = plots.plt.cm.ScalarMappable(cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1])
    cbar.ax.set_yticklabels(["low", "high"])
    cbar.set_label("feature value (rank); categorical = grey", fontsize=7, color=plots.INK_2)
    cbar.outline.set_visible(False)
    save_figure(fig, "explain_beeswarm", out)
