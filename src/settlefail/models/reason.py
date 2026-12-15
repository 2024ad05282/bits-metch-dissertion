"""Phase 5: the reason model, P(reason | fail).

Both models are trained on the **failed trades of the train months** only, with the four
``fail_reason`` classes as the target, on the Phase 4 preprocessor (fitted on train):

- multinomial logistic regression with balanced class weights, C chosen by val_tune log loss;
- XGBoost ``multi:softprob`` with balanced sample weights, a seeded Optuna TPE search over the
  spec's tree space, early stopping on val_tune multi-class log loss; the objective is val_tune
  log loss (macro-F1 is recorded too).

Validation log loss is unweighted (the natural reason mix), because the probabilities are used
as probabilities downstream. The model with the lower val_tune log loss provides
``p_reason_*``; both models are evaluated on the val_cal failed trades. P(reason | fail) is then
written for every trade of val_cal and test (test from features only; no test labels are read).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

from settlefail.config import Config
from settlefail.data.load import day_codes, load_split
from settlefail.eda import plots
from settlefail.evaluation.bootstrap import month_strata, percentile_ci
from settlefail.evaluation.multiclass import (
    evaluate_multiclass,
    from_confusion,
    log_loss_terms,
    mcnemar_test,
)
from settlefail.evaluation.timing import measure
from settlefail.features.preprocess import Preprocessor, get_model_inputs
from settlefail.models.logreg import fit_logreg
from settlefail.models.xgb import resolve_device, suggest_tree_params
from settlefail.utils.io import ensure_dir, save_figure, save_table, write_json
from settlefail.utils.seed import set_global_seed

log = logging.getLogger(__name__)

MODELS = ("lr", "xgb")
PRIOR = "prior"


def reason_codes(series: pd.Series, classes: list[str]) -> np.ndarray:
    codes = pd.Categorical(series.astype(object), categories=classes).codes
    if (codes < 0).any():
        raise ValueError("Failed trades with a missing or unknown fail_reason")
    return codes.astype(np.int64)


def log_loss(y: np.ndarray, proba: np.ndarray) -> float:
    return float(log_loss_terms(y, proba).mean())


def macro_f1(y: np.ndarray, proba: np.ndarray, k: int) -> float:
    cm = np.bincount(y * k + proba.argmax(1), minlength=k * k).reshape(k, k).astype(float)
    return float(from_confusion(cm)["macro_f1"])


def score_path(cfg: Config, split: str) -> Path:
    return cfg.scores_dir / f"reason_{split}.parquet"


# --------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------
def tune_reason_lr(X_tr, y_tr, X_vt, y_vt, C_grid, max_iter, seed, k):
    rows, models = [], []
    for C in sorted(C_grid):
        t0 = time.perf_counter()
        model, converged = fit_logreg(X_tr, y_tr, C, max_iter, seed)
        p = model.predict_proba(X_vt)
        rows.append(
            {
                "C": C,
                "val_tune_log_loss": log_loss(y_vt, p),
                "val_tune_macro_f1": macro_f1(y_vt, p, k),
                "n_iter": int(np.max(model.n_iter_)),
                "converged": converged,
                "fit_seconds": time.perf_counter() - t0,
            }
        )
        models.append(model)
        log.info("Reason LR C=%g: val_tune log loss %.4f", C, rows[-1]["val_tune_log_loss"])
    hist = pd.DataFrame(rows)
    best = int(hist["val_tune_log_loss"].to_numpy().argmin())
    hist["selected"] = np.arange(len(hist)) == best
    return models[best], hist


def tune_reason_xgb(
    X_tr, y_tr, X_vt, y_vt, *, k, n_trials, max_rounds, early_stopping, device, seed
):
    dtrain = xgb.QuantileDMatrix(X_tr, label=y_tr, weight=compute_sample_weight("balanced", y_tr))
    dval = xgb.QuantileDMatrix(X_vt, label=y_vt, ref=dtrain)
    base = {
        "objective": "multi:softprob",
        "num_class": k,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "device": device,
        "seed": seed,
        "verbosity": 0,
    }
    best: dict = {"value": np.inf}
    records = []

    def objective(trial: optuna.Trial) -> float:
        params = {**base, **suggest_tree_params(trial)}
        t0 = time.perf_counter()
        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=max_rounds,
            evals=[(dval, "val_tune")],
            callbacks=[
                xgb.callback.EarlyStopping(
                    rounds=early_stopping,
                    metric_name="mlogloss",
                    data_name="val_tune",
                    maximize=False,
                    save_best=True,
                )
            ],
            verbose_eval=False,
        )
        p = booster.predict(dval).reshape(-1, k)
        value = log_loss(y_vt, p)
        records.append(
            {
                "trial": trial.number,
                "val_tune_log_loss": value,
                "val_tune_macro_f1": macro_f1(y_vt, p, k),
                "n_rounds": booster.num_boosted_rounds(),
                "seconds": time.perf_counter() - t0,
                **trial.params,
            }
        )
        log.info(
            "Reason XGB trial %d/%d: val_tune log loss %.4f, %d rounds",
            trial.number + 1,
            n_trials,
            value,
            booster.num_boosted_rounds(),
        )
        if value < best["value"]:
            best.update(value=value, booster=booster)
        return value

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    booster: xgb.Booster = best["booster"]
    booster.set_param({"device": "cpu"})
    trials = pd.DataFrame(records)
    trials["selected"] = trials["trial"] == study.best_trial.number
    params = {
        **base,
        **study.best_trial.params,
        "n_rounds": booster.num_boosted_rounds(),
        "val_tune_log_loss": best["value"],
    }
    return booster, params, trials


def predict_reason(model, kind: str, X: np.ndarray, k: int) -> np.ndarray:
    if kind == "lr":
        p = model.predict_proba(X)
    else:
        p = model.inplace_predict(X).reshape(-1, k)
    p = np.asarray(p, dtype=np.float64)
    return p / p.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------------------
def run_reason(cfg: Config) -> dict:
    seed = cfg.seed
    set_global_seed(seed)
    classes = list(cfg["targets"]["reason_classes"])
    k = len(classes)
    target, reason = cfg["targets"]["binary"], cfg["targets"]["reason"]
    ev_cfg, r_cfg = cfg["evaluation"], cfg["reason"]
    tables, figures = cfg.tables_dir, cfg.figures_dir
    ensure_dir(cfg.scores_dir)
    pre_path = cfg.models_dir / "preprocessor.joblib"
    if not pre_path.exists():
        raise FileNotFoundError("Preprocessor not found: run `train-baselines` first.")
    pre: Preprocessor = joblib.load(pre_path)

    frames = {s: load_split(cfg, s) for s in ("train", "val_tune", "val_cal")}
    fails = {s: df[df[target] == 1].reset_index(drop=True) for s, df in frames.items()}
    X = {
        s: {kind: pre.transform(get_model_inputs(df, cfg), kind) for kind in MODELS}
        for s, df in fails.items()
    }
    y = {s: reason_codes(df[reason], classes) for s, df in fails.items()}
    prior = np.bincount(y["train"], minlength=k) / len(y["train"])
    log.info(
        "Reason model: %d failed train trades, class shares %s",
        len(y["train"]),
        np.round(prior, 3).tolist(),
    )

    with measure() as t_lr:
        lr, lr_hist = tune_reason_lr(
            X["train"]["lr"],
            y["train"],
            X["val_tune"]["lr"],
            y["val_tune"],
            cfg["logreg"]["C_grid"],
            cfg["logreg"]["max_iter"],
            seed,
            k,
        )
    device = resolve_device(str(cfg["xgb"].get("device", "auto")))
    with measure() as t_xgb:
        booster, xgb_params, trials = tune_reason_xgb(
            X["train"]["xgb"],
            y["train"],
            X["val_tune"]["xgb"],
            y["val_tune"],
            k=k,
            n_trials=int(r_cfg["optuna_trials"]),
            max_rounds=int(r_cfg["max_estimators"]),
            early_stopping=int(r_cfg["early_stopping_rounds"]),
            device=device,
            seed=seed,
        )
    joblib.dump(lr, cfg.models_dir / "reason_logreg.joblib")
    booster.save_model(cfg.models_dir / "reason_xgb.ubj")
    write_json(xgb_params, cfg.models_dir / "reason_xgb_best_params.json")
    save_table(lr_hist, "reason_lr_tuning", tables)
    save_table(trials, "reason_xgb_trials", tables)

    models = {"lr": lr, "xgb": booster}
    tune_ll = {
        m: log_loss(y["val_tune"], predict_reason(models[m], m, X["val_tune"][m], k))
        for m in MODELS
    }
    selected = min(MODELS, key=lambda m: tune_ll[m])
    log.info("Selected reason model by val_tune log loss: %s (%s)", selected, tune_ll)

    # ---- evaluation on the val_cal failed trades -----------------------------------------
    vc = fails["val_cal"]
    codes, days = day_codes(vc[ev_cfg["daily_group_col"]])
    strata = month_strata(days)
    probas = {PRIOR: np.tile(prior, (len(vc), 1))}
    probas.update({m: predict_reason(models[m], m, X["val_cal"][m], k) for m in MODELS})
    B, ci = int(ev_cfg["bootstrap_B"]), float(ev_cfg["ci"])
    evals = {
        m: evaluate_multiclass(
            y["val_cal"],
            p,
            codes,
            strata,
            classes,
            B=B,
            seed=seed,
            ci=ci,
            n_bins=int(ev_cfg["ece_bins"]),
        )
        for m, p in probas.items()
    }
    rows = []
    for m, ev in evals.items():
        for metric, est in ev.point.items():
            lo, hi = percentile_ci(ev.reps[metric], ci)
            rows.append({"model": m, "metric": metric, "estimate": est, "lo": lo, "hi": hi})
    save_table(pd.DataFrame(rows), "reason_val_cal_metrics", tables)
    save_table(
        pd.concat([ev.per_class.assign(model=m) for m, ev in evals.items() if m != PRIOR])[
            ["model", *evals["lr"].per_class.columns]
        ],
        "reason_val_cal_per_class",
        tables,
    )
    cm_rows = []
    for m in MODELS:
        cm = evals[m].confusion
        for i, c in enumerate(classes):
            cm_rows.append(
                {
                    "model": m,
                    "true": c,
                    **{f"pred_{d}": int(cm[i, j]) for j, d in enumerate(classes)},
                }
            )
    save_table(pd.DataFrame(cm_rows), "reason_val_cal_confusion", tables)
    save_table(
        pd.concat([evals[m].reliability.assign(model=m) for m in MODELS], ignore_index=True),
        "reason_val_cal_reliability",
        tables,
    )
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
            }
        )
    save_table(pd.DataFrame(diffs), "reason_val_cal_differences", tables)
    mc = mcnemar_test(
        probas["xgb"].argmax(1) == y["val_cal"], probas["lr"].argmax(1) == y["val_cal"]
    )

    # ---- P(reason | fail) for every trade of val_cal and test ------------------------------
    latency = {}
    for split in ("val_cal", "test"):
        df = frames["val_cal"] if split == "val_cal" else load_split(cfg, "test", labels=False)
        Xs = get_model_inputs(df, cfg)
        out = pd.DataFrame({"trade_id": df["trade_id"].to_numpy()})
        for m in MODELS:
            with measure() as t:
                p = predict_reason(models[m], m, pre.transform(Xs, m), k)
            if split == "val_cal":
                latency[m] = 1e6 * t["seconds"] / len(df)
            for j, c in enumerate(classes):
                out[f"p_reason_{c}_{m}"] = p[:, j]
        for c in classes:
            out[f"p_reason_{c}"] = out[f"p_reason_{c}_{selected}"]
        out.to_parquet(score_path(cfg, split), index=False)

    _fig_confusion(evals, classes, figures)
    _fig_reliability(evals, figures)
    _fig_per_class(evals, classes, figures)

    summary = {
        "mode": cfg.mode,
        "classes": classes,
        "train_class_shares": dict(zip(classes, prior.tolist(), strict=True)),
        "failed_rows": {s: int(len(v)) for s, v in y.items()},
        "lr_C": float(lr_hist.loc[lr_hist["selected"], "C"].iloc[0]),
        "xgb": {**xgb_params, "device": device, "n_trials": int(r_cfg["optuna_trials"])},
        "val_tune_log_loss": tune_ll,
        "selected": selected,
        "mcnemar": mc,
        "val_cal": {
            "days": int(len(days)),
            "months": int(strata.max()) + 1,
            "bootstrap_B": B,
            "ci": ci,
        },
        "compute": {
            "lr_tuning_seconds": t_lr["seconds"],
            "xgb_tuning_seconds": t_xgb["seconds"],
            "score_ms_per_1000": latency,
        },
        "outputs": [str(score_path(cfg, s).name) for s in ("val_cal", "test")],
    }
    write_json(summary, cfg.outputs_dir / "reason" / "reason_summary.json")
    return summary


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def _fig_confusion(evals, classes: list[str], out: Path) -> None:
    fig, axes = plots.new_figure(9.0, 3.8, ncols=2)
    for ax, m in zip(axes, MODELS, strict=True):
        cm = evals[m].confusion
        share = cm / cm.sum(axis=1, keepdims=True)
        plots.heatmap(ax, share, classes, classes, vmin=0, vmax=1, fmt="{:.2f}", rotate_x=30)
        ax.set_title(plots.MODEL_LABELS[m])
        ax.set_xlabel("Predicted reason")
        ax.set_ylabel("True reason" if m == "lr" else "")
    fig.suptitle(
        "Reason model on val_cal failed trades: share of each true reason (row)",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "reason_confusion", out)


def _fig_reliability(evals, out: Path) -> None:
    fig, ax = plots.new_figure(5.0, 4.2)
    ax.plot([0, 1], [0, 1], color=plots.INK_2, linewidth=0.9)
    ax.annotate("perfect calibration", xy=(0.1, 0.13), rotation=38, fontsize=7, color=plots.INK_2)
    for m in MODELS:
        rel = evals[m].reliability
        ax.plot(
            rel["mean_confidence"],
            rel["accuracy"],
            marker="o",
            markersize=4,
            color=plots.MODEL_COLORS[m],
            label=plots.MODEL_LABELS[m],
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean top-label probability (15 equal-mass bins)")
    ax.set_ylabel("Share correct")
    ax.set_title("Reason model: top-label reliability on val_cal")
    ax.legend(loc="upper left", frameon=False)
    save_figure(fig, "reason_reliability", out)


def _fig_per_class(evals, classes: list[str], out: Path) -> None:
    fig, ax = plots.new_figure(6.0, 3.4)
    series, errors, colors = {}, {}, {}
    for m in MODELS:
        pc = evals[m].per_class
        key = plots.MODEL_LABELS[m]
        series[key] = pc["f1"].to_numpy()
        errors[key] = (pc["f1_lo"].to_numpy(), pc["f1_hi"].to_numpy())
        colors[key] = plots.MODEL_COLORS[m]
    plots.grouped_hbars(ax, classes, series, colors, errors)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 on val_cal failed trades, 95% CI")
    ax.set_title("Reason model: F1 per class", pad=22)
    save_figure(fig, "reason_f1_per_class", out)
