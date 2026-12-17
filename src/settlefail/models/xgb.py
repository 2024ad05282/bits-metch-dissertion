"""XGBoost baseline with a seeded Optuna TPE search (spec Phase 4).

Every trial trains on train (``hist``, on the GPU when available) with early stopping on
val_tune (``aucpr``, 100 rounds, up to ``xgb.max_estimators`` rounds); the booster is cut back to
its best round. The trial's objective is val_tune PR-AUC as defined in ``evaluation.metrics``
(average precision), which is also the primary metric of the study. ``scale_pos_weight`` is
searched over {1, n_neg / n_pos of train}; Phase 6 calibration corrects the probability bias of
the weighted option. The best trial's booster is the final model (no refit).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from settlefail.evaluation.metrics import pr_auc
from settlefail.utils.system import xgboost_cuda_available

log = logging.getLogger(__name__)

SEARCH_SPACE = {
    "max_depth": "int 3-10",
    "learning_rate": "float 0.01-0.3 (log)",
    "min_child_weight": "float 1-50 (log)",
    "subsample": "float 0.5-1",
    "colsample_bytree": "float 0.5-1",
    "reg_lambda": "float 1e-3-10 (log)",
    "reg_alpha": "float 1e-3-10 (log)",
    "gamma": "float 0-5",
    "scale_pos_weight": "{1, n_neg/n_pos}",
}


def resolve_device(setting: str) -> str:
    """``auto`` -> ``cuda`` if XGBoost can train on the GPU, else ``cpu``."""
    if setting in ("cpu", "cuda"):
        return setting
    ok, message = xgboost_cuda_available()
    log.info("XGBoost device: %s (%s)", "cuda" if ok else "cpu", message)
    return "cuda" if ok else "cpu"


def base_params(device: str, seed: int) -> dict:
    return {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "device": device,
        "seed": seed,
        "verbosity": 0,
    }


def suggest_params(trial: optuna.Trial, pos_weight: float | None) -> dict:
    """The tree space plus ``scale_pos_weight`` in {1, n_neg/n_pos} (only 1 when ``None``)."""
    choices = [1.0] if pos_weight is None else [1.0, pos_weight]
    return {
        **suggest_tree_params(trial),
        "scale_pos_weight": trial.suggest_categorical("scale_pos_weight", choices),
    }


def suggest_tree_params(trial: optuna.Trial) -> dict:
    """The spec's tree search space (shared by the binary and the reason model)."""
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }


@dataclass
class XGBResult:
    booster: xgb.Booster
    best_params: dict
    trials: pd.DataFrame
    curve: pd.DataFrame  # val_tune aucpr per boosting round of the best trial
    device: str
    pos_weight: float


def tune_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_vt: np.ndarray,
    y_vt: np.ndarray,
    *,
    n_trials: int,
    max_rounds: int,
    early_stopping: int,
    device: str,
    seed: int,
    weighting: bool = True,
) -> XGBResult:
    """Seeded TPE search; returns the best trial's booster (cut to its best round, on CPU).

    ``weighting=False`` keeps ``scale_pos_weight`` at 1 (Phase 10 failure-rate sweep, where the
    training fail share itself is the experiment).
    """
    pos_weight = round(float((y_tr == 0).sum() / max(1, (y_tr == 1).sum())), 4)
    dtrain = xgb.QuantileDMatrix(X_tr, label=y_tr)
    dval = xgb.QuantileDMatrix(X_vt, label=y_vt, ref=dtrain)
    best: dict = {"value": -np.inf}
    records: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            **base_params(device, seed),
            **suggest_params(trial, pos_weight if weighting else None),
        }
        history: dict = {}
        stopper = xgb.callback.EarlyStopping(
            rounds=early_stopping,
            metric_name="aucpr",
            data_name="val_tune",
            maximize=True,
            save_best=True,
        )
        t0 = time.perf_counter()
        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=max_rounds,
            evals=[(dval, "val_tune")],
            evals_result=history,
            callbacks=[stopper],
            verbose_eval=False,
        )
        seconds = time.perf_counter() - t0
        value = pr_auc(y_vt, booster.predict(dval))
        rounds = booster.num_boosted_rounds()
        records.append(
            {
                "trial": trial.number,
                "val_tune_pr_auc": value,
                "val_tune_aucpr_xgb": float(max(history["val_tune"]["aucpr"])),
                "n_rounds": rounds,
                "seconds": seconds,
                **trial.params,
            }
        )
        log.info(
            "XGB trial %d/%d: val_tune PR-AUC %.4f, %d rounds, %.0f s (best so far %.4f)",
            trial.number + 1,
            n_trials,
            value,
            rounds,
            seconds,
            max(value, best["value"]),
        )
        if value > best["value"]:
            best.update(value=value, booster=booster, curve=history["val_tune"]["aucpr"])
        return value

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)

    booster: xgb.Booster = best["booster"]
    booster.set_param({"device": "cpu"})  # scoring runs on the CPU, like the other models
    trials = pd.DataFrame(records)
    trials["selected"] = trials["trial"] == study.best_trial.number
    curve = pd.DataFrame(
        {"round": np.arange(1, len(best["curve"]) + 1), "val_tune_aucpr_xgb": best["curve"]}
    )
    best_params = {
        **base_params(device, seed),
        **study.best_trial.params,
        "n_rounds": booster.num_boosted_rounds(),
        "val_tune_pr_auc": best["value"],
    }
    return XGBResult(booster, best_params, trials, curve, device, pos_weight)


def predict(booster: xgb.Booster, X: np.ndarray) -> np.ndarray:
    """P(fail) for a design matrix (all trees of the cut-back booster)."""
    return booster.inplace_predict(X).astype(np.float64)
