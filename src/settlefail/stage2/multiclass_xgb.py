"""The multi-class XGBoost baseline (reads train and val_tune labels).

- Five classes built from the labels: ``no_action`` (the trade settles) plus the four actions,
  each failing trade labelled with the action mapped from its ``fail_reason``.
- Inputs: the 20 features through ``get_model_inputs()`` and a new ``Preprocessor`` fitted on
  train (the XGBoost encoding of Stage 1). It never sees Stage 1 outputs or the notional.
- Trained on train with balanced sample weights; tuned with Optuna on val_tune multi-class log
  loss (``stage2.multiclass_xgb.optuna_trials``; early stopping on val_tune), reusing Stage 1's
  ``tune_reason_xgb`` with k = 5. val_tune macro-F1 is reported too.
- Scores ``s2_tune`` now (the other periods are scored in the final).

Saved under ``outputs/stage2/multiclass_xgb/``: the booster, the preprocessor, the best
parameters, and ``scores_<period>.parquet`` (``trade_id`` and ``p_mc_<class>``), which the
label-free baselines read.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from settlefail.config import Config
from settlefail.features.preprocess import FeatureSpec, Preprocessor, get_model_inputs
from settlefail.models.reason import log_loss, macro_f1, tune_reason_xgb
from settlefail.models.xgb import resolve_device
from settlefail.stage2 import io
from settlefail.stage2.config import ACTING, NO_ACTION, s2
from settlefail.utils.io import ensure_dir, read_json, write_json

log = logging.getLogger(__name__)

CLASSES = (NO_ACTION, *ACTING)


def model_dir(cfg: Config) -> Path:
    return io.out_dir(cfg) / "multiclass_xgb"


def scores_path(cfg: Config, period: str) -> Path:
    return model_dir(cfg) / f"scores_{period}.parquet"


def class_codes(labels: pd.DataFrame, cfg: Config) -> np.ndarray:
    """0 = no_action for a trade that settles, else 1 + the index of its reason's action."""
    r2a = s2(cfg)["reason_to_action"]
    failed = labels["failed"].to_numpy() == 1
    action = labels["fail_reason"].map(r2a)
    if action[failed].isna().any():
        raise ValueError("a failed trade has a reason with no mapped action")
    codes = np.zeros(len(labels), dtype=np.int64)
    codes[failed] = [CLASSES.index(a) for a in action[failed]]
    return codes


def _xy(cfg: Config, period: str, pre: Preprocessor | None = None):
    df = io.load_period(cfg, period)
    X_raw = get_model_inputs(df, cfg)
    if pre is None:
        pre = Preprocessor(FeatureSpec.from_config(cfg)).fit(X_raw)
    X = pre.transform(X_raw, "xgb")
    y = class_codes(io.load_labels(cfg, period, df["trade_id"].to_numpy()), cfg)
    return X, y, pre


def train(cfg: Config) -> dict:
    """Fit the preprocessor on train, tune and train the 5-class XGBoost, save everything."""
    X_tr, y_tr, pre = _xy(cfg, "train")
    X_vt, y_vt, _ = _xy(cfg, "val_tune", pre)
    k = len(CLASSES)
    shares = np.bincount(y_tr, minlength=k) / len(y_tr)
    log.info("Multi-class XGB: %d train rows, class shares %s", len(y_tr), np.round(shares, 4))
    device = resolve_device(str(cfg["xgb"].get("device", "auto")))
    booster, params, trials = tune_reason_xgb(
        X_tr,
        y_tr,
        X_vt,
        y_vt,
        k=k,
        n_trials=int(s2(cfg)["multiclass_xgb"]["optuna_trials"]),
        max_rounds=int(cfg["reason"]["max_estimators"]),
        early_stopping=int(cfg["reason"]["early_stopping_rounds"]),
        device=device,
        seed=cfg.seed,
    )
    p_vt = booster.predict(xgb.DMatrix(X_vt)).reshape(-1, k)
    summary = {
        "classes": list(CLASSES),
        "train_rows": int(len(y_tr)),
        "train_class_shares": dict(zip(CLASSES, shares.tolist(), strict=True)),
        "val_tune_rows": int(len(y_vt)),
        "val_tune_log_loss": log_loss(y_vt, p_vt),
        "val_tune_macro_f1": macro_f1(y_vt, p_vt, k),
        "device": device,
        "params": params,
    }
    out = ensure_dir(model_dir(cfg))
    booster.save_model(out / "model.ubj")
    joblib.dump(pre, out / "preprocessor.joblib")
    write_json(summary, out / "summary.json")
    log.info(
        "Multi-class XGB: val_tune log loss %.4f, macro-F1 %.4f (%d rounds)",
        summary["val_tune_log_loss"],
        summary["val_tune_macro_f1"],
        params["n_rounds"],
    )
    return {"summary": summary, "trials": trials}


def score(cfg: Config, period: str) -> pd.DataFrame:
    """Score a period with the saved model (label-free inputs) and save the probabilities."""
    out = model_dir(cfg)
    booster = xgb.Booster()
    booster.load_model(out / "model.ubj")
    pre: Preprocessor = joblib.load(out / "preprocessor.joblib")
    df = io.load_period(cfg, period)
    X = pre.transform(get_model_inputs(df, cfg), "xgb")
    p = booster.predict(xgb.DMatrix(X)).reshape(-1, len(CLASSES))
    scores = pd.DataFrame({"trade_id": df["trade_id"].to_numpy()})
    for j, c in enumerate(CLASSES):
        scores[f"p_mc_{c}"] = p[:, j]
    scores.to_parquet(scores_path(cfg, period), index=False)
    return scores


def load_summary(cfg: Config) -> dict:
    return read_json(model_dir(cfg) / "summary.json")
