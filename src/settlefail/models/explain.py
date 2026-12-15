"""Phase 6: per-trade explanations of the XGBoost P(fail) model (TreeSHAP).

``booster.predict(..., pred_contribs=True)`` gives exact TreeSHAP contributions in log-odds
units for every design column plus a bias term; they add up to the model's raw margin. One-hot
columns are summed back to their original feature (``Preprocessor.source_features``), so every
trade gets one contribution per feature for the 20 features. The top 3 features by absolute
contribution are saved per trade, with the feature's value and the signed contribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

TOP_COLUMNS = ("feature", "value", "contrib")


def aggregation_matrix(source: list[str], features: list[str]) -> np.ndarray:
    """(n_design_columns x n_features) 0/1 matrix mapping design columns to features."""
    index = {f: j for j, f in enumerate(features)}
    M = np.zeros((len(source), len(features)), dtype=np.float32)
    for i, f in enumerate(source):
        M[i, index[f]] = 1.0
    return M


def shap_by_feature(
    booster: xgb.Booster, X: np.ndarray, source: list[str], features: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature contributions (n x n_features) and the bias (n,), in log-odds units."""
    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True)
    d = X.shape[1]
    agg = contribs[:, :d] @ aggregation_matrix(source, features)
    return agg.astype(np.float32), contribs[:, d].astype(np.float32)


def format_values(values: pd.Series) -> np.ndarray:
    """Feature values as text (numbers with 6 significant digits; nulls as 'missing')."""
    if isinstance(values.dtype, pd.CategoricalDtype) or values.dtype == object:
        out = values.astype(object).where(values.notna(), "missing").astype(str)
        return out.to_numpy()
    num = values.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.array(["missing" if np.isnan(v) else f"{v:.6g}" for v in num], dtype=object)


def top_features(
    shap: np.ndarray, raw: pd.DataFrame, features: list[str], top_n: int = 3
) -> pd.DataFrame:
    """The ``top_n`` features by |contribution| per trade: name, value (text), contribution."""
    order = np.argsort(-np.abs(shap), axis=1, kind="stable")[:, :top_n]
    rows = np.arange(len(shap))
    out = {}
    for r in range(top_n):
        idx = order[:, r]
        names = np.asarray(features, dtype=object)[idx]
        vals = np.empty(len(shap), dtype=object)
        for j, f in enumerate(features):
            hit = idx == j
            if hit.any():
                vals[hit] = format_values(raw[f].iloc[np.flatnonzero(hit)])
        out[f"shap_top{r + 1}_feature"] = names
        out[f"shap_top{r + 1}_value"] = vals
        out[f"shap_top{r + 1}_contrib"] = shap[rows, idx]
    return pd.DataFrame(out)
