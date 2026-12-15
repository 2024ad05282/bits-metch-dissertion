"""Multicollinearity checks for the logistic regression: Spearman matrix and VIF."""

from __future__ import annotations

import numpy as np
import pandas as pd


def spearman_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Pairwise Spearman correlations (pairwise-complete rows)."""
    return df[cols].astype("float64").corr(method="spearman")


def design_matrix(
    df: pd.DataFrame, numeric: list[str], binary: list[str], categorical: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Median-imputed numeric + binary + one-hot categoricals (first level dropped)."""
    parts = [
        df[numeric].astype("float64").fillna(df[numeric].median()),
        df[binary].astype("float64"),
    ]
    source = [*numeric, *binary]
    for c in categorical:
        dummies = pd.get_dummies(
            df[c].astype(object), prefix=c, prefix_sep="=", drop_first=True, dtype=float
        )
        parts.append(dummies)
        source += [c] * dummies.shape[1]
    return pd.concat(parts, axis=1), source


def vif_table(
    df: pd.DataFrame,
    numeric: list[str],
    binary: list[str],
    categorical: list[str],
    flag_at: float = 10.0,
) -> pd.DataFrame:
    """VIF_j = j-th diagonal element of the inverse correlation matrix of the design columns
    (equivalent to 1 / (1 - R^2_j) from regressing column j on all others with an intercept)."""
    X, source = design_matrix(df, numeric, binary, categorical)
    keep = X.std(ddof=0) > 0
    X = X.loc[:, keep]
    source = [s for s, k in zip(source, keep, strict=True) if k]
    corr = np.corrcoef(X.to_numpy().T)
    vif = np.diag(np.linalg.pinv(corr))
    return pd.DataFrame(
        {"column": X.columns, "feature": source, "vif": vif, "flag": vif > flag_at}
    ).sort_values("vif", ascending=False, ignore_index=True)
