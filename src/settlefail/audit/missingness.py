"""Missingness (null rates, informative nulls) and near-constant features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from settlefail.audit.stats_tests import proportion_diff_ci


def null_rates_by_split(splits: dict[str, pd.DataFrame], features: list[str]) -> pd.DataFrame:
    return (
        pd.DataFrame({name: df[features].isna().mean() for name, df in splits.items()})
        .rename_axis("feature")
        .reset_index()
    )


def missing_vs_failure(train: pd.DataFrame, features: list[str], ci: float = 0.95) -> pd.DataFrame:
    """Fail rate of rows where the feature is null vs not null (train only)."""
    y = train["failed"].to_numpy()
    rows = []
    for f in features:
        null = train[f].isna().to_numpy()
        if not null.any():
            continue
        r = proportion_diff_ci(
            int(y[null].sum()), int(null.sum()), int(y[~null].sum()), int((~null).sum()), ci=ci
        )
        rows.append(
            {
                "feature": f,
                "n_null": int(null.sum()),
                "null_rate": float(null.mean()),
                "fail_rate_null": r["p1"],
                "fail_rate_not_null": r["p0"],
                "difference": r["diff"],
                "diff_lo": r["lo"],
                "diff_hi": r["hi"],
                "risk_ratio": r["risk_ratio"],
                "p": r["p"],
            }
        )
    return pd.DataFrame(rows)


def near_constant(
    train: pd.DataFrame,
    kinds: dict[str, str],
    day_col: str = "trade_date",
    top_share_flag: float = 0.99,
) -> pd.DataFrame:
    """Variance, unique counts, share of the most common value, and whether a numeric feature
    is constant within each day (a day-level feature)."""
    rows = []
    for f, kind in kinds.items():
        s = train[f]
        counts = s.value_counts(
            dropna=True
        )  # most common observed value (nulls reported elsewhere)
        top_share = float(counts.iloc[0] / len(s))
        row = {
            "feature": f,
            "kind": kind,
            "n_unique": int(s.nunique(dropna=True)),
            "top_value": str(counts.index[0]),
            "top_share": top_share,
            "variance": float(s.astype("float64").var()) if kind != "categorical" else np.nan,
            "constant_within_day": False,
        }
        if kind == "numeric":
            row["constant_within_day"] = bool(
                train.groupby(day_col, observed=True)[f].nunique(dropna=True).max() <= 1
            )
        row["flag"] = row["n_unique"] <= 1 or top_share >= top_share_flag
        rows.append(row)
    return pd.DataFrame(rows)
