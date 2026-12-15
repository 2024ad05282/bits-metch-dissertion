"""Temporal drift of the features (no labels): KS, chi-square + Cramér's V, and PSI.

PSI uses 10 bins at train quantiles (numeric) or the train levels (categorical/binary); missing
values get their own bin. PSI = sum((a - e) * ln(a / e)) with shares floored at 1e-4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from settlefail.audit.stats_tests import chi2_cramers_v

PSI_EPS = 1e-4


class Binner:
    """Maps one feature to integer bins defined on the train values."""

    def __init__(self, train: pd.Series, kind: str, bins: int = 10):
        self.kind = kind
        if kind == "numeric":
            v = train.to_numpy(dtype=np.float64, na_value=np.nan)
            v = v[~np.isnan(v)]
            qs = np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1])
            self.edges = np.unique(qs)
            self.n_bins = len(self.edges) + 2  # value bins + missing bin
        else:
            self.levels = [lv for lv in pd.unique(train.dropna())]
            self.n_bins = len(self.levels) + 2  # levels + unseen + missing

    def codes(self, s: pd.Series) -> np.ndarray:
        if self.kind == "numeric":
            v = s.to_numpy(dtype=np.float64, na_value=np.nan)
            out = np.searchsorted(self.edges, v, side="right")
            out[np.isnan(v)] = self.n_bins - 1
            return out
        mapping = {lv: i for i, lv in enumerate(self.levels)}
        out = s.astype(object).map(mapping)
        unseen = s.notna() & out.isna()
        codes = out.fillna(-1).to_numpy(dtype=np.int64, copy=True)  # writable (pandas 3 CoW)
        codes[unseen.to_numpy()] = len(self.levels)
        codes[s.isna().to_numpy()] = self.n_bins - 1
        return codes

    def counts(self, s: pd.Series) -> np.ndarray:
        return np.bincount(self.codes(s), minlength=self.n_bins).astype(np.float64)


def psi_from_counts(expected: np.ndarray, actual: np.ndarray, eps: float = PSI_EPS) -> float:
    e = np.clip(expected / expected.sum(), eps, None)
    a = np.clip(actual / actual.sum(), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_with_dkw(train: np.ndarray, other: np.ndarray, alpha: float = 0.05) -> dict:
    """Two-sample KS statistic D with a conservative DKW-based (1 - alpha) bound on D."""
    a = np.asarray(train, dtype=np.float64)
    b = np.asarray(other, dtype=np.float64)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    res = stats.ks_2samp(a, b, method="asymp")
    eps = np.sqrt(np.log(4 / alpha) / (2 * len(a))) + np.sqrt(np.log(4 / alpha) / (2 * len(b)))
    d = float(res.statistic)
    return {
        "ks_d": d,
        "ks_p": float(res.pvalue),
        "ks_lo": max(0.0, d - eps),
        "ks_hi": min(1.0, d + eps),
    }


def drift_table(
    train: pd.DataFrame,
    others: dict[str, pd.DataFrame],
    kinds: dict[str, str],
    bins: int = 10,
    B: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Train vs each other split, per feature: KS (numeric) or chi-square + V, and PSI."""
    rows = []
    for feat, kind in kinds.items():
        binner = Binner(train[feat], kind, bins)
        base = binner.counts(train[feat])
        for name, df in others.items():
            row = {
                "feature": feat,
                "kind": kind,
                "split": name,
                "psi": psi_from_counts(base, binner.counts(df[feat])),
            }
            if kind == "numeric":
                row.update(
                    ks_with_dkw(
                        train[feat].to_numpy(dtype=np.float64, na_value=np.nan),
                        df[feat].to_numpy(dtype=np.float64, na_value=np.nan),
                        alpha,
                    )
                )
            else:
                table = np.vstack([base, binner.counts(df[feat])])
                res = chi2_cramers_v(table, B=B, seed=seed)
                row.update(
                    {
                        "chi2": res["chi2"],
                        "chi2_p": res["p"],
                        "cramers_v": res["cramers_v"],
                        "v_lo": res["v_lo"],
                        "v_hi": res["v_hi"],
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def psi_by_month(
    train: pd.DataFrame,
    all_rows: pd.DataFrame,
    kinds: dict[str, str],
    month_col: str = "month_idx",
    bins: int = 10,
) -> pd.DataFrame:
    """PSI of every month (all splits) against the pooled train distribution: feature x month."""
    out = {}
    months = sorted(all_rows[month_col].unique().tolist())
    for feat, kind in kinds.items():
        binner = Binner(train[feat], kind, bins)
        base = binner.counts(train[feat])
        codes = binner.codes(all_rows[feat])
        mvals = all_rows[month_col].to_numpy()
        out[feat] = {
            int(m): psi_from_counts(base, np.bincount(codes[mvals == m], minlength=binner.n_bins))
            for m in months
        }
    return pd.DataFrame(out).T.rename_axis("feature")
