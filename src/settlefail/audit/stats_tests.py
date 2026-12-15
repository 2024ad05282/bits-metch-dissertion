"""Statistical tests reported with effect sizes and confidence intervals (Phase 2).

With about two million training rows nearly every p-value is tiny, so conclusions rest on the
effect sizes: Cramér's V (categorical) and the rank-biserial correlation (numeric).
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from settlefail.evaluation.delong import auc_ci


def chi2_stat(obs: np.ndarray) -> np.ndarray:
    """Pearson chi-square statistic for one table (r, k) or a stack of tables (B, r, k)."""
    obs = np.asarray(obs, dtype=np.float64)
    n = obs.sum(axis=(-2, -1), keepdims=True)
    expected = obs.sum(axis=-1, keepdims=True) * obs.sum(axis=-2, keepdims=True) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(expected > 0, (obs - expected) ** 2 / expected, 0.0)
    return terms.sum(axis=(-2, -1))


def cramers_v_from_table(obs: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float64)
    n = obs.sum(axis=(-2, -1))
    r = (obs.sum(axis=-1) > 0).sum(axis=-1)
    k = (obs.sum(axis=-2) > 0).sum(axis=-1)
    denom = n * (np.minimum(r, k) - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(np.where(denom > 0, chi2_stat(obs) / denom, np.nan))


def chi2_cramers_v(table: np.ndarray, B: int = 200, seed: int = 0, ci: float = 0.95) -> dict:
    """Chi-square test of independence and Cramér's V with a bootstrap CI.

    The CI resamples the n observations (multinomial on the table cells), which is the same as
    a row bootstrap.
    """
    obs = np.asarray(table, dtype=np.float64)
    obs = obs[obs.sum(axis=1) > 0][:, obs.sum(axis=0) > 0]
    n = int(obs.sum())
    chi2, p, dof, _ = stats.chi2_contingency(obs, correction=False)
    v = float(cramers_v_from_table(obs))
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, (obs / n).ravel(), size=B).reshape(B, *obs.shape)
    vs = cramers_v_from_table(draws)
    a = (1 - ci) / 2
    lo, hi = np.nanquantile(vs, [a, 1 - a])
    return {
        "chi2": float(chi2),
        "dof": int(dof),
        "p": float(p),
        "cramers_v": v,
        "v_lo": float(lo),
        "v_hi": float(hi),
        "n": n,
    }


def mann_whitney_rank_biserial(x_pos: np.ndarray, x_neg: np.ndarray, ci: float = 0.95) -> dict:
    """Mann-Whitney U (two-sided) with the rank-biserial correlation r = 2*AUC - 1.

    r > 0 means failed trades tend to have larger values. The CI comes from the DeLong variance
    of the AUC (r is a linear function of the AUC). NaNs are dropped.
    """
    xp = np.asarray(x_pos, dtype=np.float64)
    xn = np.asarray(x_neg, dtype=np.float64)
    xp, xn = xp[~np.isnan(xp)], xn[~np.isnan(xn)]
    res = stats.mannwhitneyu(xp, xn, alternative="two-sided", method="asymptotic")
    n1, n0 = len(xp), len(xn)
    auc = float(res.statistic) / (n1 * n0)
    y = np.r_[np.ones(n1, dtype=bool), np.zeros(n0, dtype=bool)]
    c = auc_ci(np.r_[xp, xn], y, ci=ci)
    return {
        "U": float(res.statistic),
        "p": float(res.pvalue),
        "auc": auc,
        "rank_biserial": 2 * auc - 1,
        "rb_lo": 2 * c["lo"] - 1,
        "rb_hi": 2 * c["hi"] - 1,
        "n_pos": n1,
        "n_neg": n0,
    }


def bh_fdr(pvalues: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg adjusted p-values and rejections."""
    reject, p_adj, _, _ = multipletests(
        np.asarray(pvalues, dtype=float), alpha=alpha, method="fdr_bh"
    )
    return p_adj, reject


def holm(pvalues: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Holm-Bonferroni adjusted p-values and rejections."""
    reject, p_adj, _, _ = multipletests(
        np.asarray(pvalues, dtype=float), alpha=alpha, method="holm"
    )
    return p_adj, reject


def proportion_diff_ci(k1: int, n1: int, k0: int, n0: int, ci: float = 0.95) -> dict:
    """Difference of two proportions (group 1 - group 0) with a Wald CI and a chi-square p,
    and the risk ratio p1 / p0 with a Katz log-scale CI (NaN when a group has no events)."""
    p1, p0 = k1 / n1, k0 / n0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    z = stats.norm.ppf(0.5 + ci / 2)
    table = np.array([[k1, n1 - k1], [k0, n0 - k0]], dtype=float)
    p = float(stats.chi2_contingency(table, correction=False)[1]) if table.min() >= 0 else np.nan
    rr, rr_lo, rr_hi = np.nan, np.nan, np.nan
    if k1 > 0 and k0 > 0:
        rr = p1 / p0
        se_log = np.sqrt(1 / k1 - 1 / n1 + 1 / k0 - 1 / n0)
        rr_lo, rr_hi = rr * np.exp(-z * se_log), rr * np.exp(z * se_log)
    return {
        "p1": p1,
        "p0": p0,
        "diff": p1 - p0,
        "lo": p1 - p0 - z * se,
        "hi": p1 - p0 + z * se,
        "risk_ratio": rr,
        "rr_lo": float(rr_lo),
        "rr_hi": float(rr_hi),
        "p": p,
    }


def wilson_ci(k: np.ndarray, n: np.ndarray, ci: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for proportions k/n (vectorised)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = stats.norm.ppf(0.5 + ci / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half
