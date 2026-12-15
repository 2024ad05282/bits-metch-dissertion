"""Unit tests for the Phase 2 statistics: DeLong, effect sizes, multiple testing, PSI/KS,
VIF, missingness and the point-in-time check of the rolling fail rates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint

from settlefail.audit.audit import magnitude
from settlefail.audit.drift import Binner, ks_with_dkw, psi_from_counts
from settlefail.audit.leakage import lag_profile, point_in_time_check, rolling_versions
from settlefail.audit.missingness import missing_vs_failure, near_constant
from settlefail.audit.multicollinearity import vif_table
from settlefail.audit.stats_tests import (
    bh_fdr,
    chi2_cramers_v,
    chi2_stat,
    cramers_v_from_table,
    holm,
    mann_whitney_rank_biserial,
    proportion_diff_ci,
    wilson_ci,
)
from settlefail.evaluation.delong import auc_ci, delong_test, fast_delong


def _scores(n: int = 3000, seed: int = 0, shift: float = 0.8):
    """Scores with ties (rounded) and roughly 20% positives."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.2
    s = np.round(rng.normal(size=n) + shift * y, 1)
    return s, y


# ---------------------------------------------------------------------------------- DeLong
def test_delong_auc_matches_sklearn_with_ties():
    s, y = _scores()
    aucs, cov = fast_delong(np.vstack([s, -s]), y)
    assert aucs[0] == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert aucs[1] == pytest.approx(1 - aucs[0], abs=1e-12)
    assert cov[0, 0] == pytest.approx(cov[1, 1])  # negating a score keeps its variance
    assert cov[0, 1] == pytest.approx(-cov[0, 0])


def test_delong_se_close_to_bootstrap_se():
    s, y = _scores(n=2000, seed=1)
    se = auc_ci(s, y)["se"]
    rng = np.random.default_rng(2)
    boot = []
    for _ in range(400):
        i = rng.integers(0, len(s), len(s))
        boot.append(roc_auc_score(y[i], s[i]))
    assert np.std(boot, ddof=1) == pytest.approx(se, rel=0.2)


def test_delong_ci_and_paired_test():
    s, y = _scores()
    c = auc_ci(s, y)
    assert c["lo"] < c["auc"] < c["hi"]
    same = delong_test(s, s, y)
    assert same["diff"] == 0 and same["p"] == 1.0
    rng = np.random.default_rng(3)
    yy = rng.random(4000) < 0.3
    latent = rng.normal(size=4000) + yy
    better = delong_test(
        latent + rng.normal(scale=0.3, size=4000), latent + rng.normal(scale=2.0, size=4000), yy
    )
    assert better["diff"] > 0 and better["lo"] > 0 and better["p"] < 1e-6


def test_delong_needs_two_of_each_class():
    with pytest.raises(ValueError):
        fast_delong(np.array([0.1, 0.2, 0.3]), np.array([1, 0, 0]))


# ------------------------------------------------------------------- chi-square, Cramér's V
def test_cramers_v_matches_scipy_and_extremes():
    table = np.array([[30, 10, 5], [10, 25, 20]])
    assert float(cramers_v_from_table(table)) == pytest.approx(
        stats.contingency.association(table, method="cramer")
    )
    assert float(chi2_stat(table)) == pytest.approx(
        stats.chi2_contingency(table, correction=False)[0]
    )
    independent = np.outer([100, 300], [0.2, 0.3, 0.5])
    assert float(cramers_v_from_table(independent)) == pytest.approx(0.0, abs=1e-12)
    assert float(cramers_v_from_table(np.diag([50, 60, 70]))) == pytest.approx(1.0)


def test_chi2_stat_is_vectorised_over_a_stack_of_tables():
    stack = np.random.default_rng(4).integers(1, 50, size=(5, 3, 4))
    expected = [stats.chi2_contingency(t, correction=False)[0] for t in stack]
    np.testing.assert_allclose(chi2_stat(stack), expected)


def test_chi2_cramers_v_drops_empty_rows_and_brackets_the_estimate():
    r = chi2_cramers_v(np.array([[300, 100], [200, 250], [0, 0]]), B=200, seed=0)
    assert r["dof"] == 1 and r["n"] == 850
    assert r["v_lo"] <= r["cramers_v"] <= r["v_hi"]


# ---------------------------------------------------------------------------- rank-biserial
def test_rank_biserial_is_two_auc_minus_one():
    rng = np.random.default_rng(5)
    pos = np.round(rng.normal(0.5, 1, 300), 1)
    neg = np.round(rng.normal(0.0, 1, 900), 1)
    neg[:10] = np.nan  # NaNs are dropped
    r = mann_whitney_rank_biserial(pos, neg)
    diff = pos[:, None] - neg[~np.isnan(neg)][None, :]
    auc = (diff > 0).mean() + 0.5 * (diff == 0).mean()  # P(pos > neg) + P(tie) / 2
    assert r["auc"] == pytest.approx(auc)
    assert r["rank_biserial"] == pytest.approx(2 * auc - 1)
    assert r["rb_lo"] < r["rank_biserial"] < r["rb_hi"]
    assert (r["n_pos"], r["n_neg"]) == (300, 890)


def test_magnitude_labels():
    assert [magnitude(v) for v in (0.05, -0.2, 0.35, 0.6)] == [
        "negligible",
        "small",
        "medium",
        "large",
    ]


# ---------------------------------------------------------------- multiple testing, intervals
def test_bh_and_holm_adjustments():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    p_bh, rej_bh = bh_fdr(p)
    np.testing.assert_allclose(p_bh, [0.04, 0.16 / 3, 0.16 / 3, 0.2])
    assert rej_bh.tolist() == [True, False, False, False]
    p_holm, _ = holm(p)
    np.testing.assert_allclose(p_holm, [0.04, 0.09, 0.09, 0.2])


def test_wilson_matches_statsmodels():
    k, n = np.array([0, 3, 50]), np.array([10, 40, 100])
    lo, hi = wilson_ci(k, n)
    ref_lo, ref_hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    np.testing.assert_allclose(lo, ref_lo, atol=1e-12)
    np.testing.assert_allclose(hi, ref_hi, atol=1e-12)


def test_proportion_difference():
    r = proportion_diff_ci(30, 100, 20, 200)
    assert r["diff"] == pytest.approx(0.2)
    se = np.sqrt(0.3 * 0.7 / 100 + 0.1 * 0.9 / 200)
    assert r["hi"] - r["diff"] == pytest.approx(stats.norm.ppf(0.975) * se)
    assert r["risk_ratio"] == pytest.approx(3.0)
    assert 0 < r["p"] < 1e-3


# ---------------------------------------------------------------------------------- drift
def test_psi_known_value_and_symmetry():
    e, a = np.array([50.0, 50.0]), np.array([25.0, 75.0])
    assert psi_from_counts(e, e) == 0.0
    assert psi_from_counts(e, a) == pytest.approx(0.25 * np.log(2) + 0.25 * np.log(1.5))
    assert psi_from_counts(e, a) == pytest.approx(psi_from_counts(a, e))
    assert np.isfinite(psi_from_counts(np.array([100.0, 0.0]), np.array([50.0, 50.0])))


def test_binner_numeric_deciles_and_missing_bin():
    rng = np.random.default_rng(6)
    train = pd.Series(np.r_[rng.normal(size=1000), [np.nan] * 50])
    b = Binner(train, "numeric", bins=10)
    counts = b.counts(train)
    assert b.n_bins == 11  # 10 value bins + the missing bin
    assert counts[-1] == 50
    np.testing.assert_allclose(counts[:-1], 100)


def test_binner_categorical_unseen_and_missing():
    b = Binner(pd.Series(["a", "b", "a", None, "c"]), "categorical")
    codes = b.codes(pd.Series(["a", "z", None, "c"]))
    assert codes.tolist() == [0, 3, 4, 2]  # levels a, b, c; unseen -> 3; missing -> 4


def test_ks_with_dkw_bound_contains_the_population_distance():
    rng = np.random.default_rng(7)
    a = np.r_[rng.normal(size=5000), np.nan]
    b = rng.normal(0.2, 1, size=3000)
    r = ks_with_dkw(a, b)
    assert r["ks_d"] == pytest.approx(stats.ks_2samp(a[:-1], b).statistic)
    true_d = 2 * stats.norm.cdf(0.1) - 1  # sup |Phi(x) - Phi(x - 0.2)|, at x = 0.1
    assert r["ks_lo"] <= true_d <= r["ks_hi"]


# ---------------------------------------------------------------------- multicollinearity
def test_vif_equals_one_over_one_minus_r_squared():
    rng = np.random.default_rng(9)
    n = 5000
    a, b, d = rng.normal(size=(3, n))
    c = a + b + rng.normal(scale=0.1, size=n)  # nearly a linear combination of a and b
    df = pd.DataFrame(
        {
            "a": a,
            "b": b,
            "c": c,
            "d": d,
            "flag": rng.integers(0, 2, n),
            "cat": rng.choice(["x", "y", "z"], n),
        }
    )
    vif = vif_table(df, ["a", "b", "c", "d"], ["flag"], ["cat"]).set_index("column")
    others = pd.get_dummies(df[["a", "b", "d", "flag", "cat"]], drop_first=True, dtype=float)
    r2 = LinearRegression().fit(others, c).score(others, c)
    assert vif.loc["c", "vif"] == pytest.approx(1 / (1 - r2), rel=1e-6)
    assert bool(vif.loc["c", "flag"]) and not bool(vif.loc["d", "flag"])
    assert {"cat=y", "cat=z"} <= set(vif.index)  # first level dropped


# ---------------------------------------------------------------------------- missingness
def test_missing_vs_failure_and_near_constant():
    df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-02"] * 4 + ["2024-01-03"] * 4),
            "failed": [1, 1, 0, 0, 0, 0, 0, 1],
            "x": [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "day_level": [7.0] * 4 + [9.0] * 4,
            "const": [1] * 8,
        }
    )
    miss = missing_vs_failure(df, ["x", "day_level"])
    assert miss["feature"].tolist() == ["x"]  # features without nulls are skipped
    assert miss.loc[0, "fail_rate_null"] == 1.0
    assert miss.loc[0, "fail_rate_not_null"] == pytest.approx(1 / 6)
    nc = near_constant(df, {"x": "numeric", "day_level": "numeric", "const": "binary"})
    nc = nc.set_index("feature")
    assert bool(nc.loc["day_level", "constant_within_day"])
    assert not bool(nc.loc["x", "constant_within_day"])
    assert bool(nc.loc["const", "flag"]) and not bool(nc.loc["x", "flag"])


# ------------------------------------------------------------------- point-in-time check
def test_rolling_versions_on_a_hand_checked_example():
    # Entity 1; the row of interest is C (index 2), traded on day 1010 with a 30-day window.
    #   A, B settled in [980, 1009]: past; F settled on day 980 (in), G on day 979 (out).
    #   D, E were pending at 1010 (traded <= 1010, settling >= 1010): leaky only.
    #   H belongs to entity 2 and never counts for entity 1.
    #               A     B     C     D     E     F    G    H
    entity = np.array([1, 1, 1, 1, 1, 1, 1, 2])
    trade = np.array([1000, 1005, 1010, 1009, 1010, 975, 975, 1005])
    settle = np.array([1001, 1007, 1012, 1011, 1011, 980, 979, 1006])
    y = np.array([1, 0, 1, 1, 0, 1, 1, 1])
    v = rolling_versions(entity, trade, settle, y, window=30)
    assert (v["past_fails"][2], v["past_n"][2]) == (2, 3)  # A, B, F
    assert (v["leaky_fails"][2], v["leaky_n"][2]) == (3, 5)  # + D, E (C itself excluded)
    assert (v["past_fails"][0], v["past_n"][0]) == (2, 2)  # row A: F, G
    assert (v["leaky_fails"][0], v["leaky_n"][0]) == (2, 2)  # nothing else pending at 1000
    assert (v["past_n"][7], v["leaky_n"][7]) == (0, 0)  # entity 2 has no other trades


def _toy_trades(n: int = 600, seed: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 120, n), unit="D")
    return pd.DataFrame(
        {
            "trade_date": t,
            "settle_date": t + pd.to_timedelta(rng.integers(0, 4, n), unit="D"),
            "cpty_id": rng.integers(0, 4, n),
            "failed": (rng.random(n) < 0.3).astype(np.int64),
        }
    )


def _brute_rate(
    df: pd.DataFrame, k: int, pending: bool = False, window: int = 30, m: float = 20
) -> np.ndarray:
    """Loop version: smoothed fail rate over other trades of the same counterparty that settled
    in (t + k - window, t + k]; with ``pending``, also those traded <= t and settling >= t."""
    t = df["trade_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    s = df["settle_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    e, y = df["cpty_id"].to_numpy(), df["failed"].to_numpy()
    p0 = float(y.mean())
    out = np.empty(len(df))
    for i in range(len(df)):
        other = (e == e[i]) & (np.arange(len(df)) != i)
        win = other & (s > t[i] + k - window) & (s <= t[i] + k)
        if pending:
            win |= other & (t <= t[i]) & (s >= t[i])
        out[i] = (y[win].sum() + m * p0) / (win.sum() + m)
    return out


def test_lag_profile_and_pit_check_recover_the_window():
    df = _toy_trades()
    df["point_in_time"] = _brute_rate(df, k=-1)
    df["leaky"] = _brute_rate(df, k=-1, pending=True)
    df["future"] = _brute_rate(df, k=2)
    df.loc[0, "point_in_time"] = np.nan  # a missing provided value is skipped, not propagated
    checks = {"point_in_time": "cpty_id", "leaky": "cpty_id", "future": "cpty_id"}

    lag = lag_profile(df, checks, window=30, prior_weight=20)
    peaks = {f: int(g.loc[g["rho"].idxmax(), "offset_days"]) for f, g in lag.groupby("feature")}
    assert peaks["point_in_time"] == -1 and peaks["future"] == 2
    rho = lag.set_index(["feature", "offset_days"])["rho"]
    assert rho["point_in_time", -1] == pytest.approx(1.0, abs=1e-9)
    assert rho["future", 2] == pytest.approx(1.0, abs=1e-9)

    pit = point_in_time_check(df, checks, window=30, prior_weight=20)
    pit = pit.set_index(["feature", "variant"])
    smoothed = "smoothed (m=20)"
    assert pit.loc[("point_in_time", smoothed), "rho_past_only"] == pytest.approx(1.0, abs=1e-9)
    assert not bool(pit.loc[("point_in_time", smoothed), "flag"])
    assert pit.loc[("leaky", smoothed), "rho_leaky"] == pytest.approx(1.0, abs=1e-9)
    assert bool(pit.loc[("leaky", smoothed), "flag"])
