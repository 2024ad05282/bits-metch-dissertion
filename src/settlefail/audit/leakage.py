"""Leakage screen (single-feature AUCs) and the point-in-time check of the rolling fail rates.

Point-in-time check (decisions.md D-019). For each trade of entity e (counterparty or security)
on trade day t, two versions of a 30-day fail rate are recomputed from the training rows:

- past-only: trades of e that settled in [t - 30, t - 1] (outcome known before t);
- leaky: the past-only trades plus the trades of e that were pending at t (traded on or before t,
  settling on or after t), excluding the trade itself: outcomes not yet known at t.

Both are smoothed toward the train fail rate with a prior weight m (the README says the provided
features are smoothed when there are few trades). If the provided feature correlates (Spearman)
more with the leaky version than with the past-only version, it is flagged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

from settlefail.evaluation.delong import auc_ci


def feature_score(col: pd.Series, kind: str, y: np.ndarray) -> np.ndarray:
    """A univariate score: the value itself (NaN -> median), or the level fail rate."""
    if kind == "categorical":
        rates = pd.Series(y).groupby(col.astype(object).to_numpy()).mean()
        score = col.astype(object).map(rates).astype(float)
        return score.fillna(float(np.mean(y))).to_numpy()
    v = col.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.where(np.isnan(v), np.nanmedian(v), v)


def single_feature_screen(
    train: pd.DataFrame,
    kinds: dict[str, str],
    y: np.ndarray,
    flag_at: float = 0.95,
    ci: float = 0.95,
) -> pd.DataFrame:
    """ROC-AUC (DeLong CI) and PR-AUC of each feature on its own; flag AUC >= ``flag_at``."""
    base = float(np.mean(y))
    rows = []
    for feat, kind in kinds.items():
        s = feature_score(train[feat], kind, y)
        c = auc_ci(s, y, ci=ci)
        sign = 1.0 if c["auc"] >= 0.5 else -1.0
        auc_dir = c["auc"] if sign > 0 else 1 - c["auc"]
        lo, hi = (c["lo"], c["hi"]) if sign > 0 else (1 - c["hi"], 1 - c["lo"])
        ap = float(average_precision_score(y, sign * s))
        rows.append(
            {
                "feature": feat,
                "kind": kind,
                "direction": "+" if sign > 0 else "-",
                "roc_auc": auc_dir,
                "roc_lo": lo,
                "roc_hi": hi,
                "pr_auc": ap,
                "pr_auc_no_skill": base,
                "pr_lift": ap / base,
                "flag": auc_dir >= flag_at,
            }
        )
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False, ignore_index=True)


# --------------------------------------------------------------------------------------
# Point-in-time check
# --------------------------------------------------------------------------------------
def _sorted_events(entity: np.ndarray, day: np.ndarray, y: np.ndarray, big: int):
    key = entity * big + day
    order = np.argsort(key, kind="stable")
    return key[order], np.concatenate([[0], np.cumsum(y[order])])


def _upto(keys: np.ndarray, cum: np.ndarray, entity: np.ndarray, day: np.ndarray, big: int):
    """(fails, count) of the same entity with event day <= ``day`` (vectorised over rows)."""
    hi = np.searchsorted(keys, entity * big + day, side="right")
    lo = np.searchsorted(keys, entity * big, side="left")
    return cum[hi] - cum[lo], hi - lo


def rolling_versions(
    entity: np.ndarray,
    trade_day: np.ndarray,
    settle_day: np.ndarray,
    y: np.ndarray,
    window: int = 30,
) -> dict[str, np.ndarray]:
    """Fails and counts per row for the past-only and leaky windows (see module docstring)."""
    e = np.asarray(entity, dtype=np.int64)
    t = np.asarray(trade_day, dtype=np.int64)
    s = np.asarray(settle_day, dtype=np.int64)
    yy = np.asarray(y, dtype=np.int64)
    if (t < window + 2).any():
        raise ValueError("day numbers must exceed the window (use days since 1970)")
    big = int(max(t.max(), s.max()) + window + 2)
    ks, cs = _sorted_events(e, s, yy, big)
    kt, ct = _sorted_events(e, t, yy, big)
    f1, n1 = _upto(ks, cs, e, t - 1, big)
    f0, n0 = _upto(ks, cs, e, t - window - 1, big)
    past_f, past_n = f1 - f0, n1 - n0
    ft, nt = _upto(kt, ct, e, t, big)  # traded on or before t
    pend_f, pend_n = ft - f1, nt - n1  # ... and not settled before t (includes the row itself)
    return {
        "past_fails": past_f,
        "past_n": past_n,
        "leaky_fails": past_f + pend_f - yy,
        "leaky_n": past_n + pend_n - 1,
    }


def lag_profile(
    train: pd.DataFrame,
    checks: dict[str, str],
    window: int,
    prior_weight: float,
    offsets: range = range(-5, 4),
) -> pd.DataFrame:
    """Equal-length robustness check (decisions.md D-019).

    For each offset k, the fail rate over trades of the same entity that settled in the
    ``window`` days ending at t + k (the row itself excluded), smoothed as above, and its
    Spearman correlation with the provided feature. Every window has the same length, so unlike
    the past-only vs leaky comparison the sample size does not favour any version. A
    point-in-time feature should correlate best with a window ending before t (k <= -1).
    """
    y = train["failed"].to_numpy().astype(np.int64)
    p0 = float(y.mean())
    t = train["trade_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    s = train["settle_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    rows = []
    for feat, ent in checks.items():
        e = train[ent].to_numpy().astype(np.int64)
        big = int(max(t.max(), s.max()) + window + max(offsets) + 10)
        keys, cum = _sorted_events(e, s, y, big)
        provided = train[feat].to_numpy(dtype=np.float64, na_value=np.nan)
        ok = ~np.isnan(provided)  # rows where the provided feature is known
        for k in offsets:
            f1, n1 = _upto(keys, cum, e, t + k, big)
            f0, n0 = _upto(keys, cum, e, t + k - window, big)
            own = (s > t + k - window) & (s <= t + k)  # the row's own outcome is in the window
            fails, n = f1 - f0 - y * own, n1 - n0 - own
            rate = (fails + prior_weight * p0) / (n + prior_weight)
            rows.append(
                {
                    "feature": feat,
                    "entity": ent,
                    "offset_days": k,
                    "window": f"settled in (t{k - window:+d}, t{k:+d}]",
                    "rho": float(stats.spearmanr(provided[ok], rate[ok]).statistic),
                    "mean_trades_in_window": float(np.mean(n)),
                }
            )
    return pd.DataFrame(rows)


def point_in_time_check(
    train: pd.DataFrame, checks: dict[str, str], window: int, prior_weight: float
) -> pd.DataFrame:
    """Spearman of each provided rolling feature with its past-only and leaky recomputations.

    ``checks`` maps feature -> entity column, e.g. {"cpty_fail_rate_30d": "cpty_id"}.
    """
    y = train["failed"].to_numpy()
    p0 = float(y.mean())
    t = train["trade_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    s = train["settle_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    rows = []
    for feat, ent in checks.items():
        v = rolling_versions(train[ent].to_numpy(), t, s, y, window)
        provided = train[feat].to_numpy(dtype=np.float64, na_value=np.nan)
        known = ~np.isnan(provided)
        smooth = {
            k: (v[f"{k}_fails"] + prior_weight * p0) / (v[f"{k}_n"] + prior_weight)
            for k in ("past", "leaky")
        }
        both = (v["past_n"] > 0) & (v["leaky_n"] > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = {k: v[f"{k}_fails"] / v[f"{k}_n"] for k in ("past", "leaky")}
        for variant, vers, mask in (
            (f"smoothed (m={prior_weight:g})", smooth, known),
            ("raw, rows with trades in both windows", raw, both & known),
        ):
            rp = stats.spearmanr(provided[mask], vers["past"][mask]).statistic
            rl = stats.spearmanr(provided[mask], vers["leaky"][mask]).statistic
            rows.append(
                {
                    "feature": feat,
                    "entity": ent,
                    "variant": variant,
                    "rows": int(mask.sum()),
                    "rho_past_only": float(rp),
                    "rho_leaky": float(rl),
                    "difference": float(rl - rp),
                    "mean_pending_trades": float(np.mean(v["leaky_n"] - v["past_n"])),
                    "flag": bool(rl > rp),
                }
            )
    return pd.DataFrame(rows)
