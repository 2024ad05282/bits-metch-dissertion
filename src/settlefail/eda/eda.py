"""Phase 3: exploratory data analysis. Computes the tables, figures and summary used by
``reports/02_eda.md`` (the report itself is rendered from these artifacts).

Label-based analyses (fail rates, reason mixes) use train + validation only: train, val_tune
and val_cal. Test rows are loaded without labels and appear only in unlabelled views: daily
volume, trades per counterparty, cold start, null rates and cardinalities.

Rates carry Wilson 95% CIs. These treat trades as independent; trades on the same day share
day-level conditions (for example the volatility level), so the intervals are optimistic. The
evaluation in Phase 9 resamples whole settlement days instead.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from settlefail.audit.stats_tests import chi2_cramers_v, proportion_diff_ci, wilson_ci
from settlefail.config import Config
from settlefail.data.load import SPLITS, load_split
from settlefail.eda import plots
from settlefail.eda.realism import realism_template
from settlefail.features.preprocess import FeatureSpec
from settlefail.utils.io import save_figure, save_table, write_json

log = logging.getLogger(__name__)

LABELLED = ("train", "val_tune", "val_cal")
CATEGORY_VIEWS = ("asset_class", "cpty_type", "ssi_match_status", "instruction_hour_bucket")
FLAG_VIEWS = (
    "is_period_end",
    "holiday_in_settlement_window",
    "is_cross_border",
    "corporate_action_in_window",
)
ID_COLUMNS = ("cpty_id", "sec_id", "desk_id")
TOP_SHARE = 0.10  # fail concentration: the top 10% of counterparties (spec)
MIN_VAL_CAL_FAILS = 30  # Phase 8 needs >= 30 val_cal fails to compare PR-AUC in a segment
DISCRETE_MAX_LEVELS = 15  # numeric features with at most this many values: one bin per value
SKEW_FOR_LOG = 2.0  # non-negative numeric features with skewness above this: log(1 + x) axis
VOL_BUCKETS = 5  # quintiles of the day-level market_volatility_level over train days


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_eda_data(cfg: Config, spec: FeatureSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labelled rows of train + validation (with a ``split`` column), and test without labels."""
    base = [*spec.features, "trade_date", "month_idx", "settlement_lag_bd", *ID_COLUMNS]
    parts = []
    for s in LABELLED:
        df = load_split(cfg, s, columns=[*base, "notional", "failed", "fail_reason"])
        df["split"] = s
        parts.append(df)
    lab = pd.concat(parts, ignore_index=True)
    lab["split"] = pd.Categorical(lab["split"], categories=list(SPLITS))
    test = load_split(cfg, "test", columns=base, labels=False)
    test["split"] = pd.Categorical(np.repeat("test", len(test)), categories=list(SPLITS))
    return lab, test


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------
def group_rates(df: pd.DataFrame, keys: str | list[str], classes: list[str]) -> pd.DataFrame:
    """Rows, fails and fail rate (Wilson 95% CI) per group, and the reason mix among fails."""
    keys = [keys] if isinstance(keys, str) else list(keys)
    counts = {f"n_{c}": (df["fail_reason"] == c).to_numpy() for c in classes}
    work = df[keys].assign(failed=df["failed"].to_numpy().astype(np.int64), **counts)
    agg: dict[str, tuple[str, str]] = {"rows": ("failed", "size"), "fails": ("failed", "sum")}
    agg.update({k: (k, "sum") for k in counts})
    g = work.groupby(keys, observed=True, sort=True).agg(**agg).reset_index()
    g["fail_rate"] = g["fails"] / g["rows"]
    lo, hi = wilson_ci(g["fails"].to_numpy(), g["rows"].to_numpy())
    g["fail_rate_lo"], g["fail_rate_hi"] = lo, hi
    fails = g["fails"].to_numpy(dtype=float)
    for c in classes:
        with np.errstate(divide="ignore", invalid="ignore"):
            g[f"share_{c}"] = np.where(fails > 0, g[f"n_{c}"].to_numpy() / fails, np.nan)
    return g.drop(columns=list(counts))


def overall_rate(lab: pd.DataFrame, classes: list[str]) -> tuple[dict, dict[str, float]]:
    y = lab["failed"].to_numpy()
    k, n = int(y.sum()), len(y)
    lo, hi = wilson_ci(k, n)
    mix = lab.loc[y == 1, "fail_reason"].astype(str).value_counts(normalize=True)
    return (
        {"rows": n, "fails": k, "fail_rate": k / n, "lo": float(lo), "hi": float(hi)},
        {c: float(mix.get(c, 0.0)) for c in classes},
    )


def daily_table(lab: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Trades per trade date (all splits) and fails per trade date (train + validation)."""
    rows = pd.concat(
        [lab[["trade_date", "split"]], test[["trade_date", "split"]]], ignore_index=True
    )
    d = rows.groupby("trade_date").agg(split=("split", "first"), trades=("split", "size"))
    d["fails"] = lab.groupby("trade_date")["failed"].sum().reindex(d.index)  # test: no labels
    d["fail_rate"] = d["fails"] / d["trades"]
    return d.reset_index()


def monthly_table(lab: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    g = group_rates(lab, "month_idx", classes)
    meta = lab.groupby("month_idx").agg(split=("split", "first"), first=("trade_date", "min"))
    g = g.merge(meta.reset_index(), on="month_idx")
    g.insert(1, "month", g.pop("first").dt.strftime("%Y-%m"))
    g.insert(2, "split", g.pop("split").astype(str))
    return g


def category_tables(
    lab: pd.DataFrame, classes: list[str], B: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fail rate and reason mix per level, and the level x reason association among fails."""
    failed = lab.loc[lab["failed"] == 1, [*CATEGORY_VIEWS, "fail_reason"]]
    parts, assoc = [], []
    for f in CATEGORY_VIEWS:
        g = group_rates(lab, f, classes).rename(columns={f: "level"})
        g["level"] = g["level"].astype(str)
        g.insert(0, "feature", f)
        parts.append(g)
        table = pd.crosstab(failed[f].astype(str), failed["fail_reason"].astype(str)).to_numpy()
        r = chi2_cramers_v(table, B=B, seed=seed)
        assoc.append(
            {
                "feature": f,
                "fails": r["n"],
                "chi2": r["chi2"],
                "dof": r["dof"],
                "p": r["p"],
                "cramers_v": r["cramers_v"],
                "v_lo": r["v_lo"],
                "v_hi": r["v_hi"],
            }
        )
    return pd.concat(parts, ignore_index=True), pd.DataFrame(assoc)


def flag_table(lab: pd.DataFrame, flags: tuple[str, ...] = FLAG_VIEWS) -> pd.DataFrame:
    """Fail rate with and without each binary flag, difference and risk ratio with CIs."""
    y = lab["failed"].to_numpy().astype(np.int64)
    rows = []
    for f in flags:
        on = lab[f].to_numpy() == 1
        k1, n1, k0, n0 = int(y[on].sum()), int(on.sum()), int(y[~on].sum()), int((~on).sum())
        if n1 == 0 or n0 == 0:
            continue
        r = proportion_diff_ci(k1, n1, k0, n0)
        lo, hi = wilson_ci(np.array([k1, k0]), np.array([n1, n0]))
        rows.append(
            {
                "feature": f,
                "rows_with": n1,
                "share_with": n1 / len(y),
                "fail_rate_with": r["p1"],
                "with_lo": lo[0],
                "with_hi": hi[0],
                "rows_without": n0,
                "fail_rate_without": r["p0"],
                "without_lo": lo[1],
                "without_hi": hi[1],
                "difference": r["diff"],
                "diff_lo": r["lo"],
                "diff_hi": r["hi"],
                "risk_ratio": r["risk_ratio"],
                "rr_lo": r["rr_lo"],
                "rr_hi": r["rr_hi"],
                "p": r["p"],
            }
        )
    return pd.DataFrame(rows)


def _range_label(lo: float, hi: float) -> str:
    if np.isinf(lo):
        return f"< {hi:.1f}"
    if np.isinf(hi):
        return f">= {lo:.1f}"
    return f"[{lo:.1f}, {hi:.1f})"


def volatility_table(
    lab: pd.DataFrame, classes: list[str], n: int = VOL_BUCKETS
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fail rate by volatility bucket. The feature is constant within a trade date, so the
    bucket edges are quantiles of the per-day values over train days (decisions.md D-021)."""
    is_train = (lab["split"] == "train").to_numpy()
    vol = lab["market_volatility_level"].to_numpy(dtype=np.float64)
    day_vol = pd.Series(vol[is_train]).groupby(lab["trade_date"].to_numpy()[is_train]).first()
    edges = np.unique(np.quantile(day_vol.to_numpy(), np.linspace(0, 1, n + 1)[1:-1]))
    bucket = np.searchsorted(edges, vol, side="right")
    work = pd.DataFrame(
        {
            "bucket": bucket,
            "failed": lab["failed"].to_numpy(),
            "fail_reason": lab["fail_reason"].to_numpy(),
            "trade_date": lab["trade_date"].to_numpy(),
        }
    )
    g = group_rates(work, "bucket", classes)
    g.insert(1, "days", g["bucket"].map(work.groupby("bucket")["trade_date"].nunique()))
    bounds = np.r_[-np.inf, edges, np.inf]
    g.insert(1, "range", [_range_label(bounds[b], bounds[b + 1]) for b in g["bucket"]])
    g["bucket"] = [f"Q{b + 1}" for b in g["bucket"]]
    return g, edges


def cycle_tables(
    lab: pd.DataFrame, classes: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, dict | None]:
    """Fail rate by settlement cycle, T+1 vs T+2 overall and within each asset class."""
    g = group_rates(lab, "settlement_lag_bd", classes)
    g.insert(1, "cycle", [f"T+{int(v)}" for v in g["settlement_lag_bd"]])
    g.insert(3, "share_of_trades", g["rows"] / g["rows"].sum())
    t = g.set_index("settlement_lag_bd")
    diff = None
    if {1, 2} <= set(t.index):
        diff = proportion_diff_ci(
            int(t.loc[1, "fails"]),
            int(t.loc[1, "rows"]),
            int(t.loc[2, "fails"]),
            int(t.loc[2, "rows"]),
        )
    keep = lab["settlement_lag_bd"].isin([1, 2]).to_numpy()
    sub = lab.loc[keep, ["asset_class", "settlement_lag_bd", "failed", "fail_reason"]]
    by_ac = group_rates(sub, ["asset_class", "settlement_lag_bd"], classes)
    by_ac["asset_class"] = by_ac["asset_class"].astype(str)
    by_ac.insert(2, "cycle", [f"T+{int(v)}" for v in by_ac["settlement_lag_bd"]])
    return g, by_ac, diff


def _nice_ticks(lo: float, hi: float, n: int = 6) -> list[float]:
    """Round original-scale values (0, 1, 2, 3, 5, 10, 20 ...) within [lo, hi] for a log(1 + x)
    axis, at least 1/n of the axis apart on that axis so that their labels never collide."""
    cands = sorted({0.0, *(m * 10.0**e for e in range(-4, 10) for m in (1, 2, 3, 5))})
    u_lo, u_hi = np.log1p(lo), np.log1p(hi)
    gap = (u_hi - u_lo) / n
    ticks: list[float] = []
    for c in cands:
        if lo <= c <= hi and (not ticks or np.log1p(c) - np.log1p(ticks[-1]) >= gap):
            ticks.append(c)
    return ticks


def numeric_profiles(
    lab: pd.DataFrame, numeric: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """Per numeric feature: summary statistics by outcome, and histogram shares by outcome.

    Shares are counts per bin divided by the non-null rows of the outcome group. Continuous
    features use 40 equal-width bins between the 0.5th and 99.5th percentiles (on the
    log(1 + x) scale when the feature is non-negative and skewed); discrete ones use one bin per
    value.
    """
    y = lab["failed"].to_numpy() == 1
    summary, hist_rows, hists = [], [], {}
    for f in numeric:
        v = lab[f].to_numpy(dtype=np.float64, na_value=np.nan)
        ok = ~np.isnan(v)
        vv = v[ok]
        uniq = np.unique(vv)
        discrete = len(uniq) <= DISCRETE_MAX_LEVELS
        skew = float(pd.Series(vv).skew())
        use_log = (not discrete) and vv.min() >= 0 and skew > SKEW_FOR_LOG
        x = np.log1p(v) if use_log else v
        if discrete:
            edges = np.r_[uniq[0] - 0.5, (uniq[:-1] + uniq[1:]) / 2, uniq[-1] + 0.5]
        else:
            lo, hi = np.quantile(x[ok], [0.005, 0.995])
            edges = np.linspace(lo, hi, 41) if hi > lo else np.array([lo - 0.5, lo + 0.5])
        groups = {"settled": ok & ~y, "failed": ok & y}
        shares = {
            k: np.histogram(x[m], bins=edges)[0] / max(int(m.sum()), 1) for k, m in groups.items()
        }
        scale = "per value" if discrete else ("log(1 + x)" if use_log else "linear")
        hists[f] = {"edges": edges, "log": use_log, "discrete": discrete, **shares}
        back = np.expm1 if use_log else (lambda a: a)
        for i in range(len(edges) - 1):
            hist_rows.append(
                {
                    "feature": f,
                    "bin_lo": float(back(edges[i])),
                    "bin_hi": float(back(edges[i + 1])),
                    "share_settled": float(shares["settled"][i]),
                    "share_failed": float(shares["failed"][i]),
                }
            )
        row: dict[str, Any] = {
            "feature": f,
            "scale": scale,
            "n_unique": len(uniq),
            "skewness": skew,
            "null_rate": float(1 - ok.mean()),
        }
        for k, m in groups.items():
            q = np.quantile(v[m], [0.25, 0.5, 0.75]) if m.any() else [np.nan] * 3
            row.update(
                {
                    f"q25_{k}": q[0],
                    f"median_{k}": q[1],
                    f"q75_{k}": q[2],
                    f"mean_{k}": float(v[m].mean()) if m.any() else np.nan,
                }
            )
        summary.append(row)
    return pd.DataFrame(summary), pd.DataFrame(hist_rows), hists


def missing_cardinality(
    lab: pd.DataFrame, test: pd.DataFrame, features: list[str], kinds: dict[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Null rate per feature and split, unique values on train, and id-column cardinalities."""
    null_lab = lab[features].isna().groupby(lab["split"], observed=True).mean()
    null_test = test[features].isna().mean()
    is_train = (lab["split"] == "train").to_numpy()
    rows = []
    for f in features:
        row: dict[str, Any] = {
            "feature": f,
            "kind": kinds[f],
            "n_unique_train": int(lab[f][is_train].nunique()),
        }
        for s in LABELLED:
            row[f"null_{s}"] = float(null_lab.loc[s, f]) if s in null_lab.index else np.nan
        row["null_test"] = float(null_test[f])
        rows.append(row)
    ids = []
    for c in ID_COLUMNS:
        values = lab[c].to_numpy()
        known = np.unique(values[is_train])
        row = {
            "column": c,
            "unique_train": len(known),
            "unique_all_splits": len(np.unique(np.r_[values, test[c].to_numpy()])),
        }
        for s in ("val_tune", "val_cal", "test"):
            arr = test[c].to_numpy() if s == "test" else values[(lab["split"] == s).to_numpy()]
            new = ~np.isin(arr, known)
            row[f"new_in_{s}"] = len(np.unique(arr[new]))
            row[f"trade_share_new_{s}"] = float(new.mean()) if len(arr) else np.nan
        ids.append(row)
    return pd.DataFrame(rows), pd.DataFrame(ids)


def segment_table(lab: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """asset_class x cpty_type: rows and fails per split, pooled fail rate, thin-segment mark."""
    keys = ["asset_class", "cpty_type"]
    work = lab[[*keys, "split", "failed", "fail_reason"]].assign(
        **{k: lab[k].astype(str) for k in keys}
    )
    per = (
        work.groupby([*keys, "split"], observed=True)["failed"]
        .agg(["size", "sum"])
        .unstack("split", fill_value=0)
    )
    out = pd.DataFrame(index=per.index)
    for s in LABELLED:
        out[f"{s}_rows"] = per["size"][s] if s in per["size"] else 0
        out[f"{s}_fails"] = per["sum"][s] if s in per["sum"] else 0
    pooled = group_rates(work, keys, classes)
    out = out.reset_index().merge(
        pooled[[*keys, "rows", "fails", "fail_rate", "fail_rate_lo", "fail_rate_hi"]], on=keys
    )
    out["thin"] = out["val_cal_fails"] < MIN_VAL_CAL_FAILS
    return out.sort_values("rows", ascending=False, ignore_index=True)


def counterparty_tables(lab: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Trades per counterparty (all splits), fail concentration (train + validation), and cold
    start (counterparties of later splits that never appear in train)."""
    per = pd.concat([lab["cpty_id"], test["cpty_id"]], ignore_index=True).value_counts()
    qs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    names = [
        "minimum",
        "10th percentile",
        "25th percentile",
        "median",
        "75th percentile",
        "90th percentile",
        "maximum",
    ]
    trades = pd.DataFrame(
        {
            "statistic": ["counterparties", "mean", *names],
            "trades per counterparty": [
                f"{len(per):,}",
                f"{per.mean():,.1f}",
                *(f"{v:,.0f}" for v in per.quantile(qs, interpolation="nearest")),
            ],
        }
    )

    g = lab.groupby("cpty_id")["failed"].agg(fails="sum", trades="size")
    g = g.sort_values(["fails", "trades"], ascending=False, kind="stable")
    k = max(1, math.ceil(TOP_SHARE * len(g)))
    top, rest = g.iloc[:k], g.iloc[k:]
    conc = {
        "counterparties": len(g),
        "top_n": k,
        "top_share": TOP_SHARE,
        "share_of_fails": float(top["fails"].sum() / max(g["fails"].sum(), 1)),
        "share_of_trades": float(top["trades"].sum() / g["trades"].sum()),
        "fail_rate_top": float(top["fails"].sum() / top["trades"].sum()),
        "fail_rate_rest": float(rest["fails"].sum() / rest["trades"].sum())
        if len(rest)
        else float("nan"),
    }
    x = np.arange(len(g) + 1) / len(g)
    cum_f = np.r_[0, np.cumsum(g["fails"].to_numpy())] / max(g["fails"].sum(), 1)
    cum_t = np.r_[0, np.cumsum(g["trades"].to_numpy())] / g["trades"].sum()
    pick = np.unique(np.round(np.linspace(0, len(g), 101)).astype(int))
    curve = pd.DataFrame(
        {
            "share_of_counterparties": x[pick],
            "share_of_fails": cum_f[pick],
            "share_of_trades": cum_t[pick],
        }
    )

    is_train = (lab["split"] == "train").to_numpy()
    known = np.unique(lab["cpty_id"].to_numpy()[is_train])
    rows = []
    for s in ("val_tune", "val_cal", "test"):
        if s == "test":
            ids, y = test["cpty_id"].to_numpy(), None
        else:
            m = (lab["split"] == s).to_numpy()
            ids, y = lab["cpty_id"].to_numpy()[m], lab["failed"].to_numpy()[m]
        cold = ~np.isin(ids, known)
        row: dict[str, Any] = {
            "split": s,
            "trades": len(ids),
            "cold_start_trades": int(cold.sum()),
            "cold_start_share": float(cold.mean()) if len(ids) else np.nan,
            "new_counterparties": len(np.unique(ids[cold])),
        }
        for name, mask in (("cold", cold), ("warm", ~cold)):
            if y is not None and mask.any():  # labels: validation only, never test
                kk, nn = int(y[mask].sum()), int(mask.sum())
                lo, hi = wilson_ci(kk, nn)
                row.update(
                    {f"fail_rate_{name}": kk / nn, f"{name}_lo": float(lo), f"{name}_hi": float(hi)}
                )
            else:
                row.update(
                    {f"fail_rate_{name}": np.nan, f"{name}_lo": np.nan, f"{name}_hi": np.nan}
                )
        rows.append(row)
    return {
        "per_cpty": per,
        "trades": trades,
        "concentration": conc,
        "curve": curve,
        "cold_start": pd.DataFrame(rows),
    }


def notional_table(lab: pd.DataFrame) -> pd.DataFrame:
    """Notional quantiles per asset class (descriptive only: notional is never a model input)."""
    grp = lab.groupby("asset_class", observed=True)["notional"]
    q = grp.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
    q.columns = ["p05", "p25", "median", "p75", "p95"]
    q["mean"] = grp.mean()
    q = q.round(0).astype("int64")  # whole currency units
    q.insert(0, "rows", grp.size())
    out = q.reset_index()
    out["asset_class"] = out["asset_class"].astype(str)
    return out


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _fig_daily(daily: pd.DataFrame, out) -> None:
    fig, axes = plots.new_figure(9, 5.2, nrows=2, sharex=True)
    for s in SPLITS:
        d = daily[daily["split"] == s]
        if d.empty:
            continue
        axes[0].plot(
            d["trade_date"], d["trades"], color=plots.SPLIT_COLORS[s], linewidth=1.0, label=s
        )
        if s in LABELLED:
            axes[1].plot(d["trade_date"], d["fails"], color=plots.SPLIT_COLORS[s], linewidth=1.0)
    axes[0].set_ylabel("Trades per day")
    axes[0].set_title("Trades per trade date (all splits; test shown without labels)", pad=22)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    axes[1].set_ylabel("Failed trades per day")
    axes[1].set_title("Failed trades per trade date (train and validation only)")
    axes[1].set_xlabel("Trade date")
    fig.tight_layout()
    save_figure(fig, "eda_daily_volume_fails", out)


def _fig_monthly(monthly: pd.DataFrame, overall: dict, out) -> None:
    fig, ax = plots.new_figure(8, 3.6)
    for s in LABELLED:
        d = monthly[monthly["split"] == s]
        if d.empty:
            continue
        v = 100 * d["fail_rate"].to_numpy()
        err = np.vstack(
            [v - 100 * d["fail_rate_lo"].to_numpy(), 100 * d["fail_rate_hi"].to_numpy() - v]
        )
        ax.errorbar(
            d["month_idx"],
            v,
            yerr=err,
            color=plots.SPLIT_COLORS[s],
            marker="o",
            markersize=4,
            linewidth=1.5,
            elinewidth=0.8,
            capsize=2,
            label=s,
        )
    plots.reference_line(
        ax,
        100 * overall["fail_rate"],
        f"train + validation: {100 * overall['fail_rate']:.2f}%",
        axis="y",
    )
    ax.set_xticks(sorted(monthly["month_idx"].unique()))
    ax.set_xlabel("Trade month (1 = 2024-01)")
    ax.set_ylabel("Fail rate (%)")
    ax.set_title("Fail rate per month with 95% Wilson CIs", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save_figure(fig, "eda_monthly_fail_rate", out)


def _panel_grid(n: int, ncols: int, width: float, row_height: float, **kw):
    nrows = math.ceil(n / ncols)
    fig, axes = plots.new_figure(
        width, row_height * nrows, nrows=nrows, ncols=ncols, squeeze=False, **kw
    )
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def _fig_categories(cat: pd.DataFrame, overall: dict, out) -> None:
    fig, axes = _panel_grid(len(CATEGORY_VIEWS), 2, 9, 2.6)
    for ax, f in zip(axes, CATEGORY_VIEWS, strict=True):
        d = cat[cat["feature"] == f]
        plots.hbar_ci(
            ax,
            list(d["level"]),
            100 * d["fail_rate"],
            100 * d["fail_rate_lo"],
            100 * d["fail_rate_hi"],
        )
        plots.add_headroom(ax, len(d))
        plots.reference_line(ax, 100 * overall["fail_rate"], "overall")
        ax.set_title(f)
        ax.set_xlabel("Fail rate (%)")
    fig.suptitle(
        "Fail rate by category (train + validation, 95% CIs)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
        color=plots.INK,
    )
    fig.tight_layout()
    save_figure(fig, "eda_fail_rate_by_category", out)


def _fig_reason_mix(cat: pd.DataFrame, classes: list[str], out) -> None:
    fig, axes = _panel_grid(len(CATEGORY_VIEWS), 2, 9, 2.6)
    for ax, f in zip(axes, CATEGORY_VIEWS, strict=True):
        d = cat[cat["feature"] == f]
        plots.stacked_hbars(
            ax, list(d["level"]), {c: d[f"share_{c}"] for c in classes}, plots.REASON_COLORS
        )
        ax.set_title(f)
        ax.set_xlabel("Share of failed trades")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(classes),
        frameon=False,
    )
    fig.suptitle(
        "Fail-reason mix by category (failed trades in train + validation)",
        x=0.01,
        y=1.07,
        ha="left",
        fontweight="bold",
        fontsize=10,
        color=plots.INK,
    )
    fig.tight_layout()
    save_figure(fig, "eda_reason_mix_by_category", out)


def _fig_flags_volatility(flags: pd.DataFrame, vol: pd.DataFrame, overall: dict, out) -> None:
    fig, axes = plots.new_figure(10, 3.6, ncols=2, gridspec_kw={"width_ratios": [1.2, 1]})
    series = {
        "flag = 0": 100 * flags["fail_rate_without"],
        "flag = 1": 100 * flags["fail_rate_with"],
    }
    errors = {
        "flag = 0": (100 * flags["without_lo"], 100 * flags["without_hi"]),
        "flag = 1": (100 * flags["with_lo"], 100 * flags["with_hi"]),
    }
    plots.grouped_hbars(
        axes[0],
        list(flags["feature"]),
        series,
        {"flag = 0": plots.PALETTE[0], "flag = 1": plots.PALETTE[1]},
        errors,
    )
    axes[0].set_xlabel("Fail rate (%)")
    axes[0].set_title("Calendar, cross-border and corporate-action flags", pad=22)
    labels = [f"{b}  {r}" for b, r in zip(vol["bucket"], vol["range"], strict=True)]
    plots.hbar_ci(
        axes[1],
        labels,
        100 * vol["fail_rate"],
        100 * vol["fail_rate_lo"],
        100 * vol["fail_rate_hi"],
    )
    plots.add_headroom(axes[1], len(vol))
    plots.reference_line(axes[1], 100 * overall["fail_rate"], "overall")
    axes[1].set_xlabel("Fail rate (%)")
    axes[1].set_title("Volatility quintiles (of train days)", pad=22)
    fig.tight_layout()
    save_figure(fig, "eda_flags_volatility", out)


def _fig_cycle(cycle: pd.DataFrame, by_ac: pd.DataFrame, out) -> None:
    fig, axes = plots.new_figure(10, 3.4, ncols=2, gridspec_kw={"width_ratios": [1, 1.2]})
    labels = [
        f"{c} ({100 * s:.1f}% of trades)"
        for c, s in zip(cycle["cycle"], cycle["share_of_trades"], strict=True)
    ]
    plots.hbar_ci(
        axes[0],
        labels,
        100 * cycle["fail_rate"],
        100 * cycle["fail_rate_lo"],
        100 * cycle["fail_rate_hi"],
    )
    axes[0].set_xlabel("Fail rate (%)")
    axes[0].set_title("By settlement cycle (business days)", pad=22)
    if not by_ac.empty:
        wide = by_ac.pivot(index="asset_class", columns="cycle")
        cyc = [c for c in ("T+1", "T+2") if c in wide["fail_rate"].columns]
        series = {c: 100 * wide["fail_rate"][c].to_numpy() for c in cyc}
        errors = {
            c: (100 * wide["fail_rate_lo"][c].to_numpy(), 100 * wide["fail_rate_hi"][c].to_numpy())
            for c in cyc
        }
        plots.grouped_hbars(
            axes[1],
            list(wide.index),
            series,
            {"T+1": plots.PALETTE[0], "T+2": plots.PALETTE[1]},
            errors,
        )
    axes[1].set_xlabel("Fail rate (%)")
    axes[1].set_title("T+1 vs T+2 within each asset class", pad=22)
    fig.tight_layout()
    save_figure(fig, "eda_settlement_cycle", out)


def _fig_numeric(hists: dict[str, dict], out) -> None:
    feats = list(hists)
    fig, axes = _panel_grid(len(feats), 4, 11, 2.3)
    for i, (ax, f) in enumerate(zip(axes, feats, strict=True)):
        h = hists[f]
        edges = h["edges"]
        for name in ("settled", "failed"):
            ax.stairs(h[name], edges, color=plots.OUTCOME_COLORS[name], linewidth=1.4, label=name)
        if h["log"]:
            ticks = _nice_ticks(float(np.expm1(edges[0])), float(np.expm1(edges[-1])))
            ax.set_xticks(np.log1p(ticks), [f"{t:g}" for t in ticks])
        elif h["discrete"]:
            centres = (edges[:-1] + edges[1:]) / 2
            step = max(1, math.ceil(len(centres) / 8))
            ax.set_xticks(centres[::step], [f"{c:g}" for c in centres[::step]])
        ax.set_title(f + ("  (log(1 + x) axis)" if h["log"] else ""), fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        if i % 4 == 0:
            ax.set_ylabel("Share of group")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False
    )
    fig.suptitle(
        "Numeric features by outcome (train + validation; 0.5-99.5 percentile range)",
        x=0.01,
        y=1.07,
        ha="left",
        fontweight="bold",
        fontsize=10,
        color=plots.INK,
    )
    fig.tight_layout()
    save_figure(fig, "eda_numeric_by_outcome", out)


def _fig_segments(seg: pd.DataFrame, out) -> None:
    rate = seg.pivot(index="asset_class", columns="cpty_type", values="fail_rate")
    fails = seg.pivot(index="asset_class", columns="cpty_type", values="fails")
    thin = seg.pivot(index="asset_class", columns="cpty_type", values="thin")
    fig, ax = plots.new_figure(8, 4.2)
    m = 100 * rate.to_numpy(dtype=float)
    plots.heatmap(
        ax,
        m,
        list(rate.index),
        list(rate.columns),
        vmin=0,
        annotate=False,
        rotate_x=0,
        cbar_label="Fail rate (%), train + validation",
    )
    hi = np.nanmax(m) if np.isfinite(m).any() else 1.0
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if np.isnan(m[i, j]):
                continue
            text = f"{m[i, j]:.2f}%\n{int(fails.iloc[i, j]):,} fails"
            if bool(thin.iloc[i, j]):
                text += "\nthin"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if m[i, j] > 0.6 * hi else plots.INK,
            )
    ax.set_title(
        "Segments asset_class x cpty_type: fail rate and fails "
        f"(thin = fewer than {MIN_VAL_CAL_FAILS} val_cal fails)",
        pad=10,
    )
    save_figure(fig, "eda_segments", out)


def _fig_counterparties(per: pd.Series, curve: pd.DataFrame, conc: dict, out) -> None:
    fig, axes = plots.new_figure(10, 3.6, ncols=2)
    counts = per.to_numpy(dtype=float)
    bins = np.logspace(np.log10(max(counts.min(), 1)), np.log10(counts.max() + 1), 30)
    axes[0].hist(counts, bins=bins, color=plots.PALETTE[0], edgecolor="white", linewidth=0.8)
    plots.plain_log_axis(axes[0], subs=(1.0, 2.0, 5.0), formatter=plots.compact_number)
    axes[0].grid(axis="x", visible=False)
    axes[0].set_xlabel("Trades per counterparty (all splits, log scale)")
    axes[0].set_ylabel("Counterparties")
    axes[0].set_title(f"Trades per counterparty ({len(per):,} counterparties)", pad=22)
    x = curve["share_of_counterparties"]
    axes[1].plot([0, 1], [0, 1], color=plots.AXIS, linewidth=0.9)
    axes[1].plot(
        x, curve["share_of_fails"], color=plots.OUTCOME_COLORS["failed"], label="share of fails"
    )
    axes[1].plot(
        x, curve["share_of_trades"], color=plots.OUTCOME_COLORS["settled"], label="share of trades"
    )
    plots.reference_line(axes[1], conc["top_share"], f"top {100 * conc['top_share']:.0f}%")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("Share of counterparties, ranked by number of fails")
    axes[1].set_ylabel("Cumulative share")
    axes[1].set_title("Fail concentration (train + validation)", pad=22)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    save_figure(fig, "eda_counterparties", out)


def _fig_notional(nt: pd.DataFrame, out) -> None:
    fig, ax = plots.new_figure(8, 3.2)
    stats_ = [
        {
            "label": r.asset_class,
            "med": r.median,
            "q1": r.p25,
            "q3": r.p75,
            "whislo": r.p05,
            "whishi": r.p95,
            "fliers": [],
        }
        for r in nt.itertuples()
    ]
    ax.bxp(
        stats_,
        orientation="horizontal",
        showfliers=False,
        patch_artist=True,
        widths=0.55,
        boxprops={"facecolor": plots.PALETTE[0], "edgecolor": plots.PALETTE[0]},
        medianprops={"color": "white", "linewidth": 1.6},
        whiskerprops={"color": plots.INK_2, "linewidth": 0.9},
        capprops={"color": plots.INK_2, "linewidth": 0.9},
    )
    plots.plain_log_axis(ax, subs=(1.0, 2.0, 5.0), formatter=plots.compact_number)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(
        "Notional (currency units, log scale); box = 25th-75th percentile, whiskers = 5th-95th"
    )
    ax.set_title("Notional by asset class (train + validation)")
    save_figure(fig, "eda_notional_by_asset_class", out)


# --------------------------------------------------------------------------------------
def run_eda(cfg: Config) -> dict[str, Any]:
    spec = FeatureSpec.from_config(cfg)
    classes = list(cfg["targets"]["reason_classes"])
    kinds = {c: "categorical" for c in spec.categorical}
    kinds.update({c: "binary" for c in spec.binary})
    kinds.update({c: "numeric" for c in spec.numeric})
    tables, figs = cfg.tables_dir, cfg.figures_dir
    B, seed = int(cfg["audit"]["effect_ci_B"]), cfg.seed

    lab, test = load_eda_data(cfg, spec)
    split_rows = {s: int((lab["split"] == s).sum()) for s in LABELLED} | {"test": len(test)}
    log.info("EDA on %s", split_rows)
    overall, reason_mix = overall_rate(lab, classes)

    daily = daily_table(lab, test)
    save_table(daily, "eda_daily", tables)
    monthly = monthly_table(lab, classes)
    save_table(monthly, "eda_monthly", tables)

    cat, reason_assoc = category_tables(lab, classes, B, seed)
    save_table(cat, "eda_by_category", tables)
    save_table(reason_assoc, "eda_reason_association", tables)

    flags = flag_table(lab)
    save_table(flags, "eda_by_flag", tables)
    vol, vol_edges = volatility_table(lab, classes)
    save_table(vol, "eda_by_volatility", tables)

    cycle, cycle_ac, t1_t2 = cycle_tables(lab, classes)
    save_table(cycle, "eda_by_settlement_cycle", tables)
    save_table(cycle_ac, "eda_cycle_by_asset_class", tables)

    log.info("Numeric distributions ...")
    num_summary, num_hist, hists = numeric_profiles(lab, list(spec.numeric))
    save_table(num_summary, "eda_numeric_summary", tables)
    save_table(num_hist, "eda_numeric_histograms", tables)

    miss, ids = missing_cardinality(lab, test, list(spec.features), kinds)
    save_table(miss, "eda_missing_cardinality", tables)
    save_table(ids, "eda_id_cardinality", tables)

    seg = segment_table(lab, classes)
    save_table(seg, "eda_segments", tables)

    cp = counterparty_tables(lab, test)
    save_table(cp["trades"], "eda_trades_per_counterparty", tables)
    save_table(cp["curve"], "eda_fail_concentration_curve", tables)
    save_table(cp["cold_start"], "eda_cold_start", tables)

    nt = notional_table(lab)
    save_table(nt, "eda_notional_by_asset_class", tables)

    realism = realism_template(
        overall, cat[cat["feature"] == "asset_class"], flags, vol, reason_mix
    )
    save_table(realism, "eda_realism_check", tables)

    log.info("Figures ...")
    _fig_daily(daily, figs)
    _fig_monthly(monthly, overall, figs)
    _fig_categories(cat, overall, figs)
    _fig_reason_mix(cat, classes, figs)
    _fig_flags_volatility(flags, vol, overall, figs)
    _fig_cycle(cycle, cycle_ac, figs)
    _fig_numeric(hists, figs)
    _fig_segments(seg, figs)
    _fig_counterparties(cp["per_cpty"], cp["curve"], cp["concentration"], figs)
    _fig_notional(nt, figs)

    summary = {
        "mode": cfg.mode,
        "rows": split_rows,
        "overall": overall,
        "reason_mix": reason_mix,
        "t1_vs_t2": t1_t2,
        "volatility_edges": [float(e) for e in vol_edges],
        "concentration": cp["concentration"],
        "thin_segments": seg.loc[seg["thin"], ["asset_class", "cpty_type"]].to_dict("records"),
        "numeric_scales": dict(zip(num_summary["feature"], num_summary["scale"], strict=True)),
        "constants": {
            "top_share": TOP_SHARE,
            "min_val_cal_fails": MIN_VAL_CAL_FAILS,
            "discrete_max_levels": DISCRETE_MAX_LEVELS,
            "skew_for_log": SKEW_FOR_LOG,
            "volatility_buckets": VOL_BUCKETS,
            "effect_ci_B": B,
        },
    }
    write_json(summary, cfg.outputs_dir / "eda" / "eda_summary.json")
    return summary
