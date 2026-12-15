"""Phase 2: data audit. Computes and saves every table, figure and summary used by
``reports/01_data_audit.md`` (the report itself is rendered from these artifacts)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from settlefail.audit.drift import drift_table, psi_by_month
from settlefail.audit.leakage import lag_profile, point_in_time_check, single_feature_screen
from settlefail.audit.missingness import missing_vs_failure, near_constant, null_rates_by_split
from settlefail.audit.multicollinearity import spearman_matrix, vif_table
from settlefail.audit.stats_tests import (
    bh_fdr,
    chi2_cramers_v,
    mann_whitney_rank_biserial,
    wilson_ci,
)
from settlefail.config import Config
from settlefail.data.load import SPLITS, load_split, split_path
from settlefail.eda import plots
from settlefail.features.preprocess import FeatureSpec
from settlefail.utils.io import save_figure, save_table, write_json

log = logging.getLogger(__name__)


def magnitude(value: float) -> str:
    """Conventional labels for |r| or V: <0.1 negligible, <0.3 small, <0.5 medium, else large."""
    v = abs(value)
    return "negligible" if v < 0.1 else "small" if v < 0.3 else "medium" if v < 0.5 else "large"


def feature_kinds(spec: FeatureSpec) -> dict[str, str]:
    kinds = {c: "categorical" for c in spec.categorical}
    kinds.update({c: "binary" for c in spec.binary})
    kinds.update({c: "numeric" for c in spec.numeric})
    return kinds


def _load(cfg: Config, spec: FeatureSpec) -> dict[str, pd.DataFrame]:
    feats = list(spec.features)
    base = [*feats, "month_idx", "trade_date"]
    labelled = [*base, "failed", "fail_reason"]
    out = {
        "train": load_split(cfg, "train", columns=[*labelled, "settle_date", "cpty_id", "sec_id"]),
        "val_tune": load_split(cfg, "val_tune", columns=labelled),
        "val_cal": load_split(cfg, "val_cal", columns=labelled),
        "test": load_split(cfg, "test", columns=base, labels=False),
    }
    return out


def split_integrity(
    cfg: Config, splits: dict[str, pd.DataFrame], B: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fail rate and reason mix across all four splits (decisions.md D-018 on test labels)."""
    classes = cfg["targets"]["reason_classes"]
    labels = {s: splits[s][["failed", "fail_reason"]] for s in ("train", "val_tune", "val_cal")}
    labels["test"] = load_split(cfg, "test", columns=["failed", "fail_reason"])  # descriptive only
    rates = []
    for s in SPLITS:
        y = labels[s]["failed"].to_numpy()
        lo, hi = wilson_ci(y.sum(), len(y))
        mix = labels[s].loc[y == 1, "fail_reason"].value_counts(normalize=True)
        rates.append(
            {
                "split": s,
                "rows": len(y),
                "fails": int(y.sum()),
                "fail_rate": y.mean(),
                "fail_rate_lo": float(lo),
                "fail_rate_hi": float(hi),
                **{f"share_{c}": float(mix.get(c, 0.0)) for c in classes},
            }
        )
    fail_table = np.array([[r["fails"], r["rows"] - r["fails"]] for r in rates])
    reason_table = np.array(
        [[(labels[s]["fail_reason"] == c).sum() for c in classes] for s in SPLITS]
    )
    tests = []
    for name, table in (
        ("fail rate across splits", fail_table),
        ("reason mix across splits (failed trades)", reason_table),
    ):
        res = chi2_cramers_v(table, B=B, seed=cfg.seed)
        tests.append({"test": name, **res, "magnitude": magnitude(res["cramers_v"])})
    return pd.DataFrame(rates), pd.DataFrame(tests)


def association(
    train: pd.DataFrame, kinds: dict[str, str], B: int, seed: int, alpha: float
) -> pd.DataFrame:
    """Each feature vs failure on train: Mann-Whitney + rank-biserial, or chi-square + V."""
    y = train["failed"].to_numpy()
    rows = []
    for f, kind in kinds.items():
        if kind == "numeric":
            v = train[f].to_numpy(dtype=np.float64, na_value=np.nan)
            r = mann_whitney_rank_biserial(v[y == 1], v[y == 0])
            rows.append(
                {
                    "feature": f,
                    "kind": kind,
                    "test": "Mann-Whitney U",
                    "statistic": r["U"],
                    "p": r["p"],
                    "effect": "rank-biserial r",
                    "effect_size": r["rank_biserial"],
                    "effect_lo": r["rb_lo"],
                    "effect_hi": r["rb_hi"],
                }
            )
        else:
            table = pd.crosstab(train[f].astype(object), y).to_numpy()
            r = chi2_cramers_v(table, B=B, seed=seed)
            rows.append(
                {
                    "feature": f,
                    "kind": kind,
                    "test": "chi-square",
                    "statistic": r["chi2"],
                    "p": r["p"],
                    "effect": "Cramér's V",
                    "effect_size": r["cramers_v"],
                    "effect_lo": r["v_lo"],
                    "effect_hi": r["v_hi"],
                }
            )
    out = pd.DataFrame(rows)
    out["p_bh"], out["significant_bh"] = bh_fdr(out["p"].to_numpy(), alpha)
    out["magnitude"] = out["effect_size"].map(magnitude)
    return out


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _fig_drift(drift: pd.DataFrame, flag: float, out) -> None:
    """Dot plot on a log axis (PSI spans several orders of magnitude; bars would mislead)."""
    piv = drift.pivot(index="feature", columns="split", values="psi")
    piv = piv.loc[piv.max(axis=1).sort_values(ascending=False).index]
    fig, ax = plots.new_figure(7, 6.5)
    y = np.arange(len(piv))
    for name, off in (("val_tune", -0.22), ("val_cal", 0.0), ("test", 0.22)):
        ax.scatter(
            np.clip(piv[name].to_numpy(), 1e-4, None),
            y + off,
            s=26,
            color=plots.SPLIT_COLORS[name],
            label=name,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
    plots.plain_log_axis(ax)
    ax.set_yticks(y, list(piv.index))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    plots.reference_line(ax, flag, f"flag at PSI {flag}")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_xlabel("PSI against the train distribution (log scale; values floored at 0.0001)")
    ax.set_title("Feature drift: PSI of each later split against train", pad=24)
    save_figure(fig, "audit_drift_psi", out)


def _fig_psi_month(psi_m: pd.DataFrame, cfg: Config, flag: float, out) -> None:
    order = psi_m.max(axis=1).sort_values(ascending=False).index
    m = psi_m.loc[order]
    fig, ax = plots.new_figure(9, 6)
    plots.heatmap(
        ax,
        m.to_numpy(),
        list(m.index),
        [str(c) for c in m.columns],
        vmin=0,
        vmax=max(2.5 * flag, 0.5),
        annotate=False,
        annotate_min=flag,
        fmt="{:.1f}",
        rotate_x=0,
        cbar_label="PSI vs train (colour capped; labelled cells > flag)",
    )
    s = cfg["split"]
    for boundary in (s["train_months"][1], s["val_tune_months"][1], s["val_cal_months"][1]):
        ax.axvline(boundary - 0.5, color="white", linewidth=2)
    for name, (lo, hi) in (
        ("train", s["train_months"]),
        ("val_tune", s["val_tune_months"]),
        ("val_cal", s["val_cal_months"]),
        ("test", s["test_months"]),
    ):
        ax.annotate(
            name,
            xy=((lo + hi) / 2 - 1, -0.7),
            ha="center",
            va="bottom",
            fontsize=7,
            color=plots.INK_2,
            annotation_clip=False,
        )
    ax.set_xlabel("Trade month (1 = 2024-01)")
    ax.set_title("PSI per month against the pooled train distribution", pad=16)
    save_figure(fig, "audit_psi_by_month", out)


def _fig_effects(assoc: pd.DataFrame, out) -> None:
    num = assoc[assoc["kind"] == "numeric"].sort_values("effect_size", key=abs, ascending=False)
    cat = assoc[assoc["kind"] != "numeric"].sort_values("effect_size", ascending=False)
    fig, axes = plots.new_figure(10, 5, ncols=2, gridspec_kw={"width_ratios": [1.3, 1]})
    plots.hbar_ci(
        axes[0], list(num["feature"]), num["effect_size"], num["effect_lo"], num["effect_hi"]
    )
    axes[0].axvline(0, color=plots.AXIS, linewidth=0.8)
    axes[0].set_xlabel("rank-biserial r (failed vs settled; > 0 = higher when failed)")
    axes[0].set_title("Numeric features")
    plots.hbar_ci(
        axes[1], list(cat["feature"]), cat["effect_size"], cat["effect_lo"], cat["effect_hi"]
    )
    axes[1].set_xlabel("Cramér's V with failure")
    axes[1].set_title("Categorical and binary features")
    fig.suptitle(
        "Association of each feature with failure (train, 95% CIs)",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
        color=plots.INK,
    )
    fig.tight_layout()
    save_figure(fig, "audit_effect_sizes", out)


def _fig_auc(screen: pd.DataFrame, flag: float, out) -> None:
    fig, ax = plots.new_figure(7, 5.5)
    plots.hbar_ci(
        ax,
        list(screen["feature"]),
        screen["roc_auc"],
        screen["roc_lo"],
        screen["roc_hi"],
        highlight=list(screen["flag"]),
    )
    plots.reference_line(ax, flag, f"leakage flag at {flag}")
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("ROC-AUC of the feature on its own (direction-corrected)")
    ax.set_title("Leakage screen: single-feature ROC-AUC (train, DeLong 95% CIs)", pad=14)
    save_figure(fig, "audit_single_feature_auc", out)


def _fig_pit(pit: pd.DataFrame, out) -> None:
    sm = pit[pit["variant"].str.startswith("smoothed")]
    fig, ax = plots.new_figure(7, 2.6)
    plots.grouped_hbars(
        ax,
        list(sm["feature"]),
        {"past-only": sm["rho_past_only"].to_numpy(), "leaky": sm["rho_leaky"].to_numpy()},
        {"past-only": plots.PALETTE[0], "leaky": plots.PALETTE[1]},
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Spearman correlation with the provided feature")
    ax.set_title("Point-in-time check: provided feature vs recomputed versions", pad=24)
    save_figure(fig, "audit_pit_check", out)


def _fig_lag(lag: pd.DataFrame, window: int, out) -> None:
    """Small multiples: one panel per rolling feature (their correlation levels differ)."""
    feats = list(dict.fromkeys(lag["feature"]))
    fig, axes = plots.new_figure(9, 3.2, ncols=len(feats), squeeze=False)
    for ax, feat in zip(axes[0], feats, strict=True):
        g = lag[lag["feature"] == feat]
        ax.plot(g["offset_days"], g["rho"], marker="o", color=plots.PALETTE[0], markersize=5)
        pk = g.loc[g["rho"].idxmax()]
        # Upper-left corner: clear of the curve (which rises towards the peak) and of the
        # reference-line label on the right.
        ax.text(
            0.02,
            0.97,
            f"peak: window ends t{int(pk['offset_days']):+d}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            color=plots.INK,
        )
        plots.reference_line(ax, -0.5, "outcomes known at t | not yet known")
        ax.set_title(feat)
        ax.set_xlabel(f"End of the {window}-day settlement window, days relative to t")
        ax.set_ylabel("Spearman rho with provided feature")
    fig.tight_layout()
    save_figure(fig, "audit_pit_lag_profile", out)


def _fig_spearman(corr: pd.DataFrame, out) -> None:
    fig, ax = plots.new_figure(8, 7)
    plots.heatmap(
        ax,
        corr.to_numpy(),
        list(corr.index),
        list(corr.columns),
        cmap=plots.DIV_CMAP,
        vmin=-1,
        vmax=1,
        fmt="{:.2f}",
        cbar_label="Spearman rho",
    )
    ax.set_title("Spearman correlations between numeric and binary features (train)")
    save_figure(fig, "audit_spearman", out)


def _fig_vif(vif: pd.DataFrame, flag: float, out) -> None:
    fig, ax = plots.new_figure(7, 7)
    plots.hbar_ci(ax, list(vif["column"]), vif["vif"], highlight=list(vif["flag"]), height=0.7)
    plots.reference_line(ax, flag, f"flag at VIF {flag:g}")
    plots.plain_log_axis(ax, subs=(1.0, 2.0, 5.0))
    ax.set_xlabel("Variance inflation factor (log scale)")
    ax.set_title("VIF of the logistic-regression design columns (train sample)", pad=14)
    save_figure(fig, "audit_vif", out)


def _fig_missing(nulls: pd.DataFrame, out) -> None:
    d = nulls[nulls[list(SPLITS)].max(axis=1) > 0]
    if d.empty:
        return
    fig, ax = plots.new_figure(7, 3.2)
    plots.grouped_hbars(
        ax, list(d["feature"]), {s: (100 * d[s]).to_numpy() for s in SPLITS}, plots.SPLIT_COLORS
    )
    ax.set_xlabel("Null rate (%)")
    ax.set_title("Null rate per feature and split", pad=24)
    save_figure(fig, "audit_missingness", out)


# --------------------------------------------------------------------------------------
def run_audit(cfg: Config) -> dict[str, Any]:
    a = cfg["audit"]
    spec = FeatureSpec.from_config(cfg)
    kinds = feature_kinds(spec)
    B, seed, alpha = int(a["effect_ci_B"]), cfg.seed, float(cfg["evaluation"]["alpha"])
    tables, figs = cfg.tables_dir, cfg.figures_dir
    splits = _load(cfg, spec)
    train = splits["train"]
    log.info("Audit on %s", {k: len(v) for k, v in splits.items()})

    rates, integrity = split_integrity(cfg, splits, B)
    save_table(rates, "audit_split_rates", tables)
    save_table(integrity, "audit_split_integrity", tables)

    log.info("Drift ...")
    drift = drift_table(
        train,
        {s: splits[s] for s in ("val_tune", "val_cal", "test")},
        kinds,
        bins=int(a["psi_bins"]),
        B=B,
        seed=seed,
        alpha=alpha,
    )
    drift["flag"] = drift["psi"] > float(a["psi_flag"])
    save_table(drift, "audit_drift", tables)
    all_rows = pd.concat(
        [df[[*spec.features, "month_idx"]] for df in splits.values()], ignore_index=True
    )
    psi_m = psi_by_month(train, all_rows, kinds, bins=int(a["psi_bins"]))
    save_table(psi_m.reset_index(), "audit_psi_by_month", tables)

    log.info("Association ...")
    assoc = association(train, kinds, B, seed, alpha)
    save_table(assoc, "audit_association", tables)

    log.info("Leakage screen and point-in-time check ...")
    screen = single_feature_screen(
        train, kinds, train["failed"].to_numpy(), flag_at=float(a["leakage_auc_flag"])
    )
    save_table(screen, "audit_leakage_screen", tables)
    pit_checks = {"cpty_fail_rate_30d": "cpty_id", "security_fail_rate_30d": "sec_id"}
    window, prior = int(a["pit_window_days"]), float(a.get("pit_prior_weight", 20))
    pit = point_in_time_check(train, pit_checks, window=window, prior_weight=prior)
    save_table(pit, "audit_pit_check", tables)
    lag = lag_profile(train, pit_checks, window=window, prior_weight=prior)
    save_table(lag, "audit_pit_lag_profile", tables)
    lag_peaks = {
        f: int(g.loc[g["rho"].idxmax(), "offset_days"])
        for f, g in lag.groupby("feature", sort=False)
    }

    log.info("Multicollinearity ...")
    corr_cols = [*spec.numeric, *spec.binary]
    corr = spearman_matrix(train, corr_cols)
    save_table(corr.reset_index().rename(columns={"index": "feature"}), "audit_spearman", tables)
    sample = train.sample(n=min(int(a["vif_sample_rows"]), len(train)), random_state=seed)
    vif = vif_table(
        sample,
        list(spec.numeric),
        list(spec.binary),
        list(spec.categorical),
        flag_at=float(a["vif_flag"]),
    )
    save_table(vif, "audit_vif", tables)

    log.info("Missingness and near-constant features ...")
    nulls = null_rates_by_split(splits, list(spec.features))
    save_table(nulls, "audit_missing_by_split", tables)
    miss = missing_vs_failure(train, list(spec.features))
    save_table(miss, "audit_missing_vs_fail", tables)
    const = near_constant(train, kinds)
    save_table(const, "audit_near_constant", tables)

    _fig_drift(drift, float(a["psi_flag"]), figs)
    _fig_psi_month(psi_m, cfg, float(a["psi_flag"]), figs)
    _fig_effects(assoc, figs)
    _fig_auc(screen, float(a["leakage_auc_flag"]), figs)
    _fig_pit(pit, figs)
    _fig_lag(lag, window, figs)
    _fig_spearman(corr, figs)
    _fig_vif(vif, float(a["vif_flag"]), figs)
    _fig_missing(nulls, figs)

    strong_pairs = [
        (corr.index[i], corr.columns[j], float(corr.iloc[i, j]))
        for i in range(len(corr))
        for j in range(i + 1, len(corr))
        if abs(corr.iloc[i, j]) >= 0.7
    ]
    summary = {
        "mode": cfg.mode,
        "rows": {k: len(v) for k, v in splits.items()},
        "thresholds": {
            "psi": a["psi_flag"],
            "leakage_auc": a["leakage_auc_flag"],
            "vif": a["vif_flag"],
            "pit_window_days": a["pit_window_days"],
            "pit_prior_weight": a.get("pit_prior_weight", 20),
            "effect_ci_B": B,
            "vif_sample_rows": len(sample),
        },
        "drift_flags": drift.loc[drift["flag"], ["feature", "split", "psi"]].to_dict("records"),
        "leakage_flags": screen.loc[screen["flag"], "feature"].tolist(),
        "pit_flags": pit.loc[pit["flag"], ["feature", "variant"]].to_dict("records"),
        "pit_lag_peaks": lag_peaks,
        "vif_flags": vif.loc[vif["flag"], ["column", "vif"]].to_dict("records"),
        "near_constant_flags": const.loc[const["flag"], "feature"].tolist(),
        "day_level_features": const.loc[const["constant_within_day"], "feature"].tolist(),
        "features_with_nulls": miss["feature"].tolist() if len(miss) else [],
        "strong_spearman_pairs": strong_pairs,
        "split_paths": {s: split_path(cfg, s).name for s in SPLITS},
    }
    write_json(summary, cfg.outputs_dir / "audit" / "audit_summary.json")
    return summary
