"""Phase 8: segment routing on val_cal (``route``).

Segments are ``routing.segment_cols`` (asset_class x cpty_type) for trades of counterparties
seen in train, plus one ``cold_start`` segment for trades of counterparties not seen in train.
The flag is known at prediction time: it needs only the list of train counterparties, never a
label. ``cpty_id`` is used for this flag only and never reaches a model (rule 1).

Both models are calibrated first (the out-of-fold val_cal scores of Phases 6 and 7). A segment
goes to TabPFN if

- (a) it has fewer than N train fails, or
- (b) TabPFN's PR-AUC in the segment beats XGBoost's, with the paired day-blocked bootstrap
  ``routing.ci`` (90%) interval of the difference above zero, and the segment has at least
  ``routing.min_val_fails`` val_cal fails;

otherwise it goes to XGBoost. N is chosen on val_cal: the candidate with the highest routed
PR-AUC (ties: the smallest N, which sends the fewest trades to the API). The rule and N are
fitted on val_cal, so the routed val_cal metrics are in-sample (optimistic); the test set
(Phase 9) is the honest check.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from settlefail.config import Config
from settlefail.data.load import load_split
from settlefail.eda import plots
from settlefail.evaluation.bootstrap import day_weights, percentile_ci
from settlefail.evaluation.harness import (
    NO_SKILL,
    EvalSet,
    comparison_table,
    evaluate,
    metrics_table,
    threshold_table,
    topk_name,
)
from settlefail.evaluation.metrics import (
    THRESHOLD_RULES,
    RankCurve,
    ap_from_counts,
    choose_thresholds,
)
from settlefail.evaluation.stats import paired_bootstrap_p
from settlefail.models import phase6, phase7
from settlefail.utils.io import save_figure, save_table, write_json

log = logging.getLogger(__name__)

COLD = "cold_start"


def score_path(cfg: Config) -> Path:
    return cfg.scores_dir / "routed_val_cal.parquet"


def summary_path(cfg: Config) -> Path:
    return cfg.outputs_dir / "routing" / "routing_summary.json"


def segment_labels(df: pd.DataFrame, cols: list[str], seen: np.ndarray) -> np.ndarray:
    """Segment per trade: ``value x value`` of ``cols``, or ``cold_start`` for a counterparty
    that is not in ``seen`` (the train counterparties)."""
    label = df[cols[0]].astype(str)
    for c in cols[1:]:
        label = label + " x " + df[c].astype(str)
    cold = ~df["cpty_id"].isin(seen).to_numpy()
    return np.where(cold, COLD, label.to_numpy(dtype=object)).astype(str)


def pr_auc_boot(
    y: np.ndarray, s: np.ndarray, day: np.ndarray, W: np.ndarray
) -> tuple[float, np.ndarray]:
    """PR-AUC and its replicates under the day weights ``W`` (days of the whole val_cal)."""
    curve = RankCurve(y, s)
    point = ap_from_counts(*curve.counts())
    ds = day[curve.order]
    reps = np.array([ap_from_counts(*curve.counts_sorted(W[b, ds])) for b in range(W.shape[0])])
    return point, reps


def segment_table(
    seg: np.ndarray,
    es: EvalSet,
    scores: dict[str, np.ndarray],
    train_counts: pd.DataFrame,
    W: np.ndarray,
    ci: float,
) -> pd.DataFrame:
    """Per segment: train and val_cal sizes, PR-AUC per model, and the paired difference."""
    rows = []
    for s in sorted(set(seg)):
        m = seg == s
        y = es.y[m]
        row = {
            "segment": s,
            "train_rows": int(train_counts["train_rows"].get(s, 0)),
            "train_fails": int(train_counts["train_fails"].get(s, 0)),
            "val_rows": int(m.sum()),
            "val_fails": int(y.sum()),
        }
        if 0 < y.sum() < len(y):
            p_tab, r_tab = pr_auc_boot(y, scores["tabpfn"][m], es.day[m], W)
            p_xgb, r_xgb = pr_auc_boot(y, scores["xgb"][m], es.day[m], W)
            lo, hi = percentile_ci(r_tab - r_xgb, ci)
            row.update(
                pr_auc_xgb=p_xgb,
                pr_auc_tabpfn=p_tab,
                diff=p_tab - p_xgb,
                diff_lo=lo,
                diff_hi=hi,
                p=paired_bootstrap_p(r_tab - r_xgb),
            )
        rows.append(row)
    table = pd.DataFrame(rows)
    for col in ("pr_auc_xgb", "pr_auc_tabpfn", "diff", "diff_lo", "diff_hi", "p"):
        if col not in table:
            table[col] = np.nan
    return table


def choose_n(
    table: pd.DataFrame, beats: np.ndarray, pos: np.ndarray, es: EvalSet, scores: dict
) -> pd.DataFrame:
    """Routed val_cal PR-AUC for every N at which the routing changes."""
    fails = table["train_fails"].to_numpy()
    rows = []
    for n in sorted({0, *(int(f) + 1 for f in fails)}):
        to_tab = (fails < n) | beats
        use = to_tab[pos]
        p = np.where(use, scores["tabpfn"], scores["xgb"])
        rows.append(
            {
                "N": n,
                "segments_to_tabpfn": int(to_tab.sum()),
                "trades_to_tabpfn": int(use.sum()),
                "share_to_tabpfn": float(use.mean()),
                "pr_auc": ap_from_counts(*RankCurve(es.y, p).counts()),
            }
        )
    return pd.DataFrame(rows)


def run_routing(cfg: Config) -> dict:
    rcfg, ev = cfg["routing"], cfg["evaluation"]
    target, group = cfg["targets"]["binary"], ev["daily_group_col"]
    cols = list(rcfg["segment_cols"])
    seed, B = cfg.seed, int(ev["bootstrap_B"])
    tables, figures = cfg.tables_dir, cfg.figures_dir
    for path, command in (
        (phase6.calibrated_path(cfg), "calibrate"),
        (phase7.score_path(cfg, "val_cal"), "tabpfn-score"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `{command}` first")

    train = load_split(cfg, "train", columns=[*cols, "cpty_id", target])
    vc = load_split(cfg, "val_cal", columns=["trade_id", group, target, *cols, "cpty_id"])
    seen = np.unique(train["cpty_id"].to_numpy())
    seg_tr = segment_labels(train, cols, seen)  # never cold_start: every train cpty is seen
    seg = segment_labels(vc, cols, seen)
    train_counts = (
        pd.DataFrame({"segment": seg_tr, "failed": train[target].to_numpy()})
        .groupby("segment")["failed"]
        .agg(train_rows="size", train_fails="sum")
    )
    cal = pd.read_parquet(phase6.calibrated_path(cfg))
    tab = pd.read_parquet(phase7.score_path(cfg, "val_cal"))
    ids = vc["trade_id"].to_numpy()
    for frame, command in ((cal, "calibrate"), (tab, "tabpfn-score")):
        if not np.array_equal(frame["trade_id"].to_numpy(), ids):
            raise ValueError(f"Saved val_cal scores do not line up with val_cal: rerun {command}")
    scores = {
        "lr": cal["p_fail_lr"].to_numpy(dtype=np.float64),
        "xgb": cal["p_fail_xgb"].to_numpy(dtype=np.float64),
        "tabpfn": tab["p_fail_tabpfn"].to_numpy(dtype=np.float64),
    }
    es = EvalSet.from_frame(vc, group, target)
    W = day_weights(es.strata, B, seed)  # the same replicates as `evaluate` below
    ci_route, min_fails = float(rcfg["ci"]), int(rcfg["min_val_fails"])

    table = segment_table(seg, es, scores, train_counts, W, ci_route)
    beats = ((table["diff_lo"] > 0) & (table["val_fails"] >= min_fails)).to_numpy()
    pos = pd.Index(table["segment"]).get_indexer(seg)
    curve = choose_n(table, beats, pos, es, scores)
    N = int(curve.loc[curve["pr_auc"].idxmax(), "N"])  # first maximum = smallest N
    few = (table["train_fails"] < N).to_numpy()
    table["rule_a_few_train_fails"] = few
    table["rule_b_tabpfn_better"] = beats
    table["route"] = np.where(few | beats, "tabpfn", "xgb")
    to_tab = (table["route"] == "tabpfn").to_numpy()[pos]
    p_final = np.where(to_tab, scores["tabpfn"], scores["xgb"])
    model_used = np.where(to_tab, "tabpfn", "xgb")
    log.info(
        "Routing: N = %d; %d of %d segments (%d of %d val_cal trades) go to TabPFN",
        N,
        int((table["route"] == "tabpfn").sum()),
        len(table),
        int(to_tab.sum()),
        len(to_tab),
    )

    # ---- routed vs single models (calibrated scores, same replicates) ------------------
    topk = [float(k) for k in ev["topk"]]
    all_scores = {
        NO_SKILL: np.full(len(es.y), float(train[target].mean())),
        **scores,
        "routed": p_final,
    }
    thresholds = {m: choose_thresholds(es.y, s) for m, s in all_scores.items() if m != NO_SKILL}
    thresholds[NO_SKILL] = dict.fromkeys(THRESHOLD_RULES, float("inf"))  # never flags
    result = evaluate(
        all_scores,
        es,
        B=B,
        seed=seed,
        ci=float(ev["ci"]),
        topk=topk,
        n_bins=int(ev["ece_bins"]),
        thresholds=thresholds,
    )
    compare = [
        "pr_auc",
        "recall_at_p50",
        *[f"{topk_name(k)}_capture" for k in topk],
        *[f"{topk_name(k)}_precision" for k in topk],
        "brier",
    ]
    comps = comparison_table(
        result, [("routed", "xgb"), ("routed", "tabpfn"), ("routed", "lr")], compare, ev["alpha"]
    )
    comps["data"] = "equal data"

    save_table(table, "routing_table", tables)
    save_table(curve, "routing_n_selection", tables)
    save_table(metrics_table(result), "routing_val_cal_metrics", tables)
    save_table(threshold_table(result), "routing_val_cal_thresholds", tables)
    save_table(comps, "routing_val_cal_comparisons", tables)
    pd.DataFrame(
        {
            "trade_id": ids,
            "segment": seg,
            "cold_start": seg == COLD,
            "model_used": model_used,
            "p_fail_final": p_final,
        }
    ).to_parquet(score_path(cfg), index=False)
    write_json(
        {
            "segment_cols": cols,
            "cold_start": "counterparty not among the train counterparties below",
            "N": N,
            "ci": ci_route,
            "min_val_fails": min_fails,
            "routes": dict(zip(table["segment"], table["route"], strict=True)),
            "default": "xgb",  # a segment not seen on val_cal
            "train_counterparties": [int(c) for c in seen],
            "thresholds": thresholds["routed"],
            "source": "val_cal OOF calibrated scores (Phases 6 and 7)",
        },
        cfg.models_dir / "routing.json",
    )
    _fig_n_curve(curve, N, result, figures)
    _fig_segments(table, ci_route, figures)

    pr = {m: float(result.models[m].point["pr_auc"]) for m in all_scores}
    summary = {
        "mode": cfg.mode,
        "segment_cols": cols,
        "segments": len(table),
        "cold_start": {
            "val_rows": int((seg == COLD).sum()),
            "val_fails": int(es.y[seg == COLD].sum()),
            "counterparties": int(vc.loc[seg == COLD, "cpty_id"].nunique()),
        },
        "N": N,
        "ci": ci_route,
        "min_val_fails": min_fails,
        "segments_to_tabpfn": int((table["route"] == "tabpfn").sum()),
        "trades_to_tabpfn": int(to_tab.sum()),
        "share_to_tabpfn": float(to_tab.mean()),
        "rule_b_segments": [s for s, b in zip(table["segment"], beats, strict=True) if b],
        "pr_auc": pr,
        "bootstrap_B": B,
        "ci_report": float(ev["ci"]),
    }
    write_json(summary, summary_path(cfg))
    return summary


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def _fig_n_curve(curve: pd.DataFrame, N: int, result, out: Path) -> None:
    fig, ax = plots.new_figure(6.4, 3.6)
    ax.plot(
        curve["share_to_tabpfn"],
        curve["pr_auc"],
        color=plots.MODEL_COLORS["routed"],
        marker="o",
        markersize=5,
        linewidth=1.4,
        label="routed (one point per candidate N)",
    )
    # the largest N sends every segment to TabPFN, so the curve ends at TabPFN alone; it starts
    # at XGBoost alone only if no segment meets rule (b), so XGBoost alone gets its own marker
    v_xgb = float(result.models["xgb"].point["pr_auc"])
    ax.plot(
        [0.0],
        [v_xgb],
        linestyle="none",
        marker="s",
        markersize=6,
        color=plots.MODEL_COLORS["xgb"],
        markeredgecolor="white",
        markeredgewidth=1.5,
        zorder=3,
    )
    last = curve.iloc[-1]
    ends = (
        (0.0, v_xgb, "left", f"XGBoost alone\n{v_xgb:.4f}"),
        (last["share_to_tabpfn"], last["pr_auc"], "right", f"all to TabPFN\n{last['pr_auc']:.4f}"),
    )
    for x, y, ha, text in ends:
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(0, -9),
            textcoords="offset points",
            ha=ha,
            va="top",
            fontsize=7,
            color=plots.INK_2,
        )
    sel = curve[curve["N"] == N].iloc[0]
    ax.annotate(
        f"chosen N = {N:,}: {sel['pr_auc']:.4f}",
        xy=(sel["share_to_tabpfn"], sel["pr_auc"]),
        xytext=(0, 9),
        textcoords="offset points",
        ha="left" if sel["share_to_tabpfn"] < 0.5 else "right",
        va="bottom",
        fontsize=8,
        color=plots.INK,
    )
    ax.margins(x=0.04, y=0.22)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_xlabel("Share of val_cal trades routed to TabPFN")
    ax.set_ylabel("val_cal PR-AUC (calibrated scores)")
    ax.set_title("Routing threshold N: fewer than N train fails -> TabPFN (in-sample)", pad=10)
    save_figure(fig, "routing_n_curve", out)


def _fig_segments(table: pd.DataFrame, ci: float, out: Path) -> None:
    t = table.dropna(subset=["diff"]).sort_values("diff", ascending=False)
    if t.empty:
        return
    fig, ax = plots.new_figure(7.0, 0.3 * len(t) + 1.8)
    y = np.arange(len(t))
    colors = [plots.MODEL_COLORS[r] for r in t["route"]]
    ax.barh(y, t["diff"], height=0.6, color=colors, edgecolor="white", linewidth=1)
    err = np.vstack([t["diff"] - t["diff_lo"], t["diff_hi"] - t["diff"]])
    ax.errorbar(
        t["diff"], y, xerr=np.clip(err, 0, None), fmt="none", ecolor=plots.INK, elinewidth=0.8
    )
    ax.axvline(0, color=plots.INK_2, linewidth=0.9)
    labels = [f"{s} ({f:,} val fails)" for s, f in zip(t["segment"], t["val_fails"], strict=True)]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    handles = [
        Patch(facecolor=plots.MODEL_COLORS[m], label=f"routed to {plots.MODEL_LABELS[m]}")
        for m in ("tabpfn", "xgb")
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.set_xlabel(f"PR-AUC difference, TabPFN - XGBoost, with {100 * ci:.0f}% CI (calibrated)")
    ax.set_title("Per-segment PR-AUC difference on val_cal", pad=24)
    save_figure(fig, "routing_segments", out)
