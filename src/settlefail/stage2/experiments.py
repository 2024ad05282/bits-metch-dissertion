"""Phase M5: the preliminary analyses on ``s2_tune`` (reads s2_tune labels; evaluation only).

Every result here is PRELIMINARY (s2_tune, default parameters): one month has few days, so the
tests have little power; effect sizes come with day-bootstrap 95% CIs and every p-value is
indicative. Nothing is tuned.

- calibration check: mean ``p_fail_final`` vs the observed fail rate, overall and per asset class;
- ablation preview: engine variants A1-A6 against the full engine at every budget;
- confidence check: reason accuracy per confidence level (Wilson CIs) and a Cochran-Armitage
  trend test;
- rule-model agreement: reason accuracy per rule-support group, agree vs conflict, and the
  conflict trades in detail;
- escalation check: reason accuracy of trades escalated by decision rules 3-4 vs rule 6;
- exact vs greedy: ``scipy.optimize.milp`` against the greedy fill per day and budget, with the
  Proposition 3 check;
- engine behaviour: decisions and reason codes, the tier-1 load per day, and five worked trades.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from settlefail.evaluation.bootstrap import percentile_ci
from settlefail.stage2 import capacity, cost, engine, io, metrics, simulate
from settlefail.stage2.config import ACTING, NO_ACTION, s2
from settlefail.stage2.decision import (
    ACT_BEST_VALUE,
    ESC_LOW_CONFIDENCE,
    ESC_UNEXPLAINED_RISK,
    VARIANTS,
)

LEVELS = ("low", "medium", "high")


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------
def cochran_armitage(successes, totals, scores=None) -> dict:
    """Cochran-Armitage test for a trend in proportions across ordered groups (two-sided).

    T = Σ s_i (x_i − n_i p̄), Var(T) = p̄(1 − p̄) [Σ n_i s_i² − (Σ n_i s_i)² / N], Z = T / √Var.
    Default scores 0, 1, ..., k − 1."""
    x = np.asarray(successes, dtype=np.float64)
    n = np.asarray(totals, dtype=np.float64)
    s = np.arange(len(x), dtype=np.float64) if scores is None else np.asarray(scores, float)
    keep = n > 0
    x, n, s = x[keep], n[keep], s[keep]
    N, X = n.sum(), x.sum()
    p = X / N if N > 0 else np.nan
    t = float((s * (x - n * p)).sum())
    var = float(p * (1 - p) * ((n * s**2).sum() - (n * s).sum() ** 2 / N)) if N > 0 else np.nan
    if not var > 0:
        return {"z": np.nan, "p": np.nan, "groups": int(keep.sum())}
    z = t / np.sqrt(var)
    return {"z": float(z), "p": float(2 * stats.norm.sf(abs(z))), "groups": int(keep.sum())}


def two_by_two(a_hit: int, a_n: int, b_hit: int, b_n: int) -> dict:
    """Chi-square test of two proportions, or Fisher's exact test when an expected count is
    below 5 (pre-registered)."""
    table = np.array([[a_hit, a_n - a_hit], [b_hit, b_n - b_hit]], dtype=np.float64)
    if a_n == 0 or b_n == 0:
        return {"test": "n/a", "statistic": np.nan, "p": np.nan}
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    if (expected < 5).any():
        res = stats.fisher_exact(table.astype(int))
        return {"test": "Fisher exact", "statistic": float(res.statistic), "p": float(res.pvalue)}
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    return {"test": "chi-square", "statistic": float(chi2), "p": float(p)}


def accuracy_rows(group: pd.Series, hit: np.ndarray, order) -> pd.DataFrame:
    rows = []
    for g in order:
        m = (group == g).to_numpy()
        k, n = int(hit[m].sum()), int(m.sum())
        lo, hi = metrics.wilson(k, n)
        rows.append({"group": g, "failed_trades": n, "r1_correct": k,
                     "accuracy": k / n if n else np.nan, "lo": lo, "hi": hi})  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------------------
def calibration_check(dec: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    failed = labels["failed"].to_numpy() == 1
    for name, m in [("all", np.ones(len(dec), bool))] + [
        (a, (dec["asset_class"] == a).to_numpy()) for a in sorted(dec["asset_class"].unique())
    ]:
        k, n = int(failed[m].sum()), int(m.sum())
        lo, hi = metrics.wilson(k, n)
        mean_p = float(dec.loc[m, "p_fail"].mean())
        rows.append({"group": name, "trades": n, "mean_p_fail": mean_p, "observed_fail_rate":
                     k / n, "observed_lo": lo, "observed_hi": hi,
                     "ratio_predicted_to_observed": mean_p / (k / n) if k else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def confidence_check(dec: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    failed = labels["failed"].to_numpy() == 1
    hit = (dec["r1"].to_numpy() == labels["fail_reason"].astype(object).to_numpy())[failed]
    tab = accuracy_rows(dec.loc[failed, "confidence"], hit, LEVELS)
    trend = cochran_armitage(tab["r1_correct"], tab["failed_trades"])
    return tab, trend


def rule_agreement(dec: pd.DataFrame, labels: pd.DataFrame, kept_causes: dict) -> dict:
    failed = labels["failed"].to_numpy() == 1
    truth = labels["fail_reason"].astype(object).to_numpy()
    hit = (dec["r1"].to_numpy() == truth)[failed]
    tab = accuracy_rows(dec.loc[failed, "rule_support"], hit, ("agree", "conflict", "none"))
    a, c = tab.set_index("group").loc["agree"], tab.set_index("group").loc["conflict"]
    test = two_by_two(int(a["r1_correct"]), int(a["failed_trades"]),
                      int(c["r1_correct"]), int(c["failed_trades"]))  # fmt: skip
    conflict = (dec["rule_support"] == "conflict").to_numpy()
    fc = conflict & failed
    fired = dec["rules_fired"].fillna("").to_numpy()
    rule_match = np.array(
        [
            t in {kept_causes[r] for r in f.split(";") if r}
            for f, t in zip(fired, truth, strict=True)
        ]
    )
    multi = np.array([len({kept_causes[r] for r in f.split(";") if r}) > 1 for f in fired])
    escalated = (dec["action"] == "escalate").to_numpy()
    n_fc = int(fc.sum())
    k_model = int((dec["r1"].to_numpy() == truth)[fc].sum())
    k_rule = int(rule_match[fc].sum())
    detail = {
        "conflict_trades": int(conflict.sum()),
        "conflict_escalated": int((conflict & escalated).sum()),
        "conflict_escalated_share": float((conflict & escalated).sum() / conflict.sum())
        if conflict.sum()
        else np.nan,
        "failed_conflict_trades": n_fc,
        "failed_conflict_escalated": int((fc & escalated).sum()),
        "true_is_model_top": k_model,
        "true_is_model_top_share": k_model / n_fc if n_fc else np.nan,
        "true_is_model_top_ci": metrics.wilson(k_model, n_fc),
        "true_is_rule_cause": k_rule,
        "true_is_rule_cause_share": k_rule / n_fc if n_fc else np.nan,
        "true_is_rule_cause_ci": metrics.wilson(k_rule, n_fc),
        "failed_conflict_multi_cause": int((fc & multi).sum()),
    }
    return {"table": tab, "test": test, "detail": detail}


def escalation_check(dec: pd.DataFrame, labels: pd.DataFrame) -> dict:
    failed = labels["failed"].to_numpy() == 1
    truth = labels["fail_reason"].astype(object).to_numpy()
    hit = dec["r1"].to_numpy() == truth
    code = dec["reason_code"].to_numpy()
    esc = np.isin(code, (ESC_LOW_CONFIDENCE, ESC_UNEXPLAINED_RISK)) & failed
    r6 = (code == ACT_BEST_VALUE) & failed
    rows = []
    for name, m in (("escalated by rules 3-4", esc), ("decided by rule 6", r6)):
        k, n = int(hit[m].sum()), int(m.sum())
        lo, hi = metrics.wilson(k, n)
        rows.append({"group": name, "failed_trades": n, "r1_correct": k,
                     "accuracy": k / n if n else np.nan, "lo": lo, "hi": hi})  # fmt: skip
    tab = pd.DataFrame(rows)
    test = two_by_two(rows[0]["r1_correct"], rows[0]["failed_trades"],
                      rows[1]["r1_correct"], rows[1]["failed_trades"])  # fmt: skip
    return {"table": tab, "test": test}


def exact_vs_greedy(dec: pd.DataFrame, df: pd.DataFrame, cfg) -> pd.DataFrame:
    budgets, ref_hours = capacity.params_from_config(cfg)
    day, uniq = io.day_index(df, io.day_col(cfg))
    n_day = np.bincount(day, minlength=len(uniq))
    out = []
    for b in budgets:
        t = capacity.exact_vs_greedy(dec, day, n_day, b, ref_hours, dec["trade_id"].to_numpy(),
                                     dec["ep"].to_numpy())  # fmt: skip
        t.insert(1, "date", uniq[t["day"].to_numpy()])
        out.append(t)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------------------
# ablation preview
# --------------------------------------------------------------------------------------
def ablation_daily(df: pd.DataFrame, labels: pd.DataFrame, ctx, cfg) -> pd.DataFrame:
    """Daily simulated outcomes of the full engine and A1-A6 (hours budgets)."""
    truth = simulate.build_truth(df, labels, cfg)
    rows = []
    for v in VARIANTS:
        dec, _days = engine.run_engine(df, ctx, v)
        for b in ctx.budgets:
            d = simulate.simulate(truth, dec["action"].to_numpy(),
                                  dec[f"selected_{capacity.budget_key(b)}"].to_numpy())  # fmt: skip
            d.insert(0, "variant", v)
            d.insert(1, "budget", b)
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def ablation_preview(daily: pd.DataFrame, B: int, seed: int) -> pd.DataFrame:
    """Each variant minus the full engine: mean daily difference (net saving, penalty avoided,
    fails prevented) and the difference in hours per prevented fail, with day-bootstrap CIs."""
    W, _ = metrics.boot_weights(daily, B, seed)
    wsum = W.sum(1)
    rows = []
    for b in sorted(daily["budget"].unique()):
        sub = daily[daily["budget"] == b]

        def col(v, c, sub=sub):
            return sub[sub["variant"] == v].sort_values("day")[c].to_numpy(dtype=float)

        for v in [x for x in VARIANTS if x != "full"]:
            row = {"variant": v, "budget": b}
            for c in ("net_saving", "penalty_avoided", "fails_prevented"):
                d = col(v, c) - col("full", c)
                row[f"{c}_diff"] = float(d.mean())
                row[f"{c}_lo"], row[f"{c}_hi"] = percentile_ci((W @ d) / wsum)
                row[f"{c}_full"] = float(col("full", c).mean())
            hv, fv = col(v, "hours_used"), col(v, "fails_prevented")
            hf, ff = col("full", "hours_used"), col("full", "fails_prevented")
            with np.errstate(divide="ignore", invalid="ignore"):
                reps = (W @ hv) / (W @ fv) - (W @ hf) / (W @ ff)
            row["hours_per_prevented_diff"] = float(hv.sum() / fv.sum() - hf.sum() / ff.sum())
            row["hours_per_prevented_lo"], row["hours_per_prevented_hi"] = percentile_ci(reps)
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# engine behaviour (label-free)
# --------------------------------------------------------------------------------------
def tier1_load(days: pd.DataFrame) -> pd.DataFrame:
    out = days[["date", "budget", "n_day", "capacity_h", "tier1_queued", "tier1_hours",
                "tier1_selected"]].copy()  # fmt: skip
    out["tier1_share_of_capacity"] = out["tier1_hours"] / out["capacity_h"]
    return out


def pick_worked_trades(dec: pd.DataFrame) -> pd.DataFrame:
    """One trade per action: the one whose NB is closest to that action's median NB (no_action:
    the best NB over the four actions); ties by trade id."""
    nb_cols = [f"nb_{a}" for a in ACTING]
    rows = []
    for a in (*ACTING, NO_ACTION):
        sub = dec[dec["action"] == a]
        if sub.empty:
            rows.append({"action": a, "trade_id": None})
            continue
        val = sub[nb_cols].max(axis=1) if a == NO_ACTION else sub["nb_chosen"]
        med = float(np.median(val))
        dist = (val - med).abs()
        pick = sub.assign(_d=dist.to_numpy()).sort_values(["_d", "trade_id"]).iloc[0]
        rows.append({"action": a, "trade_id": int(pick["trade_id"]), "median_nb": med})
    return pd.DataFrame(rows)


def worked_trade(dec_row: pd.Series, df_row: pd.Series, cfg) -> dict:
    """Every intermediate number of one trade's decision."""
    params = cost.CostParams.from_config(cfg)
    reasons = list(params.reasons)
    q = [float(df_row[f"p_reason_{r}"]) for r in reasons]
    sc = cost.scalar_cost(float(df_row["notional"]), str(df_row["asset_class"]),
                          float(dec_row["p_fail"]), q, params)  # fmt: skip
    rec = {
        "trade_id": int(dec_row["trade_id"]),
        "settle_date": str(pd.Timestamp(dec_row[io.day_col(cfg)]).date()),
        "notional": float(df_row["notional"]),
        "asset_class": str(df_row["asset_class"]),
        "rate_bp": params.rate_bp[str(df_row["asset_class"])],
        "p_fail": float(dec_row["p_fail"]),
        "q": dict(zip(reasons, q, strict=True)),
        "loss": dict(zip(reasons, sc["loss"], strict=True)),
        "ep": sc["ep"],
        "actions": {
            a: {
                **sc[a],
                "be_notional": float(dec_row[f"be_notional_{a}"]),
                "be_p": float(dec_row[f"be_p_{a}"]),
            }
            for a in ACTING
        },  # fmt: skip
        "rules_fired": dec_row["rules_fired"] or "none",
        "rule_support": dec_row["rule_support"],
        "shap": [
            (df_row[f"shap_top{k}_feature"], float(df_row[f"shap_top{k}_contrib"]))
            for k in (1, 2, 3)
        ],  # fmt: skip
        "shap_support": dec_row["shap_support"],
        "r1": dec_row["r1"],
        "margin": float(dec_row["margin"]),
        "points": (
            float(dec_row["rule_points"]),
            float(dec_row["shap_points"]),
            float(dec_row["margin_points"]),
        ),  # fmt: skip
        "conf_score": float(dec_row["conf_score"]),
        "confidence": dec_row["confidence"],
        "cold_start": bool(dec_row["cold_start"]),
        "action": dec_row["action"],
        "reason_code": dec_row["reason_code"],
        "tier": int(dec_row["tier"]),
        "nb_chosen": float(dec_row["nb_chosen"]),
        "v_chosen": float(dec_row["v_chosen"]),
        "needs_review": bool(dec_row["needs_review"]),
        "queue_rank": int(dec_row["queue_rank"]),
        "selected": {
            b: bool(dec_row[f"selected_{capacity.budget_key(b)}"])
            for b in s2(cfg)["capacity"]["budgets"]
        },  # fmt: skip
        "explain_no_action": dec_row["explain_no_action"],
    }
    return rec


# --------------------------------------------------------------------------------------
# the whole of Phase M5 analyses, saved for the report
# --------------------------------------------------------------------------------------
def prelim_dir(cfg):
    return io.out_dir(cfg) / "preliminary"


def run_preliminary(cfg, period: str = "s2_tune") -> dict:
    """Compute every M5 analysis from the saved engine, baseline and simulation outputs."""
    from settlefail.stage2 import rules as R
    from settlefail.stage2.baselines import METHODS

    st = s2(cfg)["stats"]
    B, seed = int(st["bootstrap_B"]), cfg.seed
    df = io.load_period(cfg, period)
    labels = io.load_labels(cfg, period, df["trade_id"].to_numpy())
    dec = pd.read_parquet(engine.engine_dir(cfg) / f"decisions_{period}.parquet")
    if not (dec["trade_id"].to_numpy() == df["trade_id"].to_numpy()).all():
        raise ValueError("engine decisions are not aligned with the period")
    daily = pd.read_parquet(io.out_dir(cfg) / "simulate" / f"daily_{period}.parquet")
    budgets, _ = capacity.params_from_config(cfg)
    primary = float(s2(cfg)["capacity"]["primary_budget"])

    diffs = [metrics.paired_differences(daily, "engine", METHODS + ("oracle",), b, "hours", B,
                                        seed) for b in budgets]  # fmt: skip
    diffs.append(metrics.paired_differences(daily, "engine", METHODS, primary, "count", B, seed))
    ctx = engine.EngineContext.from_config(cfg)
    abl_daily = ablation_daily(df, labels, ctx, cfg)
    kept, _ = R.load_kept(cfg)
    kept_causes = {r.id: r.cause for r in kept}
    conf_tab, trend = confidence_check(dec, labels)
    agree = rule_agreement(dec, labels, kept_causes)
    esc = escalation_check(dec, labels)
    exg = exact_vs_greedy(dec, df, cfg)
    days = pd.read_csv(engine.engine_dir(cfg) / f"days_{period}.csv")
    worked_ids = pick_worked_trades(dec)
    worked = []
    for r in worked_ids.itertuples(index=False):
        if r.trade_id is None or pd.isna(r.trade_id):
            worked.append({"action": r.action, "missing": True})
            continue
        i = int(np.flatnonzero(dec["trade_id"].to_numpy() == r.trade_id)[0])
        worked.append({"action": r.action, "missing": False,
                       **worked_trade(dec.iloc[i], df.iloc[i], cfg)})  # fmt: skip
    failed = labels["failed"].to_numpy() == 1
    facts = {
        "period": period,
        "trades": len(df),
        "fails": int(failed.sum()),
        "fail_rate": float(failed.mean()),
        "days": int(daily["day"].nunique()),
        "first_day": str(pd.Timestamp(daily["date"].min()).date()),
        "last_day": str(pd.Timestamp(daily["date"].max()).date()),
        "budgets": budgets,
        "primary_budget": primary,
        "bootstrap_B": B,
        "seeds": [int(x) for x in s2(cfg)["static_rules"]["tie_break_seeds"]],
        "high_value_limit": ctx.dec.hv_limit,
        "kept_rules": [r.id for r in kept],
        "needs_review": int(dec["needs_review"].sum()),
        "confidence_trend": trend,
        "agree_vs_conflict": agree["test"],
        "conflict_detail": agree["detail"],
        "escalation_test": esc["test"],
        "exact_vs_greedy": {
            "cells": len(exg),
            "prop3_all_ok": bool(exg["prop3_ok"].all()),
            "exact_ge_greedy_all": bool(exg["exact_ge_greedy"].all()),
            "min_ratio": float(exg["ratio"].min()),
            "median_ratio": float(exg["ratio"].median()),
            "max_exact_s": float(exg["exact_s"].max()),
            "median_exact_s": float(exg["exact_s"].median()),
        },
        "worked": worked,
    }
    return {
        "facts": facts,
        "diffs": pd.concat(diffs, ignore_index=True),
        "calibration": calibration_check(dec, labels),
        "ablation_daily": abl_daily,
        "ablation": ablation_preview(abl_daily, B, seed),
        "confidence": conf_tab,
        "rule_support": agree["table"],
        "escalation": esc["table"],
        "exact_greedy": exg,
        "tier1": tier1_load(days),
    }
