"""Metrics of the simulation and the classification view (reads labels; evaluation only).

Simulation (O3, O5), per method, budget and budget mode: totals and daily means of penalty
avoided, net saving and expected fails prevented; analyst hours per prevented fail; the
wasted-review share; the escalation rate (escalations ÷ reviews); the share of the oracle's
penalty avoided. Seeded methods are averaged over their seeds day by day first. CIs resample
settlement days (Stage 1's month-stratified day bootstrap).

Classification view (O3) on population F (``p_fail_final`` ≥ Stage 1's F1-maximising
threshold): every method gives one of the five actions for every trade in F without the
capacity step; macro-F1 over the five classes, per-action precision and recall, the confusion
matrix, cause-action accuracy (and an escalation-tolerant version), and "No action" safety.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from statsmodels.stats.proportion import proportion_confint

from settlefail.evaluation.bootstrap import day_weights, month_strata, percentile_ci
from settlefail.evaluation.stats import wilcoxon_test
from settlefail.stage2.config import ACTING, NO_ACTION, s2

CLASSES = (NO_ACTION, *ACTING)
SUMS = ("penalty_avoided", "net_saving", "fails_prevented", "hours_used", "reviews",
        "wasted_reviews", "escalations", "action_cost", "no_review_penalty")  # fmt: skip


def wilson(k: float, n: float, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return float(lo), float(hi)


# --------------------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------------------
def seed_mean(daily: pd.DataFrame) -> pd.DataFrame:
    """Average the seeded methods over their seeds, day by day."""
    num = [c for c in daily.columns if c not in ("method", "seed", "budget", "mode", "day", "date")]
    g = daily.groupby(["method", "budget", "mode", "day", "date"], as_index=False, sort=False)
    return g[num].mean()


def day_matrix(daily: pd.DataFrame, method: str, budget: float, mode: str, col: str) -> np.ndarray:
    d = daily[(daily["method"] == method) & (daily["budget"] == budget) & (daily["mode"] == mode)]
    return d.sort_values("day")[col].to_numpy(dtype=np.float64)


def boot_weights(daily: pd.DataFrame, B: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    days = np.sort(daily["date"].unique()).astype("datetime64[D]")
    return day_weights(month_strata(days), B, seed), days


def _ratio_ci(W: np.ndarray, num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = (W @ num) / (W @ den)
    return percentile_ci(reps)


def summary(daily: pd.DataFrame, B: int, seed: int) -> pd.DataFrame:
    """One row per method, budget and mode, with day-bootstrap 95% CIs of the daily means."""
    dm = seed_mean(daily)
    W, _ = boot_weights(dm, B, seed)
    rows = []
    for (m, b, mode), _g in dm.groupby(["method", "budget", "mode"], sort=False):
        x = {c: day_matrix(dm, m, b, mode, c) for c in SUMS}
        ora = day_matrix(dm, "oracle", b, mode, "penalty_avoided")
        n_days = len(x["reviews"])
        row = {"method": m, "budget": b, "mode": mode, "days": n_days}
        for c in ("penalty_avoided", "net_saving", "fails_prevented"):
            row[f"total_{c}"] = float(x[c].sum())
            row[f"daily_{c}"] = float(x[c].mean())
            row[f"daily_{c}_lo"], row[f"daily_{c}_hi"] = percentile_ci((W @ x[c]) / W.sum(1))
        for name, num, den in (
            ("hours_per_prevented_fail", x["hours_used"], x["fails_prevented"]),
            ("wasted_share", x["wasted_reviews"], x["reviews"]),
            ("escalation_rate", x["escalations"], x["reviews"]),
            ("share_of_oracle", x["penalty_avoided"], ora),
            ("share_of_no_review_penalty", x["penalty_avoided"], x["no_review_penalty"]),
        ):
            row[name] = float(num.sum() / den.sum()) if den.sum() > 0 else np.nan
            row[f"{name}_lo"], row[f"{name}_hi"] = _ratio_ci(W, num, den)
        row["total_reviews"] = float(x["reviews"].sum())
        row["total_hours"] = float(x["hours_used"].sum())
        row["total_escalations"] = float(x["escalations"].sum())
        row["total_action_cost"] = float(x["action_cost"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(
    daily: pd.DataFrame,
    ref: str,
    others,
    budget: float,
    mode: str,
    B: int,
    seed: int,
    metrics=("net_saving", "penalty_avoided", "fails_prevented"),
) -> pd.DataFrame:
    """``ref`` minus each other method: the mean daily difference with a day-bootstrap CI and an
    indicative Wilcoxon signed-rank test across days."""
    dm = seed_mean(daily)
    W, _ = boot_weights(dm, B, seed)
    rows = []
    for o in others:
        for c in metrics:
            a = day_matrix(dm, ref, budget, mode, c)
            b = day_matrix(dm, o, budget, mode, c)
            d = a - b
            lo, hi = percentile_ci((W @ d) / W.sum(1))
            w = wilcoxon_test(a, b)
            rows.append(
                {
                    "reference": ref,
                    "other": o,
                    "budget": budget,
                    "mode": mode,
                    "metric": c,
                    "mean_daily_diff": float(d.mean()),
                    "diff_lo": lo,
                    "diff_hi": hi,
                    "ref_better_days": w["a_better"],
                    "other_better_days": w["b_better"],
                    "wilcoxon_p": w["p"],
                }
            )
    return pd.DataFrame(rows)


def hours_per_prevented(daily: pd.DataFrame) -> pd.Series:
    return daily["hours_used"] / daily["fails_prevented"].replace(0, np.nan)


# --------------------------------------------------------------------------------------
# sanity checks (spec Phase 4)
# --------------------------------------------------------------------------------------
def sanity_checks(daily: pd.DataFrame, capacity_days: dict[str, pd.DataFrame], cfg) -> pd.DataFrame:
    """The oracle beats every method on every day; random is below the engine and risk-only;
    hours used ≤ capacity on every day; every method sees the same days and budgets."""
    rows = []
    hrs = daily[daily["mode"] == "hours"]
    budgets = sorted(hrs["budget"].unique())
    for b in budgets:
        sub = hrs[hrs["budget"] == b]
        ora = sub[sub["method"] == "oracle"].set_index("day")["net_saving"]
        bad = []
        for (m, sd), g in sub[sub["method"] != "oracle"].groupby(["method", "seed"]):
            diff = g.set_index("day")["net_saving"] - ora.reindex(g["day"]).to_numpy()
            if (diff > 1e-6).any():
                bad.append(f"{m}{'' if sd < 0 else f'_s{sd}'}: {int((diff > 1e-6).sum())} days")
        rows.append(
            {"check": "oracle net saving ≥ every method, every day", "budget": b,
             "status": "PASS" if not bad else "FAIL", "detail": "; ".join(bad) or "all days"}
        )  # fmt: skip
        dm = seed_mean(sub)
        tot = dm.groupby("method")[["net_saving", "penalty_avoided"]].sum()
        for other in ("engine", "risk_only"):
            ok = all(tot.loc["random", c] < tot.loc[other, c] for c in tot.columns)
            rows.append(
                {"check": f"random below {other} (total net saving and penalty avoided)",
                 "budget": b, "status": "PASS" if ok else "FAIL",
                 "detail": f"random {tot.loc['random', 'net_saving']:,.0f} vs {other} "
                 f"{tot.loc[other, 'net_saving']:,.0f} EUR net saving"}
            )  # fmt: skip
    over = []
    for name, days in capacity_days.items():
        n = int((days["hours_used"] > days["capacity_h"] + 1e-6).sum())
        if n:
            over.append(f"{name}: {n}")
    rows.append(
        {"check": "hours used ≤ capacity on every day (every method, budget, seed)",
         "budget": np.nan, "status": "PASS" if not over else "FAIL",
         "detail": "; ".join(over) or f"{sum(len(d) for d in capacity_days.values())} day cells"}
    )  # fmt: skip
    keys = daily.groupby(["method", "seed", "mode"]).apply(
        lambda g: tuple(sorted(zip(g["budget"], g["day"], strict=True))), include_groups=False
    )
    same = keys.nunique() == 1
    rows.append(
        {"check": "every method sees the same days and budgets", "budget": np.nan,
         "status": "PASS" if same else "FAIL",
         "detail": f"{daily['day'].nunique()} days × {len(budgets)} budgets × 2 modes"}
    )  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# classification view (population F)
# --------------------------------------------------------------------------------------
def true_classes(labels: pd.DataFrame, cfg) -> np.ndarray:
    r2a = s2(cfg)["reason_to_action"]
    failed = labels["failed"].to_numpy() == 1
    act = labels["fail_reason"].map(r2a).astype(object).to_numpy()
    return np.where(failed, act, NO_ACTION).astype(object)


def classification_view(pred: dict[str, np.ndarray], truth: np.ndarray, in_f: np.ndarray):
    """Per method: macro-F1, per-action precision/recall, confusion matrix, cause-action
    accuracy (strict and escalation-tolerant) and no-action safety, on population F."""
    t = truth[in_f]
    failed = t != NO_ACTION
    summ, per_class, confusions = [], [], {}
    for m, p_all in pred.items():
        p = np.asarray(p_all, dtype=object)[in_f]
        macro = f1_score(t, p, labels=list(CLASSES), average="macro", zero_division=0)
        prec, rec, f1, sup = precision_recall_fscore_support(
            t, p, labels=list(CLASSES), average=None, zero_division=0
        )
        for c, a, r, f, s in zip(CLASSES, prec, rec, f1, sup, strict=True):
            per_class.append(
                {"method": m, "action": c, "precision": a, "recall": r, "f1": f,
                 "support": int(s), "predicted": int((p == c).sum())}
            )  # fmt: skip
        confusions[m] = pd.DataFrame(
            confusion_matrix(t, p, labels=list(CLASSES)), index=CLASSES, columns=CLASSES
        )
        acted = failed & (p != NO_ACTION)
        hit = int((p[acted] == t[acted]).sum())
        tol = int(((p[acted] == t[acted]) | (p[acted] == "escalate")).sum())
        n_act = int(acted.sum())
        closed = p == NO_ACTION
        settled = int((closed & ~failed).sum())
        row = {
            "method": m,
            "trades_in_F": int(len(t)),
            "fails_in_F": int(failed.sum()),
            "macro_f1": float(macro),
            "acted_fails": n_act,
            "cause_action_accuracy": hit / n_act if n_act else np.nan,
            "escalation_tolerant_accuracy": tol / n_act if n_act else np.nan,
            "no_action_share": float(closed.mean()),
            "no_action_settled_share": settled / closed.sum() if closed.sum() else np.nan,
        }
        row["cause_action_accuracy_lo"], row["cause_action_accuracy_hi"] = wilson(hit, n_act)
        row["escalation_tolerant_lo"], row["escalation_tolerant_hi"] = wilson(tol, n_act)
        row["no_action_settled_lo"], row["no_action_settled_hi"] = wilson(settled, closed.sum())
        summ.append(row)
    return pd.DataFrame(summ), pd.DataFrame(per_class), confusions
