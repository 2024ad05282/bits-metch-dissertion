"""The day simulator (reads labels; evaluation only).

For each day, method and budget, take the method's reviewed set. With the true labels
(``failed``, and ``fail_reason`` → r*):

- each reviewed trade with an action that does fail adds E[a, r*] to the expected fails
  prevented and E[a, r*] × L_{r*} to the penalty avoided;
- reviewed trades that do not fail count as wasted reviews;
- every reviewed trade adds its analyst hours and its action cost K_a;
- reference point: the no-review penalty, the sum of L_{r*} over all failing trades.

Daily outputs: penalty avoided, net saving (penalty avoided − action costs), expected fails
prevented, hours used, reviews, wasted reviews and escalations, each also per action.
Money is always the real cost model of ``configs/stage2.yaml`` (even for ablation A3), and every
figure is a simulated expected value, not an observed outcome.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from settlefail.stage2 import cost, io
from settlefail.stage2.config import ACTING, NO_ACTION

METRICS = (
    "reviews",
    "hours_used",
    "action_cost",
    "penalty_avoided",
    "net_saving",
    "fails_prevented",
    "wasted_reviews",
    "escalations",
)


@dataclass(frozen=True)
class Truth:
    """The labels and the real money of every trade of a period, aligned with its rows."""

    day: np.ndarray  # dense day code
    days: np.ndarray  # the unique days
    failed: np.ndarray  # bool
    r_idx: np.ndarray  # true reason index, -1 if the trade settles
    loss_true: np.ndarray  # L_{r*} in EUR (0 if the trade settles)
    k: np.ndarray  # (n, A) action costs in EUR
    eff: np.ndarray  # (A, R)
    hours: np.ndarray  # (A,)

    @property
    def no_review_penalty(self) -> np.ndarray:
        """Per day: the penalty if nothing is reviewed."""
        return np.bincount(self.day, weights=self.loss_true, minlength=len(self.days))


def build_truth(df: pd.DataFrame, labels: pd.DataFrame, cfg) -> Truth:
    if not (labels["trade_id"].to_numpy() == df["trade_id"].to_numpy()).all():
        raise ValueError("labels must be aligned with the trades")
    params = cost.CostParams.from_config(cfg)
    reasons = list(params.reasons)
    failed = labels["failed"].to_numpy() == 1
    reason = labels["fail_reason"].astype(object).to_numpy()
    r_idx = np.array([reasons.index(r) if f else -1 for r, f in zip(reason, failed, strict=True)])
    notional = df["notional"].to_numpy(dtype=np.float64)
    loss = cost.losses(notional, df["asset_class"].astype(str).to_numpy(), params)
    rows = np.arange(len(df))
    loss_true = np.where(failed, loss[rows, np.maximum(r_idx, 0)], 0.0)
    day, days = io.day_index(df, io.day_col(cfg))
    return Truth(
        day=day,
        days=days,
        failed=failed,
        r_idx=r_idx,
        loss_true=loss_true,
        k=cost.action_costs(notional, params),
        eff=params.eff,
        hours=params.hours,
    )


def simulate(truth: Truth, action: np.ndarray, selected: np.ndarray) -> pd.DataFrame:
    """Daily outcomes of reviewing the ``selected`` trades with their ``action``."""
    action = np.asarray(action, dtype=object)
    selected = np.asarray(selected, dtype=bool) & (action != NO_ACTION)
    a_idx = np.full(len(action), -1)
    for j, a in enumerate(ACTING):
        a_idx[action == a] = j
    if (selected & (a_idx < 0)).any():
        raise ValueError("a selected trade has no acting action")
    s = np.flatnonzero(selected)
    a = a_idx[s]
    f = truth.failed[s]
    e = np.where(f, truth.eff[a, np.maximum(truth.r_idx[s], 0)], 0.0)
    nd = len(truth.days)
    d = truth.day[s]
    per = {
        "reviews": np.ones(len(s)),
        "hours_used": truth.hours[a],
        "action_cost": truth.k[s, a],
        "penalty_avoided": e * truth.loss_true[s],
        "fails_prevented": e,
        "wasted_reviews": (~f).astype(float),
        "escalations": (a == ACTING.index("escalate")).astype(float),
    }
    out = {name: np.bincount(d, weights=w, minlength=nd) for name, w in per.items()}
    out["net_saving"] = out["penalty_avoided"] - out["action_cost"]
    for j, act in enumerate(ACTING):
        m = a == j
        out[f"reviews_{act}"] = np.bincount(d[m], minlength=nd).astype(float)
        out[f"penalty_avoided_{act}"] = np.bincount(
            d[m], weights=per["penalty_avoided"][m], minlength=nd
        )
        out[f"fails_prevented_{act}"] = np.bincount(d[m], weights=e[m], minlength=nd)
    frame = pd.DataFrame(out)
    frame.insert(0, "day", np.arange(nd))
    frame.insert(1, "date", truth.days)
    frame["no_review_penalty"] = truth.no_review_penalty
    frame["fails"] = np.bincount(truth.day, weights=truth.failed.astype(float), minlength=nd)
    return frame


# --------------------------------------------------------------------------------------
# every method, budget and seed on one period
# --------------------------------------------------------------------------------------
def selections(engine_dec: pd.DataFrame, base: pd.DataFrame, oracle_sel: pd.DataFrame, cfg):
    """(method, seed, budget, mode, action, selected) for every simulated configuration."""
    from settlefail.stage2 import capacity
    from settlefail.stage2.baselines import METHODS, SEEDED

    budgets, _ = capacity.params_from_config(cfg)
    seeds = [int(x) for x in cfg["stage2"]["static_rules"]["tie_break_seeds"]]
    out = []
    for b in budgets:
        key = capacity.budget_key(b)
        for mode, pre in (("hours", "selected"), ("count", "selected_count")):
            out.append(("engine", -1, b, mode, engine_dec["action"].to_numpy(),
                        engine_dec[f"{pre}_{key}"].to_numpy()))  # fmt: skip
            out.append(("oracle", -1, b, mode, oracle_sel["action"].to_numpy(),
                        oracle_sel[f"{pre}_{key}"].to_numpy()))  # fmt: skip
            for m in METHODS:
                for seed in seeds if m in SEEDED else [-1]:
                    tag = m if seed < 0 else f"{m}_s{seed}"
                    out.append((m, seed, b, mode, base[f"action_{m}"].to_numpy(),
                                base[f"{pre}_{tag}_{key}"].to_numpy()))  # fmt: skip
    return out


def oracle_selection(df: pd.DataFrame, truth: Truth, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The oracle's queue through the same greedy hours fill (and count check)."""
    from settlefail.stage2 import capacity
    from settlefail.stage2.oracle import oracle_queue

    q = oracle_queue(truth, cfg)
    budgets, ref_hours = capacity.params_from_config(cfg)
    n_day = np.bincount(truth.day, minlength=len(truth.days))
    sel, days = capacity.prioritise(
        q, truth.day, n_day, budgets, ref_hours, df["trade_id"].to_numpy(), np.zeros(len(df))
    )
    return pd.concat([q, sel], axis=1), days


def run_all(
    df: pd.DataFrame, labels: pd.DataFrame, engine_dec: pd.DataFrame, base: pd.DataFrame, cfg
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily outcomes of every method, seed, budget and budget mode, and the oracle's
    capacity summary."""
    for name, frame in (("engine decisions", engine_dec), ("baselines", base)):
        if not (frame["trade_id"].to_numpy() == df["trade_id"].to_numpy()).all():
            raise ValueError(f"{name} are not aligned with the period's trades")
    truth = build_truth(df, labels, cfg)
    oracle_sel, oracle_days = oracle_selection(df, truth, cfg)
    rows = []
    for method, seed, b, mode, action, selected in selections(engine_dec, base, oracle_sel, cfg):
        daily = simulate(truth, action, selected)
        daily.insert(0, "method", method)
        daily.insert(1, "seed", seed)
        daily.insert(2, "budget", b)
        daily.insert(3, "mode", mode)
        rows.append(daily)
    return pd.concat(rows, ignore_index=True), oracle_days
