"""The comparison methods (label-free): every one uses the same days and hour budgets as the
engine, and the same Stage 1 outputs where it uses them.

| Method | Ranking | Action |
|---|---|---|
| risk_only | P(fail), highest first | the action mapped from the most likely reason |
| static | rule priority, then a seeded random order (no P(fail), no notional) | the action of the highest-priority static rule that fires; trades where none fires are not queued |
| multiclass_xgb | 1 − P(no_action), highest first | the most likely of the four acting classes |
| expected_loss | EP, highest first (uses notional) | the action mapped from the most likely reason |
| random | a seeded random order | the action mapped from the most likely reason |

``static`` and ``random`` are run with each seed of ``static_rules.tie_break_seeds`` and averaged
later. Each method's queue goes through the same greedy hours fill as the engine (one tier).

The classification view gives one of the five actions for every trade, without the capacity
step: ``static`` says no_action when no rule fires, ``multiclass_xgb`` takes the most likely of
all five classes, and the reason-mapped methods never say no_action.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from settlefail.stage2 import capacity, cost, io
from settlefail.stage2 import rules as R
from settlefail.stage2.config import ACTING, NO_ACTION, s2

METHODS = ("risk_only", "static", "multiclass_xgb", "expected_loss", "random")
SEEDED = ("static", "random")
MC_CLASSES = (NO_ACTION, *ACTING)


def mapped_actions(df: pd.DataFrame, cfg) -> np.ndarray:
    """The action of each trade's most likely reason (ties: first reason in config order)."""
    reasons = list(cfg["targets"]["reason_classes"])
    q = cost.reason_matrix(df, reasons)
    r2a = s2(cfg)["reason_to_action"]
    return np.asarray([r2a[r] for r in reasons], dtype=object)[np.argmax(q, axis=1)]


def static_actions(df: pd.DataFrame, cfg) -> tuple[np.ndarray, np.ndarray]:
    """(action or no_action, priority or 0) of the highest-priority static rule that fires."""
    rules = R.static_rules(cfg)  # sorted by priority
    action = np.full(len(df), NO_ACTION, dtype=object)
    prio = np.zeros(len(df), dtype=np.int64)
    for rule in reversed(rules):  # the highest priority (lowest number) is written last
        m = R.rule_mask(df, rule)
        action[m] = rule.action
        prio[m] = rule.priority
    return action, prio


def action_hours(cfg) -> dict[str, float]:
    ap = s2(cfg)["action_params"]
    return {a: float(ap[a]["hours"]) for a in (*ACTING, NO_ACTION)}


def queue(
    method: str, df: pd.DataFrame, cfg, ep: np.ndarray, mc: pd.DataFrame | None, seed: int = 0
) -> pd.DataFrame:
    """A method's queue: action, tier (2 = queued, 0 = not), hours and ranking value."""
    io.assert_no_labels(df, f"baseline {method}")
    n = len(df)
    p_col = s2(cfg)["inputs"]["p_fail_column"]
    tier = np.full(n, 2, dtype=np.int8)
    if method in ("risk_only", "expected_loss", "random"):
        action = mapped_actions(df, cfg)
        if method == "risk_only":
            value = df[p_col].to_numpy(dtype=np.float64)
        elif method == "expected_loss":
            value = np.asarray(ep, dtype=np.float64)
        else:
            value = np.random.default_rng(seed).random(n)
    elif method == "static":
        action, prio = static_actions(df, cfg)
        tier = np.where(prio > 0, 2, 0).astype(np.int8)
        perm = np.random.default_rng(seed).permutation(n)
        value = -(prio.astype(np.float64) * n + perm)  # priority first, then the seeded order
    elif method == "multiclass_xgb":
        if mc is None:
            raise ValueError("multiclass_xgb needs the saved multi-class scores")
        p = _mc_matrix(df, mc)
        action = np.asarray(ACTING, dtype=object)[np.argmax(p[:, 1:], axis=1)]
        value = 1.0 - p[:, 0]
    else:
        raise ValueError(f"unknown method {method!r}")
    hours = pd.Series(action).map(action_hours(cfg)).to_numpy(dtype=np.float64)
    hours = np.where(tier > 0, hours, 0.0)
    return pd.DataFrame(
        {
            "action": np.where(tier > 0, action, NO_ACTION).astype(object),
            "tier": tier,
            "hours": hours,
            "rank_value": np.where(tier > 0, value, np.nan),
        }
    )


def _mc_matrix(df: pd.DataFrame, mc: pd.DataFrame) -> np.ndarray:
    m = df[["trade_id"]].merge(mc, on="trade_id", how="left", validate="one_to_one")
    cols = [f"p_mc_{c}" for c in MC_CLASSES]
    p = m[cols].to_numpy(dtype=np.float64)
    if np.isnan(p).any():
        raise ValueError("multi-class scores are missing for some trades")
    return p


def classification_actions(
    method: str, df: pd.DataFrame, cfg, mc: pd.DataFrame | None
) -> np.ndarray:
    """One of the five actions for every trade, without the capacity step."""
    if method in ("risk_only", "expected_loss", "random"):
        return mapped_actions(df, cfg)
    if method == "static":
        return static_actions(df, cfg)[0]
    if method == "multiclass_xgb":
        p = _mc_matrix(df, mc)
        return np.asarray(MC_CLASSES, dtype=object)[np.argmax(p, axis=1)]
    raise ValueError(f"unknown method {method!r}")


def run_baselines(
    df: pd.DataFrame, cfg, ep: np.ndarray, mc: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every baseline's action and per-budget selection (one column set per seed for the seeded
    methods) and the per-day capacity summary of each."""
    budgets, ref_hours = capacity.params_from_config(cfg)
    seeds = [int(x) for x in s2(cfg)["static_rules"]["tie_break_seeds"]]
    day, uniq = io.day_index(df, io.day_col(cfg))
    n_day = np.bincount(day, minlength=len(uniq))
    tid = df["trade_id"].to_numpy()
    zeros = np.zeros(len(df))
    cols: dict[str, np.ndarray] = {"trade_id": tid, io.day_col(cfg): df[io.day_col(cfg)].to_numpy()}
    day_rows = []
    for m in METHODS:
        cols[f"class_{m}"] = classification_actions(m, df, cfg, mc)
        for seed in seeds if m in SEEDED else [None]:
            q = queue(m, df, cfg, ep, mc, seed=seed or 0)
            sel, days = capacity.prioritise(q, day, n_day, budgets, ref_hours, tid, zeros)
            tag = m if seed is None else f"{m}_s{seed}"
            cols.setdefault(f"action_{m}", q["action"].to_numpy())
            for b in budgets:
                cols[f"selected_{tag}_{capacity.budget_key(b)}"] = sel[
                    f"selected_{capacity.budget_key(b)}"
                ].to_numpy()
                cols[f"selected_count_{tag}_{capacity.budget_key(b)}"] = sel[
                    f"selected_count_{capacity.budget_key(b)}"
                ].to_numpy()
            days.insert(0, "method", m)
            days.insert(1, "seed", -1 if seed is None else seed)
            days.insert(3, "date", uniq[days["day"].to_numpy()])
            day_rows.append(days)
    return pd.DataFrame(cols), pd.concat(day_rows, ignore_index=True)
