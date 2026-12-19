"""Component 5: the capacity prioritiser (label-free).

For each settlement day and budget b:

1. capacity ``H_day = b × n_day × reference_hours_per_review`` (``n_day`` counts every trade of
   the day, acting or not);
2. order: tier 1 (ESC_HIGH_VALUE) first by EP, highest first; then every other acting trade by
   its ranking value (V of the chosen action; NB under ablation A5), highest first; ties by
   trade id;
3. greedy knapsack: walk down the list and take each item whose hours fit in what is left;
   skip items that do not fit and keep going;
4. items not taken are "not reviewed today" and keep their recommended action;
5. the hours used never exceed ``H_day`` (asserted);
6. count check: every review counts as one trade, the first ``k = ⌈b × n_day⌉`` items;
7. exact check: ``scipy.optimize.milp`` per day, with tier 1 taken first in the same way and the
   rest solved exactly on the hours left (Phase M5 compares it with the greedy fill).
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from settlefail.stage2.config import s2

EPS = 1e-9


def budget_key(b: float) -> str:
    """Column suffix of a budget: 0.02 -> '2pct'."""
    return f"{100 * b:g}pct".replace(".", "_")


def capacity_hours(b: float, n_day, ref_hours: float):
    return b * np.asarray(n_day, dtype=np.float64) * ref_hours


def count_k(b: float, n_day: int) -> int:
    return int(math.ceil(b * n_day - EPS))


def queue_order(
    day: np.ndarray, tier: np.ndarray, ep: np.ndarray, rank_value: np.ndarray, trade_id
) -> np.ndarray:
    """Row indices of the acting trades (tier > 0) in review order: by day, tier 1 before
    tier 2, the key (EP for tier 1, the ranking value for tier 2) highest first, then trade id."""
    tier = np.asarray(tier)
    key = np.where(tier == 1, ep, rank_value).astype(np.float64)
    idx = np.flatnonzero(tier > 0)
    order = np.lexsort(
        (np.asarray(trade_id)[idx], -key[idx], tier[idx], np.asarray(day)[idx])
    )  # last key is primary
    return idx[order]


def day_spans(day: np.ndarray, order: np.ndarray, n_days: int) -> list[tuple[int, int]]:
    """For each day code 0..n_days-1, the [start, end) slice of ``order`` (sorted by day)."""
    day_of = np.asarray(day)[order]
    codes = np.arange(n_days)
    starts = np.searchsorted(day_of, codes, side="left")
    ends = np.searchsorted(day_of, codes, side="right")
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def greedy_fill(hours: np.ndarray, capacity: float) -> np.ndarray:
    """Greedy knapsack over items already in priority order: take each item that fits."""
    hours = np.asarray(hours, dtype=np.float64)
    taken = np.zeros(len(hours), dtype=bool)
    if len(hours) == 0:
        return taken
    left = float(capacity)
    smallest = float(hours.min())
    for i, h in enumerate(hours):
        if h <= left + EPS:
            taken[i] = True
            left -= h
            if left + EPS < smallest:
                break
    assert hours[taken].sum() <= capacity + 1e-6, "greedy fill exceeded the hours budget"
    return taken


def exact_fill(nb: np.ndarray, hours: np.ndarray, capacity: float) -> tuple[np.ndarray, float]:
    """The 0/1 knapsack ``max Σ nb·x s.t. Σ hours·x ≤ capacity`` with ``scipy.optimize.milp``
    (items with NB ≤ 0 are never worth taking). Returns the selection and the solve time (s)."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    nb = np.asarray(nb, dtype=np.float64)
    hours = np.asarray(hours, dtype=np.float64)
    taken = np.zeros(len(nb), dtype=bool)
    cand = np.flatnonzero(nb > 0)
    if len(cand) == 0 or capacity <= 0:
        return taken, 0.0
    t0 = time.perf_counter()
    res = milp(
        c=-nb[cand],
        constraints=LinearConstraint(hours[cand][None, :], -np.inf, capacity),
        integrality=np.ones(len(cand)),
        bounds=Bounds(0, 1),
        options={"mip_rel_gap": 0.0},
    )
    elapsed = time.perf_counter() - t0
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"milp did not solve the knapsack: {res.message}")
    taken[cand] = res.x > 0.5
    assert hours[taken].sum() <= capacity + 1e-6, "exact fill exceeded the hours budget"
    return taken, elapsed


def prioritise(
    dec: pd.DataFrame,
    day: np.ndarray,
    n_day: np.ndarray,
    budgets,
    ref_hours: float,
    trade_id,
    ep: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Queue rank and per-budget selection for every trade, and a per-day, per-budget summary.

    ``dec`` is the output of ``decision.decide``; ``day`` is a dense day code per row and
    ``n_day[code]`` the number of trades of that day."""
    n = len(dec)
    tier = dec["tier"].to_numpy()
    hours = dec["hours"].to_numpy(dtype=np.float64)
    order = queue_order(day, tier, ep, dec["rank_value"].to_numpy(), trade_id)
    rank = np.zeros(n, dtype=np.int32)
    out = {}
    rows = []
    spans = day_spans(day, order, len(n_day))
    for b in budgets:
        sel = np.zeros(n, dtype=bool)
        sel_k = np.zeros(n, dtype=bool)
        for d, (s, e) in enumerate(spans):
            items = order[s:e]
            rank[items] = np.arange(1, len(items) + 1)
            cap = float(capacity_hours(b, n_day[d], ref_hours))
            take = greedy_fill(hours[items], cap)
            sel[items[take]] = True
            k = count_k(b, int(n_day[d]))
            sel_k[items[:k]] = True
            t1 = items[tier[items] == 1]
            rows.append(
                {
                    "day": d,
                    "budget": b,
                    "n_day": int(n_day[d]),
                    "capacity_h": cap,
                    "queued": len(items),
                    "selected": int(take.sum()),
                    "hours_used": float(hours[items[take]].sum()),
                    "tier1_queued": len(t1),
                    "tier1_hours": float(hours[t1].sum()),
                    "tier1_selected": int(sel[t1].sum()),
                    "count_k": k,
                    "count_selected": int(min(k, len(items))),
                }
            )
        out[f"selected_{budget_key(b)}"] = sel
        out[f"selected_count_{budget_key(b)}"] = sel_k
    frame = pd.DataFrame({"queue_rank": rank, **out})
    return frame, pd.DataFrame(rows)


def exact_vs_greedy(
    dec: pd.DataFrame, day: np.ndarray, n_day: np.ndarray, b: float, ref_hours: float, trade_id,
    ep: np.ndarray,
) -> pd.DataFrame:  # fmt: skip
    """Per day: greedy and exact NB totals for the trades outside tier 1 on the hours left after
    tier 1, and the Proposition 3 check (greedy ≥ optimum − the largest NB)."""
    tier = dec["tier"].to_numpy()
    hours = dec["hours"].to_numpy(dtype=np.float64)
    nb = dec["nb_chosen"].to_numpy(dtype=np.float64)
    order = queue_order(day, tier, ep, dec["rank_value"].to_numpy(), trade_id)
    rows = []
    for d, (s, e) in enumerate(day_spans(day, order, len(n_day))):
        items = order[s:e]
        cap = float(capacity_hours(b, n_day[d], ref_hours))
        t1 = items[tier[items] == 1]
        t1_take = greedy_fill(hours[t1], cap)
        left = cap - float(hours[t1][t1_take].sum())
        rest = items[tier[items] == 2]
        t0 = time.perf_counter()
        g = greedy_fill(hours[rest], left)
        g_time = time.perf_counter() - t0
        x, x_time = exact_fill(nb[rest], hours[rest], left)
        g_nb, x_nb = float(nb[rest][g].sum()), float(nb[rest][x].sum())
        max_nb = float(nb[rest].max()) if len(rest) else 0.0
        rows.append(
            {
                "day": d,
                "budget": b,
                "hours_left_after_tier1": left,
                "items": len(rest),
                "greedy_nb": g_nb,
                "exact_nb": x_nb,
                "ratio": g_nb / x_nb if x_nb > 0 else np.nan,
                "max_nb": max_nb,
                "prop3_ok": bool(g_nb >= x_nb - max_nb - 1e-6),
                "exact_ge_greedy": bool(x_nb >= g_nb - 1e-6),
                "greedy_s": g_time,
                "exact_s": x_time,
            }
        )
    return pd.DataFrame(rows)


def params_from_config(cfg) -> tuple[list[float], float]:
    c = s2(cfg)["capacity"]
    return [float(b) for b in c["budgets"]], float(c["reference_hours_per_review"])
