"""Component 3: the cost calculator (label-free, vectorised).

For a trade with notional N (EUR), asset class c, P = P(fail) and q_r = P(reason r | fail):

- loss if it fails for reason r: ``L_r = N × rate_bp(c) × 1e-4 × D_r + F`` (F = fixed cost per
  fail, 0 in the mid-term);
- expected penalty with no action: ``EP = P × Σ_r q_r × L_r``;
- expected penalty avoided by action a: ``EPA_a = P × Σ_r q_r × E[a, r] × L_r``;
- action cost: ``K_a = cost_eur_a + N × cost_bp_notional_a × 1e-4``;
- net benefit: ``NB_a = EPA_a − K_a``; value per analyst hour: ``V_a = NB_a / hours_a``.

The expectation runs over the whole reason distribution, not only the most likely reason, so
when the cause is uncertain an action that works for every cause (escalation) can beat a direct
fix. ``no_action`` has NB = 0 by definition and is not part of these arrays.

Inputs must be complete: a missing notional, P(fail) or reason probability, or an unknown asset
class, raises ``ValueError`` (a decision is never made on a missing input). ``unit_money=True``
(ablation A3) sets every loss to 1 and every action cost to 0, so values ignore money.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from settlefail.stage2.config import ACTING, s2, value
from settlefail.stage2.io import assert_no_labels

BP = 1e-4


@dataclass(frozen=True)
class CostParams:
    """The cost model's assumptions, as arrays over (acting action, reason)."""

    reasons: tuple[str, ...]
    actions: tuple[str, ...]
    rate_bp: dict[str, float]  # per asset class, bp of notional per business day
    days_late: np.ndarray  # (R,) business days per reason
    fixed_cost: float  # EUR per fail
    eff: np.ndarray  # (A, R) P(action prevents the fail | reason)
    cost_eur: np.ndarray  # (A,)
    cost_bp: np.ndarray  # (A,) bp of notional
    hours: np.ndarray  # (A,) analyst hours
    unit_money: bool = field(default=False)

    @classmethod
    def from_config(cls, cfg) -> CostParams:
        s = s2(cfg)
        reasons = tuple(cfg["targets"]["reason_classes"])
        ap = s["action_params"]
        return cls(
            reasons=reasons,
            actions=ACTING,
            rate_bp={k: float(value(v)) for k, v in s["penalty_rate_bp_per_day"].items()},
            days_late=np.array([float(value(s["days_late_by_reason"][r])) for r in reasons]),
            fixed_cost=float(value(s["money"]["fail_fixed_cost_eur"])),
            eff=np.array([[float(s["effectiveness"][a][r]) for r in reasons] for a in ACTING]),
            cost_eur=np.array([float(ap[a]["cost_eur"]) for a in ACTING]),
            cost_bp=np.array([float(ap[a]["cost_bp_notional"]) for a in ACTING]),
            hours=np.array([float(ap[a]["hours"]) for a in ACTING]),
        )

    def with_(self, **changes) -> CostParams:
        return replace(self, **changes)


@dataclass(frozen=True)
class CostResult:
    """Per trade: losses L (n, R), EP (n,), EPA, K, NB, V (n, A); columns follow ``actions``."""

    actions: tuple[str, ...]
    reasons: tuple[str, ...]
    loss: np.ndarray
    ep: np.ndarray
    epa: np.ndarray
    k: np.ndarray
    nb: np.ndarray
    v: np.ndarray

    def frame(self) -> pd.DataFrame:
        cols = {"ep": self.ep}
        for j, r in enumerate(self.reasons):
            cols[f"loss_{r}"] = self.loss[:, j]
        for name, arr in (("epa", self.epa), ("k", self.k), ("nb", self.nb), ("v", self.v)):
            for i, a in enumerate(self.actions):
                cols[f"{name}_{a}"] = arr[:, i]
        return pd.DataFrame(cols)


def _check(name: str, arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    bad = ~np.isfinite(arr)
    if bad.any():
        raise ValueError(f"cost calculator: {int(bad.sum())} missing or infinite values in {name}")
    return arr


def rates_for(asset_class, params: CostParams) -> np.ndarray:
    ac = pd.Series(np.asarray(asset_class, dtype=object))
    rates = ac.map(params.rate_bp)
    if rates.isna().any():
        unknown = sorted(set(ac[rates.isna()].astype(str)))
        raise ValueError(f"cost calculator: no penalty rate for asset class(es) {unknown}")
    return rates.to_numpy(dtype=np.float64)


def losses(notional, asset_class, params: CostParams) -> np.ndarray:
    """``L[n, r]`` in EUR (all ones when ``unit_money``)."""
    n = _check("notional", notional)
    if params.unit_money:
        return np.ones((len(n), len(params.reasons)))
    rate = rates_for(asset_class, params)
    return (n * rate * BP)[:, None] * params.days_late[None, :] + params.fixed_cost


def action_costs(notional, params: CostParams) -> np.ndarray:
    """``K[n, a]`` in EUR (all zeros when ``unit_money``)."""
    n = _check("notional", notional)
    if params.unit_money:
        return np.zeros((len(n), len(params.actions)))
    return params.cost_eur[None, :] + n[:, None] * params.cost_bp[None, :] * BP


def compute(notional, asset_class, p_fail, q, params: CostParams) -> CostResult:
    """The cost model for arrays of trades (``q`` has one column per reason, in order)."""
    p = _check("p_fail", p_fail)
    q = _check("p_reason", q)
    if q.ndim != 2 or q.shape != (len(p), len(params.reasons)):
        raise ValueError(f"p_reason must have shape ({len(p)}, {len(params.reasons)})")
    loss = losses(notional, asset_class, params)
    k = action_costs(notional, params)
    ql = q * loss  # (n, R)
    ep = p * ql.sum(axis=1)
    epa = p[:, None] * (ql @ params.eff.T)  # (n, A)
    nb = epa - k
    v = nb / params.hours[None, :]
    return CostResult(params.actions, params.reasons, loss, ep, epa, k, nb, v)


def reason_matrix(df: pd.DataFrame, reasons) -> np.ndarray:
    return df[[f"p_reason_{r}" for r in reasons]].to_numpy(dtype=np.float64)


def compute_frame(df: pd.DataFrame, params: CostParams, p_col: str = "p_fail_final") -> CostResult:
    """``compute`` on an engine-input frame; refuses a frame that holds a label column."""
    assert_no_labels(df, "cost.compute_frame")
    return compute(
        df["notional"].to_numpy(),
        df["asset_class"].astype(str).to_numpy(),
        df[p_col].to_numpy(),
        reason_matrix(df, params.reasons),
        params,
    )


def scalar_cost(notional: float, asset_class: str, p_fail: float, q, params: CostParams) -> dict:
    """The same formulas for one trade with plain loops (the reference for the tests)."""
    if params.unit_money:
        loss = [1.0] * len(params.reasons)
    else:
        rate = params.rate_bp[asset_class]
        loss = [
            notional * rate * BP * params.days_late[j] + params.fixed_cost
            for j in range(len(params.reasons))
        ]
    ep = p_fail * sum(q[j] * loss[j] for j in range(len(loss)))
    out: dict = {"ep": ep, "loss": loss}
    for i, a in enumerate(params.actions):
        epa = p_fail * sum(q[j] * params.eff[i, j] * loss[j] for j in range(len(loss)))
        k = 0.0 if params.unit_money else params.cost_eur[i] + notional * params.cost_bp[i] * BP
        out[a] = {"epa": epa, "k": k, "nb": epa - k, "v": (epa - k) / params.hours[i]}
    return out
