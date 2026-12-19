"""Break-even explanations (N5, label-free).

NB_a is affine in the notional N and linear in P = P(fail):

    NB_a(N) = N × s_a + c_a,   s_a = P × Σ_r q_r E[a,r] rate × 1e-4 × D_r − cost_bp_a × 1e-4,
                               c_a = P × Σ_r q_r E[a,r] F − cost_eur_a
    NB_a(P) = P × A_a − K_a,   A_a = Σ_r q_r E[a,r] L_r,  K_a = the action cost at N

- **Break-even notional:** the N at which NB_a = 0 with everything else fixed, ``−c_a / s_a``
  when s_a > 0 (the action pays above it; 0 if it pays at any notional). It is infinite when
  s_a ≤ 0: the action never starts to pay as the notional grows (for example when its
  notional-based cost grows faster than its benefit).
- **Break-even P(fail):** ``K_a / A_a`` with the reason mix fixed (infinite when A_a = 0). A
  value above 1 means the action does not pay at this notional.
- For ``no_action`` trades, the lowest break-even notional over the four actions gives the
  sentence "Fix SSI would start to pay at a notional of about €5.9M".

These values explain decision rule 2 and the size of each NB; they do not replay the table.
"""

from __future__ import annotations

import numpy as np

from settlefail.stage2.cost import BP, CostParams, losses, rates_for

ACTION_LABELS = {
    "fix_ssi": "Fix SSI",
    "arrange_borrow": "Arrange borrow",
    "chase_confirmation": "Chase confirmation",
    "escalate": "Escalate",
}


def break_even(notional, asset_class, p_fail, q, params: CostParams) -> tuple[np.ndarray, ...]:
    """(break-even notional, break-even P(fail)), each (n, A) in ``params.actions`` order."""
    n = np.asarray(notional, dtype=np.float64)
    p = np.asarray(p_fail, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    rate = rates_for(asset_class, params)
    qe = q[:, None, :] * params.eff[None, :, :]  # (n, A, R)
    slope = (
        p[:, None] * (qe * (rate[:, None, None] * BP * params.days_late[None, None, :])).sum(axis=2)
        - params.cost_bp[None, :] * BP
    )
    intercept = p[:, None] * qe.sum(axis=2) * params.fixed_cost - params.cost_eur[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        be_n = np.where(slope > 0, np.maximum(-intercept / slope, 0.0), np.inf)
    loss = losses(n, asset_class, params)  # (n, R)
    a = (qe * loss[:, None, :]).sum(axis=2)  # (n, A)
    k = params.cost_eur[None, :] + n[:, None] * params.cost_bp[None, :] * BP
    with np.errstate(divide="ignore", invalid="ignore"):
        be_p = np.where(a > 0, k / np.where(a > 0, a, 1.0), np.inf)
    return be_n, be_p


def eur_short(x: float) -> str:
    """€5.9M, €595k, €740."""
    if not np.isfinite(x):
        return "never"
    if x >= 1e9:
        return f"€{x / 1e9:.1f}bn"
    if x >= 1e6:
        return f"€{x / 1e6:.1f}M"
    if x >= 1e3:
        return f"€{x / 1e3:.0f}k"
    return f"€{x:.0f}"


def no_action_texts(be_n: np.ndarray, actions) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """For each row: the action with the lowest break-even notional, that notional, and the
    sentence for a no_action trade."""
    j = np.argmin(be_n, axis=1)
    low = be_n[np.arange(len(be_n)), j]
    names = np.asarray(actions, dtype=object)[j]
    texts = [
        f"{ACTION_LABELS.get(a, a)} would start to pay at a notional of about {eur_short(v)}"
        if np.isfinite(v)
        else "No action pays at any notional at this P(fail) and reason mix"
        for a, v in zip(names, low, strict=True)
    ]
    return names, low, texts


def scalar_break_even(notional: float, asset_class: str, p_fail: float, q, params: CostParams):
    """The same formulas for one trade with plain loops (the reference for the tests)."""
    rate = params.rate_bp[asset_class]
    out = {}
    for i, a in enumerate(params.actions):
        s = (
            sum(
                p_fail * q[j] * params.eff[i, j] * rate * BP * params.days_late[j]
                for j in range(len(q))
            )
            - params.cost_bp[i] * BP
        )
        c = sum(p_fail * q[j] * params.eff[i, j] * params.fixed_cost for j in range(len(q)))
        c -= params.cost_eur[i]
        be_n = max(-c / s, 0.0) if s > 0 else float("inf")
        loss = [
            notional * rate * BP * params.days_late[j] + params.fixed_cost for j in range(len(q))
        ]
        aa = sum(q[j] * params.eff[i, j] * loss[j] for j in range(len(q)))
        k = params.cost_eur[i] + notional * params.cost_bp[i] * BP
        out[a] = (be_n, k / aa if aa > 0 else float("inf"))
    return out
