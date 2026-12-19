"""Component 4: the decision table with reason codes (label-free).

NB is computed for the four acting actions; the rules below are applied in order and the first
match wins. Every decision stores its reason code.

| # | Condition | Decision | Reason code |
|---|---|---|---|
| 1 | notional ≥ high-value limit and P(fail) ≥ ``high_value_min_p_fail`` | escalate (tier 1) | ESC_HIGH_VALUE |
| 2 | the highest NB among the four actions ≤ 0 | no_action | NA_NOT_WORTH |
| 3 | confidence is low and NB_escalate > 0 | escalate | ESC_LOW_CONFIDENCE |
| 4 | P(fail) ≥ ``unexplained_min_p_fail``, no kept rule fires, NB_escalate > 0 | escalate | ESC_UNEXPLAINED_RISK |
| 5 | cold_start, NB_escalate > 0 and ``cold_start_enabled`` | escalate | ESC_COLD_START |
| 6 | otherwise | the action with the highest NB (can be escalate) | ACT_BEST_VALUE |

A low-confidence trade with NB_escalate ≤ 0 falls through to rule 6 and gets
``needs_review = true``. Ties in NB go to the first action in the config order.

Tiers: 1 for ESC_HIGH_VALUE (ranked by EP), 2 for every other acting decision (ranked by the V of
its action: NB_escalate / hours for rules 3-5), 0 for no_action (never queued).

Ablation variants (spec M5.4, pre-registered definitions): A1 no evidence rules, A2 no
confidence scorer, A3 no cost calculator, A4 the action of the most likely reason, A5 rank by NB,
A6 no escalation rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from settlefail.stage2.config import ACTING, NO_ACTION, s2

ESC_HIGH_VALUE = "ESC_HIGH_VALUE"
NA_NOT_WORTH = "NA_NOT_WORTH"
ESC_LOW_CONFIDENCE = "ESC_LOW_CONFIDENCE"
ESC_UNEXPLAINED_RISK = "ESC_UNEXPLAINED_RISK"
ESC_COLD_START = "ESC_COLD_START"
ACT_BEST_VALUE = "ACT_BEST_VALUE"
REASON_CODES = (
    ESC_HIGH_VALUE,
    NA_NOT_WORTH,
    ESC_LOW_CONFIDENCE,
    ESC_UNEXPLAINED_RISK,
    ESC_COLD_START,
    ACT_BEST_VALUE,
)
ESCALATION_CODES = (ESC_HIGH_VALUE, ESC_LOW_CONFIDENCE, ESC_UNEXPLAINED_RISK, ESC_COLD_START)

# the table as data: the generated docs/stage2_decision_table.md is built from it
DECISION_TABLE = (
    (1, "notional ≥ high-value limit ({hv_limit}) and P(fail) ≥ {high_value_min_p_fail}",
     "escalate (tier 1, mandatory review)", ESC_HIGH_VALUE),
    (2, "the highest NB among the four acting actions ≤ 0", "no_action", NA_NOT_WORTH),
    (3, "confidence is low and NB_escalate > 0", "escalate", ESC_LOW_CONFIDENCE),
    (4, "P(fail) ≥ {unexplained_min_p_fail}, no kept rule fires, and NB_escalate > 0",
     "escalate", ESC_UNEXPLAINED_RISK),
    (5, "cold_start is true, NB_escalate > 0, and cold_start_enabled ({cold_start_enabled})",
     "escalate", ESC_COLD_START),
    (6, "otherwise", "the action with the highest NB (this can be escalate)", ACT_BEST_VALUE),
)  # fmt: skip


@dataclass(frozen=True)
class Variant:
    """The full engine or one ablation (spec M5.4)."""

    name: str = "full"
    use_rules: bool = True  # A1: rule support always none, decision rule 4 off
    use_scorer: bool = True  # A2: every trade medium, so decision rule 3 never fires
    unit_money: bool = False  # A3: losses 1 and costs 0 in the engine's values
    naive_action: bool = False  # A4: rules 2 and 6 use the action of the most likely reason
    rank_by: str = "v"  # A5: "nb" ranks tier 2 by NB instead of NB per hour
    escalation_rules: bool = True  # A6: decision rules 1, 3, 4 and 5 off


VARIANTS = {
    "full": Variant(),
    "A1": Variant("A1", use_rules=False),
    "A2": Variant("A2", use_scorer=False),
    "A3": Variant("A3", unit_money=True),
    "A4": Variant("A4", naive_action=True),
    "A5": Variant("A5", rank_by="nb"),
    "A6": Variant("A6", escalation_rules=False),
}


@dataclass(frozen=True)
class DecisionParams:
    actions: tuple[str, ...]  # the four acting actions, in NB column order
    reason_action: np.ndarray  # (R,) index into ``actions`` of each reason's mapped action
    hv_limit: float
    high_value_min_p_fail: float
    unexplained_min_p_fail: float
    cold_start_enabled: bool
    hours: np.ndarray  # (A,)

    @classmethod
    def from_config(cls, cfg, hv_limit: float) -> DecisionParams:
        s = s2(cfg)
        e = s["escalation"]
        reasons = cfg["targets"]["reason_classes"]
        return cls(
            actions=ACTING,
            reason_action=np.array([ACTING.index(s["reason_to_action"][r]) for r in reasons]),
            hv_limit=float(hv_limit),
            high_value_min_p_fail=float(e["high_value_min_p_fail"]),
            unexplained_min_p_fail=float(e["unexplained_min_p_fail"]),
            cold_start_enabled=bool(e["cold_start_enabled"]),
            hours=np.array([float(s["action_params"][a]["hours"]) for a in ACTING]),
        )

    @property
    def esc(self) -> int:
        return self.actions.index("escalate")


def decide(
    notional: np.ndarray,
    p_fail: np.ndarray,
    cold_start: np.ndarray,
    any_rule: np.ndarray,
    confidence: np.ndarray,
    r1: np.ndarray,
    nb: np.ndarray,
    ep: np.ndarray,
    params: DecisionParams,
    variant: Variant = VARIANTS["full"],
) -> pd.DataFrame:
    """Apply the decision table to arrays of trades.

    ``r1`` is the index of the most likely reason; ``nb`` has one column per acting action.
    Returns the action, reason code, tier, the chosen action's NB and V, its hours, the ranking
    value (EP for tier 1; V, or NB under A5, for tier 2) and ``needs_review``."""
    n = len(p_fail)
    rows = np.arange(n)
    esc = params.esc
    nb_esc = nb[:, esc]
    if variant.naive_action:
        best = params.reason_action[r1]
    else:
        best = np.argmax(nb, axis=1)  # first action on ties
    nb_best = nb[rows, best]
    low = np.asarray(confidence, dtype=object) == "low"
    on = variant.escalation_rules

    c1 = on & (notional >= params.hv_limit) & (p_fail >= params.high_value_min_p_fail)
    c2 = nb_best <= 0
    c3 = on & low & (nb_esc > 0)
    c4 = (
        on
        & variant.use_rules
        & (p_fail >= params.unexplained_min_p_fail)
        & ~np.asarray(any_rule, bool)
        & (nb_esc > 0)
    )
    c5 = on & params.cold_start_enabled & np.asarray(cold_start, bool) & (nb_esc > 0)
    code = np.select(
        [c1, c2, c3, c4, c5],
        [ESC_HIGH_VALUE, NA_NOT_WORTH, ESC_LOW_CONFIDENCE, ESC_UNEXPLAINED_RISK, ESC_COLD_START],
        ACT_BEST_VALUE,
    ).astype(object)

    act_idx = np.where(np.isin(code, ESCALATION_CODES), esc, best)
    acting = code != NA_NOT_WORTH
    action = np.where(acting, np.asarray(params.actions, dtype=object)[act_idx], NO_ACTION)
    nb_chosen = np.where(acting, nb[rows, act_idx], 0.0)
    hours = np.where(acting, params.hours[act_idx], 0.0)
    v_chosen = np.divide(nb_chosen, hours, out=np.zeros(n), where=hours > 0)
    tier = np.where(code == ESC_HIGH_VALUE, 1, np.where(acting, 2, 0))
    tier2_value = nb_chosen if variant.rank_by == "nb" else v_chosen
    rank_value = np.where(tier == 1, ep, np.where(tier == 2, tier2_value, np.nan))
    needs_review = (code == ACT_BEST_VALUE) & low
    return pd.DataFrame(
        {
            "action": action.astype(object),
            "reason_code": code,
            "tier": tier.astype(np.int8),
            "nb_chosen": nb_chosen,
            "v_chosen": v_chosen,
            "hours": hours,
            "rank_value": rank_value,
            "needs_review": needs_review,
        }
    )
