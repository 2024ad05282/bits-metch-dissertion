# Stage 2 decision table

*Generated from `src/settlefail/stage2/decision.py` and `configs/stage2.yaml` by `python -m settlefail.cli stage2-docs`; do not edit by hand. Config file hash (SHA-256, LF line endings): `443b4b5571ac8bb9`.*

NB is computed for the four acting actions (`docs/stage2_assumptions.md`), then the rules are applied in order and **the first match wins**. Every decision stores its reason code.

| # | condition | decision | reason code |
|---|---|---|---|
| 1 | notional ≥ high-value limit (EUR 49,753,716, the q0.995 of train notional) and P(fail) ≥ 0.05 | escalate (tier 1, mandatory review) | ESC_HIGH_VALUE |
| 2 | the highest NB among the four acting actions ≤ 0 | no_action | NA_NOT_WORTH |
| 3 | confidence is low and NB_escalate > 0 | escalate | ESC_LOW_CONFIDENCE |
| 4 | P(fail) ≥ 0.25, no kept rule fires, and NB_escalate > 0 | escalate | ESC_UNEXPLAINED_RISK |
| 5 | cold_start is true, NB_escalate > 0, and cold_start_enabled (true) | escalate | ESC_COLD_START |
| 6 | otherwise | the action with the highest NB (this can be escalate) | ACT_BEST_VALUE |

- A low-confidence trade with NB_escalate ≤ 0 falls through to rule 6 and is marked `needs_review = true` (the agent layer of the final routes it to human approval).
- Rule 1 also enforces the guardrail that a high-value trade is never closed as `no_action` automatically. Rule 2 is the proposal's "No action". Rules 1 and 3–5 are the explicit escalation logic. Rule 6 maximises net benefit.
- Ties in NB go to the first action in the order fix_ssi, arrange_borrow, chase_confirmation, escalate. Ties in the reason probabilities go to the first reason in the config order.

```mermaid
flowchart TD
    T["Trade: P(fail), reason mix q, notional, kept rules, confidence"] --> R1{"1: notional ≥ high-value limit<br/>and P(fail) ≥ 0.05?"}
    R1 -- yes --> E1["escalate, tier 1<br/>ESC_HIGH_VALUE"]
    R1 -- no --> R2{"2: highest NB of the<br/>four actions ≤ 0?"}
    R2 -- yes --> NA["no_action<br/>NA_NOT_WORTH"]
    R2 -- no --> R3{"3: confidence low<br/>and NB_escalate > 0?"}
    R3 -- yes --> E3["escalate<br/>ESC_LOW_CONFIDENCE"]
    R3 -- no --> R4{"4: P(fail) ≥ 0.25, no kept rule fires,<br/>NB_escalate > 0?"}
    R4 -- yes --> E4["escalate<br/>ESC_UNEXPLAINED_RISK"]
    R4 -- no --> R5{"5: cold start<br/>and NB_escalate > 0?"}
    R5 -- yes --> E5["escalate<br/>ESC_COLD_START"]
    R5 -- no --> A6["action with the highest NB<br/>ACT_BEST_VALUE<br/>needs_review if confidence is low"]
```

## Confidence score (input of rule 3)

| part | points |
|---|---|
| rule support agree / conflict / none | +2 / -2 / 0 |
| SHAP support agree / conflict / none | +1 / -1 / 0 |
| margin q(r1) − q(r2) ≥ 0.4 / < 0.15 | +1 / −1 |
| level | high if score ≥ 3, medium if ≥ 1, otherwise low |

## Capacity (after the decisions)

- Daily hours: H_day = budget × n_day × 0.25 h, for budgets 1%, 2%, 5% (primary 2%).
- Tier 1 (ESC_HIGH_VALUE) is queued first, by EP; then every other acting decision by V = NB / hours of its action (NB_escalate for rules 3–5). Greedy fill: take each item that fits in the hours left, skip the rest and keep going. no_action trades are never queued.
- Count check: every review counts as one trade, k = ⌈budget × n_day⌉.

## Ablation variants (pre-registered)

| id | variant | change |
|---|---|---|
| A1 | no evidence rules | rule support is always none; decision rule 4 off |
| A2 | no confidence scorer | every trade is medium; decision rule 3 off |
| A3 | no cost calculator | every loss set to 1 and every action cost to 0, so values and ranking ignore money (the simulator still counts real money) |
| A4 | the action of the most likely reason | decision rules 2 and 6 both use the action mapped from the most likely reason and that action's NB (rule 2: no_action if that NB ≤ 0; rule 6: that action, ranked by its V) instead of the highest NB over the four actions; the money calculation and the escalation rules 1, 3, 4 and 5 stay as in the full engine |
| A5 | rank by NB | within the hours budget, rank by NB instead of NB per hour (tiers kept) |
| A6 | no escalation rules | decision rules 1, 3, 4 and 5 off (rule 6 may still choose escalate by value) |
