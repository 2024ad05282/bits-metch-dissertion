# Stage 2 theory: three propositions (draft)

> **Draft written by Claude Code from the spec (section 0.1).** The student checks every step,
> rewrites it in their own words and verifies the references before citing them. Each
> proposition rests on a classic result: the claim of the dissertation is the formulation for
> settlement operations, the combination and the evaluation, not the mathematics.

**Notation.** For one trade: notional N, P = P(fail), reason distribution q = (q_r) over the
reasons r ∈ {ssi_problem, shortfall, unmatched, other}, loss L_r if the trade fails for reason
r, effectiveness E[a, r] = P(action a prevents the fail | reason r), action cost K_a and
analyst hours h_a. The expected penalty avoided is EPA_a = P Σ_r q_r E[a, r] L_r, the net benefit
NB_a = EPA_a − K_a, and V_a = NB_a / h_a. `no_action` has NB = 0. The cost model and its
assumptions are in `docs/stage2_assumptions.md`; the decision table is in
`docs/stage2_decision_table.md`.

---

## Proposition 1 (Bayes decision)

**Assumptions.**

1. P and q are the true conditional probabilities of a fail and of its reason given the trade's
   data (well-calibrated Stage 1 scores approximate this).
2. The cost model holds: if the trade fails for reason r and action a was taken, the fail is
   prevented with probability E[a, r], independently of everything else given r; a prevented
   fail costs nothing, an unprevented fail costs L_r; taking a costs K_a whatever happens.
3. Each trade is decided on its own (no capacity limit).

**Claim.** Choosing the action with the highest NB, with `no_action` at 0, maximises the
expected net saving of the trade, where the net saving is the penalty avoided minus the action
cost, relative to doing nothing.

**Proof.** Let S_a be the net saving of action a. With no action the trade costs L_R if it fails
(R is the random reason) and 0 otherwise, so the penalty avoided by a is L_R × 1{fail} ×
1{prevented}. By assumption 2, given a fail with reason r, prevention happens with probability
E[a, r]. Taking expectations with the tower rule:

E[S_a] = P(fail) × Σ_r P(r | fail) × E[a, r] × L_r − K_a = P Σ_r q_r E[a, r] L_r − K_a = NB_a.

The expected net saving of each available action is therefore exactly its NB (0 for
`no_action`), and picking the largest one maximises the expectation. ∎

**Remarks.**

- This is the Bayes decision rule of statistical decision theory; it is why Stage 1's
  calibration matters: NB is only the expected saving if P and q are calibrated.
- Decision rule 2 (`NA_NOT_WORTH`) is the case max_a NB_a ≤ 0 and rule 6 (`ACT_BEST_VALUE`) is
  the argmax. Rules 1 and 3–5 deliberately depart from the per-trade optimum: they buy human
  review for trades where the inputs of the calculation are least trustworthy (high value, low
  confidence, unexplained risk, cold start).
- The capacity limit is not part of this result. The engine is a two-step design (choose each
  action first, then rank within the hours budget); a joint optimisation in the final measures
  what the two steps lose.

**Test.** `tests/stage2/test_s2_cost.py` checks the formulas (worked example: EPA €168,
NB €148, V €592 per hour) and that the vectorised and scalar versions agree;
`tests/stage2/test_s2_engine.py::test_rule6_best_value_and_ties` checks that rule 6 takes the
argmax of NB.

---

## Proposition 2 (the naive rule is a special case)

**Naive rule.** Take the action mapped from the most likely reason (ssi_problem → fix_ssi,
shortfall → arrange_borrow, unmatched → chase_confirmation, other → escalate).

**Assumptions.**

1. Each direct action works only on its own reason: E[a(r), r] = e and E[a(r), r'] = 0 for
   r' ≠ r, with the same e > 0 for every direct action.
2. All direct actions have the same cost K.
3. Every reason has the same loss L.
4. Escalation is not used (it is not one of the candidate actions).

**Claim.** Whenever the expected-value rule acts, it picks the action of the most likely reason
among the reasons that have their own action, which is the naive rule's choice. If any
assumption fails, the two rules can disagree. The naive rule also never chooses `no_action`.

**Proof.** Under assumptions 1–3, NB_{a(r)} = P q_r e L − K for each reason r with a direct
action. This is strictly increasing in q_r, so the largest NB belongs to the reason with the
largest q_r among those reasons. The expected-value rule acts when that largest NB is positive,
and then it picks exactly that action. ∎

**When they disagree.** With escalation available (E[escalate, r] = 0.5 for every r), take
q = (0.30, 0.25, 0.25, 0.20): the naive rule picks fix_ssi, whose avoided penalty is
P × 0.30 × 0.8 × L = 0.24 P L, while escalation avoids P × 0.5 × L = 0.5 P L. With equal costs
the expected-value rule escalates. When the cause is uncertain, an action that works for every
cause beats a direct fix; this is contribution N1 and the ablation A4 measures it on the data.
The naive rule never says "No action", because it always maps the top reason to an action;
the expected-value rule closes a trade as `no_action` when no action is worth its cost.

**Tests.** `tests/stage2/test_s2_engine.py::test_prop2_agree_when_the_conditions_hold` (500
random reason distributions: the two rules agree on every trade) and
`::test_prop2_disagree_when_the_cause_is_uncertain` (the case above: escalation wins).

---

## Proposition 3 (greedy bound)

**Setting.** Fix a day and a budget. Tier 1 (`ESC_HIGH_VALUE`) is taken first; let H be the
hours left after tier 1. The remaining candidates are the other acting trades i, each with
hours h_i > 0 and NB_i > 0 (true by construction: rule 6 acts only if the best NB is positive,
and rules 3–5 require NB_escalate > 0). The greedy fill sorts them by NB_i / h_i, highest first,
and takes each item that still fits, skipping the others.

**Claim.** Greedy ≥ OPT − max_i NB_i, where OPT is the best possible total NB of a selection
with total hours ≤ H (the 0/1 knapsack optimum).

**Proof.** Sort the items by NB_i / h_i. Let k be the first item that does not fit when the items
are taken in order without skipping (the "critical item"), and let G_0 be the total NB of the
items before k. The fractional knapsack optimum takes the items before k plus a fraction of k,
and it is an upper bound on the 0/1 optimum (Dantzig, 1957): OPT ≤ OPT_LP ≤ G_0 + NB_k. The
greedy fill takes every item before k (they fit in order) and may add later items that fit, so
Greedy ≥ G_0 ≥ OPT − NB_k ≥ OPT − max_i NB_i. If every item fits, Greedy = OPT. ∎

**Remarks.** The bound is tight in the worst case but loose in practice here, because a single
trade's NB is small compared with a day's total. With hour values of 0.25 h and 0.5 h, the
greedy fill leaves less than 0.5 h unused on any day whose queue is not exhausted (a skipped
item is one that no longer fits).

**Tests.** `tests/stage2/test_s2_engine.py::test_exact_at_least_greedy_and_proposition3`
(random instances against `scipy.optimize.milp`); on every `s2_tune` day and budget the
Phase M5 exact-vs-greedy check (`capacity.exact_vs_greedy`, column `prop3_ok`); a failure means
a bug.

---

## References (starting points, to be verified before citing)

- Chow, C. K. (1970). On optimum recognition error and reject tradeoff. *IEEE Transactions on
  Information Theory*. [verify]
- Bertsimas, D., & Kallus, N. (2020). From predictive to prescriptive analytics. *Management
  Science*. [verify]
- Elmachtoub, A. N., & Grigas, P. (2022). Smart "predict, then optimize". *Management
  Science*. [verify]
- Dantzig, G. B. (1957). Discrete-variable extremum problems. *Operations Research*. [verify]
- Savage, L. J. (1951). The theory of statistical decision. *Journal of the American
  Statistical Association*. [verify]
