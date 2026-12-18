# Stage 2 mid-term spec: the action engine and the mid-term report (M.Tech dissertation)

> **For Claude Code.** Continue in the **existing Stage 1 repository** (package `settlefail`). Do not start a new repository, and do not change Stage 1 code paths, models or outputs. If this text was pasted into the chat or attached, first save it verbatim as `docs/STAGE2_MIDTERM_SPEC.md` and commit it, so that later sessions can re-read it. Stage 1's rules (`docs/STAGE1_SPEC.md`, section 1) still apply.

> **Scope of this spec (mid-term).**
> - **Build now:** the deterministic action engine (components 1–5), its baselines and day simulator, preliminary results on `s2_tune` only, and a mid-term report that covers Stage 1 and then the engine.
> - **Later, with the full Stage 2 spec:** the agent layer (LangGraph, SLM notes, faithfulness checker, human approval, audit log), tuning, the holdout validation, the one-time test evaluation and the experiments.
> - Use the module names, config keys, report names and tags given here, so that the later phases can be added without rewriting anything.

---

## 0. Context (read first)

**Project title.** "Risk, cost and capacity-aware corrective-action algorithm for settlement fails, with validated evidence rules and explicit escalation logic."

**Stage 2 is the headline contribution.** For each trade, at the prediction cut-off before its intended settlement date, recommend one of five corrective actions and a priority rank that maximise the expected penalty avoided within a fixed daily analyst capacity. Each recommendation can be explained from the trade's own data.

**The five actions and their ground-truth labels.** The labels are used for evaluation only, never as inputs:

| Ground truth in the dataset | Action label |
|---|---|
| `failed = 1`, `fail_reason = ssi_problem` | `fix_ssi` (Fix SSI) |
| `failed = 1`, `fail_reason = shortfall` | `arrange_borrow` (Arrange a borrow) |
| `failed = 1`, `fail_reason = unmatched` | `chase_confirmation` (Chase confirmation) |
| `failed = 1`, `fail_reason = other` | `escalate` (Escalate to operations) |
| `failed = 0` (flagged by Stage 1 but settles) | `no_action` (No action needed) |

**The six components (from the proposal).** Components 1–5 are built in this scope:

1. **Evidence rules.** Map trade attributes to failure causes. Each rule is validated on train by its precision, with a Wilson 95% CI, and weak rules are dropped.
2. **Confidence scorer.** Combines rule evidence, SHAP direction and the margin between the top two reason probabilities into high, medium or low confidence.
3. **Cost calculator.** Expected penalty = notional × CSDR daily rate for the asset class × expected days late × P(fail). Action cost, action effectiveness and analyst time per action are configurable.
4. **Decision logic.** Picks the action with the highest net benefit (expected penalty avoided minus action cost). It returns "No action" when no action has a positive net benefit, and "Escalate" when confidence is low or the notional exceeds a limit. The full decision table is in Phase 3.
5. **Capacity prioritiser.** Ranks trades by net benefit per analyst hour and fills the daily review budget (greedy knapsack).
6. **Agentic orchestration (LangGraph):** later, with the full Stage 2 spec.

**No language model is used in this scope.** Components 1–5 are plain, deterministic Python. In the final, language models will only write notes: they never compute money, choose actions, change ranks or override business rules.

**Stage 2 objectives (from the proposal):**

| Objective | Primary metrics | In this scope |
|---|---|---|
| O3. Action engine (headline) | Action macro-F1 and per-action recall against the ground-truth labels; fails prevented and penalty avoided at 1%, 2% and 5% daily review budgets, vs risk-only ranking, static rules and multi-class XGBoost | Preliminary results on `s2_tune` |
| O4. Agent and SLM notes | Faithfulness of action notes; latency and cost per 1,000 trades | Later (agent layer) |
| O5. Operational efficiency | Analyst hours per prevented fail; share of flagged trades safely closed as "No action"; escalation rate | Preliminary results on `s2_tune` |

A method that does not beat its baseline is reported as a finding, not hidden.

**What the dataset does not contain.** The cost model needs the items below, so each one becomes a documented assumption:

- **Days late.** There is no actual-settlement-date column. `settle_date` is the intended settlement date.
- **Currency.** Treat notional as EUR.
- **Actions.** The cost, effectiveness and analyst time of each action.
- **Penalty mechanics.** The dataset README lists them as out of scope.

"Penalty avoided" and "fails prevented" are therefore **simulated expected values under stated assumptions**, never observed outcomes. Every report must say this.

**Penalty rates.** The proposal cites Commission Delegated Regulation (EU) 2017/389: 1.0 bp per day for liquid shares, 0.2 bp for corporate bonds and 0.1 bp for government bonds.

- ESMA's technical advice of November 2024 proposed higher rates. When this spec was written, no act amending 2017/389 could be confirmed. The student checks EUR-Lex before the final write-up, and updates the config if an amendment applies.
- The ETF and repo rates are not in the proposal. Their config values are provisional and marked "to confirm".
- Never invent a rate.

**Inputs from Stage 1** (see `docs/stage2_contract.md`):

- `outputs/stage1/scores_{val_cal,test}.parquet`:
  - identifiers, `notional`, `asset_class`, `cpty_type`, `settlement_lag_bd`, `split`, `cold_start`
  - `p_fail_lr`, `p_fail_xgb`, `p_fail_tabpfn` (nullable), `p_fail_final`, `model_used`
  - `p_reason_{ssi_problem,shortfall,unmatched,other}`
  - `shap_top{1,2,3}_{feature,value,contrib}`
  - The val_cal scores are out-of-fold calibrated.
- `outputs/stage1/labels_{val_cal,test}.parquet`: `failed`, `fail_reason`, `scenario_mask`. Evaluation only.
- Raw features: join `data/processed/full/*.parquet` on `trade_id`.
- Train and val_tune have features and labels in `data/processed/full/`, but no Stage 1 scores.

Read `reports/stage1_summary.md`, `docs/decisions.md` and the Stage 1 verification record (`VERIFICATION.md`) before starting.

**A known shift between periods.** Stage 1's verification follow-up (decision D-039) found these rates:

| Period | Fail rate | ROC-AUC |
|---|---|---|
| val_cal | 2.31% | 0.851 |
| test, overall | 4.47% | 0.863 |
| test, months 22–23 | about 5.7% | — |

- ROC-AUC barely changes, so the ranking quality holds.
- Stage 2's money estimates use P(fail) directly, so the higher fail rate will matter in the final. The mid-term report states this as a known limitation.
- Re-check these rates from the Stage 1 files in Phase 0.

### 0.1 Research contributions and hypotheses (the dissertation's novelty)

The novelty lies in how the parts are formulated, combined and evaluated, not in any single technique. Every contribution must be built, tested and reported. Each one has a test that removes or varies it, and nothing is claimed without its test.

| # | Contribution | Built in | Mid-term evidence (`s2_tune`, preliminary) | Final evidence (test) |
|---|---|---|---|---|
| N1 | Action choice by expected value over the whole reason distribution, instead of "most likely reason → its action" | `cost.py`, `decision.py` | Ablation A4 preview; Proposition 2 tests | RH2 |
| N2 | Prioritisation by net benefit per analyst hour within a hard daily hours budget (a knapsack) | `capacity.py` | Ablation A5 preview; exact vs greedy; Proposition 3 check | RH3 |
| N3 | Explicit "No action" and escalation outcomes with reason codes: a reject option for operations | `decision.py` | Escalation check; ablation A6 preview; O5 metrics | RH4 |
| N4 | Pre-registered evidence rules, validated with Wilson CIs and used as an independent check on the model (agree, conflict, unexplained risk) | `rules.py`, `rule_validation.py`, `confidence.py` | Rule validation on train; confidence and rule–model agreement checks | RH5 |
| N5 | Break-even explanations: for each trade, the notional and the P(fail) at which each action starts to pay | `explain.py` | Unit tests; worked trades | — |
| N6 | Decision stability when the assumptions change, and a robust (minimax-regret) variant | later | — | Flip rates; robust vs frozen engine |
| N7 | Shift-aware operation: a time-respecting monthly base-rate update | later | — | Base-rate experiment |
| N8 | SLM action notes with an automatic, mutation-tested faithfulness checker (the proposal's contribution C3) | later (agent layer) | — | O4 |
| N9 | Evaluation in money and analyst hours with a day-by-day simulator, including assumptions the engine got wrong | `simulate.py` | Engine vs baselines on `s2_tune` | RH1, RH6; misspecified mode |

**Research hypotheses.** They are pre-registered at checkpoint 2 in this scope and tested once on test in the final. In this scope they get previews on `s2_tune` only, never verdicts. They are called RH, so that they are not confused with the dataset's hard cases H1–H4.

- **RH1 (primary).** At the 2% budget, the engine's daily penalty avoided is higher than risk-only ranking's.
- **RH2.** Choosing the action by expected value gives a higher daily net saving than choosing the action of the most likely reason (full engine vs ablation A4, 2% budget).
- **RH3.** Within the same hours, ranking by net benefit per hour gives a higher daily net saving than ranking by net benefit (full engine vs ablation A5, 2% budget).
- **RH4 (reject option).** Among failed trades, the model's most likely reason is right less often on trades escalated by decision rules 3–4 than on trades decided by rule 6. In other words, the escalation logic sends to people the trades whose cause is hardest to guess.
- **RH5.** Among failed trades, reason accuracy rises from low to medium to high confidence. It is also higher when the kept rules agree with the model than when they conflict.
- **RH6 (robustness).** In misspecified mode (the engine keeps the frozen assumptions, and only the simulator changes them), the engine's daily penalty avoided at 2% stays above risk-only's in each of the eight ±50% scenarios.

**Test families** (for the final). Holm within each family, α = 0.05.
- RH1 is a single test with no correction (the primary hypothesis): a Wilcoxon signed-rank test across test days.
- RH2 and RH3 are part of the ablation family: the six ablations A1–A6, on daily net saving at 2%.
- Family D holds RH4 and RH5: the RH4 test, the RH5 trend test and the RH5 agree-vs-conflict test.
- Family E holds RH6: the eight misspecified scenarios.

A hypothesis is "supported" if its Holm-adjusted p < 0.05 and the effect goes in the predicted direction. Otherwise it is "not supported", and the report says whether the effect went the other way.

**Theory (`docs/stage2_theory.md`).** Claude Code drafts it; the student checks it and rewrites it in their own words. Each proposition gets a short proof and a test.
- **Proposition 1 (Bayes decision).** Assume P(fail) and q_r are the true probabilities given the trade's data (well-calibrated scores approximate this), and that the cost model of Phase 1 holds. Then, for each trade on its own, choosing the action with the highest NB (with `no_action` at 0) maximises the expected net saving. This is why Stage 1's calibration matters. The capacity limit is not part of this result: choosing each action first and then ranking is a two-step design, and a joint optimisation in the final measures what it loses.
- **Proposition 2 (the naive rule is a special case).** Suppose that each action works only on its own reason, all actions have the same cost and the same effectiveness, every reason has the same loss, and escalation is not used. Then, whenever the expected-value rule acts, it picks the action of the most likely reason among the reasons that have their own action: the naive rule's choice. If any condition fails, the two rules can disagree. The naive rule also never chooses `no_action`. Tests (Phase 3): one toy case where the two rules agree, and one where they disagree (an uncertain cause, where escalation wins).
- **Proposition 3 (greedy bound).** Take the trades outside tier 1 and the hours left after tier 1; every such trade has NB > 0. The greedy fill by NB per hour is within one trade's NB of the best possible selection: greedy ≥ optimum − the largest NB (the fractional-knapsack bound). Test: this holds on every `s2_tune` day against the exact solver (Phase M5), and again on test in the final.

**Positioning.** Each proposition rests on a classic result. The claim is the formulation for settlement operations, the combination and the evaluation, not the mathematics. Starting references, to be checked before citing:
- Chow (1970), on the reject option (IEEE Transactions on Information Theory): RH4
- Bertsimas and Kallus (2020), "From predictive to prescriptive analytics" (Management Science): N1, N9
- Elmachtoub and Grigas (2022), "Smart 'predict, then optimize'" (Management Science): N1, Proposition 1
- Dantzig (1957), on the greedy solution of the knapsack problem (Operations Research): Proposition 3
- Savage (1951), on minimax regret (Journal of the American Statistical Association): N6

**Never claim:**
- real euros saved: every money figure is a simulated expected value
- that the engine catches fails with no visible reason (hard case H4)
- that any single technique is new on its own
- that absolute numbers are real-world estimates: on synthetic data they are upper bounds
- any test result from `s2_tune` as a confirmed finding: it is preliminary

---

## 1. Non-negotiable rules (in addition to Stage 1's rules)

1. **Stage 1 is frozen.**
   - Do not retrain, retune, recalibrate or rescore Stage 1 models, and never edit `outputs/stage1/`.
   - If the contract is missing or broken, stop at checkpoint 1.
   - Stage 2 makes no TabPFN calls, and no calls to any other paid API. It uses the saved Stage 1 scores only.
2. **Label firewall.** The engine and the baselines' decision code never read `failed`, `fail_reason` or `scenario_mask`.
   - Labels are used only for:
     - validating the evidence rules (train, val_tune)
     - training the multi-class XGBoost baseline (train, val_tune)
     - simulation outcomes and evaluation on `s2_tune`
   - Enforce this in code: decision functions take a frame without label columns and raise if one is present.
   - A test checks that behaviour, and also scans the label-free modules for label column names: `rules.py`, `confidence.py`, `cost.py`, `decision.py`, `explain.py`, `capacity.py`, `engine.py` and `baselines.py`.
   - Code that needs labels lives in separate modules: `rule_validation.py`, `multiclass_xgb.py`, `oracle.py`, `simulate.py`, `metrics.py` and `experiments.py`.
3. **Notional.** `notional` stays forbidden as an ML input (Stage 1, rule 1). The cost calculator needs it by design, and that is the only place it is used.
4. **Data periods (mid-term scope).**
   - **Evidence rules** are validated on train (months 1–16). Val_tune (months 17–18) is used only to report their stability.
   - **`s2_tune`** (val_cal month 19) is used for every result in this scope.
   - **`s2_holdout`** (val_cal month 20) and **test** (months 21–24) are **not used** in this scope. While `stage2.scope` is `midterm`, `load_labels` and every `--period` option refuse them. The only exception is the structural check of Phase 0, which reads row counts, join status and overall fail rates (already published by Stage 1), and nothing else. They stay untouched for the final, so that its results remain honest.
   - **Feature-based thresholds** (quantiles of notional or volatility) are computed on train only.
5. **Pre-registration.**
   - Before any label-based Stage 2 run, commit the evidence-rule file, the keep criteria, the assumption values, the tuning grid, the hypotheses RH1–RH6 and the test families (section 0.1), and tag the commit `stage2-prereg`.
   - Any later change is a deviation. Log it in `docs/decisions.md` with the reason, and keep the pre-registered version's results in the report as well.
   - The test families never change after any test result has been seen. (Stage 1 changed a Holm grouping after seeing test results, decision D-038. Stage 2 must not repeat this.)
6. **No generator code and no `truth/` folder.**
   - Evidence rules come from domain knowledge.
   - `scenario_mask` may be decoded only if the dataset README or its `reports/` files document the bit mapping. Never decode it from generator code.
7. **Assumptions live in config, with a source.**
   - Every cost, effectiveness value, analyst time, days-late value, penalty rate and limit lives in `configs/stage2.yaml`.
   - Each value has a `source` field: a regulation citation, "assumption" or "to confirm".
   - `docs/stage2_assumptions.md` is generated from the config, never written by hand.
8. **No language models and no external APIs in this scope.** Trade data is never sent anywhere.
9. **Determinism.**
   - The engine and the simulator are deterministic, given the inputs and the config.
   - The simulator uses expected values, not random draws.
   - Seeded randomness is allowed only for the static-rules tie-break, the random baseline and sampling.
10. **Stage 1 rules still apply:**
    - no invented numbers
    - secrets stay in `.env`
    - keep the decision log
    - git stays local
    - the code stays Windows-friendly
11. **Pinned runs.**
    - Commit the code before every run whose results go into a report, so that the run manifest pins the exact git hash.
    - Manifests also list the input files with checksums.
    - The mid-term report is built only from pinned runs.
    - In Stage 1, most manifests could not pin the code. Stage 2 must not repeat this.

---

## 2. How to work

- **Phases.** Work phase by phase through Phases 0–4 and M5. Each phase has a definition of done (DoD). Run everything in dev mode first, then in full mode.
- **After each phase:**
  - run `pytest` and `ruff`
  - update `PROGRESS.md` (add a Stage 2 section)
  - commit as `stage2 phase N: <summary>`
  - give the student a short plain-language summary (Hinglish or simple English)
- **Dev mode for Stage 2** uses the first `stage2.dev.days_per_period` settlement days of each period.
- **Long jobs** run in the background with progress logs. State the expected runtime before starting.
- **Stop and ask the student only at these checkpoints:**
  1. Any of these:
     - Stage 1 is not frozen: there is no `stage1-freeze` tag, or no `outputs/TEST_EVALUATED.lock`.
     - The contract fails validation.
     - The working tree has uncommitted files. List them, and ask whether to commit them first.
  2. **Pre-registration review** (Phase 2). Show the draft evidence rules, the keep criteria, the assumptions table, the confidence and escalation settings, the tuning grid, the hypotheses RH1–RH6 and the test families (section 0.1). The student may change values from domain knowledge. Wait for an explicit OK, then commit and tag `stage2-prereg`.
  3. Any deviation from this spec.
  4. **The mid-term report draft is ready** (Phase M5). Show the student the file and a short summary, apply their changes, then tag `stage2-midterm`.
- **Decisions to record in `docs/decisions.md` at the start**, each with the alternatives considered and the reason:
  - the mid-term scope: Phases 0–4 and M5 on `s2_tune` only; `s2_holdout` and test stay untouched until the final
  - in the final, tuning on val_cal month 19 and validating on month 20, because Stage 1 scores exist only for val_cal and test
  - choosing each action by its expected value over the reason distribution
  - the order of the decision table
  - an hours-based capacity derived from the proposal's review-share budgets, with a count-based check as secondary
  - an expected-value simulator instead of Monte Carlo
  - the penalty rates, and the ETF and repo assumptions
  - the assumption that the bank bears the penalty of every fail (an upper bound)
  - the extra expected-loss comparison
  - the minimum P(fail) for high-value escalation. The proposal escalates when notional exceeds a limit. Without a minimum risk, large but safe trades would use up review capacity.
  - `s2_tune` and `s2_holdout` are adjacent months with no gap between them. They share no trades, and Stage 2 tunes only a few thresholds, so no gap is added.
  - a minor limitation: Stage 1 cross-fitted its calibration over both val_cal months and chose its thresholds on both. Month-19 scores therefore carry a little information from month-20 labels.
  - month 20 is shorter than month 19, because Stage 1 dropped the last 5 business days before the test boundary

---

## 3. Repository additions (this scope)

```
configs/stage2.yaml            # Stage 2 parameters; merged by the config loader, dev overrides in dev.yaml
configs/stage2_rules.yaml      # evidence rules + keep criteria (pre-registered)
docs/STAGE2_MIDTERM_SPEC.md    # this file
docs/stage2_assumptions.md     # generated from configs/stage2.yaml
docs/stage2_decision_table.md  # generated from code + config
docs/stage2_preregistration.md # what was pre-registered, with the config hash
docs/stage2_theory.md          # propositions 1-3 with proofs (draft for the student)
src/settlefail/stage2/
    io.py           load contract + features, schema checks, label firewall, scope guard, day grouping
    rules.py        rule language + rule evaluation (no labels)
    rule_validation.py  Wilson CIs, chi-square, keep criteria (uses train/val_tune labels)
    confidence.py
    cost.py
    decision.py     decision table + reason codes
    explain.py      break-even notional and P(fail) per action (no labels)
    capacity.py     daily budget, tiers, greedy knapsack, exact solver
    engine.py       components 1-5 on a frame -> decisions
    baselines.py    risk-only, static rules, expected-loss, random (no labels)
    multiclass_xgb.py  multi-class XGBoost baseline (training uses labels; scoring does not)
    oracle.py       label-based ceiling, evaluation only
    simulate.py     day simulator
    metrics.py      classification view, simulation metrics, confidence and escalation checks
    experiments.py  ablation preview, exact vs greedy
    report.py       07 report, preliminary report, mid-term report
tests/stage2/
reports/  07_evidence_rules.md, stage2_preliminary.md, midterm_report.md (+ figures/, tables/)
outputs/stage2/                # git-ignored: decisions, simulations
```

Later phases (full Stage 2 spec) add `tuning.py`, `queue.py` and `agent/`.

Reuse the Stage 1 utilities instead of copying them: the config loader, run manifests, the day-blocked bootstrap, Holm correction, the statistical tests and the plotting style.

---

## 4. Configuration

### `configs/stage2.yaml` (starting values)

```yaml
stage2:
  scope: midterm                           # midterm: s2_tune only (this spec); the full Stage 2 spec sets final
  inputs:
    contract_dir: outputs/stage1
    features_dir: data/processed/full
    p_fail_column: p_fail_final            # engine input; the other p_fail columns are compared in the final
  periods:                                 # [first, last] trade month, inclusive, as in Stage 1
    day_col: settle_date
    s2_tune_months: [19, 19]               # val_cal month 19: every result in this scope
    s2_holdout_months: [20, 20]            # val_cal month 20: final only (refused while scope is midterm)
    test_months: [21, 24]                  # final only (refused while scope is midterm)
  dev:
    days_per_period: 5
  actions: [fix_ssi, arrange_borrow, chase_confirmation, escalate, no_action]
  reason_to_action:
    ssi_problem: fix_ssi
    shortfall: arrange_borrow
    unmatched: chase_confirmation
    other: escalate
  money:
    currency: {value: EUR, source: "assumption: the dataset has no currency column"}
    bank_bears_penalty: {value: true, source: "assumption: every fail costs the bank its penalty (upper bound)"}
    fail_fixed_cost_eur: {value: 0, source: "assumption: the proposal formula is penalty-only; varied in the final"}
  penalty_rate_bp_per_day:                 # CSDR cash penalty, in bp of notional per business day of fail
    equity:          {value: 1.0, source: "Reg (EU) 2017/389: shares with a liquid market (assumes every equity is liquid)"}
    corporate_bond:  {value: 0.2, source: "Reg (EU) 2017/389: non-sovereign debt"}
    government_bond: {value: 0.1, source: "Reg (EU) 2017/389: sovereign debt"}
    etf:             {value: 0.5, source: "to confirm: assumed residual 'other instruments' category"}
    repo:            {value: 0.1, source: "to confirm: assumed penalty on sovereign-bond collateral"}
  days_late_by_reason:                     # business days a fail lasts; assumption (no days-late column)
    ssi_problem: {value: 1, source: assumption}
    shortfall:   {value: 3, source: assumption}
    unmatched:   {value: 1, source: assumption}
    other:       {value: 3, source: assumption}
  action_params:                           # assumptions for the student to confirm (no confidential data)
    fix_ssi:            {hours: 0.25, cost_eur: 20, cost_bp_notional: 0.0, source: assumption}
    arrange_borrow:     {hours: 0.50, cost_eur: 50, cost_bp_notional: 0.2, source: "assumption: fixed cost + lending-fee proxy"}
    chase_confirmation: {hours: 0.25, cost_eur: 10, cost_bp_notional: 0.0, source: assumption}
    escalate:           {hours: 0.50, cost_eur: 50, cost_bp_notional: 0.0, source: assumption}
    no_action:          {hours: 0.0,  cost_eur: 0,  cost_bp_notional: 0.0, source: definition}
  effectiveness:                           # P(action prevents the fail | true reason); assumption
    fix_ssi:            {ssi_problem: 0.85, shortfall: 0.00, unmatched: 0.00, other: 0.00}
    arrange_borrow:     {ssi_problem: 0.00, shortfall: 0.75, unmatched: 0.00, other: 0.00}
    chase_confirmation: {ssi_problem: 0.00, shortfall: 0.00, unmatched: 0.80, other: 0.00}
    escalate:           {ssi_problem: 0.50, shortfall: 0.50, unmatched: 0.50, other: 0.50}
  capacity:
    budgets: [0.01, 0.02, 0.05]            # the proposal's daily review budgets
    primary_budget: 0.02
    reference_hours_per_review: 0.25       # H_day = budget × n_day × this
    count_budget_check: true               # secondary: every review counts as one trade
  confidence:
    points: {rule_agree: 2, rule_conflict: -2, shap_agree: 1, shap_conflict: -1}
    margin_high: 0.40                      # +1 point if the top-two reason margin is at least this
    margin_low: 0.15                       # -1 point if the margin is below this
    high_min_score: 3
    medium_min_score: 1
    feature_cause_map:                     # domain knowledge; unlisted features count as general risk
      ssi_problem: [ssi_match_status, ssi_age_days]
      shortfall: [obligation_coverage_ratio, chain_depth]
      unmatched: [hours_to_confirmation, amendment_count, allocation_delay_hrs,
                  instruction_hour_bucket, abs_price_deviation_bps]
      other: [holiday_in_settlement_window, is_cross_border, corporate_action_in_window,
              is_period_end, market_volatility_level]
  escalation:
    high_value_notional_quantile: 0.995    # quantile of train notional
    high_value_min_p_fail: 0.05
    unexplained_min_p_fail: 0.25
    cold_start_enabled: true
  tuning:                                  # pre-registered now; used in the final, on s2_tune only
    objective: net_saving_at_primary_budget
    max_escalation_share: 0.30             # of reviewed trades
    grid:
      high_value_notional_quantile: [0.99, 0.995, 0.999]
      unexplained_min_p_fail: [0.15, 0.25, 0.35]
      margin_high_low: [[0.30, 0.10], [0.40, 0.15], [0.50, 0.20]]
  flagged_threshold: f1_max                # Stage 1's F1-maximising threshold for p_fail_final
  static_rules:                            # baseline: single conditions, fixed priority, no P(fail), no notional
    tie_break_seeds: [0, 1, 2, 3, 4]
    rules:
      - {priority: 1, action: fix_ssi, any: [{col: ssi_match_status, op: in, value: [mismatch, missing]}]}
      - {priority: 2, action: arrange_borrow, any: [{col: obligation_coverage_ratio, op: "<", value: 1.0}]}
      - {priority: 3, action: chase_confirmation, any: [{col: hours_to_confirmation, op: ">", value: 24},
                                                         {col: hours_to_confirmation, op: isnull},
                                                         {col: amendment_count, op: ">=", value: 2}]}
      - {priority: 4, action: escalate, all: [{col: holiday_in_settlement_window, op: "==", value: 1},
                                              {col: is_cross_border, op: "==", value: 1}]}
  multiclass_xgb:
    optuna_trials: 20                      # dev: 5
  stats:
    bootstrap_B: 1000                      # dev: 200
    alpha: 0.05
  # The final's experiments: pre-registered now, used later
  sensitivity:
    factors: [0.5, 1.5]
    groups: [penalty_rate, days_late, action_cost, effectiveness]
    modes: [consistent, misspecified]
    fail_fixed_cost_eur: [0, 100, 250]
  reason_mix:
    target_fail_share: {shortfall: 0.60}
  t_plus_1:
    effectiveness_multiplier: {value: 0.7, source: assumption}
  # The agent settings are added with the agent layer (full Stage 2 spec)
```

### `configs/stage2_rules.yaml` (draft for pre-registration)

The thresholds below come from general settlement-operations practice. The student confirms or edits them at checkpoint 2, before any validation run.

```yaml
keep_criteria:                    # pre-registered; applied on train
  min_fired_fails: 300
  min_precision_lower: 0.50       # Wilson 95% lower bound of cause precision
  min_lift_lower: 1.5             # that lower bound ÷ the cause's base share among fails
rules:
  - id: SSI_STATUS
    cause: ssi_problem
    all: [{col: ssi_match_status, op: in, value: [mismatch, missing]}]
    rationale: "Instructions that are missing or do not match cannot settle as instructed."
  - id: SSI_STALE
    cause: ssi_problem
    all: [{col: ssi_age_days, op: ">", value: 365}]
    rationale: "SSIs not re-verified for over a year are more likely to be out of date."
  - id: SHORT_COVERAGE
    cause: shortfall
    all: [{col: obligation_coverage_ratio, op: "<", value: 1.0}]
    rationale: "Less than the full amount owed is available or confirmed incoming."
  - id: SHORT_CHAIN
    cause: shortfall
    all: [{col: chain_depth, op: ">=", value: 2}]
    rationale: "Delivery depends on two or more upstream trades settling first."
  - id: UNM_LATE_CONFIRM
    cause: unmatched
    all: [{col: hours_to_confirmation, op: ">", value: 24}]
    rationale: "No counterparty confirmation within a day of execution."
  - id: UNM_NO_CONFIRM
    cause: unmatched
    all: [{col: hours_to_confirmation, op: isnull}]
    rationale: "No confirmation by the cut-off. Keep only if the Stage 1 audit shows that a null means this."
  - id: UNM_AMENDMENTS
    cause: unmatched
    all: [{col: amendment_count, op: ">=", value: 2}]
    rationale: "Repeated amendments leave the two sides with different versions of the instruction."
  - id: UNM_LATE_ALLOCATION
    cause: unmatched
    all: [{col: allocation_delay_hrs, op: ">", value: 8}]
    rationale: "Block allocation not completed within the trading day."
  - id: UNM_LATE_INSTRUCTION
    cause: unmatched
    all: [{col: instruction_hour_bucket, op: in, value: [late, overnight]}]
    rationale: "Instructions sent after market cut-offs miss the matching window."
  - id: UNM_PRICE_GAP
    cause: unmatched
    all: [{col: abs_price_deviation_bps, op: ">", value: 50}]
    rationale: "Large price differences break matching tolerances."
  - id: OTH_HOLIDAY_XBORDER
    cause: other
    all: [{col: holiday_in_settlement_window, op: "==", value: 1}, {col: is_cross_border, op: "==", value: 1}]
    rationale: "Cross-border settlement across a market holiday."
  - id: OTH_CORP_ACTION
    cause: other
    all: [{col: corporate_action_in_window, op: "==", value: 1}]
    rationale: "A corporate-action date falls inside the settlement window."
  - id: OTH_PERIOD_END_STRESS
    cause: other
    all: [{col: is_period_end, op: "==", value: 1}, {col: market_volatility_level, op: ">", value: {quantile: 0.90}}]
    rationale: "A period-end with high market volatility strains settlement capacity."
```

**Rule-language notes:**
- `{quantile: q}` values are computed on the train feature distribution only.
- A comparison with a null value returns false, so a rule never fires on a null by accident. Use `isnull` to test for nulls explicitly.
- Before checkpoint 2, check every category value used in a rule against the data (for example, the values of `instruction_hour_bucket`), and report any mismatch at the checkpoint.

---

## 5. Phases

**Phase map:**

| Phase | Output | Objective |
|---|---|---|
| 0 | Stage 2 skeleton; Stage 1 contract checked; scope guard | — |
| 1 | Inputs, cost calculator, assumptions doc | O3 |
| 2 | Pre-registration; validated evidence rules (`07_evidence_rules.md`) | O3 |
| 3 | Confidence, decision table, capacity, break-even explanations: the full engine; theory draft | O3, O5 |
| 4 | Baselines, day simulator, metrics on `s2_tune` | O3, O5 |
| M5 | Preliminary results (`stage2_preliminary.md`) and the mid-term report (`midterm_report.md`) | O3, O5 |

### Phase 0: Stage 2 bootstrap and Stage 1 check

1. **Confirm the Stage 1 state.** If anything below is missing, stop at checkpoint 1.
   - The working tree is clean.
   - The tags `stage1-freeze` and `stage1-v1.0` exist. Later Stage 1 tags, such as `stage1-v1.1`, are fine if no file in `outputs/stage1/` changed.
   - `outputs/TEST_EVALUATED.lock` exists.
   - The contract files exist, and the contract-schema test passes.

   Then save `outputs/stage2/stage1_inputs.json` with the Stage 1 commit hash and a checksum of every contract file. Every Stage 2 run checks these checksums, and stops if a contract file has changed.
2. **Validate the contract for Stage 2 use.** Write the results to `reports/tables/stage2_input_check.csv`:
   - every `p_fail_*` is in [0, 1], and `p_fail_final` is non-null for every row
   - the four `p_reason_*` columns sum to 1 (±1e-6)
   - the SHAP columns are present, and their feature names are among the 20 features
   - the join with `data/processed/full/{val_cal,test}.parquet` on `trade_id` is one-to-one and loses no rows
   - **structural label check** (`check_label_files()`, counts only): the labels join one-to-one, `fail_reason` is null if and only if `failed = 0`, and rows and fail rate per split match Stage 1's `split_summary.csv`
   - the fail rate and reason mix of `s2_tune`. Every later report shows them next to its results, because the money totals scale with them. Those of `s2_holdout` and test are reported only in the final.
3. **Flagged threshold.** Find Stage 1's F1-maximising threshold for `p_fail_final` on val_cal in the Stage 1 artifacts. If none was saved for `p_fail_final`, compute it on val_cal and record that.
4. **Skeleton.** Add the package skeleton, the configs (with `scope: midterm`) and the CLI commands (section 6), including `stage2-check`. Implement the scope guard of rule 4 and test it. Extend `CLAUDE.md` with the Stage 2 rules and commands.

**DoD:** `stage2-check` passes on the full contract; the scope guard is tested; the tests pass; the phase is committed.

### Phase 1: Inputs, cost calculator and assumptions

1. **Inputs (`io.py`).**
   - `load_period(period)` returns the engine inputs: the contract columns plus the 20 features, with no labels.
   - `load_labels(period)` returns the labels separately, and refuses `s2_holdout` and test while the scope is `midterm`.
   - The day key is `settle_date`. Compute the daily trade count `n_day` per period.
   - Periods are cut by trade month, as in Stage 1, so the first and last days of a period can be partial. Keep them, and report `n_day` per day.
2. **Cost calculator (`cost.py`), vectorised.** For a trade with notional `N`, asset class `c`, `P = P(fail)` and `q_r = P(reason r | fail)`:
   - loss if it fails for reason r: `L_r = N × rate_bp(c) × 1e-4 × D_r + fail_fixed_cost_eur`
   - expected penalty with no action: `EP = P × Σ_r q_r × L_r`
   - expected penalty avoided by action a: `EPA_a = P × Σ_r q_r × E[a, r] × L_r`
   - action cost: `K_a = cost_eur_a + N × cost_bp_notional_a × 1e-4`
   - net benefit: `NB_a = EPA_a − K_a`
   - value per analyst hour: `V_a = NB_a / hours_a`

   The expectation runs over the whole reason distribution, not just the most likely reason. When the cause is uncertain, an escalation (which works for any cause) can therefore win over a direct fix.
3. **Assumptions document.** Generate `docs/stage2_assumptions.md` from the config, with columns: parameter, value, unit, source, and the ±50% range used in the final's sensitivity analysis.
4. **Tests:**
   - The worked example from the design discussion:
     - inputs: N = €5,000,000 equity at 1 bp; `D_ssi_problem` = 2; P = 0.30; q = (0.70, 0.05, 0.10, 0.15); E[fix_ssi, ssi_problem] = 0.8; cost €20; 0.25 h
     - expected outputs: `EPA_fix_ssi` = €168, `NB` = €148, `V` = €592 per hour
     - the test sets these values explicitly instead of reading the config defaults
   - bp units, null handling, and a check that the vectorised version equals a simple scalar version
   - the label-firewall test

**DoD:** the cost module and its tests; the assumptions doc is generated; the phase is committed.

### Phase 2: Evidence rules → `reports/07_evidence_rules.md`

1. **Rule language.** Write `configs/stage2_rules.yaml` from domain knowledge (draft in section 4).
   - Implement a small, safe rule language with no `eval`: `all`/`any` lists of clauses, each with `col`, `op` and `value`.
   - Allowed operators: `==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not_in`, `isnull`, `notnull`.
   - Validate every column name (it must be one of the 20 features) and every category value.
2. **Checkpoint 2 (pre-registration).** Show the student:
   - the rule table (id, cause, condition, rationale) and the keep criteria
   - the assumptions table
   - the confidence and escalation settings
   - the tuning grid (used in the final)
   - the hypotheses RH1–RH6 and the test families (section 0.1)

   After an explicit OK, write `docs/stage2_preregistration.md` (everything above, with the config hash), commit, and tag `stage2-prereg`.
3. **Validate on train** (all rows). For each rule, compute:
   - **support:** trades where the rule fires, and failed trades where it fires
   - **fail rate** when it fires vs when it does not, and the fail-rate lift
   - **cause precision:** among failed trades where the rule fires, the share whose `fail_reason` is the rule's cause, with a Wilson 95% CI (`statsmodels` `proportion_confint`, `method="wilson"`)
   - **base share** of the cause among all fails, and the lift of the CI lower bound over it
   - **cause coverage:** the share of that cause's fails where the rule fires
   - a **chi-square test** of rule firing × `fail_reason` among failed trades, with Cramér's V, and Holm correction across rules
4. **Keep rule.** Keep a rule only if all the pre-registered criteria hold: fired fails ≥ `min_fired_fails`, Wilson lower bound ≥ `min_precision_lower`, and lower bound ÷ base share ≥ `min_lift_lower`. The engine uses kept rules only.
5. **Stability.** Compute the same table on val_tune, for reporting only. Do not re-select rules from it.
6. **Also report:**
   - a co-firing matrix (how often rules for different causes fire together)
   - the share of fails where no kept rule fires
   - each cause's coverage by the kept set

**DoD:** the report has the full table (kept and dropped rules), the stability table and the decisions; `outputs/stage2/rules_kept.json` is saved; the phase is committed.

### Phase 3: Confidence, decision logic and capacity → the full engine (no labels)

**Confidence scorer (`confidence.py`).** Let r1 be the most likely reason, and let m = q(r1) − q(r2) be the margin over the second most likely one.

- **Rule support:**
  - `agree` if a kept rule for r1 fires
  - `conflict` if kept rules fire only for other causes
  - `none` otherwise
- **SHAP support.** Map each top-3 SHAP feature with a positive contribution to a cause, using `feature_cause_map`:
  - `agree` if any of them maps to r1
  - `conflict` if they map only to other causes
  - `none` if none of them maps to a cause (general-risk features)
- **Score:** points(rule support) + points(SHAP support) + 1 if m ≥ `margin_high`, or − 1 if m < `margin_low`.
- **Level:** `high` if score ≥ `high_min_score`; `medium` if score ≥ `medium_min_score`; otherwise `low`.

The SHAP values come from Stage 1's XGBoost, even when `model_used` is TabPFN. Say so in the report.

**Decision logic (`decision.py`).** Compute NB for the four acting actions, then apply the rules below in order; the first match wins. Every decision stores its reason code.

| # | Condition | Decision | Reason code |
|---|---|---|---|
| 1 | notional ≥ high-value limit and P(fail) ≥ `high_value_min_p_fail` | escalate (tier 1, mandatory review) | `ESC_HIGH_VALUE` |
| 2 | the highest NB among the four actions ≤ 0 | no_action | `NA_NOT_WORTH` |
| 3 | confidence is low and NB_escalate > 0 | escalate | `ESC_LOW_CONFIDENCE` |
| 4 | P(fail) ≥ `unexplained_min_p_fail`, no kept rule fires, and NB_escalate > 0 | escalate | `ESC_UNEXPLAINED_RISK` |
| 5 | `cold_start` is true, NB_escalate > 0, and `cold_start_enabled` | escalate | `ESC_COLD_START` |
| 6 | otherwise | the action with the highest NB (this can be escalate) | `ACT_BEST_VALUE` |

How the table maps to the proposal:
- Rule 1 also enforces the guardrail that a high-value trade is never closed as "No action" automatically. The high-value limit is the train-notional quantile from the config.
- Rule 2 is the proposal's "No action".
- Rules 1 and 3–5 are the explicit escalation logic.
- Rule 6 maximises net benefit.

A low-confidence trade with NB_escalate ≤ 0 falls through to rule 6. Mark it `needs_review = true` in the decisions; the agent layer (final) will route such trades to human approval. Generate `docs/stage2_decision_table.md` from the code and the config.

**Capacity prioritiser (`capacity.py`).** For each day and budget b:
1. Capacity: `H_day = b × n_day × reference_hours_per_review`.
2. Ordering:
   - Tier 1 (`ESC_HIGH_VALUE`) comes first, ordered by EP, highest first.
   - Then every other trade with an acting decision, ordered by `V = NB / hours` of its chosen action, highest first. For escalations from rules 3–5, use NB_escalate.
3. Filling (greedy knapsack): walk down the list and take each item whose hours fit in the capacity that is left. Skip items that do not fit and keep going.
4. Items not taken are "not reviewed today". They keep their recommended action in the decision log.
5. Assert that the hours used never exceed `H_day`.
6. Secondary check (`count_budget_check`): each review counts as one trade, and k = ⌈b × n_day⌉.
7. Exact solution with `scipy.optimize.milp` per day, with tier 1 handled the same way, for the exact-vs-greedy check in Phase M5.

**Break-even explanations (`explain.py`, N5).** NB_a is affine in the notional and linear in P(fail), so each zero point has a closed form. For each trade and each acting action, compute:
- **the break-even notional:** the notional at which NB_a = 0, with everything else fixed. It is infinite when the action never pays at any notional, for example when its notional-based cost (`cost_bp_notional`) grows faster than its benefit.
- **the break-even P(fail):** the P(fail) at which NB_a = 0, with the reason mix fixed. A value above 1 means that the action does not pay at this notional.
- **for `no_action` trades:** the lowest break-even notional over the four actions, written like "Fix SSI would start to pay at a notional of about €5.9M".

These values explain rule 2 and the size of each NB; they do not replay the whole decision table. They go into the decisions file and the worked trades.

Tests:
- NB_a is zero at both break-even values (within €0.01).
- The scalar and the vectorised versions agree.
- With the Phase 1 worked example, `fix_ssi` breaks even at a notional of about €595,238 and a P(fail) of about 3.57%.

**Engine (`engine.py`).** `run_engine(inputs, params) → decisions`. Per trade, it outputs:
- rules fired, the confidence level and its parts
- EP, and NB for each action
- the break-even notional and the break-even P(fail) of each acting action
- the chosen action, the reason code, V, the tier and `needs_review`
- for each budget: whether the trade is selected, and its rank

Keep it vectorised: a full period should take minutes, not hours.

**Theory draft.** Write the first draft of `docs/stage2_theory.md`: Propositions 1–3 of section 0.1, each with its assumptions, a short proof and the test that checks it.

**Tests:**
- one test per decision-table row, plus rule precedence
- confidence points
- greedy filling never exceeds capacity
- tier 1 comes first
- the exact solver's total is at least the greedy total
- the same input always gives the same output
- Proposition 2: one toy case where the naive rule and the expected-value rule agree, and one where they disagree (an uncertain cause, where escalation wins)

**DoD:** the engine runs end to end on `s2_tune` without labels; the decision-table doc is generated; the theory draft exists, and the Proposition 2 tests pass; the phase is committed.

### Phase 4: Baselines, day simulator and metrics (on `s2_tune`)

**Decision methods.** Every method uses the same days and the same hour budgets. The methods that use Stage 1 outputs use the same ones.

| Method | Ranking | Action |
|---|---|---|
| Engine | tiers, then V (Phase 3) | decision table |
| Risk-only ranking (baseline) | P(fail), highest first | the action mapped from the most likely reason |
| Static rules (baseline) | rule priority, then a seeded random order (no P(fail), no notional); results averaged over 5 seeds | the action of the highest-priority static rule that fires; trades where no rule fires are not queued |
| Multi-class XGBoost (baseline) | 1 − P(no_action), highest first | the most likely of the four acting classes |
| Expected-loss ranking (extra comparison) | EP, highest first (uses notional) | the action mapped from the most likely reason |
| Random (floor) | seeded random order, averaged over the same 5 seeds | the action mapped from the most likely reason |
| Oracle (ceiling: uses labels, so it is not a method) | `(E × L − K) / hours` with the true reason, failing trades only | the correct action |

The expected-loss ranking is not in the proposal. It is added so that the report can show what the engine adds beyond simply weighting risk by money.

**Multi-class XGBoost baseline.**
- Five classes, built from the labels: `no_action` plus the four actions.
- Inputs: the 20 features, through `get_model_inputs()`.
- Trained on train with balanced sample weights. Tuned with Optuna (`multiclass_xgb.optuna_trials`) on val_tune, with multi-class log loss as the objective; also report macro-F1.
- Scores `s2_tune` now; the other periods are scored in the final.
- It never sees Stage 1 outputs or notional.
- In the classification view (below), its action is the most likely of all five classes, so it can say `no_action`.

**Day simulator (`simulate.py`).** For each day, method and budget, take the method's reviewed set. Using the true labels (`failed`, and `fail_reason` → r*):
- For each reviewed trade with an action that does fail:
  - expected fails prevented += E[a, r*]
  - penalty avoided += E[a, r*] × L_{r*}
- Reviewed trades that do not fail count as wasted reviews.
- Every reviewed trade adds its analyst hours and its action cost K_a.
- **Reference point:** the no-review penalty, i.e. the sum of L_{r*} over all failing trades.
- **Daily outputs:**
  - penalty avoided, and net saving (= penalty avoided − action costs)
  - expected fails prevented
  - hours used and wasted reviews
  - escalations
  - all of the above broken down per action

**Metrics (`metrics.py`).**
- **Simulation (O3, O5),** for each budget:
  - totals and daily means of penalty avoided, net saving and fails prevented
  - analyst hours per prevented fail
  - the wasted-review share
  - the escalation rate (the share of reviewed trades that are escalations)
  - the share of the oracle's penalty avoided
- **Classification view (O3).**
  - **Population F:** trades with `p_fail_final` ≥ Stage 1's F1-maximising threshold (the trades "flagged by Stage 1").
  - Every method gives one of the five actions for every trade in F, without the capacity step. Static rules give `no_action` when no rule fires; risk-only never gives `no_action`.
  - **Report:**
    - macro-F1 over the five classes, per-action precision and recall, and the confusion matrix
    - **cause-action accuracy:** among failed trades in F where the method acted, the share whose action matches the label; plus an escalation-tolerant version that also accepts escalate for any cause
    - **"No action" safety (O5):** the share of F the method closes as `no_action`, and the share of those that really settled
  - The report must explain that a value-based "No action" on a small failing trade lowers macro-F1 by design, which is why the money metrics are reported next to it.

**Sanity checks** (on `s2_tune`, with the default parameters; dev mode, then full):
- the oracle's net saving is at least that of every other method on every day (investigate any day where it is not)
- random scores below both the engine and risk-only
- hours used ≤ capacity on every day
- every method sees the same days and budgets

**DoD:** every method and the simulator run on `s2_tune`; the sanity checks pass; the simulator is tested on toy data against hand-computed outcomes; the phase is committed.

### Phase M5: Preliminary results and the mid-term report

Every result in this phase is on `s2_tune` (val_cal month 19), with the pre-registered default parameters. Nothing is tuned. Every Stage 2 table and figure carries the label "PRELIMINARY (s2_tune, default parameters)". One month has few days, so tests have little power: report effect sizes with day-bootstrap 95% CIs (resample settlement days, as in Stage 1), and call every p-value indicative. No hypothesis gets a verdict here.

1. **Main comparison:** every method of Phase 4 at 1%, 2% and 5%:
   - all the simulation metrics of Phase 4, with day-bootstrap 95% CIs
   - engine vs each baseline: the mean daily difference with its CI, and an indicative Wilcoxon signed-rank test across days
   - the count-budget check (every review counts as one trade), for the main comparison at 2%
2. **Classification view** on F, as defined in Phase 4.
3. **Calibration check:** mean `p_fail_final` vs the observed fail rate on `s2_tune`, overall and per asset class.
4. **Component checks** (previews of the final tests; each with Wilson or bootstrap CIs):
   - **Ablation preview** at 2% (also 1% and 5%): the difference from the full engine in net saving, penalty avoided, fails prevented and hours per prevented fail.
     - **A1** no evidence rules (rule support is always none; decision rule 4 off)
     - **A2** no confidence scorer (every trade is medium; rule 3 off)
     - **A3** no cost calculator (losses set to 1 and costs to 0, so ranking ignores money)
     - **A4** the action of the most likely reason instead of the expectation over reasons (the ranking still uses that action's V)
     - **A5** rank by NB instead of NB per hour
     - **A6** no escalation rules (rules 1, 3, 4 and 5 off)
   - **Confidence check:** on failed trades, the reason accuracy (r1 = the true reason) per confidence level, with Wilson CIs, and a Cochran–Armitage trend test (implement and unit-test it).
   - **Rule–model agreement:**
     - the reason accuracy per rule-support group (agree, conflict, none), with Wilson CIs; agree vs conflict with a chi-square test
     - on failed conflict trades: how often the true reason is the model's top reason, and how often it is the cause of a fired kept rule (if rules for more than one cause fire, a match with any of them counts; say so)
     - the share of conflict trades that the engine escalated
   - **Escalation check:** on failed trades, the reason accuracy of the trades escalated by decision rules 3–4 vs the trades decided by rule 6, with Wilson CIs and a chi-square test (Fisher's exact test for small counts).
   - **Exact vs greedy:** per day and budget, `scipy.optimize.milp` vs the greedy fill, with the same tiers: greedy ÷ optimal NB, solve times, and the Proposition 3 check (greedy ≥ optimum − the largest NB) on every day. A failure means a bug.
5. **Engine behaviour:**
   - the distribution of decisions and reason codes, and the `needs_review` count
   - the tier-1 load compared with capacity, per day
   - five worked trades, one per action, with every intermediate number, including the break-even values. Pick each one deterministically (for example, the trade with the median NB for that action). If an action never occurs, say so.
6. **Write `reports/stage2_preliminary.md`** with all of the above, the simulation caveat, and a short paragraph on what these results do and do not show.
7. **Mid-term report** (`midterm-report` command) → `reports/midterm_report.md`. It tells one story: Stage 1 predicts which trades may fail and why; Stage 2 turns that into actions within limited analyst hours. Outline:
   - **Front matter:** the title; `[STUDENT]` placeholders for name, ID, supervisor and date; and a banner: "Draft generated from project artifacts. The student reviews, verifies and rewrites it before submission."
   - **Abstract** (at most 250 words).
   - **1. Introduction:** settlement fails and CSDR cash penalties; why a risk score alone is not enough (someone still has to choose the action and the order within limited hours); objectives O1–O5 with their status (done, preliminary or planned). Take the wording of O1 and O2 from the Stage 1 spec or summary.
   - **2. Data:** the public synthetic dataset (source, licence, size, the 20 features, the labels); the time-based split with its gaps; the fail rate and reason mix per Stage 1 split; the shift between val_cal and test.
   - **3. Stage 1: failure and reason prediction:**
     - 3.1 methods: leakage controls, the models (logistic regression, XGBoost, TabPFN), calibration, the reason model, SHAP and the thresholds
     - 3.2 results on test: PR-AUC, ROC-AUC, Brier, ECE, lift and top-k%, from the Stage 1 tables
     - 3.3 the TabPFN vs XGBoost study: the learning curve and its Holm results, with decision D-039 as the main result and the D-038 grouping beside it
     - 3.4 verification and reproducibility: tests, tags, lock files and pinned manifests (D-040)
     - 3.5 what Stage 1 hands to Stage 2 (the contract)
   - **4. Stage 2: the action engine:**
     - 4.1 design overview, with the engine flowchart
     - 4.2 the evidence rules and their validation (kept and dropped rules)
     - 4.3 the confidence scorer
     - 4.4 the cost model: the formulas, and the assumptions table with sources
     - 4.5 the decision table with reason codes (flowchart)
     - 4.6 the capacity prioritiser: hours budget, tiers, greedy fill and exact check
     - 4.7 break-even explanations
     - 4.8 research contributions, pre-registered hypotheses and propositions (section 0.1), each marked built, previewed or planned
   - **5. Preliminary results** (PRELIMINARY banner): the main comparison, the classification view, the O5 metrics, the component checks and the worked trades, with figures.
   - **6. Limitations so far:**
     - synthetic data and generator circularity: absolute numbers are upper bounds, and the conclusions rest on relative comparisons
     - the engine and the simulator share the cost assumptions (the final tests a misspecified mode)
     - no days-late data; outcomes are expected values
     - one development month only
     - SHAP comes from XGBoost only
     - the fail-rate shift between val_cal and test
   - **7. Remaining work and timeline** to 31 Jan 2027:
     - tuning on `s2_tune` and one honest validation on `s2_holdout`, then the engine freeze
     - the one-time test evaluation, with verdicts for RH1–RH6
     - the agent layer: LangGraph orchestration, local SLM notes, the faithfulness checker, human approval and the audit log (objective O4)
     - the experiments: ablation, sensitivity with the misspecified mode, decision stability and the robust variant, the base-rate update, the joint vs two-step optimisation, the T+1 what-if, the reason mix, and Stage 1 model choice in money
     - the final report

     Starting timeline, marked "[STUDENT] adjust": tuning and holdout by 27 Dec 2026; test evaluation and agent layer from 28 Dec 2026 to 12 Jan 2027; agent evaluation and experiments from 12 to 21 Jan 2027; integration and write-up from 19 to 31 Jan 2027.
   - **References:** only sources already cited in the Stage 1 reports, the dataset page, Commission Delegated Regulation (EU) 2017/389 and the starting references of section 0.1. Mark each one "[verify]" until the student has checked it. Never invent a reference.
   - **Appendices:** the full rule table, the decision table, the assumptions table, the pre-registration summary, and a student to-do list. The to-do list holds every `[STUDENT]` item, including unfilled templates from the Stage 1 reports, which stay out of the main text.

   **Report rules:**
   - Every number comes from a saved artifact: a Stage 1 table or report, or a Stage 2 output. Next to each table, an HTML comment names its source file. Never retype a number from memory.
   - Reuse the Stage 1 figure files by linking them; do not regenerate them. New figures go to `reports/figures/`.
   - No names, IDs, emails or phone numbers of any person: placeholders only.
   - If `pandoc` is already installed, also export `reports/midterm_report.docx`. Do not install anything for this.
8. **Checkpoint 4.** Show the student the report and a short summary, apply their changes, then tag `stage2-midterm`.

**DoD:** both reports are generated from pinned runs; every Stage 2 number is traceable to an artifact; the Proposition 3 check passes on every `s2_tune` day; `stage2-midterm` ran in dev mode from a clean working tree; the tag `stage2-midterm`; the phase is committed.

---

## 6. CLI commands (`python -m settlefail.cli <command> --config <file>`)

While the scope is `midterm`, every `--period` option accepts `s2_tune` only.

| Command | What it does |
|---|---|
| `stage2-check` | Phase 0 checks of the Stage 1 state and the contract |
| `stage2-rules` | Validates the rules on train (after `stage2-prereg`) and writes `07_evidence_rules.md` |
| `stage2-engine --period s2_tune` | Runs components 1–5 and writes the decisions |
| `stage2-baselines` | Trains the multi-class XGBoost and builds every baseline's decisions for `s2_tune` |
| `stage2-simulate --period s2_tune` | Runs the day simulator for every method and budget |
| `stage2-preliminary` | Phase M5 analyses and `stage2_preliminary.md` |
| `midterm-report` | Builds `midterm_report.md` from artifacts (and the .docx if `pandoc` is installed) |
| `stage2-midterm [--dev]` | Phases 1–4 and M5 in order |

---

## 7. Standards

The Stage 1 standards (section 7 of the Stage 1 spec) apply: type hints, docstrings, `ruff`, `logging`, run folders with manifests, the figure and table formats, and reports regenerated from artifacts only. In addition:

- **Units.** Money is in EUR, with thousands separators in reports. Units (bp, business days, hours) appear in every column name or caption.
- **Simulation caveat.** Every report states that the penalty and prevention figures are simulated expected values under the assumptions in `docs/stage2_assumptions.md`.
- **Preliminary label.** Every Stage 2 result in this scope is labelled "PRELIMINARY (s2_tune, default parameters)".
- **Figures** (PNG with matplotlib; no new installs):
  - the engine flowchart, and the decision-table flowchart (keep a Mermaid version in the markdown as well)
  - daily penalty avoided by method at 2% (box plot)
  - penalty avoided vs budget, with CIs
  - reason accuracy by confidence level, and by rule support
  - the ablation preview: the difference from the full engine at 2%, with CIs

---

## 8. Definition of done (mid-term)

- [ ] The DoDs of Phases 0–4 and M5 are met; `pytest` is green and `ruff` is clean
- [ ] The tag `stage2-prereg` comes before every label-based Stage 2 result
- [ ] `07_evidence_rules.md`, `stage2_preliminary.md` and `midterm_report.md`, with CIs and effect sizes
- [ ] `s2_holdout` and test are untouched: no engine result, and no label read beyond the Phase 0 structural check
- [ ] `docs/stage2_theory.md` is drafted; the Proposition 2 tests pass; the Proposition 3 check passes on every `s2_tune` day
- [ ] `decisions.md` and `PROGRESS.md` are up to date; every reported run is pinned to a commit
- [ ] The tags `stage2-prereg` and `stage2-midterm`

**What comes next (not in this scope).** The full Stage 2 spec continues from its Phase 5: tuning, the holdout validation and the freeze; then the one-time test evaluation, the agent layer, the experiments and the final report. Its first step is to set `stage2.scope` to `final`, logged in `decisions.md`.
