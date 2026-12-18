# Stage 2 assumptions

*Generated from `configs/stage2.yaml` by `python -m settlefail.cli stage2-docs`; do not edit by hand. Config file hash (SHA-256, LF line endings): `443b4b5571ac8bb9`.*

> Penalty avoided and fails prevented are **simulated expected values** under the assumptions in `docs/stage2_assumptions.md`, never observed outcomes: the dataset has no days-late, currency, action or penalty-mechanics data, and on synthetic data the absolute amounts are upper bounds.

The dataset has no days-late column (`settle_date` is the intended settlement date), no currency (notional is treated as EUR), no data on corrective actions, and its README lists penalty mechanics as out of scope. Each item below is therefore an assumption with a stated source. *Source* is a regulation citation, "assumption" or "to confirm". *Range* is the ±50% range of the final's sensitivity analysis (groups: penalty_rate, days_late, action_cost, effectiveness), or the tuning grid where a value is tuned in the final; "—" means the value is not varied.

Penalty rates: Commission Delegated Regulation (EU) 2017/389, as cited in the proposal. ESMA's technical advice of November 2024 proposed higher rates; no act amending 2017/389 could be confirmed when the spec was written. **[STUDENT] check EUR-Lex before the final write-up** and update the config if an amendment applies. The ETF and repo rates are provisional ("to confirm").

## Parameters

| parameter | value | unit | source | range |
|---|---|---|---|---|
| money.currency | EUR | — | assumption: the dataset has no currency column | — |
| money.bank_bears_penalty | true | — | assumption: every fail costs the bank its penalty (upper bound) | — |
| money.fail_fixed_cost_eur | 0 | EUR per fail | assumption: the proposal formula is penalty-only; varied in the final | grid [0, 100, 250] |
| penalty_rate_bp_per_day.equity | 1 | bp of notional per business day | Reg (EU) 2017/389: shares with a liquid market (assumes every equity is liquid) | 0.5 – 1.5 |
| penalty_rate_bp_per_day.corporate_bond | 0.2 | bp of notional per business day | Reg (EU) 2017/389: non-sovereign debt | 0.1 – 0.3 |
| penalty_rate_bp_per_day.government_bond | 0.1 | bp of notional per business day | Reg (EU) 2017/389: sovereign debt | 0.05 – 0.15 |
| penalty_rate_bp_per_day.etf | 0.5 | bp of notional per business day | to confirm: assumed residual 'other instruments' category | 0.25 – 0.75 |
| penalty_rate_bp_per_day.repo | 0.1 | bp of notional per business day | to confirm: assumed penalty on sovereign-bond collateral | 0.05 – 0.15 |
| days_late_by_reason.ssi_problem | 1 | business days | assumption | 0.5 – 1.5 |
| days_late_by_reason.shortfall | 3 | business days | assumption | 1.5 – 4.5 |
| days_late_by_reason.unmatched | 1 | business days | assumption | 0.5 – 1.5 |
| days_late_by_reason.other | 3 | business days | assumption | 1.5 – 4.5 |
| action_params.fix_ssi.hours | 0.25 | analyst hours | assumption | — |
| action_params.fix_ssi.cost_eur | 20 | EUR per action | assumption | 10 – 30 |
| action_params.fix_ssi.cost_bp_notional | 0 | bp of notional | assumption | 0 – 0 |
| action_params.arrange_borrow.hours | 0.5 | analyst hours | assumption: fixed cost + lending-fee proxy | — |
| action_params.arrange_borrow.cost_eur | 50 | EUR per action | assumption: fixed cost + lending-fee proxy | 25 – 75 |
| action_params.arrange_borrow.cost_bp_notional | 0.2 | bp of notional | assumption: fixed cost + lending-fee proxy | 0.1 – 0.3 |
| action_params.chase_confirmation.hours | 0.25 | analyst hours | assumption | — |
| action_params.chase_confirmation.cost_eur | 10 | EUR per action | assumption | 5 – 15 |
| action_params.chase_confirmation.cost_bp_notional | 0 | bp of notional | assumption | 0 – 0 |
| action_params.escalate.hours | 0.5 | analyst hours | assumption | — |
| action_params.escalate.cost_eur | 50 | EUR per action | assumption | 25 – 75 |
| action_params.escalate.cost_bp_notional | 0 | bp of notional | assumption | 0 – 0 |
| action_params.no_action.hours | 0 | analyst hours | definition | — |
| action_params.no_action.cost_eur | 0 | EUR per action | definition | 0 – 0 |
| action_params.no_action.cost_bp_notional | 0 | bp of notional | definition | 0 – 0 |
| effectiveness.fix_ssi.ssi_problem | 0.85 | probability | assumption: no public data on how often each action prevents a fail | 0.425 – 1 (capped at 1) |
| effectiveness.fix_ssi.shortfall | 0 | probability | assumption: no public data on how often each action prevents a fail | 0 – 0 |
| effectiveness.fix_ssi.unmatched | 0 | probability | assumption: no public data on how often each action prevents a fail | 0 – 0 |
| effectiveness.fix_ssi.other | 0 | probability | assumption: no public data on how often each action prevents a fail | 0 – 0 |
| effectiveness.arrange_borrow.ssi_problem | 0 | probability | assumption: no public data on how often each action prevents a fail | 0 – 0 |
| effectiveness.arrange_borrow.shortfall | 0.75 | probability | assumption: no public data on how often each action prevents a fail | 0.375 – 1 (capped at 1) |
| effectiveness.arrange_borrow.unmatched | 0 | probability | assumption: no public data on how often each action prevents a fail | 0 – 0 |
| effectiveness.arrange_borrow.other | 0 | probability | assumption: no public data on how often each action prevents a fail | 0 – 0 |
| effectiveness.chase_confirmation.ssi_problem | 0 | probability | assumption: no public data on how often each action prevents a fail | 0 – 0 |
| effectiveness.chase_confirmation.shortfall | 0 | probability | assumption: no public data on how often each action prevents a fail | 0 – 0 |
| effectiveness.chase_confirmation.unmatched | 0.8 | probability | assumption: no public data on how often each action prevents a fail | 0.4 – 1 (capped at 1) |
| effectiveness.chase_confirmation.other | 0 | probability | assumption: no public data on how often each action prevents a fail | 0 – 0 |
| effectiveness.escalate.ssi_problem | 0.5 | probability | assumption: no public data on how often each action prevents a fail | 0.25 – 0.75 |
| effectiveness.escalate.shortfall | 0.5 | probability | assumption: no public data on how often each action prevents a fail | 0.25 – 0.75 |
| effectiveness.escalate.unmatched | 0.5 | probability | assumption: no public data on how often each action prevents a fail | 0.25 – 0.75 |
| effectiveness.escalate.other | 0.5 | probability | assumption: no public data on how often each action prevents a fail | 0.25 – 0.75 |
| capacity.budgets | [0.01, 0.02, 0.05] | share of the day's trades | budgets: the proposal's daily review shares; hours per review: assumption | — |
| capacity.primary_budget | 0.02 | share of the day's trades | budgets: the proposal's daily review shares; hours per review: assumption | — |
| capacity.reference_hours_per_review | 0.25 | analyst hours per review | budgets: the proposal's daily review shares; hours per review: assumption | — |
| escalation.high_value_notional_quantile | 0.995 | quantile of train notional | assumption: limits for the student to confirm; tuned in the final on s2_tune only | grid [0.99, 0.995, 0.999] |
| escalation.high_value_min_p_fail | 0.05 | probability | assumption: limits for the student to confirm; tuned in the final on s2_tune only | — |
| escalation.unexplained_min_p_fail | 0.25 | probability | assumption: limits for the student to confirm; tuned in the final on s2_tune only | grid [0.15, 0.25, 0.35] |
| escalation.cold_start_enabled | true | — | assumption: limits for the student to confirm; tuned in the final on s2_tune only | — |
| confidence.points.rule_agree | 2 | points | assumption: points, margins and the feature-cause map from domain knowledge | — |
| confidence.points.rule_conflict | -2 | points | assumption: points, margins and the feature-cause map from domain knowledge | — |
| confidence.points.shap_agree | 1 | points | assumption: points, margins and the feature-cause map from domain knowledge | — |
| confidence.points.shap_conflict | -1 | points | assumption: points, margins and the feature-cause map from domain knowledge | — |
| confidence.margin_high | 0.4 | probability margin | assumption: points, margins and the feature-cause map from domain knowledge | grid [0.3, 0.4, 0.5] (paired with margin_low) |
| confidence.margin_low | 0.15 | probability margin | assumption: points, margins and the feature-cause map from domain knowledge | grid [0.1, 0.15, 0.2] (paired with margin_high) |
| confidence.high_min_score | 3 | points | assumption: points, margins and the feature-cause map from domain knowledge | — |
| confidence.medium_min_score | 1 | points | assumption: points, margins and the feature-cause map from domain knowledge | — |
| t_plus_1.effectiveness_multiplier | 0.7 | factor | assumption | — |

## Feature-to-cause map (confidence scorer)

Source: assumption: points, margins and the feature-cause map from domain knowledge. Features not listed count as general risk.

| cause | features |
|---|---|
| ssi_problem | ssi_match_status, ssi_age_days |
| shortfall | obligation_coverage_ratio, chain_depth |
| unmatched | hours_to_confirmation, amendment_count, allocation_delay_hrs, instruction_hour_bucket, abs_price_deviation_bps |
| other | holiday_in_settlement_window, is_cross_border, corporate_action_in_window, is_period_end, market_volatility_level |

## Formulas

For a trade with notional N, asset class c, P = P(fail) and q_r = P(reason r | fail):

- loss if it fails for reason r: L_r = N × rate_bp(c) × 1e-4 × D_r + fail_fixed_cost_eur
- expected penalty with no action: EP = P × Σ_r q_r × L_r
- expected penalty avoided by action a: EPA_a = P × Σ_r q_r × E[a, r] × L_r
- action cost: K_a = cost_eur_a + N × cost_bp_notional_a × 1e-4
- net benefit: NB_a = EPA_a − K_a; value per analyst hour: V_a = NB_a / hours_a
- daily capacity: H_day = budget × n_day × reference_hours_per_review
