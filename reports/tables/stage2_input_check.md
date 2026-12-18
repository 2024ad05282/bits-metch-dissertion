| check | split | status | value | expected | detail |
|---|---|---|---|---|---|
| working tree clean |  | PASS | 0 | 0 | nothing to commit |
| tag stage1-freeze |  | PASS | 07b1aa406a55 |  |  |
| tag stage1-v1.0 |  | PASS | 76a4dc6adf42 |  |  |
| outputs/TEST_EVALUATED.lock |  | PASS | complete | complete |  |
| contract files exist |  | PASS | 5 | 5 |  |
| contract files unchanged since stage1-v1.0 |  | PASS | 2026-12-17T10:26:15+00:00 | <= 2026-12-17T20:56:19+05:30 | newest file time vs the stage1-v1.0 commit (the outputs folder is git-ignored); from now on the checksums in stage1_inputs.json are the reference |
| contract schema (Stage 1 validate_contract) |  | PASS | 0 | 0 |  |
| every p_fail_* in [0, 1] | val_cal | PASS | 0 | 0 | p_fail_lr, p_fail_xgb, p_fail_tabpfn, p_fail_final |
| p_fail_final non-null | val_cal | PASS | 0 | 0 |  |
| p_reason_* sum to 1 (+-1e-6) | val_cal | PASS | 2.22e-16 | <= 1e-06 | p_reason_ssi_problem, p_reason_shortfall, p_reason_unmatched, p_reason_other |
| SHAP columns present, features among the 20 | val_cal | PASS | 19 | <= 20 | abs_price_deviation_bps, allocation_delay_hrs, amendment_count, asset_class, chain_depth, corporate_action_in_window, cpty_fail_rate_30d, cpty_type, holiday_in_settlement_window, hours_to_confirmation, instruction_hour_bucket, is_cross_border, is_period_end, notional_vs_cpty_median, obligation_coverage_ratio, pair_history_trades_90d, security_fail_rate_30d, ssi_age_days, ssi_match_status |
| one-to-one join with data/processed/full | val_cal | PASS | 231148 | 231148 scores, 231148 feature rows |  |
| every p_fail_* in [0, 1] | test | PASS | 0 | 0 | p_fail_lr, p_fail_xgb, p_fail_tabpfn, p_fail_final |
| p_fail_final non-null | test | PASS | 0 | 0 |  |
| p_reason_* sum to 1 (+-1e-6) | test | PASS | 2.22e-16 | <= 1e-06 | p_reason_ssi_problem, p_reason_shortfall, p_reason_unmatched, p_reason_other |
| SHAP columns present, features among the 20 | test | PASS | 20 | <= 20 | abs_price_deviation_bps, allocation_delay_hrs, amendment_count, asset_class, chain_depth, corporate_action_in_window, cpty_fail_rate_30d, cpty_type, holiday_in_settlement_window, hours_to_confirmation, instruction_hour_bucket, is_cross_border, is_period_end, market_volatility_level, notional_vs_cpty_median, obligation_coverage_ratio, pair_history_trades_90d, security_fail_rate_30d, ssi_age_days, ssi_match_status |
| one-to-one join with data/processed/full | test | PASS | 551978 | 551978 scores, 551978 feature rows |  |
| labels join one-to-one with the scores | val_cal | PASS | 231148 |  |  |
| fail_reason null iff failed = 0 | val_cal | PASS | 0 | 0 | inconsistent rows |
| rows match split_summary.csv | val_cal | PASS | 231148 | 231148 |  |
| fail rate matches split_summary.csv | val_cal | PASS | 0.0231 | 0.0231 | split_summary.csv rounds to 4 decimals |
| labels join one-to-one with the scores | test | PASS | 551978 |  |  |
| fail_reason null iff failed = 0 | test | PASS | 0 | 0 | inconsistent rows |
| rows match split_summary.csv | test | PASS | 551978 | 551978 |  |
| fail rate matches split_summary.csv | test | PASS | 0.0447 | 0.0447 | split_summary.csv rounds to 4 decimals |
| fail rate (D-039) | val_cal | INFO | 0.0231 | 0.0231 | reports/tables/split_summary.csv |
| ROC-AUC, routed (D-039) | val_cal | INFO | 0.8515 | 0.8510 | reports/tables/evaluate_val_cal_full_metrics.csv |
| fail rate (D-039) | test | INFO | 0.0447 | 0.0447 | reports/tables/split_summary.csv |
| ROC-AUC, routed (D-039) | test | INFO | 0.8630 | 0.8630 | reports/tables/final_test_full_metrics.csv |
| fail rate, months 22-23 (D-039) | test | INFO | 0.0564 | about 0.057 | reports/tables/final_test_by_month.csv (all trades) |
| rows / settlement days | s2_tune | INFO | 134979 / 24 |  |  |
| fail rate | s2_tune | INFO | 0.0234 |  |  |
| reason share among fails: ssi_problem | s2_tune | INFO | 0.3203 |  |  |
| reason share among fails: shortfall | s2_tune | INFO | 0.2342 |  |  |
| reason share among fails: unmatched | s2_tune | INFO | 0.1854 |  |  |
| reason share among fails: other | s2_tune | INFO | 0.2601 |  |  |
| flagged threshold (F1-max, p_fail_final) | val_cal | INFO | 0.1536 |  | outputs/models/routing.json (thresholds.f1_max: the routed score = p_fail_final, chosen on the out-of-fold calibrated val_cal scores, Phase 8) |
