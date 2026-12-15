| check | status | expected | actual | detail |
|---|---|---|---|---|
| columns_present | PASS | 30 published columns | 30 present | missing=[]; extra=[] |
| dtypes_sensible | PASS | category / numeric / integer / datetime as documented | all as expected | bad=[] |
| trade_id_unique | PASS | unique | 3,144,572 unique of 3,144,572 |  |
| settle_date_ge_trade_date | PASS | 0 rows with settle_date < trade_date | 0 rows |  |
| settlement_lag_mostly_T1_T2 | PASS | >= 90% settle T+1 or T+2 | 95.46% | T+0: 3.09%; T+1: 70.03%; T+2: 25.42%; T+3: 1.10%; T+4: 0.21%; T+5: 0.15% |
| settle_dates_on_business_days | PASS | < 0.1% of settle dates off the (extended) calendar | 0 rows | counted as the next business day (D-011) |
| category_values_ssi_match_status | PASS | only ['matched', 'mismatch', 'missing'] | no unexpected values | levels present=3; absent=[] |
| category_values_instruction_hour_bucket | PASS | only ['overnight', 'early_morning', 'business_hours', 'late'] | no unexpected values | levels present=4; absent=[] |
| category_values_cpty_type | PASS | only ['custodian', 'broker_dealer', 'asset_manager', 'hedge_fund', 'corporate_treasury'] | no unexpected values | levels present=5; absent=[] |
| category_values_asset_class | PASS | only ['equity', 'corporate_bond', 'government_bond', 'etf', 'repo'] | no unexpected values | levels present=5; absent=[] |
| category_values_fail_reason | PASS | only ['ssi_problem', 'shortfall', 'unmatched', 'other'] | no unexpected values | levels present=4; absent=[] |
| failed_is_binary | PASS | {0, 1} | [0, 1] |  |
| fail_reason_null_iff_not_failed | PASS | fail_reason null exactly when failed = 0 | 0 inconsistent rows |  |
| fail_reason_classes | PASS | one of ['ssi_problem', 'shortfall', 'unmatched', 'other'] | all valid |  |
| binary_features_are_0_1 | PASS | values in {0, 1} | ok |  |
| fail_rate | PASS | 3.00% ± 0.5 pp (README) | 3.00% |  |
| reason_share_ssi_problem | PASS | 29.80% ± 0.5 pp (README) | 29.79% |  |
| reason_share_shortfall | PASS | 24.90% ± 0.5 pp (README) | 24.94% |  |
| reason_share_unmatched | PASS | 18.80% ± 0.5 pp (README) | 18.76% |  |
| reason_share_other | PASS | 26.50% ± 0.5 pp (README) | 26.51% |  |
| row_count | PASS | 3,144,572 (README) | 3,144,572 |  |
| distinct_business_days | PASS | 503 (README) | 503 trade dates; calendar has 503 |  |
| months | PASS | 24 | 24 |  |
| no_nulls_in_ids_dates_labels | PASS | no nulls | none |  |
| feature_null_rates | INFO | reported (decided in Phase 2) | 5 features with nulls | ssi_age_days: 1.51%; hours_to_confirmation: 2.01%; allocation_delay_hrs: 1.49%; notional_vs_cpty_median: 1.24%; abs_price_deviation_bps: 1.99% |
| split_integrity | PASS | no overlap, months respected, gap dropped, labels known before the next period | ok |  |
| published_split_sizes | PASS | train 2,043,690 / val 483,249 / test 551,978 (coverage report) | train 2,043,690 / val 483,249 / test 551,978 |  |
