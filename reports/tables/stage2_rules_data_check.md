| id | cause | condition | values_missing_in_train | train_trades_fired | train_share_fired |
|---|---|---|---|---|---|
| SSI_STATUS | ssi_problem | ssi_match_status in [mismatch, missing] |  | 166580 | 0.0815 |
| SSI_STALE | ssi_problem | ssi_age_days > 365 |  | 234390 | 0.1147 |
| SHORT_COVERAGE | shortfall | obligation_coverage_ratio < 1 |  | 295932 | 0.1448 |
| SHORT_CHAIN | shortfall | chain_depth >= 2 |  | 143997 | 0.0705 |
| UNM_LATE_CONFIRM | unmatched | hours_to_confirmation > 24 |  | 27776 | 0.0136 |
| UNM_NO_CONFIRM | unmatched | hours_to_confirmation isnull |  | 41177 | 0.0201 |
| UNM_AMENDMENTS | unmatched | amendment_count >= 2 |  | 69038 | 0.0338 |
| UNM_LATE_ALLOCATION | unmatched | allocation_delay_hrs > 8 |  | 28102 | 0.0138 |
| UNM_LATE_INSTRUCTION | unmatched | instruction_hour_bucket in [late, overnight] |  | 522861 | 0.2558 |
| UNM_PRICE_GAP | unmatched | abs_price_deviation_bps > 50 |  | 21991 | 0.0108 |
| OTH_HOLIDAY_XBORDER | other | holiday_in_settlement_window == 1 AND is_cross_border == 1 |  | 77548 | 0.0379 |
| OTH_CORP_ACTION | other | corporate_action_in_window == 1 |  | 88007 | 0.0431 |
| OTH_PERIOD_END_STRESS | other | is_period_end == 1 AND market_volatility_level > 19.1797 |  | 7864 | 0.0038 |
