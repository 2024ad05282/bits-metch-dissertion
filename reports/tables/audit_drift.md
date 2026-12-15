| feature | kind | split | psi | chi2 | chi2_p | cramers_v | v_lo | v_hi | ks_d | ks_p | ks_lo | ks_hi | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ssi_match_status | categorical | val_tune | 0.0001 | 25.1107 | 3.53e-06 | 0.0033 | 0.0020 | 0.0045 |  |  |  |  | False |
| ssi_match_status | categorical | val_cal | 0.0003 | 69.0721 | 1e-15 | 0.0055 | 0.0041 | 0.0068 |  |  |  |  | False |
| ssi_match_status | categorical | test | 0.0011 | 500.6826 | 1.9e-109 | 0.0139 | 0.0124 | 0.0149 |  |  |  |  | False |
| instruction_hour_bucket | categorical | val_tune | 0.0001 | 20.6645 | 0.000124 | 0.0030 | 0.0018 | 0.0043 |  |  |  |  | False |
| instruction_hour_bucket | categorical | val_cal | 0.0000 | 4.6304 | 0.201 | 0.0014 | 0.0006 | 0.0029 |  |  |  |  | False |
| instruction_hour_bucket | categorical | test | 0.0000 | 11.2037 | 0.0107 | 0.0021 | 0.0012 | 0.0033 |  |  |  |  | False |
| cpty_type | categorical | val_tune | 0.0083 | 1919.3745 | <1e-300 | 0.0289 | 0.0275 | 0.0302 |  |  |  |  | False |
| cpty_type | categorical | val_cal | 0.0083 | 1766.2680 | <1e-300 | 0.0279 | 0.0266 | 0.0293 |  |  |  |  | False |
| cpty_type | categorical | test | 0.0084 | 3716.7318 | <1e-300 | 0.0378 | 0.0367 | 0.0391 |  |  |  |  | False |
| asset_class | categorical | val_tune | 0.0001 | 13.9352 | 0.0075 | 0.0025 | 0.0015 | 0.0040 |  |  |  |  | False |
| asset_class | categorical | val_cal | 0.0000 | 9.4847 | 0.0501 | 0.0020 | 0.0012 | 0.0036 |  |  |  |  | False |
| asset_class | categorical | test | 0.0001 | 26.8358 | 2.15e-05 | 0.0032 | 0.0021 | 0.0046 |  |  |  |  | False |
| corporate_action_in_window | binary | val_tune | 0.0000 | 2.2962 | 0.13 | 0.0010 | 0.0001 | 0.0022 |  |  |  |  | False |
| corporate_action_in_window | binary | val_cal | 0.0000 | 0.0139 | 0.906 | 0.0001 | 0.0000 | 0.0015 |  |  |  |  | False |
| corporate_action_in_window | binary | test | 0.0000 | 5.0422 | 0.0247 | 0.0014 | 0.0002 | 0.0027 |  |  |  |  | False |
| is_cross_border | binary | val_tune | 0.0005 | 114.0325 | 1.28e-26 | 0.0070 | 0.0058 | 0.0085 |  |  |  |  | False |
| is_cross_border | binary | val_cal | 0.0004 | 80.6851 | 2.65e-19 | 0.0060 | 0.0048 | 0.0071 |  |  |  |  | False |
| is_cross_border | binary | test | 0.0006 | 261.0146 | 1.03e-58 | 0.0100 | 0.0089 | 0.0113 |  |  |  |  | False |
| holiday_in_settlement_window | binary | val_tune | 0.0003 | 58.8786 | 1.68e-14 | 0.0051 | 0.0037 | 0.0063 |  |  |  |  | False |
| holiday_in_settlement_window | binary | val_cal | 0.0074 | 1345.3064 | 1.61e-294 | 0.0243 | 0.0233 | 0.0252 |  |  |  |  | False |
| holiday_in_settlement_window | binary | test | 0.0000 | 0.2095 | 0.647 | 0.0003 | 0.0001 | 0.0016 |  |  |  |  | False |
| is_period_end | binary | val_tune | 0.0003 | 61.3062 | 4.89e-15 | 0.0052 | 0.0038 | 0.0064 |  |  |  |  | False |
| is_period_end | binary | val_cal | 0.0108 | 1857.2298 | <1e-300 | 0.0286 | 0.0276 | 0.0296 |  |  |  |  | False |
| is_period_end | binary | test | 0.0000 | 0.9835 | 0.321 | 0.0006 | 0.0000 | 0.0020 |  |  |  |  | False |
| ssi_age_days | numeric | val_tune | 0.0293 |  |  |  |  |  | 0.0368 | 4.25e-261 | 0.0328 | 0.0409 | False |
| ssi_age_days | numeric | val_cal | 0.0119 |  |  |  |  |  | 0.0342 | 8.02e-208 | 0.0300 | 0.0383 | False |
| ssi_age_days | numeric | test | 0.0176 |  |  |  |  |  | 0.0624 | <1e-300 | 0.0594 | 0.0655 | False |
| hours_to_confirmation | numeric | val_tune | 0.0001 |  |  |  |  |  | 0.0048 | 7.1e-05 | 0.0008 | 0.0088 | False |
| hours_to_confirmation | numeric | val_cal | 0.0002 |  |  |  |  |  | 0.0058 | 2.69e-06 | 0.0016 | 0.0099 | False |
| hours_to_confirmation | numeric | test | 0.0001 |  |  |  |  |  | 0.0047 | 1.11e-08 | 0.0017 | 0.0078 | False |
| amendment_count | numeric | val_tune | 0.0000 |  |  |  |  |  | 0.0024 | 0.139 | 0.0000 | 0.0064 | False |
| amendment_count | numeric | val_cal | 0.0000 |  |  |  |  |  | 0.0018 | 0.492 | 0.0000 | 0.0059 | False |
| amendment_count | numeric | test | 0.0000 |  |  |  |  |  | 0.0023 | 0.017 | 0.0000 | 0.0054 | False |
| allocation_delay_hrs | numeric | val_tune | 0.0009 |  |  |  |  |  | 0.0165 | 1.4e-52 | 0.0125 | 0.0205 | False |
| allocation_delay_hrs | numeric | val_cal | 0.0007 |  |  |  |  |  | 0.0134 | 1.95e-32 | 0.0093 | 0.0176 | False |
| allocation_delay_hrs | numeric | test | 0.0007 |  |  |  |  |  | 0.0144 | 3.81e-77 | 0.0113 | 0.0174 | False |
| chain_depth | numeric | val_tune | 0.0000 |  |  |  |  |  | 0.0002 | 1 | 0.0000 | 0.0042 | False |
| chain_depth | numeric | val_cal | 0.0000 |  |  |  |  |  | 0.0019 | 0.422 | 0.0000 | 0.0060 | False |
| chain_depth | numeric | test | 0.0000 |  |  |  |  |  | 0.0007 | 0.988 | 0.0000 | 0.0037 | False |
| obligation_coverage_ratio | numeric | val_tune | 0.0003 |  |  |  |  |  | 0.0055 | 2.15e-06 | 0.0015 | 0.0095 | False |
| obligation_coverage_ratio | numeric | val_cal | 0.0002 |  |  |  |  |  | 0.0050 | 6.59e-05 | 0.0009 | 0.0091 | False |
| obligation_coverage_ratio | numeric | test | 0.0015 |  |  |  |  |  | 0.0138 | 8.19e-73 | 0.0108 | 0.0169 | False |
| cpty_fail_rate_30d | numeric | val_tune | 0.1300 |  |  |  |  |  | 0.1569 | <1e-300 | 0.1529 | 0.1608 | False |
| cpty_fail_rate_30d | numeric | val_cal | 0.0753 |  |  |  |  |  | 0.1232 | <1e-300 | 0.1191 | 0.1273 | False |
| cpty_fail_rate_30d | numeric | test | 0.2119 |  |  |  |  |  | 0.1907 | <1e-300 | 0.1877 | 0.1937 | True |
| pair_history_trades_90d | numeric | val_tune | 0.0197 |  |  |  |  |  | 0.0466 | <1e-300 | 0.0426 | 0.0505 | False |
| pair_history_trades_90d | numeric | val_cal | 0.0222 |  |  |  |  |  | 0.0476 | <1e-300 | 0.0435 | 0.0517 | False |
| pair_history_trades_90d | numeric | test | 0.0177 |  |  |  |  |  | 0.0486 | <1e-300 | 0.0456 | 0.0516 | False |
| security_fail_rate_30d | numeric | val_tune | 0.0561 |  |  |  |  |  | 0.1015 | <1e-300 | 0.0975 | 0.1055 | False |
| security_fail_rate_30d | numeric | val_cal | 0.0297 |  |  |  |  |  | 0.0674 | <1e-300 | 0.0632 | 0.0715 | False |
| security_fail_rate_30d | numeric | test | 0.1139 |  |  |  |  |  | 0.1430 | <1e-300 | 0.1400 | 0.1460 | False |
| notional_vs_cpty_median | numeric | val_tune | 0.0012 |  |  |  |  |  | 0.0028 | 0.0651 | 0.0000 | 0.0068 | False |
| notional_vs_cpty_median | numeric | val_cal | 0.0011 |  |  |  |  |  | 0.0020 | 0.368 | 0.0000 | 0.0062 | False |
| notional_vs_cpty_median | numeric | test | 0.0010 |  |  |  |  |  | 0.0014 | 0.343 | 0.0000 | 0.0045 | False |
| abs_price_deviation_bps | numeric | val_tune | 0.0023 |  |  |  |  |  | 0.0173 | 1.25e-57 | 0.0133 | 0.0213 | False |
| abs_price_deviation_bps | numeric | val_cal | 0.0011 |  |  |  |  |  | 0.0128 | 1.52e-29 | 0.0087 | 0.0170 | False |
| abs_price_deviation_bps | numeric | test | 0.0132 |  |  |  |  |  | 0.0427 | <1e-300 | 0.0397 | 0.0458 | False |
| market_volatility_level | numeric | val_tune | 4.1699 |  |  |  |  |  | 0.5840 | <1e-300 | 0.5800 | 0.5880 | True |
| market_volatility_level | numeric | val_cal | 2.3597 |  |  |  |  |  | 0.2364 | <1e-300 | 0.2323 | 0.2405 | True |
| market_volatility_level | numeric | test | 1.0346 |  |  |  |  |  | 0.2450 | <1e-300 | 0.2420 | 0.2480 | True |
