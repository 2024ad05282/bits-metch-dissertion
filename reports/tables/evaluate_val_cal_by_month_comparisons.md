| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject | scope | month_idx | period |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tabpfn | xgb | pr_auc | paired bootstrap | 0.2481 | 0.2453 | 0.0028 | 0.0008 | 0.0052 | 0.002 | 0.012 | True | comparison sample, raw scores | 19 | 2025-07 |
| tabpfn_best | xgb | pr_auc | paired bootstrap | 0.2469 | 0.2453 | 0.0016 | -0.0008 | 0.0042 | 0.166 | 0.498 | False | comparison sample, raw scores | 19 | 2025-07 |
| tabpfn | xgb | pr_auc | paired bootstrap | 0.2431 | 0.2418 | 0.0014 | -0.0023 | 0.0052 | 0.428 | 0.856 | False | comparison sample, raw scores | 20 | 2025-08 |
| tabpfn_best | xgb | pr_auc | paired bootstrap | 0.2458 | 0.2418 | 0.0040 | -0.0007 | 0.0086 | 0.096 | 0.384 | False | comparison sample, raw scores | 20 | 2025-08 |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.2460 | 0.2453 | 0.0008 | 0.0000 | 0.0016 | 0.046 | 0.23 | False | all trades, calibrated scores | 19 | 2025-07 |
| xgb_cal | lr_cal | pr_auc | paired bootstrap | 0.2453 | 0.1994 | 0.0458 | 0.0391 | 0.0532 | <1e-300 | 0.008 | True | all trades, calibrated scores | 19 | 2025-07 |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.2416 | 0.2417 | -0.0001 | -0.0006 | 0.0003 | 0.566 | 0.856 | False | all trades, calibrated scores | 20 | 2025-08 |
| xgb_cal | lr_cal | pr_auc | paired bootstrap | 0.2417 | 0.1901 | 0.0516 | 0.0429 | 0.0606 | <1e-300 | 0.008 | True | all trades, calibrated scores | 20 | 2025-08 |
