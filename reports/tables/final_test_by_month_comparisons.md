| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject | scope | month_idx | period |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tabpfn | xgb | pr_auc | paired bootstrap | 0.2342 | 0.2301 | 0.0041 | -0.0015 | 0.0105 | 0.14 | 1 | False | comparison sample, raw scores | 21 | 2025-09 |
| tabpfn_best | xgb | pr_auc | paired bootstrap | 0.2316 | 0.2301 | 0.0015 | -0.0038 | 0.0072 | 0.548 | 1 | False | comparison sample, raw scores | 21 | 2025-09 |
| tabpfn | xgb | pr_auc | paired bootstrap | 0.3800 | 0.3760 | 0.0040 | -0.0001 | 0.0080 | 0.056 | 0.616 | False | comparison sample, raw scores | 22 | 2025-10 |
| tabpfn_best | xgb | pr_auc | paired bootstrap | 0.3783 | 0.3760 | 0.0023 | -0.0017 | 0.0071 | 0.288 | 1 | False | comparison sample, raw scores | 22 | 2025-10 |
| tabpfn | xgb | pr_auc | paired bootstrap | 0.3927 | 0.3859 | 0.0069 | 0.0021 | 0.0118 | 0.012 | 0.144 | False | comparison sample, raw scores | 23 | 2025-11 |
| tabpfn_best | xgb | pr_auc | paired bootstrap | 0.3912 | 0.3859 | 0.0053 | -0.0007 | 0.0114 | 0.086 | 0.774 | False | comparison sample, raw scores | 23 | 2025-11 |
| tabpfn | xgb | pr_auc | paired bootstrap | 0.3302 | 0.3265 | 0.0037 | -0.0009 | 0.0085 | 0.13 | 1 | False | comparison sample, raw scores | 24 | 2025-12 |
| tabpfn_best | xgb | pr_auc | paired bootstrap | 0.3278 | 0.3265 | 0.0013 | -0.0034 | 0.0064 | 0.638 | 1 | False | comparison sample, raw scores | 24 | 2025-12 |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.2412 | 0.2417 | -0.0005 | -0.0009 | 0.0000 | 0.074 | 0.74 | False | all trades, calibrated scores | 21 | 2025-09 |
| xgb_cal | lr_cal | pr_auc | paired bootstrap | 0.2417 | 0.1894 | 0.0523 | 0.0440 | 0.0613 | <1e-300 | 0.016 | True | all trades, calibrated scores | 21 | 2025-09 |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.3693 | 0.3695 | -0.0002 | -0.0006 | 0.0003 | 0.504 | 1 | False | all trades, calibrated scores | 22 | 2025-10 |
| xgb_cal | lr_cal | pr_auc | paired bootstrap | 0.3695 | 0.3190 | 0.0506 | 0.0451 | 0.0554 | <1e-300 | 0.016 | True | all trades, calibrated scores | 22 | 2025-10 |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.3724 | 0.3722 | 0.0002 | -0.0002 | 0.0005 | 0.378 | 1 | False | all trades, calibrated scores | 23 | 2025-11 |
| xgb_cal | lr_cal | pr_auc | paired bootstrap | 0.3722 | 0.2937 | 0.0785 | 0.0727 | 0.0842 | <1e-300 | 0.016 | True | all trades, calibrated scores | 23 | 2025-11 |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.3280 | 0.3277 | 0.0003 | -0.0003 | 0.0009 | 0.33 | 1 | False | all trades, calibrated scores | 24 | 2025-12 |
| xgb_cal | lr_cal | pr_auc | paired bootstrap | 0.3277 | 0.2595 | 0.0683 | 0.0600 | 0.0768 | <1e-300 | 0.016 | True | all trades, calibrated scores | 24 | 2025-12 |
