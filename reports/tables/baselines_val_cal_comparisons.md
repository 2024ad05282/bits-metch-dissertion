| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xgb | lr | pr_auc | paired bootstrap | 0.2438 | 0.2002 | 0.0436 | 0.0381 | 0.0490 | <1e-300 | 0.008 | True |
| xgb | lr | recall_at_p50 | paired bootstrap | 0.1250 | 0.0442 | 0.0809 | 0.0533 | 0.1113 | <1e-300 | 0.008 | True |
| xgb | lr | top1_capture | paired bootstrap | 0.1879 | 0.1615 | 0.0264 | 0.0201 | 0.0330 | <1e-300 | 0.008 | True |
| xgb | lr | top2_capture | paired bootstrap | 0.2844 | 0.2542 | 0.0301 | 0.0219 | 0.0381 | <1e-300 | 0.008 | True |
| xgb | lr | top5_capture | paired bootstrap | 0.4549 | 0.4242 | 0.0307 | 0.0218 | 0.0400 | <1e-300 | 0.008 | True |
| xgb | lr | top1_precision | paired bootstrap | 0.4309 | 0.3704 | 0.0605 | 0.0462 | 0.0756 | <1e-300 | 0.008 | True |
| xgb | lr | top2_precision | paired bootstrap | 0.3272 | 0.2925 | 0.0347 | 0.0252 | 0.0444 | <1e-300 | 0.008 | True |
| xgb | lr | top5_precision | paired bootstrap | 0.2100 | 0.1958 | 0.0142 | 0.0101 | 0.0184 | <1e-300 | 0.008 | True |
| xgb | lr | roc_auc | DeLong | 0.8514 | 0.8404 | 0.0110 | 0.0090 | 0.0130 | 1.14e-27 | 1.03e-26 | True |
