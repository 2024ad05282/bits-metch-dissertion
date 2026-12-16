| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject | data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| routed | xgb | pr_auc | paired bootstrap | 0.2442 | 0.2438 | 0.0004 | -0.0001 | 0.0010 | 0.164 | 1 | False | equal data |
| routed | xgb | recall_at_p50 | paired bootstrap | 0.1279 | 0.1256 | 0.0022 | -0.0032 | 0.0068 | 0.374 | 1 | False | equal data |
| routed | xgb | top1_capture | paired bootstrap | 0.1885 | 0.1879 | 0.0006 | -0.0004 | 0.0017 | 0.378 | 1 | False | equal data |
| routed | xgb | top2_capture | paired bootstrap | 0.2845 | 0.2844 | 0.0001 | -0.0014 | 0.0016 | 0.866 | 1 | False | equal data |
| routed | xgb | top5_capture | paired bootstrap | 0.4545 | 0.4549 | -0.0004 | -0.0019 | 0.0010 | 0.688 | 1 | False | equal data |
| routed | xgb | top1_precision | paired bootstrap | 0.4322 | 0.4309 | 0.0013 | -0.0009 | 0.0038 | 0.378 | 1 | False | equal data |
| routed | xgb | top2_precision | paired bootstrap | 0.3274 | 0.3272 | 0.0001 | -0.0016 | 0.0018 | 0.866 | 1 | False | equal data |
| routed | xgb | top5_precision | paired bootstrap | 0.2098 | 0.2100 | -0.0002 | -0.0009 | 0.0004 | 0.688 | 1 | False | equal data |
| routed | xgb | brier | paired bootstrap | 0.0196 | 0.0196 | -0.0000 | -0.0000 | -0.0000 | 0.04 | 0.68 | False | equal data |
| routed | xgb | roc_auc | DeLong | 0.8515 | 0.8514 | 0.0001 | -0.0001 | 0.0003 | 0.318 | 1 | False | equal data |
| routed | tabpfn | pr_auc | paired bootstrap | 0.2442 | 0.2410 | 0.0032 | 0.0012 | 0.0055 | 0.002 | 0.038 | True | equal data |
| routed | tabpfn | recall_at_p50 | paired bootstrap | 0.1279 | 0.1166 | 0.0112 | -0.0085 | 0.0258 | 0.444 | 1 | False | equal data |
| routed | tabpfn | top1_capture | paired bootstrap | 0.1885 | 0.1915 | -0.0030 | -0.0065 | 0.0003 | 0.088 | 1 | False | equal data |
| routed | tabpfn | top2_capture | paired bootstrap | 0.2845 | 0.2855 | -0.0010 | -0.0048 | 0.0024 | 0.622 | 1 | False | equal data |
| routed | tabpfn | top5_capture | paired bootstrap | 0.4545 | 0.4558 | -0.0012 | -0.0038 | 0.0015 | 0.38 | 1 | False | equal data |
| routed | tabpfn | top1_precision | paired bootstrap | 0.4322 | 0.4391 | -0.0069 | -0.0148 | 0.0007 | 0.088 | 1 | False | equal data |
| routed | tabpfn | top2_precision | paired bootstrap | 0.3274 | 0.3285 | -0.0011 | -0.0054 | 0.0029 | 0.622 | 1 | False | equal data |
| routed | tabpfn | top5_precision | paired bootstrap | 0.2098 | 0.2104 | -0.0006 | -0.0017 | 0.0007 | 0.38 | 1 | False | equal data |
| routed | tabpfn | brier | paired bootstrap | 0.0196 | 0.0196 | 0.0000 | 0.0000 | 0.0001 | 0.03 | 0.54 | False | equal data |
| routed | tabpfn | roc_auc | DeLong | 0.8515 | 0.8499 | 0.0015 | 0.0008 | 0.0023 | 5.19e-05 | 0.0015 | True | equal data |
| routed | lr | pr_auc | paired bootstrap | 0.2442 | 0.1953 | 0.0489 | 0.0438 | 0.0541 | <1e-300 | 0.028 | True | equal data |
| routed | lr | recall_at_p50 | paired bootstrap | 0.1279 | 0.0384 | 0.0895 | 0.0693 | 0.1249 | <1e-300 | 0.028 | True | equal data |
| routed | lr | top1_capture | paired bootstrap | 0.1885 | 0.1608 | 0.0277 | 0.0216 | 0.0342 | <1e-300 | 0.028 | True | equal data |
| routed | lr | top2_capture | paired bootstrap | 0.2845 | 0.2548 | 0.0297 | 0.0220 | 0.0369 | <1e-300 | 0.028 | True | equal data |
| routed | lr | top5_capture | paired bootstrap | 0.4545 | 0.4236 | 0.0309 | 0.0229 | 0.0393 | <1e-300 | 0.028 | True | equal data |
| routed | lr | top1_precision | paired bootstrap | 0.4322 | 0.3686 | 0.0636 | 0.0497 | 0.0786 | <1e-300 | 0.028 | True | equal data |
| routed | lr | top2_precision | paired bootstrap | 0.3274 | 0.2932 | 0.0342 | 0.0250 | 0.0428 | <1e-300 | 0.028 | True | equal data |
| routed | lr | top5_precision | paired bootstrap | 0.2098 | 0.1955 | 0.0143 | 0.0106 | 0.0181 | <1e-300 | 0.028 | True | equal data |
| routed | lr | brier | paired bootstrap | 0.0196 | 0.0202 | -0.0006 | -0.0007 | -0.0005 | <1e-300 | 0.028 | True | equal data |
| routed | lr | roc_auc | DeLong | 0.8515 | 0.8388 | 0.0126 | 0.0106 | 0.0147 | 1.43e-34 | 4.3e-33 | True | equal data |
