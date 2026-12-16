| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject | scores | data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tabpfn | xgb | pr_auc | paired bootstrap | 0.2460 | 0.2438 | 0.0022 | 0.0002 | 0.0041 | 0.032 | 0.512 | False | raw | equal data |
| tabpfn | xgb | recall_at_p50 | paired bootstrap | 0.1252 | 0.1250 | 0.0002 | -0.0176 | 0.0142 | 0.918 | 1 | False | raw | equal data |
| tabpfn | xgb | top1_capture | paired bootstrap | 0.1923 | 0.1879 | 0.0043 | 0.0011 | 0.0075 | 0.006 | 0.108 | False | raw | equal data |
| tabpfn | xgb | top2_capture | paired bootstrap | 0.2847 | 0.2844 | 0.0004 | -0.0038 | 0.0047 | 0.892 | 1 | False | raw | equal data |
| tabpfn | xgb | top5_capture | paired bootstrap | 0.4581 | 0.4549 | 0.0032 | -0.0000 | 0.0066 | 0.07 | 0.98 | False | raw | equal data |
| tabpfn | xgb | top1_precision | paired bootstrap | 0.4408 | 0.4309 | 0.0099 | 0.0025 | 0.0171 | 0.006 | 0.108 | False | raw | equal data |
| tabpfn | xgb | top2_precision | paired bootstrap | 0.3277 | 0.3272 | 0.0004 | -0.0043 | 0.0055 | 0.892 | 1 | False | raw | equal data |
| tabpfn | xgb | top5_precision | paired bootstrap | 0.2115 | 0.2100 | 0.0015 | -0.0000 | 0.0030 | 0.07 | 0.98 | False | raw | equal data |
| tabpfn | xgb | roc_auc | DeLong | 0.8513 | 0.8514 | -0.0001 | -0.0007 | 0.0005 | 0.674 | 1 | False | raw | equal data |
| tabpfn | lr | pr_auc | paired bootstrap | 0.2460 | 0.2002 | 0.0458 | 0.0407 | 0.0505 | <1e-300 | 0.026 | True | raw | equal data |
| tabpfn | lr | recall_at_p50 | paired bootstrap | 0.1252 | 0.0442 | 0.0811 | 0.0536 | 0.1051 | <1e-300 | 0.026 | True | raw | equal data |
| tabpfn | lr | top1_capture | paired bootstrap | 0.1923 | 0.1615 | 0.0307 | 0.0248 | 0.0367 | <1e-300 | 0.026 | True | raw | equal data |
| tabpfn | lr | top2_capture | paired bootstrap | 0.2847 | 0.2542 | 0.0305 | 0.0240 | 0.0370 | <1e-300 | 0.026 | True | raw | equal data |
| tabpfn | lr | top5_capture | paired bootstrap | 0.4581 | 0.4242 | 0.0339 | 0.0258 | 0.0423 | <1e-300 | 0.026 | True | raw | equal data |
| tabpfn | lr | top1_precision | paired bootstrap | 0.4408 | 0.3704 | 0.0704 | 0.0568 | 0.0841 | <1e-300 | 0.026 | True | raw | equal data |
| tabpfn | lr | top2_precision | paired bootstrap | 0.3277 | 0.2925 | 0.0351 | 0.0275 | 0.0428 | <1e-300 | 0.026 | True | raw | equal data |
| tabpfn | lr | top5_precision | paired bootstrap | 0.2115 | 0.1958 | 0.0156 | 0.0120 | 0.0195 | <1e-300 | 0.026 | True | raw | equal data |
| tabpfn | lr | roc_auc | DeLong | 0.8513 | 0.8404 | 0.0109 | 0.0090 | 0.0128 | 4.93e-28 | 1.33e-26 | True | raw | equal data |
| tabpfn_best | xgb | pr_auc | paired bootstrap | 0.2463 | 0.2438 | 0.0025 | 0.0001 | 0.0048 | 0.04 | 0.6 | False | raw | practical |
| tabpfn_best | xgb | recall_at_p50 | paired bootstrap | 0.1367 | 0.1250 | 0.0116 | -0.0077 | 0.0227 | 0.182 | 1 | False | raw | practical |
| tabpfn_best | xgb | top1_capture | paired bootstrap | 0.1906 | 0.1879 | 0.0026 | -0.0013 | 0.0067 | 0.196 | 1 | False | raw | practical |
| tabpfn_best | xgb | top2_capture | paired bootstrap | 0.2873 | 0.2844 | 0.0030 | -0.0015 | 0.0077 | 0.208 | 1 | False | raw | practical |
| tabpfn_best | xgb | top5_capture | paired bootstrap | 0.4539 | 0.4549 | -0.0009 | -0.0059 | 0.0041 | 0.732 | 1 | False | raw | practical |
| tabpfn_best | xgb | top1_precision | paired bootstrap | 0.4369 | 0.4309 | 0.0060 | -0.0030 | 0.0154 | 0.196 | 1 | False | raw | practical |
| tabpfn_best | xgb | top2_precision | paired bootstrap | 0.3307 | 0.3272 | 0.0034 | -0.0018 | 0.0089 | 0.208 | 1 | False | raw | practical |
| tabpfn_best | xgb | top5_precision | paired bootstrap | 0.2096 | 0.2100 | -0.0004 | -0.0027 | 0.0019 | 0.732 | 1 | False | raw | practical |
| tabpfn_best | xgb | roc_auc | DeLong | 0.8514 | 0.8514 | 0.0000 | -0.0005 | 0.0006 | 0.922 | 1 | False | raw | practical |
| tabpfn_cal | xgb_cal | brier | paired bootstrap | 0.0196 | 0.0196 | -0.0000 | -0.0001 | -0.0000 | 0.002 | 0.004 | True | calibrated (OOF) | equal data |
| tabpfn_cal | lr_cal | brier | paired bootstrap | 0.0196 | 0.0202 | -0.0006 | -0.0007 | -0.0006 | <1e-300 | 0.003 | True | calibrated (OOF) | equal data |
| tabpfn_best_cal | xgb_cal | brier | paired bootstrap | 0.0196 | 0.0196 | -0.0000 | -0.0001 | -0.0000 | 0.014 | 0.014 | True | calibrated (OOF) | practical |
