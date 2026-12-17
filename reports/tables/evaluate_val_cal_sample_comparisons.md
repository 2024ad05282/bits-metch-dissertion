| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject | family | data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tabpfn | xgb | pr_auc | paired bootstrap | 0.2460 | 0.2438 | 0.0022 | 0.0002 | 0.0041 | 0.032 | 0.512 | False | ranking, raw scores | equal data |
| tabpfn | xgb | recall_at_p50 | paired bootstrap | 0.1252 | 0.1250 | 0.0002 | -0.0176 | 0.0142 | 0.918 | 1 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top1_capture | paired bootstrap | 0.1923 | 0.1879 | 0.0043 | 0.0011 | 0.0075 | 0.006 | 0.108 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top2_capture | paired bootstrap | 0.2847 | 0.2844 | 0.0004 | -0.0038 | 0.0047 | 0.892 | 1 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top5_capture | paired bootstrap | 0.4581 | 0.4549 | 0.0032 | -0.0000 | 0.0066 | 0.07 | 0.98 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top1_precision | paired bootstrap | 0.4408 | 0.4309 | 0.0099 | 0.0025 | 0.0171 | 0.006 | 0.108 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top2_precision | paired bootstrap | 0.3277 | 0.3272 | 0.0004 | -0.0043 | 0.0055 | 0.892 | 1 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top5_precision | paired bootstrap | 0.2115 | 0.2100 | 0.0015 | -0.0000 | 0.0030 | 0.07 | 0.98 | False | ranking, raw scores | equal data |
| tabpfn | xgb | roc_auc | DeLong | 0.8513 | 0.8514 | -0.0001 | -0.0007 | 0.0005 | 0.674 | 1 | False | ranking, raw scores | equal data |
| tabpfn | lr | pr_auc | paired bootstrap | 0.2460 | 0.2002 | 0.0458 | 0.0407 | 0.0505 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | recall_at_p50 | paired bootstrap | 0.1252 | 0.0442 | 0.0811 | 0.0536 | 0.1051 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top1_capture | paired bootstrap | 0.1923 | 0.1615 | 0.0307 | 0.0248 | 0.0367 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top2_capture | paired bootstrap | 0.2847 | 0.2542 | 0.0305 | 0.0240 | 0.0370 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top5_capture | paired bootstrap | 0.4581 | 0.4242 | 0.0339 | 0.0258 | 0.0423 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top1_precision | paired bootstrap | 0.4408 | 0.3704 | 0.0704 | 0.0568 | 0.0841 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top2_precision | paired bootstrap | 0.3277 | 0.2925 | 0.0351 | 0.0275 | 0.0428 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top5_precision | paired bootstrap | 0.2115 | 0.1958 | 0.0156 | 0.0120 | 0.0195 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | roc_auc | DeLong | 0.8513 | 0.8404 | 0.0109 | 0.0090 | 0.0128 | 4.93e-28 | 1.78e-26 | True | ranking, raw scores | equal data |
| xgb | lr | pr_auc | paired bootstrap | 0.2438 | 0.2002 | 0.0436 | 0.0381 | 0.0490 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | recall_at_p50 | paired bootstrap | 0.1250 | 0.0442 | 0.0809 | 0.0533 | 0.1113 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top1_capture | paired bootstrap | 0.1879 | 0.1615 | 0.0264 | 0.0201 | 0.0330 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top2_capture | paired bootstrap | 0.2844 | 0.2542 | 0.0301 | 0.0219 | 0.0381 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top5_capture | paired bootstrap | 0.4549 | 0.4242 | 0.0307 | 0.0218 | 0.0400 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top1_precision | paired bootstrap | 0.4309 | 0.3704 | 0.0605 | 0.0462 | 0.0756 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top2_precision | paired bootstrap | 0.3272 | 0.2925 | 0.0347 | 0.0252 | 0.0444 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top5_precision | paired bootstrap | 0.2100 | 0.1958 | 0.0142 | 0.0101 | 0.0184 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | roc_auc | DeLong | 0.8514 | 0.8404 | 0.0110 | 0.0090 | 0.0130 | 1.14e-27 | 3.99e-26 | True | ranking, raw scores | equal data |
| tabpfn_best | xgb | pr_auc | paired bootstrap | 0.2463 | 0.2438 | 0.0025 | 0.0001 | 0.0048 | 0.04 | 0.6 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | recall_at_p50 | paired bootstrap | 0.1367 | 0.1250 | 0.0116 | -0.0077 | 0.0227 | 0.182 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top1_capture | paired bootstrap | 0.1906 | 0.1879 | 0.0026 | -0.0013 | 0.0067 | 0.196 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top2_capture | paired bootstrap | 0.2873 | 0.2844 | 0.0030 | -0.0015 | 0.0077 | 0.208 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top5_capture | paired bootstrap | 0.4539 | 0.4549 | -0.0009 | -0.0059 | 0.0041 | 0.732 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top1_precision | paired bootstrap | 0.4369 | 0.4309 | 0.0060 | -0.0030 | 0.0154 | 0.196 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top2_precision | paired bootstrap | 0.3307 | 0.3272 | 0.0034 | -0.0018 | 0.0089 | 0.208 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top5_precision | paired bootstrap | 0.2096 | 0.2100 | -0.0004 | -0.0027 | 0.0019 | 0.732 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | roc_auc | DeLong | 0.8514 | 0.8514 | 0.0000 | -0.0005 | 0.0006 | 0.922 | 1 | False | ranking, raw scores | practical |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.2442 | 0.2438 | 0.0004 | -0.0001 | 0.0010 | 0.164 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | recall_at_p50 | paired bootstrap | 0.1279 | 0.1256 | 0.0022 | -0.0032 | 0.0068 | 0.374 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top1_capture | paired bootstrap | 0.1885 | 0.1879 | 0.0006 | -0.0004 | 0.0017 | 0.378 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top2_capture | paired bootstrap | 0.2845 | 0.2844 | 0.0001 | -0.0014 | 0.0016 | 0.866 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top5_capture | paired bootstrap | 0.4545 | 0.4549 | -0.0004 | -0.0019 | 0.0010 | 0.688 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top1_precision | paired bootstrap | 0.4322 | 0.4309 | 0.0013 | -0.0009 | 0.0038 | 0.378 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top2_precision | paired bootstrap | 0.3274 | 0.3272 | 0.0001 | -0.0016 | 0.0018 | 0.866 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top5_precision | paired bootstrap | 0.2098 | 0.2100 | -0.0002 | -0.0009 | 0.0004 | 0.688 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | brier | paired bootstrap | 0.0196 | 0.0196 | -0.0000 | -0.0000 | -0.0000 | 0.04 | 0.68 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | roc_auc | DeLong | 0.8515 | 0.8514 | 0.0001 | -0.0001 | 0.0003 | 0.318 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | pr_auc | paired bootstrap | 0.2442 | 0.2410 | 0.0032 | 0.0012 | 0.0055 | 0.002 | 0.038 | True | routing, calibrated scores | equal data |
| routed | tabpfn_cal | recall_at_p50 | paired bootstrap | 0.1279 | 0.1166 | 0.0112 | -0.0085 | 0.0258 | 0.444 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top1_capture | paired bootstrap | 0.1885 | 0.1915 | -0.0030 | -0.0065 | 0.0003 | 0.088 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top2_capture | paired bootstrap | 0.2845 | 0.2855 | -0.0010 | -0.0048 | 0.0024 | 0.622 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top5_capture | paired bootstrap | 0.4545 | 0.4558 | -0.0012 | -0.0038 | 0.0015 | 0.38 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top1_precision | paired bootstrap | 0.4322 | 0.4391 | -0.0069 | -0.0148 | 0.0007 | 0.088 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top2_precision | paired bootstrap | 0.3274 | 0.3285 | -0.0011 | -0.0054 | 0.0029 | 0.622 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top5_precision | paired bootstrap | 0.2098 | 0.2104 | -0.0006 | -0.0017 | 0.0007 | 0.38 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | brier | paired bootstrap | 0.0196 | 0.0196 | 0.0000 | 0.0000 | 0.0001 | 0.03 | 0.54 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | roc_auc | DeLong | 0.8515 | 0.8499 | 0.0015 | 0.0008 | 0.0023 | 5.19e-05 | 0.0015 | True | routing, calibrated scores | equal data |
| routed | lr_cal | pr_auc | paired bootstrap | 0.2442 | 0.1953 | 0.0489 | 0.0438 | 0.0541 | <1e-300 | 0.028 | True | routing, calibrated scores | equal data |
| routed | lr_cal | recall_at_p50 | paired bootstrap | 0.1279 | 0.0384 | 0.0895 | 0.0693 | 0.1249 | <1e-300 | 0.028 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top1_capture | paired bootstrap | 0.1885 | 0.1608 | 0.0277 | 0.0216 | 0.0342 | <1e-300 | 0.028 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top2_capture | paired bootstrap | 0.2845 | 0.2548 | 0.0297 | 0.0220 | 0.0369 | <1e-300 | 0.028 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top5_capture | paired bootstrap | 0.4545 | 0.4236 | 0.0309 | 0.0229 | 0.0393 | <1e-300 | 0.028 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top1_precision | paired bootstrap | 0.4322 | 0.3686 | 0.0636 | 0.0497 | 0.0786 | <1e-300 | 0.028 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top2_precision | paired bootstrap | 0.3274 | 0.2932 | 0.0342 | 0.0250 | 0.0428 | <1e-300 | 0.028 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top5_precision | paired bootstrap | 0.2098 | 0.1955 | 0.0143 | 0.0106 | 0.0181 | <1e-300 | 0.028 | True | routing, calibrated scores | equal data |
| routed | lr_cal | brier | paired bootstrap | 0.0196 | 0.0202 | -0.0006 | -0.0007 | -0.0005 | <1e-300 | 0.028 | True | routing, calibrated scores | equal data |
| routed | lr_cal | roc_auc | DeLong | 0.8515 | 0.8388 | 0.0126 | 0.0106 | 0.0147 | 1.43e-34 | 4.3e-33 | True | routing, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | brier | paired bootstrap | 0.0196 | 0.0196 | -0.0000 | -0.0001 | -0.0000 | 0.002 | 0.004 | True | probabilities, calibrated scores | equal data |
| tabpfn_cal | lr_cal | brier | paired bootstrap | 0.0196 | 0.0202 | -0.0006 | -0.0007 | -0.0006 | <1e-300 | 0.004 | True | probabilities, calibrated scores | equal data |
| xgb_cal | lr_cal | brier | paired bootstrap | 0.0196 | 0.0202 | -0.0006 | -0.0007 | -0.0005 | <1e-300 | 0.004 | True | probabilities, calibrated scores | equal data |
| tabpfn_best_cal | xgb_cal | brier | paired bootstrap | 0.0196 | 0.0196 | -0.0000 | -0.0001 | -0.0000 | 0.014 | 0.014 | True | probabilities, calibrated scores | practical |
| tabpfn_cal | xgb_cal | f1_max:f1 | paired bootstrap | 0.3134 | 0.3126 | 0.0008 | -0.0023 | 0.0040 | 0.604 | 1 | False | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | f1_max:precision | paired bootstrap | 0.2847 | 0.2966 | -0.0119 | -0.0156 | -0.0082 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | f1_max:recall | paired bootstrap | 0.3486 | 0.3304 | 0.0182 | 0.0128 | 0.0233 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | precision_50:precision | paired bootstrap | 0.5253 | 0.5011 | 0.0242 | 0.0116 | 0.0369 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | precision_50:recall | paired bootstrap | 0.1166 | 0.1256 | -0.0090 | -0.0133 | -0.0048 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | youden:balanced_accuracy | paired bootstrap | 0.7777 | 0.7760 | 0.0017 | 0.0000 | 0.0033 | 0.044 | 0.484 | False | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | f1_max:f1 | paired bootstrap | 0.3134 | 0.2819 | 0.0315 | 0.0263 | 0.0367 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | f1_max:precision | paired bootstrap | 0.2847 | 0.2618 | 0.0229 | 0.0175 | 0.0284 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | f1_max:recall | paired bootstrap | 0.3486 | 0.3053 | 0.0432 | 0.0349 | 0.0517 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | precision_50:precision | paired bootstrap | 0.5253 | 0.5037 | 0.0216 | -0.0283 | 0.0616 | 0.364 | 1 | False | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | precision_50:recall | paired bootstrap | 0.1166 | 0.0384 | 0.0782 | 0.0715 | 0.0848 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7777 | 0.7676 | 0.0100 | 0.0068 | 0.0132 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:f1 | paired bootstrap | 0.3126 | 0.2819 | 0.0307 | 0.0255 | 0.0359 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:precision | paired bootstrap | 0.2966 | 0.2618 | 0.0348 | 0.0287 | 0.0409 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:recall | paired bootstrap | 0.3304 | 0.3053 | 0.0251 | 0.0188 | 0.0309 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | precision_50:precision | paired bootstrap | 0.5011 | 0.5037 | -0.0026 | -0.0552 | 0.0425 | 0.926 | 1 | False | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | precision_50:recall | paired bootstrap | 0.1256 | 0.0384 | 0.0872 | 0.0792 | 0.0957 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7760 | 0.7676 | 0.0083 | 0.0057 | 0.0111 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:f1 | paired bootstrap | 0.3124 | 0.3126 | -0.0003 | -0.0021 | 0.0016 | 0.784 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:precision | paired bootstrap | 0.2930 | 0.2966 | -0.0037 | -0.0055 | -0.0018 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:recall | paired bootstrap | 0.3345 | 0.3304 | 0.0041 | 0.0021 | 0.0060 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | precision_50:precision | paired bootstrap | 0.5000 | 0.5011 | -0.0011 | -0.0054 | 0.0033 | 0.616 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | precision_50:recall | paired bootstrap | 0.1279 | 0.1256 | 0.0022 | 0.0010 | 0.0037 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | youden:balanced_accuracy | paired bootstrap | 0.7761 | 0.7760 | 0.0001 | -0.0004 | 0.0007 | 0.646 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:f1 | paired bootstrap | 0.3124 | 0.2819 | 0.0305 | 0.0251 | 0.0359 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:precision | paired bootstrap | 0.2930 | 0.2618 | 0.0312 | 0.0249 | 0.0374 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:recall | paired bootstrap | 0.3345 | 0.3053 | 0.0292 | 0.0226 | 0.0358 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | precision_50:precision | paired bootstrap | 0.5000 | 0.5037 | -0.0037 | -0.0584 | 0.0419 | 0.892 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | precision_50:recall | paired bootstrap | 0.1279 | 0.0384 | 0.0895 | 0.0809 | 0.0986 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7761 | 0.7676 | 0.0085 | 0.0057 | 0.0113 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_best_cal | xgb_cal | f1_max:f1 | paired bootstrap | 0.3136 | 0.3126 | 0.0010 | -0.0039 | 0.0063 | 0.708 | 1 | False | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | f1_max:precision | paired bootstrap | 0.2680 | 0.2966 | -0.0287 | -0.0342 | -0.0222 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | f1_max:recall | paired bootstrap | 0.3779 | 0.3304 | 0.0475 | 0.0403 | 0.0545 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | precision_50:precision | paired bootstrap | 0.5003 | 0.5011 | -0.0008 | -0.0137 | 0.0121 | 0.892 | 1 | False | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | precision_50:recall | paired bootstrap | 0.1363 | 0.1256 | 0.0107 | 0.0055 | 0.0162 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | youden:balanced_accuracy | paired bootstrap | 0.7765 | 0.7760 | 0.0006 | -0.0013 | 0.0023 | 0.574 | 1 | False | fixed thresholds, calibrated scores | practical |
