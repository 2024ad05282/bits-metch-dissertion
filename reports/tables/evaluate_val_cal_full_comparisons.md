| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject | family | data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xgb | lr | pr_auc | paired bootstrap | 0.2438 | 0.2002 | 0.0436 | 0.0381 | 0.0490 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | recall_at_p50 | paired bootstrap | 0.1250 | 0.0442 | 0.0809 | 0.0533 | 0.1113 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top1_capture | paired bootstrap | 0.1879 | 0.1615 | 0.0264 | 0.0201 | 0.0330 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top2_capture | paired bootstrap | 0.2844 | 0.2542 | 0.0301 | 0.0219 | 0.0381 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top5_capture | paired bootstrap | 0.4549 | 0.4242 | 0.0307 | 0.0218 | 0.0400 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top1_precision | paired bootstrap | 0.4309 | 0.3704 | 0.0605 | 0.0462 | 0.0756 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top2_precision | paired bootstrap | 0.3272 | 0.2925 | 0.0347 | 0.0252 | 0.0444 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top5_precision | paired bootstrap | 0.2100 | 0.1958 | 0.0142 | 0.0101 | 0.0184 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | roc_auc | DeLong | 0.8514 | 0.8404 | 0.0110 | 0.0090 | 0.0130 | 1.14e-27 | 1.03e-26 | True | ranking, raw scores | equal data |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.2442 | 0.2438 | 0.0004 | -0.0001 | 0.0010 | 0.164 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | recall_at_p50 | paired bootstrap | 0.1279 | 0.1256 | 0.0022 | -0.0032 | 0.0068 | 0.374 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top1_capture | paired bootstrap | 0.1885 | 0.1879 | 0.0006 | -0.0004 | 0.0017 | 0.378 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top2_capture | paired bootstrap | 0.2845 | 0.2844 | 0.0001 | -0.0014 | 0.0016 | 0.866 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top5_capture | paired bootstrap | 0.4545 | 0.4549 | -0.0004 | -0.0019 | 0.0010 | 0.688 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top1_precision | paired bootstrap | 0.4322 | 0.4309 | 0.0013 | -0.0009 | 0.0038 | 0.378 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top2_precision | paired bootstrap | 0.3274 | 0.3272 | 0.0001 | -0.0016 | 0.0018 | 0.866 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top5_precision | paired bootstrap | 0.2098 | 0.2100 | -0.0002 | -0.0009 | 0.0004 | 0.688 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | brier | paired bootstrap | 0.0196 | 0.0196 | -0.0000 | -0.0000 | -0.0000 | 0.04 | 0.4 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | roc_auc | DeLong | 0.8515 | 0.8514 | 0.0001 | -0.0001 | 0.0003 | 0.318 | 1 | False | routing, calibrated scores | equal data |
| routed | lr_cal | pr_auc | paired bootstrap | 0.2442 | 0.1953 | 0.0489 | 0.0438 | 0.0541 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | recall_at_p50 | paired bootstrap | 0.1279 | 0.0384 | 0.0895 | 0.0693 | 0.1249 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top1_capture | paired bootstrap | 0.1885 | 0.1608 | 0.0277 | 0.0216 | 0.0342 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top2_capture | paired bootstrap | 0.2845 | 0.2548 | 0.0297 | 0.0220 | 0.0369 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top5_capture | paired bootstrap | 0.4545 | 0.4236 | 0.0309 | 0.0229 | 0.0393 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top1_precision | paired bootstrap | 0.4322 | 0.3686 | 0.0636 | 0.0497 | 0.0786 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top2_precision | paired bootstrap | 0.3274 | 0.2932 | 0.0342 | 0.0250 | 0.0428 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top5_precision | paired bootstrap | 0.2098 | 0.1955 | 0.0143 | 0.0106 | 0.0181 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | brier | paired bootstrap | 0.0196 | 0.0202 | -0.0006 | -0.0007 | -0.0005 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | roc_auc | DeLong | 0.8515 | 0.8388 | 0.0126 | 0.0106 | 0.0147 | 1.43e-34 | 2.87e-33 | True | routing, calibrated scores | equal data |
| xgb_cal | lr_cal | brier | paired bootstrap | 0.0196 | 0.0202 | -0.0006 | -0.0007 | -0.0005 | <1e-300 | 0.001 | True | probabilities, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:f1 | paired bootstrap | 0.3126 | 0.2819 | 0.0307 | 0.0255 | 0.0359 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:precision | paired bootstrap | 0.2966 | 0.2618 | 0.0348 | 0.0287 | 0.0409 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:recall | paired bootstrap | 0.3304 | 0.3053 | 0.0251 | 0.0188 | 0.0309 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | precision_50:precision | paired bootstrap | 0.5011 | 0.5037 | -0.0026 | -0.0552 | 0.0425 | 0.926 | 1 | False | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | precision_50:recall | paired bootstrap | 0.1256 | 0.0384 | 0.0872 | 0.0792 | 0.0957 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7760 | 0.7676 | 0.0083 | 0.0057 | 0.0111 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:f1 | paired bootstrap | 0.3124 | 0.3126 | -0.0003 | -0.0021 | 0.0016 | 0.784 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:precision | paired bootstrap | 0.2930 | 0.2966 | -0.0037 | -0.0055 | -0.0018 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:recall | paired bootstrap | 0.3345 | 0.3304 | 0.0041 | 0.0021 | 0.0060 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | precision_50:precision | paired bootstrap | 0.5000 | 0.5011 | -0.0011 | -0.0054 | 0.0033 | 0.616 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | precision_50:recall | paired bootstrap | 0.1279 | 0.1256 | 0.0022 | 0.0010 | 0.0037 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | youden:balanced_accuracy | paired bootstrap | 0.7761 | 0.7760 | 0.0001 | -0.0004 | 0.0007 | 0.646 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:f1 | paired bootstrap | 0.3124 | 0.2819 | 0.0305 | 0.0251 | 0.0359 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:precision | paired bootstrap | 0.2930 | 0.2618 | 0.0312 | 0.0249 | 0.0374 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:recall | paired bootstrap | 0.3345 | 0.3053 | 0.0292 | 0.0226 | 0.0358 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | precision_50:precision | paired bootstrap | 0.5000 | 0.5037 | -0.0037 | -0.0584 | 0.0419 | 0.892 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | precision_50:recall | paired bootstrap | 0.1279 | 0.0384 | 0.0895 | 0.0809 | 0.0986 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7761 | 0.7676 | 0.0085 | 0.0057 | 0.0113 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
