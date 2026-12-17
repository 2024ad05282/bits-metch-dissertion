| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject | family | data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xgb | lr | pr_auc | paired bootstrap | 0.3449 | 0.2873 | 0.0576 | 0.0538 | 0.0610 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | recall_at_p50 | paired bootstrap | 0.2562 | 0.1336 | 0.1226 | 0.1072 | 0.1339 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top1_capture | paired bootstrap | 0.1266 | 0.1108 | 0.0157 | 0.0130 | 0.0186 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top2_capture | paired bootstrap | 0.2149 | 0.1881 | 0.0268 | 0.0236 | 0.0300 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top5_capture | paired bootstrap | 0.3855 | 0.3444 | 0.0411 | 0.0370 | 0.0456 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top1_precision | paired bootstrap | 0.5622 | 0.4923 | 0.0700 | 0.0571 | 0.0827 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top2_precision | paired bootstrap | 0.4789 | 0.4193 | 0.0596 | 0.0534 | 0.0664 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | top5_precision | paired bootstrap | 0.3445 | 0.3078 | 0.0368 | 0.0332 | 0.0408 | <1e-300 | 0.008 | True | ranking, raw scores | equal data |
| xgb | lr | roc_auc | DeLong | 0.8630 | 0.8497 | 0.0133 | 0.0124 | 0.0142 | 7.66e-185 | 6.89e-184 | True | ranking, raw scores | equal data |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.3449 | 0.3449 | -0.0000 | -0.0003 | 0.0003 | 0.848 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | recall_at_p50 | paired bootstrap | 0.2548 | 0.2562 | -0.0014 | -0.0052 | 0.0022 | 0.838 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top1_capture | paired bootstrap | 0.1267 | 0.1266 | 0.0001 | -0.0003 | 0.0006 | 0.564 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top2_capture | paired bootstrap | 0.2145 | 0.2149 | -0.0003 | -0.0009 | 0.0002 | 0.17 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top5_capture | paired bootstrap | 0.3850 | 0.3855 | -0.0005 | -0.0011 | 0.0001 | 0.132 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top1_precision | paired bootstrap | 0.5629 | 0.5622 | 0.0006 | -0.0013 | 0.0026 | 0.564 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top2_precision | paired bootstrap | 0.4782 | 0.4789 | -0.0008 | -0.0019 | 0.0004 | 0.17 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top5_precision | paired bootstrap | 0.3441 | 0.3445 | -0.0004 | -0.0010 | 0.0001 | 0.132 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | brier | paired bootstrap | 0.0350 | 0.0350 | 0.0000 | -0.0000 | 0.0000 | 0.42 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | roc_auc | DeLong | 0.8630 | 0.8630 | 0.0000 | -0.0001 | 0.0001 | 0.462 | 1 | False | routing, calibrated scores | equal data |
| routed | lr_cal | pr_auc | paired bootstrap | 0.3449 | 0.2755 | 0.0694 | 0.0654 | 0.0727 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | recall_at_p50 | paired bootstrap | 0.2548 | 0.1327 | 0.1221 | 0.1111 | 0.1529 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top1_capture | paired bootstrap | 0.1267 | 0.1102 | 0.0165 | 0.0139 | 0.0194 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top2_capture | paired bootstrap | 0.2145 | 0.1876 | 0.0270 | 0.0239 | 0.0301 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top5_capture | paired bootstrap | 0.3850 | 0.3434 | 0.0416 | 0.0375 | 0.0462 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top1_precision | paired bootstrap | 0.5629 | 0.4897 | 0.0732 | 0.0614 | 0.0858 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top2_precision | paired bootstrap | 0.4782 | 0.4180 | 0.0601 | 0.0542 | 0.0670 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top5_precision | paired bootstrap | 0.3441 | 0.3069 | 0.0372 | 0.0334 | 0.0412 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | brier | paired bootstrap | 0.0350 | 0.0369 | -0.0018 | -0.0020 | -0.0017 | <1e-300 | 0.019 | True | routing, calibrated scores | equal data |
| routed | lr_cal | roc_auc | DeLong | 0.8630 | 0.8496 | 0.0134 | 0.0125 | 0.0143 | 6.14e-190 | 1.23e-188 | True | routing, calibrated scores | equal data |
| xgb_cal | lr_cal | brier | paired bootstrap | 0.0350 | 0.0369 | -0.0019 | -0.0020 | -0.0017 | <1e-300 | 0.001 | True | probabilities, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:f1 | paired bootstrap | 0.3765 | 0.3340 | 0.0425 | 0.0388 | 0.0461 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:precision | paired bootstrap | 0.2951 | 0.2442 | 0.0509 | 0.0463 | 0.0557 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:recall | paired bootstrap | 0.5200 | 0.5280 | -0.0081 | -0.0141 | -0.0020 | 0.012 | 0.06 | False | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | precision_50:precision | paired bootstrap | 0.4898 | 0.4991 | -0.0093 | -0.0236 | 0.0052 | 0.19 | 0.57 | False | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | precision_50:recall | paired bootstrap | 0.2647 | 0.1358 | 0.1289 | 0.1188 | 0.1384 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7526 | 0.7335 | 0.0191 | 0.0167 | 0.0219 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:f1 | paired bootstrap | 0.3749 | 0.3765 | -0.0016 | -0.0021 | -0.0011 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:precision | paired bootstrap | 0.2915 | 0.2951 | -0.0036 | -0.0041 | -0.0031 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:recall | paired bootstrap | 0.5252 | 0.5200 | 0.0052 | 0.0043 | 0.0061 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | precision_50:precision | paired bootstrap | 0.4857 | 0.4898 | -0.0041 | -0.0053 | -0.0029 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | precision_50:recall | paired bootstrap | 0.2682 | 0.2647 | 0.0035 | 0.0029 | 0.0043 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | youden:balanced_accuracy | paired bootstrap | 0.7526 | 0.7526 | -0.0000 | -0.0002 | 0.0002 | 0.898 | 0.898 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:f1 | paired bootstrap | 0.3749 | 0.3340 | 0.0409 | 0.0372 | 0.0445 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:precision | paired bootstrap | 0.2915 | 0.2442 | 0.0472 | 0.0429 | 0.0519 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:recall | paired bootstrap | 0.5252 | 0.5280 | -0.0029 | -0.0087 | 0.0033 | 0.38 | 0.76 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | precision_50:precision | paired bootstrap | 0.4857 | 0.4991 | -0.0134 | -0.0280 | 0.0013 | 0.068 | 0.272 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | precision_50:recall | paired bootstrap | 0.2682 | 0.1358 | 0.1325 | 0.1225 | 0.1420 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7526 | 0.7335 | 0.0191 | 0.0168 | 0.0218 | <1e-300 | 0.018 | True | fixed thresholds, calibrated scores | equal data |
