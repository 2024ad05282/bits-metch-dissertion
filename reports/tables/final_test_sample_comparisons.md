| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject | family | data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tabpfn | xgb | pr_auc | paired bootstrap | 0.3532 | 0.3494 | 0.0038 | 0.0011 | 0.0063 | 0.002 | 0.036 | True | ranking, raw scores | equal data |
| tabpfn | xgb | recall_at_p50 | paired bootstrap | 0.2695 | 0.2579 | 0.0116 | 0.0002 | 0.0234 | 0.05 | 0.85 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top1_capture | paired bootstrap | 0.1283 | 0.1252 | 0.0031 | -0.0002 | 0.0061 | 0.068 | 1 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top2_capture | paired bootstrap | 0.2141 | 0.2120 | 0.0022 | -0.0017 | 0.0065 | 0.31 | 1 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top5_capture | paired bootstrap | 0.3856 | 0.3830 | 0.0026 | -0.0022 | 0.0072 | 0.282 | 1 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top1_precision | paired bootstrap | 0.5684 | 0.5548 | 0.0136 | -0.0010 | 0.0272 | 0.068 | 1 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top2_precision | paired bootstrap | 0.4804 | 0.4754 | 0.0049 | -0.0039 | 0.0149 | 0.31 | 1 | False | ranking, raw scores | equal data |
| tabpfn | xgb | top5_precision | paired bootstrap | 0.3493 | 0.3470 | 0.0024 | -0.0020 | 0.0065 | 0.282 | 1 | False | ranking, raw scores | equal data |
| tabpfn | xgb | roc_auc | DeLong | 0.8598 | 0.8595 | 0.0003 | -0.0003 | 0.0009 | 0.369 | 1 | False | ranking, raw scores | equal data |
| tabpfn | lr | pr_auc | paired bootstrap | 0.3532 | 0.2904 | 0.0629 | 0.0550 | 0.0696 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | recall_at_p50 | paired bootstrap | 0.2695 | 0.1419 | 0.1277 | 0.0920 | 0.1545 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top1_capture | paired bootstrap | 0.1283 | 0.1077 | 0.0206 | 0.0145 | 0.0267 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top2_capture | paired bootstrap | 0.2141 | 0.1848 | 0.0293 | 0.0226 | 0.0366 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top5_capture | paired bootstrap | 0.3856 | 0.3370 | 0.0486 | 0.0405 | 0.0578 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top1_precision | paired bootstrap | 0.5684 | 0.4772 | 0.0912 | 0.0647 | 0.1171 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top2_precision | paired bootstrap | 0.4804 | 0.4145 | 0.0658 | 0.0503 | 0.0808 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | top5_precision | paired bootstrap | 0.3493 | 0.3053 | 0.0440 | 0.0368 | 0.0519 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| tabpfn | lr | roc_auc | DeLong | 0.8598 | 0.8457 | 0.0142 | 0.0122 | 0.0161 | 1.34e-46 | 4.81e-45 | True | ranking, raw scores | equal data |
| xgb | lr | pr_auc | paired bootstrap | 0.3494 | 0.2904 | 0.0591 | 0.0508 | 0.0665 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | recall_at_p50 | paired bootstrap | 0.2579 | 0.1419 | 0.1160 | 0.0802 | 0.1447 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top1_capture | paired bootstrap | 0.1252 | 0.1077 | 0.0175 | 0.0123 | 0.0229 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top2_capture | paired bootstrap | 0.2120 | 0.1848 | 0.0272 | 0.0195 | 0.0349 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top5_capture | paired bootstrap | 0.3830 | 0.3370 | 0.0460 | 0.0375 | 0.0552 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top1_precision | paired bootstrap | 0.5548 | 0.4772 | 0.0776 | 0.0546 | 0.0996 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top2_precision | paired bootstrap | 0.4754 | 0.4145 | 0.0609 | 0.0438 | 0.0778 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | top5_precision | paired bootstrap | 0.3470 | 0.3053 | 0.0417 | 0.0345 | 0.0492 | <1e-300 | 0.034 | True | ranking, raw scores | equal data |
| xgb | lr | roc_auc | DeLong | 0.8595 | 0.8457 | 0.0139 | 0.0118 | 0.0159 | 1.7e-40 | 5.93e-39 | True | ranking, raw scores | equal data |
| tabpfn_best | xgb | pr_auc | paired bootstrap | 0.3517 | 0.3494 | 0.0023 | -0.0009 | 0.0053 | 0.134 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | recall_at_p50 | paired bootstrap | 0.2586 | 0.2579 | 0.0007 | -0.0104 | 0.0179 | 0.56 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top1_capture | paired bootstrap | 0.1263 | 0.1252 | 0.0011 | -0.0024 | 0.0044 | 0.508 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top2_capture | paired bootstrap | 0.2133 | 0.2120 | 0.0013 | -0.0026 | 0.0053 | 0.534 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top5_capture | paired bootstrap | 0.3843 | 0.3830 | 0.0013 | -0.0038 | 0.0066 | 0.674 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top1_precision | paired bootstrap | 0.5597 | 0.5548 | 0.0048 | -0.0100 | 0.0193 | 0.508 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top2_precision | paired bootstrap | 0.4784 | 0.4754 | 0.0029 | -0.0060 | 0.0117 | 0.534 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | top5_precision | paired bootstrap | 0.3481 | 0.3470 | 0.0012 | -0.0034 | 0.0061 | 0.674 | 1 | False | ranking, raw scores | practical |
| tabpfn_best | xgb | roc_auc | DeLong | 0.8595 | 0.8595 | -0.0000 | -0.0006 | 0.0006 | 0.952 | 1 | False | ranking, raw scores | practical |
| routed | xgb_cal | pr_auc | paired bootstrap | 0.3493 | 0.3494 | -0.0001 | -0.0007 | 0.0006 | 0.834 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | recall_at_p50 | paired bootstrap | 0.2577 | 0.2579 | -0.0002 | -0.0057 | 0.0046 | 0.776 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top1_capture | paired bootstrap | 0.1257 | 0.1252 | 0.0004 | -0.0008 | 0.0016 | 0.566 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top2_capture | paired bootstrap | 0.2117 | 0.2120 | -0.0003 | -0.0013 | 0.0006 | 0.57 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top5_capture | paired bootstrap | 0.3830 | 0.3830 | 0.0001 | -0.0016 | 0.0017 | 1 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top1_precision | paired bootstrap | 0.5567 | 0.5548 | 0.0019 | -0.0034 | 0.0068 | 0.566 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top2_precision | paired bootstrap | 0.4748 | 0.4754 | -0.0007 | -0.0029 | 0.0014 | 0.57 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | top5_precision | paired bootstrap | 0.3470 | 0.3470 | 0.0001 | -0.0015 | 0.0016 | 1 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | brier | paired bootstrap | 0.0356 | 0.0356 | 0.0000 | -0.0000 | 0.0000 | 0.474 | 1 | False | routing, calibrated scores | equal data |
| routed | xgb_cal | roc_auc | DeLong | 0.8594 | 0.8595 | -0.0002 | -0.0003 | 0.0000 | 0.123 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | pr_auc | paired bootstrap | 0.3493 | 0.3401 | 0.0092 | 0.0063 | 0.0121 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | tabpfn_cal | recall_at_p50 | paired bootstrap | 0.2577 | 0.2625 | -0.0048 | -0.0154 | 0.0130 | 0.706 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top1_capture | paired bootstrap | 0.1257 | 0.1281 | -0.0025 | -0.0055 | 0.0004 | 0.094 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top2_capture | paired bootstrap | 0.2117 | 0.2139 | -0.0022 | -0.0059 | 0.0013 | 0.238 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top5_capture | paired bootstrap | 0.3830 | 0.3845 | -0.0015 | -0.0060 | 0.0031 | 0.502 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top1_precision | paired bootstrap | 0.5567 | 0.5676 | -0.0109 | -0.0241 | 0.0016 | 0.094 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top2_precision | paired bootstrap | 0.4748 | 0.4798 | -0.0050 | -0.0135 | 0.0029 | 0.238 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | top5_precision | paired bootstrap | 0.3470 | 0.3484 | -0.0013 | -0.0054 | 0.0029 | 0.502 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | brier | paired bootstrap | 0.0356 | 0.0356 | 0.0000 | -0.0001 | 0.0001 | 0.89 | 1 | False | routing, calibrated scores | equal data |
| routed | tabpfn_cal | roc_auc | DeLong | 0.8594 | 0.8595 | -0.0001 | -0.0008 | 0.0005 | 0.645 | 1 | False | routing, calibrated scores | equal data |
| routed | lr_cal | pr_auc | paired bootstrap | 0.3493 | 0.2765 | 0.0729 | 0.0650 | 0.0804 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | lr_cal | recall_at_p50 | paired bootstrap | 0.2577 | 0.1369 | 0.1209 | 0.0947 | 0.1582 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top1_capture | paired bootstrap | 0.1257 | 0.1078 | 0.0179 | 0.0128 | 0.0231 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top2_capture | paired bootstrap | 0.2117 | 0.1839 | 0.0278 | 0.0204 | 0.0358 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top5_capture | paired bootstrap | 0.3830 | 0.3369 | 0.0462 | 0.0377 | 0.0556 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top1_precision | paired bootstrap | 0.5567 | 0.4775 | 0.0793 | 0.0574 | 0.0997 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top2_precision | paired bootstrap | 0.4748 | 0.4124 | 0.0624 | 0.0459 | 0.0791 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | lr_cal | top5_precision | paired bootstrap | 0.3470 | 0.3052 | 0.0418 | 0.0346 | 0.0494 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | lr_cal | brier | paired bootstrap | 0.0356 | 0.0376 | -0.0019 | -0.0022 | -0.0017 | <1e-300 | 0.029 | True | routing, calibrated scores | equal data |
| routed | lr_cal | roc_auc | DeLong | 0.8594 | 0.8455 | 0.0139 | 0.0119 | 0.0159 | 8.13e-41 | 2.44e-39 | True | routing, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | brier | paired bootstrap | 0.0356 | 0.0356 | 0.0000 | -0.0001 | 0.0001 | 0.97 | 0.97 | False | probabilities, calibrated scores | equal data |
| tabpfn_cal | lr_cal | brier | paired bootstrap | 0.0356 | 0.0376 | -0.0019 | -0.0022 | -0.0017 | <1e-300 | 0.004 | True | probabilities, calibrated scores | equal data |
| xgb_cal | lr_cal | brier | paired bootstrap | 0.0356 | 0.0376 | -0.0019 | -0.0022 | -0.0017 | <1e-300 | 0.004 | True | probabilities, calibrated scores | equal data |
| tabpfn_best_cal | xgb_cal | brier | paired bootstrap | 0.0357 | 0.0356 | 0.0000 | -0.0001 | 0.0001 | 0.428 | 0.856 | False | probabilities, calibrated scores | practical |
| tabpfn_cal | xgb_cal | f1_max:f1 | paired bootstrap | 0.3698 | 0.3790 | -0.0093 | -0.0129 | -0.0059 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | f1_max:precision | paired bootstrap | 0.2795 | 0.2989 | -0.0194 | -0.0230 | -0.0160 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | f1_max:recall | paired bootstrap | 0.5461 | 0.5178 | 0.0282 | 0.0224 | 0.0342 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | precision_50:precision | paired bootstrap | 0.5112 | 0.4900 | 0.0212 | 0.0124 | 0.0295 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | precision_50:recall | paired bootstrap | 0.2601 | 0.2628 | -0.0026 | -0.0079 | 0.0024 | 0.308 | 1 | False | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | xgb_cal | youden:balanced_accuracy | paired bootstrap | 0.7453 | 0.7482 | -0.0029 | -0.0051 | -0.0005 | 0.02 | 0.162 | False | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | f1_max:f1 | paired bootstrap | 0.3698 | 0.3369 | 0.0328 | 0.0268 | 0.0395 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | f1_max:precision | paired bootstrap | 0.2795 | 0.2471 | 0.0324 | 0.0263 | 0.0391 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | f1_max:recall | paired bootstrap | 0.5461 | 0.5295 | 0.0166 | 0.0070 | 0.0269 | 0.004 | 0.044 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | precision_50:precision | paired bootstrap | 0.5112 | 0.5053 | 0.0059 | -0.0204 | 0.0336 | 0.666 | 1 | False | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | precision_50:recall | paired bootstrap | 0.2601 | 0.1369 | 0.1233 | 0.1101 | 0.1357 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_cal | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7453 | 0.7305 | 0.0147 | 0.0115 | 0.0181 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:f1 | paired bootstrap | 0.3790 | 0.3369 | 0.0421 | 0.0361 | 0.0491 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:precision | paired bootstrap | 0.2989 | 0.2471 | 0.0519 | 0.0453 | 0.0592 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | f1_max:recall | paired bootstrap | 0.5178 | 0.5295 | -0.0116 | -0.0229 | 0.0010 | 0.078 | 0.546 | False | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | precision_50:precision | paired bootstrap | 0.4900 | 0.5053 | -0.0153 | -0.0418 | 0.0136 | 0.296 | 1 | False | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | precision_50:recall | paired bootstrap | 0.2628 | 0.1369 | 0.1259 | 0.1119 | 0.1404 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| xgb_cal | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7482 | 0.7305 | 0.0177 | 0.0138 | 0.0214 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:f1 | paired bootstrap | 0.3773 | 0.3790 | -0.0018 | -0.0031 | -0.0004 | 0.018 | 0.162 | False | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:precision | paired bootstrap | 0.2952 | 0.2989 | -0.0037 | -0.0050 | -0.0025 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | f1_max:recall | paired bootstrap | 0.5227 | 0.5178 | 0.0048 | 0.0028 | 0.0068 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | precision_50:precision | paired bootstrap | 0.4868 | 0.4900 | -0.0032 | -0.0057 | -0.0009 | 0.012 | 0.12 | False | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | precision_50:recall | paired bootstrap | 0.2660 | 0.2628 | 0.0033 | 0.0017 | 0.0050 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | xgb_cal | youden:balanced_accuracy | paired bootstrap | 0.7482 | 0.7482 | -0.0000 | -0.0005 | 0.0005 | 0.892 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:f1 | paired bootstrap | 0.3773 | 0.3369 | 0.0404 | 0.0345 | 0.0473 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:precision | paired bootstrap | 0.2952 | 0.2471 | 0.0481 | 0.0417 | 0.0553 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | f1_max:recall | paired bootstrap | 0.5227 | 0.5295 | -0.0068 | -0.0180 | 0.0058 | 0.282 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | precision_50:precision | paired bootstrap | 0.4868 | 0.5053 | -0.0185 | -0.0452 | 0.0104 | 0.192 | 1 | False | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | precision_50:recall | paired bootstrap | 0.2660 | 0.1369 | 0.1292 | 0.1156 | 0.1435 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| routed | lr_cal | youden:balanced_accuracy | paired bootstrap | 0.7482 | 0.7305 | 0.0176 | 0.0139 | 0.0214 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | equal data |
| tabpfn_best_cal | xgb_cal | f1_max:f1 | paired bootstrap | 0.3589 | 0.3790 | -0.0201 | -0.0246 | -0.0156 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | f1_max:precision | paired bootstrap | 0.2608 | 0.2989 | -0.0381 | -0.0417 | -0.0344 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | f1_max:recall | paired bootstrap | 0.5752 | 0.5178 | 0.0574 | 0.0498 | 0.0650 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | precision_50:precision | paired bootstrap | 0.4670 | 0.4900 | -0.0230 | -0.0319 | -0.0132 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | precision_50:recall | paired bootstrap | 0.2947 | 0.2628 | 0.0320 | 0.0251 | 0.0384 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | practical |
| tabpfn_best_cal | xgb_cal | youden:balanced_accuracy | paired bootstrap | 0.7422 | 0.7482 | -0.0060 | -0.0085 | -0.0034 | <1e-300 | 0.036 | True | fixed thresholds, calibrated scores | practical |
