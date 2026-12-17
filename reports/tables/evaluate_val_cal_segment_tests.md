| test | models | blocks | statistic | p | detail |
|---|---|---|---|---|---|
| Friedman | lr_cal, xgb_cal, routed | 26 | 22.9091 | 1.06e-05 | mean rank (1 = best): lr_cal 2.69, xgb_cal 1.77, routed 1.54; Nemenyi critical difference 0.65 |
| Wilcoxon signed-rank | xgb_cal vs lr_cal | 26 | 24.0000 | 2.27e-05 | 26 non-zero differences; median difference +0.0471; first model higher in 22, lower in 4 |
| Wilcoxon signed-rank | tabpfn_cal vs xgb_cal | 26 | 163.0000 | 0.764 | 26 non-zero differences; median difference -0.0005; first model higher in 12, lower in 14 |
| Wilcoxon signed-rank | routed vs xgb_cal | 26 | 5.0000 | 0.0218 | 10 non-zero differences; median difference +0.0000; first model higher in 8, lower in 2 |
