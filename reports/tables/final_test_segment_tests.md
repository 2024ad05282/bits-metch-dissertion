| test | models | blocks | statistic | p | detail |
|---|---|---|---|---|---|
| Friedman | lr_cal, xgb_cal, routed | 26 | 44.4545 | 2.22e-10 | mean rank (1 = best): lr_cal 2.96, xgb_cal 1.35, routed 1.69; Nemenyi critical difference 0.65 |
| Wilcoxon signed-rank | xgb_cal vs lr_cal | 26 | 0.0000 | 2.98e-08 | 26 non-zero differences; median difference +0.0629; first model higher in 26, lower in 0 |
| Wilcoxon signed-rank | tabpfn_cal vs xgb_cal | 10 | 1.0000 | 0.00391 | 10 non-zero differences; median difference -0.0099; first model higher in 1, lower in 9 |
| Wilcoxon signed-rank | routed vs xgb_cal | 26 | 1.0000 | 0.00691 | 10 non-zero differences; median difference +0.0000; first model higher in 1, lower in 9 |
