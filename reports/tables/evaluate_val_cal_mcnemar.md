| scope | model_a | model_b | rule | accuracy_a | accuracy_b | a_right_b_wrong | a_wrong_b_right | statistic | exact | p | test | p_holm | reject |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| comparison sample | tabpfn_cal | xgb_cal | f1_max | 0.9647 | 0.9664 | 346 | 742 | 143.4053 | False | 4.79e-33 | McNemar | 6.23e-32 | True |
| comparison sample | tabpfn_cal | xgb_cal | youden | 0.8147 | 0.8129 | 2580 | 2169 | 35.3969 | False | 2.69e-09 | McNemar | 2.15e-08 | True |
| comparison sample | tabpfn_cal | xgb_cal | precision_50 | 0.9771 | 0.9769 | 192 | 135 | 9.5902 | False | 0.00196 | McNemar | 0.0137 | True |
| comparison sample | tabpfn_cal | lr_cal | f1_max | 0.9647 | 0.9640 | 1888 | 1736 | 6.2917 | False | 0.0121 | McNemar | 0.0728 | False |
| comparison sample | tabpfn_cal | lr_cal | youden | 0.8147 | 0.7781 | 12451 | 3996 | 4345.4804 | False | <1e-300 | McNemar | <1e-300 | True |
| comparison sample | tabpfn_cal | lr_cal | precision_50 | 0.9771 | 0.9769 | 542 | 485 | 3.0536 | False | 0.0806 | McNemar | 0.403 | False |
| comparison sample | xgb_cal | lr_cal | f1_max | 0.9664 | 0.9640 | 2092 | 1544 | 82.2907 | False | 1.17e-19 | McNemar | 1.41e-18 | True |
| comparison sample | xgb_cal | lr_cal | youden | 0.8129 | 0.7781 | 12327 | 4283 | 3894.6327 | False | <1e-300 | McNemar | <1e-300 | True |
| comparison sample | xgb_cal | lr_cal | precision_50 | 0.9769 | 0.9769 | 595 | 595 | 0.0008 | False | 0.977 | McNemar | 1 | False |
| comparison sample | routed | xgb_cal | f1_max | 0.9660 | 0.9664 | 37 | 143 | 61.2500 | False | 5.03e-15 | McNemar | 5.53e-14 | True |
| comparison sample | routed | xgb_cal | youden | 0.8134 | 0.8129 | 196 | 90 | 38.5490 | False | 5.34e-10 | McNemar | 4.81e-09 | True |
| comparison sample | routed | xgb_cal | precision_50 | 0.9769 | 0.9769 | 13 | 16 | 0.1379 | False | 0.71 | McNemar | 1 | False |
| comparison sample | routed | lr_cal | f1_max | 0.9660 | 0.9640 | 2057 | 1615 | 52.9632 | False | 3.4e-13 | McNemar | 3.4e-12 | True |
| comparison sample | routed | lr_cal | youden | 0.8134 | 0.7781 | 12374 | 4224 | 4000.8556 | False | <1e-300 | McNemar | <1e-300 | True |
| comparison sample | routed | lr_cal | precision_50 | 0.9769 | 0.9769 | 607 | 610 | 0.0033 | False | 0.954 | McNemar | 1 | False |
| comparison sample | tabpfn_best_cal | xgb_cal | f1_max | 0.9618 | 0.9664 | 358 | 1434 | 644.8800 | False | 2.9e-142 | McNemar | 4.06e-141 | True |
| comparison sample | tabpfn_best_cal | xgb_cal | youden | 0.8001 | 0.8129 | 1211 | 4170 | 1626.0479 | False | <1e-300 | McNemar | <1e-300 | True |
| comparison sample | tabpfn_best_cal | xgb_cal | precision_50 | 0.9769 | 0.9769 | 195 | 197 | 0.0026 | False | 0.96 | McNemar | 1 | False |
