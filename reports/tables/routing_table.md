| segment | train_rows | train_fails | val_rows | val_fails | pr_auc_xgb | pr_auc_tabpfn | diff | diff_lo | diff_hi | p | rule_a_few_train_fails | rule_b_tabpfn_better | route |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cold_start | 0 | 0 | 1255 | 32 | 0.2388 | 0.2508 | 0.0120 | -0.0319 | 0.0492 | 0.766 | True | False | tabpfn |
| corporate_bond x asset_manager | 127400 | 5480 | 16178 | 493 | 0.2479 | 0.2380 | -0.0099 | -0.0155 | -0.0037 | 0.008 | False | False | xgb |
| corporate_bond x broker_dealer | 155308 | 4524 | 16494 | 430 | 0.2141 | 0.2108 | -0.0034 | -0.0119 | 0.0030 | 0.414 | False | False | xgb |
| corporate_bond x corporate_treasury | 1294 | 87 | 133 | 8 | 0.4004 | 0.4348 | 0.0343 | -0.0393 | 0.1626 | 0.507 | True | False | tabpfn |
| corporate_bond x custodian | 72362 | 1576 | 8153 | 136 | 0.2066 | 0.1845 | -0.0221 | -0.0346 | -0.0105 | 0.004 | False | False | xgb |
| corporate_bond x hedge_fund | 64587 | 3979 | 6659 | 341 | 0.3670 | 0.3694 | 0.0024 | -0.0087 | 0.0114 | 0.798 | False | False | xgb |
| equity x asset_manager | 233521 | 7335 | 29954 | 707 | 0.2194 | 0.2218 | 0.0025 | -0.0027 | 0.0069 | 0.414 | False | False | xgb |
| equity x broker_dealer | 338824 | 7048 | 35669 | 677 | 0.2250 | 0.2240 | -0.0010 | -0.0058 | 0.0041 | 0.842 | False | False | xgb |
| equity x corporate_treasury | 1160 | 63 | 93 | 5 | 0.2677 | 0.3024 | 0.0348 | 0.0000 | 0.0906 | 0.156 | True | False | tabpfn |
| equity x custodian | 157844 | 2255 | 17836 | 219 | 0.1923 | 0.1845 | -0.0078 | -0.0152 | 0.0037 | 0.308 | False | False | xgb |
| equity x hedge_fund | 198557 | 8698 | 20512 | 746 | 0.2780 | 0.2756 | -0.0024 | -0.0072 | 0.0018 | 0.332 | False | False | xgb |
| etf x asset_manager | 100393 | 2887 | 12826 | 285 | 0.2596 | 0.2610 | 0.0014 | -0.0091 | 0.0113 | 0.814 | False | False | xgb |
| etf x broker_dealer | 110973 | 2233 | 11794 | 232 | 0.1979 | 0.1967 | -0.0012 | -0.0109 | 0.0070 | 0.804 | False | False | xgb |
| etf x corporate_treasury | 917 | 48 | 83 | 4 | 0.1337 | 0.1236 | -0.0100 | -0.0551 | 0.0074 | 0.622 | True | False | tabpfn |
| etf x custodian | 51964 | 689 | 5817 | 61 | 0.1324 | 0.1446 | 0.0122 | 0.0027 | 0.0226 | 0.012 | True | True | tabpfn |
| etf x hedge_fund | 55421 | 2380 | 5816 | 198 | 0.3025 | 0.2970 | -0.0055 | -0.0134 | 0.0042 | 0.42 | False | False | xgb |
| government_bond x asset_manager | 64588 | 1278 | 8336 | 131 | 0.2057 | 0.2039 | -0.0018 | -0.0127 | 0.0098 | 0.824 | False | False | xgb |
| government_bond x broker_dealer | 93467 | 1213 | 9765 | 110 | 0.1575 | 0.1540 | -0.0034 | -0.0142 | 0.0060 | 0.534 | False | False | xgb |
| government_bond x corporate_treasury | 1906 | 57 | 179 | 2 | 0.0325 | 0.0325 | -0.0000 | -0.0056 | 0.0063 | 0.946 | True | False | tabpfn |
| government_bond x custodian | 43555 | 386 | 4925 | 39 | 0.1198 | 0.1222 | 0.0023 | -0.0139 | 0.0176 | 0.874 | True | False | tabpfn |
| government_bond x hedge_fund | 27539 | 750 | 2841 | 60 | 0.2517 | 0.2616 | 0.0099 | -0.0072 | 0.0249 | 0.342 | True | False | tabpfn |
| repo x asset_manager | 37752 | 1376 | 4843 | 165 | 0.3190 | 0.3206 | 0.0016 | -0.0092 | 0.0114 | 0.806 | False | False | xgb |
| repo x broker_dealer | 54921 | 1260 | 5613 | 121 | 0.2978 | 0.2942 | -0.0036 | -0.0188 | 0.0104 | 0.702 | False | False | xgb |
| repo x corporate_treasury | 1135 | 52 | 111 | 9 | 0.6471 | 0.6942 | 0.0471 | -0.0061 | 0.1669 | 0.746 | True | False | tabpfn |
| repo x custodian | 25505 | 386 | 2868 | 38 | 0.1723 | 0.1974 | 0.0250 | -0.0138 | 0.0553 | 0.37 | True | False | tabpfn |
| repo x hedge_fund | 22797 | 1110 | 2395 | 93 | 0.3213 | 0.3051 | -0.0162 | -0.0341 | 0.0111 | 0.366 | False | False | xgb |
