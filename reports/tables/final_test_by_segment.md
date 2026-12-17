| segment | route | rows | fails | fail_rate | pr_auc_lr_cal | pr_auc_xgb_cal | pr_auc_routed | pr_auc_tabpfn_cal | diff_tabpfn_xgb | diff_lo | diff_hi | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cold_start | tabpfn | 6236 | 296 | 0.0475 | 0.2498 | 0.3340 | 0.3189 | 0.3189 | -0.0151 | -0.0265 | -0.0031 | 0.022 |
| corporate_bond x asset_manager | xgb | 39081 | 2524 | 0.0646 | 0.2982 | 0.3833 | 0.3833 |  |  |  |  |  |
| corporate_bond x broker_dealer | xgb | 38602 | 1982 | 0.0513 | 0.2864 | 0.3594 | 0.3594 |  |  |  |  |  |
| corporate_bond x corporate_treasury | tabpfn | 308 | 32 | 0.1039 | 0.3692 | 0.3705 | 0.3590 | 0.3590 | -0.0114 | -0.0463 | 0.0316 | 0.766 |
| corporate_bond x custodian | xgb | 19296 | 656 | 0.0340 | 0.2304 | 0.2913 | 0.2913 |  |  |  |  |  |
| corporate_bond x hedge_fund | xgb | 15868 | 1480 | 0.0933 | 0.3619 | 0.4451 | 0.4451 |  |  |  |  |  |
| equity x asset_manager | xgb | 71300 | 3294 | 0.0462 | 0.2584 | 0.3166 | 0.3166 |  |  |  |  |  |
| equity x broker_dealer | xgb | 84801 | 3081 | 0.0363 | 0.2494 | 0.3121 | 0.3121 |  |  |  |  |  |
| equity x corporate_treasury | tabpfn | 279 | 22 | 0.0789 | 0.3361 | 0.4800 | 0.4337 | 0.4337 | -0.0463 | -0.1014 | 0.0029 | 0.078 |
| equity x custodian | xgb | 41969 | 1039 | 0.0248 | 0.1973 | 0.2532 | 0.2532 |  |  |  |  |  |
| equity x hedge_fund | xgb | 48888 | 3384 | 0.0692 | 0.3189 | 0.3919 | 0.3919 |  |  |  |  |  |
| etf x asset_manager | xgb | 30409 | 1250 | 0.0411 | 0.2647 | 0.3278 | 0.3278 |  |  |  |  |  |
| etf x broker_dealer | xgb | 27983 | 1057 | 0.0378 | 0.2677 | 0.3184 | 0.3184 |  |  |  |  |  |
| etf x corporate_treasury | tabpfn | 215 | 16 | 0.0744 | 0.2929 | 0.3475 | 0.3241 | 0.3241 | -0.0234 | -0.0761 | 0.0473 | 0.862 |
| etf x custodian | tabpfn | 13773 | 272 | 0.0197 | 0.1656 | 0.2342 | 0.2312 | 0.2312 | -0.0029 | -0.0144 | 0.0056 | 0.454 |
| etf x hedge_fund | xgb | 13874 | 910 | 0.0656 | 0.3266 | 0.4291 | 0.4291 |  |  |  |  |  |
| government_bond x asset_manager | xgb | 19384 | 561 | 0.0289 | 0.2119 | 0.2599 | 0.2599 |  |  |  |  |  |
| government_bond x broker_dealer | xgb | 23540 | 535 | 0.0227 | 0.1931 | 0.2399 | 0.2399 |  |  |  |  |  |
| government_bond x corporate_treasury | tabpfn | 485 | 28 | 0.0577 | 0.2836 | 0.3183 | 0.3130 | 0.3130 | -0.0052 | -0.0388 | 0.0300 | 0.88 |
| government_bond x custodian | tabpfn | 11670 | 161 | 0.0138 | 0.1751 | 0.2389 | 0.2272 | 0.2272 | -0.0118 | -0.0240 | 0.0039 | 0.138 |
| government_bond x hedge_fund | tabpfn | 6743 | 308 | 0.0457 | 0.2325 | 0.2953 | 0.2870 | 0.2870 | -0.0083 | -0.0224 | 0.0031 | 0.152 |
| repo x asset_manager | xgb | 11229 | 602 | 0.0536 | 0.2830 | 0.3526 | 0.3526 |  |  |  |  |  |
| repo x broker_dealer | xgb | 13595 | 573 | 0.0421 | 0.2863 | 0.3413 | 0.3413 |  |  |  |  |  |
| repo x corporate_treasury | tabpfn | 271 | 24 | 0.0886 | 0.3919 | 0.4662 | 0.4641 | 0.4641 | -0.0021 | -0.0563 | 0.0451 | 0.78 |
| repo x custodian | tabpfn | 6724 | 165 | 0.0245 | 0.2049 | 0.2511 | 0.2521 | 0.2521 | 0.0010 | -0.0124 | 0.0120 | 1 |
| repo x hedge_fund | xgb | 5455 | 449 | 0.0823 | 0.3305 | 0.4172 | 0.4172 |  |  |  |  |  |
