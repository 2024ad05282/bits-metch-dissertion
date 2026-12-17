| month | model_a | model_b | data | family | metric | test | a | b | diff | lo | hi | p | p_holm | reject |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 21 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.2269 | 0.2117 | 0.0152 | 0.0062 | 0.0255 | 0.004 | 0.044 | True |
| 21 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0213 | 0.0216 | -0.0003 | -0.0004 | -0.0001 | <1e-300 | 0.016 | True |
| 21 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.2342 | 0.2301 | 0.0041 | -0.0015 | 0.0105 | 0.14 | 0.91 | False |
| 21 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0212 | 0.0213 | -0.0001 | -0.0002 | 0.0000 | 0.11 | 0.88 | False |
| 21 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.2269 | 0.2342 | -0.0073 | -0.0146 | -0.0006 | 0.028 | 0.308 | False |
| 21 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0213 | 0.0212 | 0.0001 | 0.0000 | 0.0002 | 0.004 | 0.064 | False |
| 21 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.2117 | 0.2301 | -0.0184 | -0.0293 | -0.0063 | <1e-300 | 0.028 | True |
| 21 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0216 | 0.0213 | 0.0003 | 0.0001 | 0.0005 | <1e-300 | 0.028 | True |
| 22 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3626 | 0.3425 | 0.0202 | 0.0124 | 0.0269 | <1e-300 | 0.016 | True |
| 22 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0453 | 0.0458 | -0.0005 | -0.0007 | -0.0002 | <1e-300 | 0.016 | True |
| 22 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3800 | 0.3760 | 0.0040 | -0.0001 | 0.0080 | 0.056 | 0.504 | False |
| 22 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0433 | 0.0434 | -0.0001 | -0.0003 | 0.0000 | 0.17 | 0.91 | False |
| 22 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3626 | 0.3800 | -0.0173 | -0.0245 | -0.0104 | <1e-300 | 0.028 | True |
| 22 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0453 | 0.0433 | 0.0020 | 0.0013 | 0.0028 | <1e-300 | 0.028 | True |
| 22 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3425 | 0.3760 | -0.0335 | -0.0403 | -0.0262 | <1e-300 | 0.028 | True |
| 22 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0458 | 0.0434 | 0.0024 | 0.0016 | 0.0032 | <1e-300 | 0.028 | True |
| 22 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3626 | 0.3639 | -0.0012 | -0.0063 | 0.0047 | 0.742 | 1 | False |
| 22 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0453 | 0.0451 | 0.0003 | -0.0001 | 0.0005 | 0.138 | 0.828 | False |
| 22 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3425 | 0.3503 | -0.0078 | -0.0147 | 0.0008 | 0.074 | 0.592 | False |
| 22 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0458 | 0.0454 | 0.0004 | -0.0000 | 0.0007 | 0.082 | 0.592 | False |
| 23 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3845 | 0.3683 | 0.0162 | 0.0077 | 0.0251 | <1e-300 | 0.016 | True |
| 23 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0462 | 0.0485 | -0.0023 | -0.0027 | -0.0020 | <1e-300 | 0.016 | True |
| 23 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3927 | 0.3859 | 0.0069 | 0.0021 | 0.0118 | 0.012 | 0.12 | False |
| 23 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0429 | 0.0429 | -0.0000 | -0.0002 | 0.0002 | 0.902 | 1 | False |
| 23 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3845 | 0.3927 | -0.0082 | -0.0127 | -0.0025 | 0.012 | 0.168 | False |
| 23 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0462 | 0.0429 | 0.0033 | 0.0026 | 0.0040 | <1e-300 | 0.028 | True |
| 23 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3683 | 0.3859 | -0.0175 | -0.0250 | -0.0083 | <1e-300 | 0.028 | True |
| 23 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0485 | 0.0429 | 0.0056 | 0.0045 | 0.0067 | <1e-300 | 0.028 | True |
| 23 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3845 | 0.3828 | 0.0018 | -0.0053 | 0.0102 | 0.604 | 1 | False |
| 23 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0462 | 0.0433 | 0.0028 | 0.0020 | 0.0037 | <1e-300 | 0.028 | True |
| 23 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3683 | 0.3547 | 0.0136 | 0.0032 | 0.0251 | 0.012 | 0.168 | False |
| 23 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0485 | 0.0450 | 0.0035 | 0.0023 | 0.0048 | <1e-300 | 0.028 | True |
| 24 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3230 | 0.3188 | 0.0041 | -0.0028 | 0.0116 | 0.26 | 1 | False |
| 24 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0330 | 0.0331 | -0.0001 | -0.0003 | 0.0001 | 0.276 | 1 | False |
| 24 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3302 | 0.3265 | 0.0037 | -0.0009 | 0.0085 | 0.13 | 0.91 | False |
| 24 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0329 | 0.0328 | 0.0000 | -0.0001 | 0.0002 | 0.748 | 1 | False |
| 24 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3230 | 0.3302 | -0.0072 | -0.0122 | -0.0010 | 0.028 | 0.308 | False |
| 24 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0330 | 0.0329 | 0.0002 | -0.0001 | 0.0004 | 0.204 | 1 | False |
| 24 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3188 | 0.3265 | -0.0076 | -0.0151 | 0.0003 | 0.056 | 0.504 | False |
| 24 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0331 | 0.0328 | 0.0003 | 0.0000 | 0.0006 | 0.012 | 0.168 | False |
| 24 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3230 | 0.3212 | 0.0017 | -0.0055 | 0.0098 | 0.656 | 1 | False |
| 24 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0330 | 0.0331 | -0.0001 | -0.0004 | 0.0002 | 0.56 | 1 | False |
| 24 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3188 | 0.3062 | 0.0127 | 0.0029 | 0.0237 | 0.01 | 0.15 | False |
| 24 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0331 | 0.0338 | -0.0006 | -0.0010 | -0.0003 | <1e-300 | 0.028 | True |
