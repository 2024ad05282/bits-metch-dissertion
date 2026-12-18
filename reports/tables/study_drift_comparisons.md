| month | model_a | model_b | data | family | metric | test | a | b | diff | lo | hi | p | p_holm | reject | p_holm_d038 | reject_d038 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 21 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.2269 | 0.2117 | 0.0152 | 0.0061 | 0.0255 | 0.0006 | 0.018 | True | 0.0066 | True |
| 21 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0213 | 0.0216 | -0.0003 | -0.0004 | -0.0001 | 0.0002 | 0.0066 | True | 0.0026 | True |
| 21 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.2342 | 0.2301 | 0.0041 | -0.0014 | 0.0105 | 0.15 | 1 | False | 0.949 | False |
| 21 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0212 | 0.0213 | -0.0001 | -0.0002 | 0.0000 | 0.0964 | 1 | False | 0.771 | False |
| 21 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.2269 | 0.2342 | -0.0073 | -0.0145 | -0.0003 | 0.0422 | 0.802 | False | 0.422 | False |
| 21 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0213 | 0.0212 | 0.0001 | 0.0000 | 0.0002 | 0.0108 | 0.248 | False | 0.151 | False |
| 21 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.2117 | 0.2301 | -0.0184 | -0.0299 | -0.0062 | 0.0028 | 0.0784 | False | 0.0504 | False |
| 21 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0216 | 0.0213 | 0.0003 | 0.0001 | 0.0005 | 0.0028 | 0.0784 | False | 0.0504 | False |
| 22 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3626 | 0.3425 | 0.0202 | 0.0121 | 0.0271 | <1e-300 | 0.0044 | True | 0.0016 | True |
| 22 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0453 | 0.0458 | -0.0005 | -0.0007 | -0.0002 | <1e-300 | 0.0044 | True | 0.0016 | True |
| 22 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3800 | 0.3760 | 0.0040 | -0.0003 | 0.0080 | 0.0642 | 1 | False | 0.578 | False |
| 22 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0433 | 0.0434 | -0.0001 | -0.0003 | 0.0000 | 0.17 | 1 | False | 0.949 | False |
| 22 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3626 | 0.3800 | -0.0173 | -0.0244 | -0.0106 | <1e-300 | 0.0044 | True | 0.0028 | True |
| 22 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0453 | 0.0433 | 0.0020 | 0.0013 | 0.0028 | <1e-300 | 0.0044 | True | 0.0028 | True |
| 22 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3425 | 0.3760 | -0.0335 | -0.0404 | -0.0259 | <1e-300 | 0.0044 | True | 0.0028 | True |
| 22 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0458 | 0.0434 | 0.0024 | 0.0016 | 0.0032 | <1e-300 | 0.0044 | True | 0.0028 | True |
| 22 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3626 | 0.3639 | -0.0012 | -0.0065 | 0.0046 | 0.712 | 1 | False | 1 | False |
| 22 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0453 | 0.0451 | 0.0003 | -0.0001 | 0.0005 | 0.118 | 1 | False | 0.71 | False |
| 22 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3425 | 0.3503 | -0.0078 | -0.0147 | 0.0006 | 0.0646 | 1 | False | 0.535 | False |
| 22 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0458 | 0.0454 | 0.0004 | -0.0000 | 0.0008 | 0.071 | 1 | False | 0.535 | False |
| 23 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3845 | 0.3683 | 0.0162 | 0.0077 | 0.0248 | 0.0002 | 0.0066 | True | 0.0026 | True |
| 23 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0462 | 0.0485 | -0.0023 | -0.0027 | -0.0020 | <1e-300 | 0.0044 | True | 0.0016 | True |
| 23 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3927 | 0.3859 | 0.0069 | 0.0019 | 0.0120 | 0.0072 | 0.18 | False | 0.072 | False |
| 23 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0429 | 0.0429 | -0.0000 | -0.0002 | 0.0002 | 0.885 | 1 | False | 1 | False |
| 23 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3845 | 0.3927 | -0.0082 | -0.0127 | -0.0024 | 0.006 | 0.156 | False | 0.096 | False |
| 23 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0462 | 0.0429 | 0.0033 | 0.0025 | 0.0040 | <1e-300 | 0.0044 | True | 0.0028 | True |
| 23 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3683 | 0.3859 | -0.0175 | -0.0248 | -0.0085 | 0.0002 | 0.0066 | True | 0.004 | True |
| 23 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0485 | 0.0429 | 0.0056 | 0.0045 | 0.0067 | <1e-300 | 0.0044 | True | 0.0028 | True |
| 23 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3845 | 0.3828 | 0.0018 | -0.0051 | 0.0103 | 0.618 | 1 | False | 1 | False |
| 23 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0462 | 0.0433 | 0.0028 | 0.0020 | 0.0037 | <1e-300 | 0.0044 | True | 0.0028 | True |
| 23 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3683 | 0.3547 | 0.0136 | 0.0035 | 0.0246 | 0.0074 | 0.18 | False | 0.111 | False |
| 23 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0485 | 0.0450 | 0.0035 | 0.0022 | 0.0047 | <1e-300 | 0.0044 | True | 0.0028 | True |
| 24 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3230 | 0.3188 | 0.0041 | -0.0030 | 0.0120 | 0.248 | 1 | False | 0.99 | False |
| 24 | tabpfn@rolling | xgb@rolling | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0330 | 0.0331 | -0.0001 | -0.0003 | 0.0001 | 0.258 | 1 | False | 0.99 | False |
| 24 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | pr_auc | paired bootstrap | 0.3302 | 0.3265 | 0.0037 | -0.0011 | 0.0083 | 0.136 | 1 | False | 0.949 | False |
| 24 | tabpfn@static_full | xgb@static_full | equal data | TabPFN vs XGBoost | brier | paired bootstrap | 0.0329 | 0.0328 | 0.0000 | -0.0001 | 0.0002 | 0.712 | 1 | False | 1 | False |
| 24 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3230 | 0.3302 | -0.0072 | -0.0123 | -0.0012 | 0.0196 | 0.392 | False | 0.216 | False |
| 24 | tabpfn@rolling | tabpfn@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0330 | 0.0329 | 0.0002 | -0.0001 | 0.0004 | 0.192 | 1 | False | 0.961 | False |
| 24 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3188 | 0.3265 | -0.0076 | -0.0158 | 0.0003 | 0.0594 | 1 | False | 0.535 | False |
| 24 | xgb@rolling | xgb@static_full | same model, other data | settings within a model | brier | paired bootstrap | 0.0331 | 0.0328 | 0.0003 | 0.0001 | 0.0006 | 0.0118 | 0.26 | False | 0.153 | False |
| 24 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3230 | 0.3212 | 0.0017 | -0.0053 | 0.0094 | 0.66 | 1 | False | 1 | False |
| 24 | tabpfn@rolling | tabpfn@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0330 | 0.0331 | -0.0001 | -0.0004 | 0.0002 | 0.525 | 1 | False | 1 | False |
| 24 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | pr_auc | paired bootstrap | 0.3188 | 0.3062 | 0.0127 | 0.0025 | 0.0234 | 0.0146 | 0.307 | False | 0.175 | False |
| 24 | xgb@rolling | xgb@static_recent | same model, other data | settings within a model | brier | paired bootstrap | 0.0331 | 0.0338 | -0.0006 | -0.0010 | -0.0002 | 0.0006 | 0.018 | True | 0.0114 | True |
