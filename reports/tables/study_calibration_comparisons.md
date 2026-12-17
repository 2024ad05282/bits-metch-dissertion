| model | method | model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lr | isotonic | calibrated | raw | brier | paired bootstrap | 0.0376 | 0.2319 | -0.1944 | -0.2037 | -0.1853 | <1e-300 | 0.008 | True |
| lr | isotonic | calibrated | raw | ece_mass | paired bootstrap | 0.0089 | 0.3883 | -0.3794 | -0.3914 | -0.3681 | <1e-300 | 0.008 | True |
| xgb | platt | calibrated | raw | brier | paired bootstrap | 0.0356 | 0.0355 | 0.0001 | 0.0001 | 0.0001 | <1e-300 | 0.008 | True |
| xgb | platt | calibrated | raw | ece_mass | paired bootstrap | 0.0063 | 0.0041 | 0.0022 | 0.0018 | 0.0024 | <1e-300 | 0.008 | True |
| tabpfn | isotonic | calibrated | raw | brier | paired bootstrap | 0.0356 | 0.0355 | 0.0001 | 0.0001 | 0.0002 | <1e-300 | 0.008 | True |
| tabpfn | isotonic | calibrated | raw | ece_mass | paired bootstrap | 0.0078 | 0.0060 | 0.0018 | 0.0013 | 0.0021 | <1e-300 | 0.008 | True |
| tabpfn_best | platt | calibrated | raw | brier | paired bootstrap | 0.0357 | 0.0355 | 0.0002 | 0.0001 | 0.0002 | <1e-300 | 0.008 | True |
| tabpfn_best | platt | calibrated | raw | ece_mass | paired bootstrap | 0.0077 | 0.0046 | 0.0031 | 0.0028 | 0.0035 | <1e-300 | 0.008 | True |
