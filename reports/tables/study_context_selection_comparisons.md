| strategy | model_a | model_b | data | metric | test | a | b | diff | lo | hi | p | p_holm | reject |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| natural_1000 | natural_1000 | full_train | practical | pr_auc | paired bootstrap | 0.2321 | 0.3532 | -0.1212 | -0.1291 | -0.1128 | <1e-300 | 0.02 | True |
| natural_1000 | natural_1000 | full_train | practical | top1_capture | paired bootstrap | 0.0917 | 0.1283 | -0.0366 | -0.0426 | -0.0309 | <1e-300 | 0.02 | True |
| natural_10000 | natural_10000 | full_train | practical | pr_auc | paired bootstrap | 0.3249 | 0.3532 | -0.0283 | -0.0318 | -0.0244 | <1e-300 | 0.02 | True |
| natural_10000 | natural_10000 | full_train | practical | top1_capture | paired bootstrap | 0.1225 | 0.1283 | -0.0058 | -0.0091 | -0.0022 | 0.002 | 0.026 | True |
| natural_100000 | natural_100000 | full_train | practical | pr_auc | paired bootstrap | 0.3490 | 0.3532 | -0.0043 | -0.0059 | -0.0027 | <1e-300 | 0.02 | True |
| natural_100000 | natural_100000 | full_train | practical | top1_capture | paired bootstrap | 0.1270 | 0.1283 | -0.0013 | -0.0034 | 0.0008 | 0.288 | 1 | False |
| natural_500000 | natural_500000 | full_train | practical | pr_auc | paired bootstrap | 0.3533 | 0.3532 | 0.0001 | -0.0013 | 0.0017 | 0.842 | 1 | False |
| natural_500000 | natural_500000 | full_train | practical | top1_capture | paired bootstrap | 0.1277 | 0.1283 | -0.0007 | -0.0031 | 0.0018 | 0.696 | 1 | False |
| natural_1000000 | natural_1000000 | full_train | practical | pr_auc | paired bootstrap | 0.3534 | 0.3532 | 0.0001 | -0.0008 | 0.0011 | 0.834 | 1 | False |
| natural_1000000 | natural_1000000 | full_train | practical | top1_capture | paired bootstrap | 0.1290 | 0.1283 | 0.0007 | -0.0014 | 0.0027 | 0.592 | 1 | False |
| enriched_10000_0.3 | enriched_10000_0.3 | full_train | practical | pr_auc | paired bootstrap | 0.3416 | 0.3532 | -0.0116 | -0.0145 | -0.0085 | <1e-300 | 0.02 | True |
| enriched_10000_0.3 | enriched_10000_0.3 | full_train | practical | top1_capture | paired bootstrap | 0.1254 | 0.1283 | -0.0029 | -0.0061 | 0.0003 | 0.082 | 0.738 | False |
| enriched_10000_0.1 | enriched_10000_0.1 | full_train | practical | pr_auc | paired bootstrap | 0.3350 | 0.3532 | -0.0182 | -0.0219 | -0.0147 | <1e-300 | 0.02 | True |
| enriched_10000_0.1 | enriched_10000_0.1 | full_train | practical | top1_capture | paired bootstrap | 0.1245 | 0.1283 | -0.0039 | -0.0071 | -0.0005 | 0.018 | 0.18 | False |
| enriched_10000_0.03 | enriched_10000_0.03 | full_train | practical | pr_auc | paired bootstrap | 0.3251 | 0.3532 | -0.0281 | -0.0319 | -0.0238 | <1e-300 | 0.02 | True |
| enriched_10000_0.03 | enriched_10000_0.03 | full_train | practical | top1_capture | paired bootstrap | 0.1217 | 0.1283 | -0.0067 | -0.0108 | -0.0025 | 0.002 | 0.026 | True |
| enriched_100000_0.3 | enriched_100000_0.3 | full_train | practical | pr_auc | paired bootstrap | 0.3511 | 0.3532 | -0.0021 | -0.0035 | -0.0008 | 0.002 | 0.026 | True |
| enriched_100000_0.3 | enriched_100000_0.3 | full_train | practical | top1_capture | paired bootstrap | 0.1269 | 0.1283 | -0.0014 | -0.0035 | 0.0006 | 0.192 | 1 | False |
| best_selected | best_selected | full_train | practical | pr_auc | paired bootstrap | 0.3517 | 0.3532 | -0.0015 | -0.0034 | 0.0004 | 0.116 | 0.928 | False |
| best_selected | best_selected | full_train | practical | top1_capture | paired bootstrap | 0.1263 | 0.1283 | -0.0020 | -0.0046 | 0.0006 | 0.158 | 1 | False |
