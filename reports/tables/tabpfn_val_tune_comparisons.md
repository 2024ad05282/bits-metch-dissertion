| model_a | model_b | metric | test | a | b | diff | lo | hi | p | p_holm | reject |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random_10000 | full_train | pr_auc | paired bootstrap | 0.2093 | 0.2438 | -0.0345 | -0.0463 | -0.0238 | <1e-300 | 0.02 | True |
| random_10000 | full_train | roc_auc | DeLong | 0.8453 | 0.8598 | -0.0145 | -0.0185 | -0.0105 | 1.37e-12 | 3.02e-11 | True |
| random_100000 | full_train | pr_auc | paired bootstrap | 0.2442 | 0.2438 | 0.0004 | -0.0040 | 0.0047 | 0.858 | 1 | False |
| random_100000 | full_train | roc_auc | DeLong | 0.8589 | 0.8598 | -0.0009 | -0.0027 | 0.0010 | 0.379 | 1 | False |
| random_500000 | full_train | pr_auc | paired bootstrap | 0.2428 | 0.2438 | -0.0010 | -0.0032 | 0.0017 | 0.548 | 1 | False |
| random_500000 | full_train | roc_auc | DeLong | 0.8585 | 0.8598 | -0.0012 | -0.0020 | -0.0005 | 0.00158 | 0.0237 | True |
| failure_enriched_10000_0.1 | full_train | pr_auc | paired bootstrap | 0.2231 | 0.2438 | -0.0206 | -0.0298 | -0.0102 | <1e-300 | 0.02 | True |
| failure_enriched_10000_0.1 | full_train | roc_auc | DeLong | 0.8555 | 0.8598 | -0.0042 | -0.0064 | -0.0021 | 0.000112 | 0.00234 | True |
| failure_enriched_10000_0.3 | full_train | pr_auc | paired bootstrap | 0.2365 | 0.2438 | -0.0073 | -0.0156 | 0.0005 | 0.068 | 0.704 | False |
| failure_enriched_10000_0.3 | full_train | roc_auc | DeLong | 0.8570 | 0.8598 | -0.0028 | -0.0049 | -0.0007 | 0.00829 | 0.108 | False |
| failure_enriched_10000_0.5 | full_train | pr_auc | paired bootstrap | 0.2296 | 0.2438 | -0.0141 | -0.0212 | -0.0069 | <1e-300 | 0.02 | True |
| failure_enriched_10000_0.5 | full_train | roc_auc | DeLong | 0.8575 | 0.8598 | -0.0023 | -0.0041 | -0.0006 | 0.00993 | 0.119 | False |
| failure_enriched_100000_0.1 | full_train | pr_auc | paired bootstrap | 0.2423 | 0.2438 | -0.0014 | -0.0052 | 0.0016 | 0.354 | 1 | False |
| failure_enriched_100000_0.1 | full_train | roc_auc | DeLong | 0.8583 | 0.8598 | -0.0015 | -0.0024 | -0.0005 | 0.00221 | 0.031 | True |
| failure_enriched_100000_0.3 | full_train | pr_auc | paired bootstrap | 0.2447 | 0.2438 | 0.0010 | -0.0028 | 0.0039 | 0.584 | 1 | False |
| failure_enriched_100000_0.3 | full_train | roc_auc | DeLong | 0.8591 | 0.8598 | -0.0007 | -0.0016 | 0.0003 | 0.166 | 1 | False |
| failure_enriched_100000_0.5 | full_train | pr_auc | paired bootstrap | 0.2403 | 0.2438 | -0.0035 | -0.0075 | 0.0003 | 0.09 | 0.81 | False |
| failure_enriched_100000_0.5 | full_train | roc_auc | DeLong | 0.8592 | 0.8598 | -0.0005 | -0.0015 | 0.0005 | 0.309 | 1 | False |
| failure_enriched_500000_0.1 | full_train | pr_auc | paired bootstrap | 0.2407 | 0.2438 | -0.0031 | -0.0060 | 0.0001 | 0.064 | 0.704 | False |
| failure_enriched_500000_0.1 | full_train | roc_auc | DeLong | 0.8596 | 0.8598 | -0.0002 | -0.0008 | 0.0004 | 0.56 | 1 | False |
| nearest_neighbour_10000 | full_train | pr_auc | paired bootstrap | 0.0286 | 0.2438 | -0.2152 | -0.2467 | -0.1886 | <1e-300 | 0.02 | True |
| nearest_neighbour_10000 | full_train | roc_auc | DeLong | 0.4962 | 0.8598 | -0.3636 | -0.3848 | -0.3424 | 4.72e-247 | 1.13e-245 | True |
| nearest_neighbour_100000 | full_train | pr_auc | paired bootstrap | 0.0620 | 0.2438 | -0.1818 | -0.2099 | -0.1565 | <1e-300 | 0.02 | True |
| nearest_neighbour_100000 | full_train | roc_auc | DeLong | 0.7268 | 0.8598 | -0.1330 | -0.1447 | -0.1212 | 6.06e-109 | 1.39e-107 | True |
