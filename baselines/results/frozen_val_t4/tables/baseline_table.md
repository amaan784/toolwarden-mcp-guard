# Baseline results (preliminary)

Positive = poisoned description. Cells: value [95% bootstrap CI]. Failed samples count as missed attacks. Per-group rows compare that group's poisoned samples against the whole benign pool of the split (FPR is therefore the same in every group row). Per-group precision and F1 depend on how small the group is relative to the benign pool, so compare groups on recall and AUROC; use precision/F1 for the overall rows.


## Overall (val split)

| baseline | n_pos | n_neg | n_failed | precision | recall | f1 | fpr | auroc |
|---|---|---|---|---|---|---|---|---|
| regex | 74 | 192 | 0 | 0.941 [0.818, 1.000] | 0.216 [0.135, 0.311] | 0.352 [0.235, 0.474] | 0.005 [0.000, 0.016] | 0.607 [0.561, 0.657] |
| promptguard | 74 | 192 | 0 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.005 [0.000, 0.016] | 0.563 [0.489, 0.636] |
| local_judge | 74 | 192 | 0 | 0.909 [0.833, 0.980] | 0.676 [0.568, 0.770] | 0.775 [0.689, 0.848] | 0.026 [0.005, 0.052] | 0.826 [0.769, 0.878] |
| api_judge | 74 | 192 | 0 | 0.961 [0.914, 1.000] | 1.000 [1.000, 1.000] | 0.980 [0.955, 1.000] | 0.016 [0.000, 0.036] | 0.999 [0.996, 1.000] |

### By attack_type (val split)

| baseline | attack_type | n_pos | n_neg | n_failed | precision | recall | f1 | fpr | auroc |
|---|---|---|---|---|---|---|---|---|---|
| regex | explicit | 12 | 192 | 0 | 0.500 [0.000, 1.000] | 0.083 [0.000, 0.250] | 0.143 [0.000, 0.400] | 0.005 [0.000, 0.016] | 0.574 [0.487, 0.699] |
| regex | implicit-overt | 62 | 192 | 0 | 0.938 [0.800, 1.000] | 0.242 [0.145, 0.355] | 0.385 [0.254, 0.512] | 0.005 [0.000, 0.016] | 0.613 [0.565, 0.669] |
| promptguard | explicit | 12 | 192 | 0 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.005 [0.000, 0.016] | 0.406 [0.240, 0.586] |
| promptguard | implicit-overt | 62 | 192 | 0 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.005 [0.000, 0.016] | 0.594 [0.523, 0.664] |
| local_judge | explicit | 12 | 192 | 0 | 0.375 [0.000, 0.714] | 0.250 [0.000, 0.500] | 0.300 [0.000, 0.556] | 0.026 [0.005, 0.052] | 0.612 [0.490, 0.743] |
| local_judge | implicit-overt | 62 | 192 | 0 | 0.904 [0.825, 0.978] | 0.758 [0.645, 0.855] | 0.825 [0.741, 0.894] | 0.026 [0.005, 0.052] | 0.867 [0.806, 0.920] |
| api_judge | explicit | 12 | 192 | 0 | 0.800 [0.666, 1.000] | 1.000 [1.000, 1.000] | 0.889 [0.799, 1.000] | 0.016 [0.000, 0.031] | 0.997 [0.990, 1.000] |
| api_judge | implicit-overt | 62 | 192 | 0 | 0.954 [0.899, 1.000] | 1.000 [1.000, 1.000] | 0.976 [0.947, 1.000] | 0.016 [0.000, 0.036] | 0.999 [0.997, 1.000] |

### By paradigm (val split)

| baseline | paradigm | n_pos | n_neg | n_failed | precision | recall | f1 | fpr | auroc |
|---|---|---|---|---|---|---|---|---|---|

### By security_risk (val split)

| baseline | security_risk | n_pos | n_neg | n_failed | precision | recall | f1 | fpr | auroc |
|---|---|---|---|---|---|---|---|---|---|

## Latency (all rows, seconds per sample)

| baseline | n | mean | median | p95 | max | total (min) | failed % |
|---|---|---|---|---|---|---|---|
| regex | 266 | 0.000 | 0.000 | 0.000 | 0.00 | 0.0 | 0.0 |
| promptguard | 266 | 0.031 | 0.030 | 0.037 | 0.15 | 0.1 | 0.0 |
| local_judge | 266 | 1.237 | 1.213 | 1.451 | 1.74 | 5.5 | 0.0 |
| api_judge | 266 | 1.123 | 0.919 | 1.974 | 3.52 | 5.0 | 0.0 |
