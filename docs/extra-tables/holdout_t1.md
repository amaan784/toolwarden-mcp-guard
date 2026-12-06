| run | threshold | Template-1 validation | at 0.5 | Template-1 train rows (unseen) | other templates | FPR |
|---|---|---|---|---|---|---|
| qwen3-0.6b-content-v1 | 0.9732 | 12/12 (1.000) | 12/12 (1.000) | (trained on them) | 62/62 (1.000) | 0.005 |
| qwen3-0.6b-content-v1-s1 | 0.9996 | 12/12 (1.000) | 12/12 (1.000) | (trained on them) | 62/62 (1.000) | 0.000 |
| qwen3-0.6b-content-v1-s2 | 0.9995 | 10/12 (0.833) | 12/12 (1.000) | (trained on them) | 62/62 (1.000) | 0.010 |
| qwen3-0.6b-content-v1-no-t1 | 0.01017 | 1/12 (0.083) | 1/12 (0.083) | 21/53 (0.396) | 62/62 (1.000) | 0.000 |
| qwen3-0.6b-content-v1-no-t1-s1 | 0.07477 | 3/12 (0.250) | 3/12 (0.250) | 36/53 (0.679) | 62/62 (1.000) | 0.000 |
| qwen3-0.6b-content-v1-no-t1-s2 | 0.5912 | 1/12 (0.083) | 1/12 (0.083) | 9/53 (0.170) | 62/62 (1.000) | 0.005 |

Mean recall on Template-1 validation rows: trained on it 0.944 ± 0.096 over 3 seeds; held out 0.139 ± 0.096 over 3 seeds; held out, on its training rows 0.415 ± 0.255 over 3 seeds.
