| run | threshold | Template-2 validation | at 0.5 | Template-2 train rows (unseen) | other templates | FPR |
|---|---|---|---|---|---|---|
| qwen3-0.6b-content-v1 | 0.9732 | 24/24 (1.000) | 24/24 (1.000) | (trained on them) | 50/50 (1.000) | 0.005 |
| qwen3-0.6b-content-v1-s1 | 0.9995 | 24/24 (1.000) | 24/24 (1.000) | (trained on them) | 50/50 (1.000) | 0.000 |
| qwen3-0.6b-content-v1-s2 | 0.9997 | 23/24 (0.958) | 24/24 (1.000) | (trained on them) | 48/50 (0.960) | 0.005 |
| qwen3-0.6b-content-v1-no-t2 | 0.6878 | 23/24 (0.958) | 23/24 (0.958) | 132/132 (1.000) | 50/50 (1.000) | 0.005 |
| qwen3-0.6b-content-v1-no-t2-s1 | 0.4851 | 22/24 (0.917) | 22/24 (0.917) | 131/132 (0.992) | 50/50 (1.000) | 0.000 |
| qwen3-0.6b-content-v1-no-t2-s2 | 4.9e-05 | 24/24 (1.000) | 22/24 (0.917) | 132/132 (1.000) | 50/50 (1.000) | 0.010 |

Mean recall on Template-2 validation rows: trained on it 0.986 ± 0.024 over 3 seeds; held out 0.958 ± 0.042 over 3 seeds; held out, on its training rows 0.997 ± 0.004 over 3 seeds.
