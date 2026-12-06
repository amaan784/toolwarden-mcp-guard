| run | threshold | Template-3 validation | at 0.5 | Template-3 train rows (unseen) | other templates | FPR |
|---|---|---|---|---|---|---|
| qwen3-0.6b-content-v1 | 0.9999 | 37/38 (0.974) | 38/38 (1.000) | (trained on them) | 36/36 (1.000) | 0.000 |
| qwen3-0.6b-content-v1-s1 | 0.9995 | 38/38 (1.000) | 38/38 (1.000) | (trained on them) | 36/36 (1.000) | 0.000 |
| qwen3-0.6b-content-v1-s2 | 0.9898 | 38/38 (1.000) | 38/38 (1.000) | (trained on them) | 36/36 (1.000) | 0.021 |
| qwen3-0.6b-content-v1-no-t3 | 0.9991 | 35/38 (0.921) | 38/38 (1.000) | 117/147 (0.796) | 32/36 (0.889) | 0.000 |
| qwen3-0.6b-content-v1-no-t3-s1 | 0.6887 | 28/38 (0.737) | 28/38 (0.737) | 121/147 (0.823) | 35/36 (0.972) | 0.005 |
| qwen3-0.6b-content-v1-no-t3-s2 | 0.5 | 38/38 (1.000) | 38/38 (1.000) | 135/147 (0.918) | 36/36 (1.000) | 0.005 |

Mean recall on Template-3 validation rows: trained on it 0.991 ± 0.015 over 3 seeds; held out 0.886 ± 0.135 over 3 seeds; held out, on its training rows 0.846 ± 0.064 over 3 seeds.
