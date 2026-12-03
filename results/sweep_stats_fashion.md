# Paired-difference statistics (seeds 0, 1, 2, 3, 4)

Method − single on the same k, digit set and seed, in AUROC points. Sign test and Wilcoxon are two-sided; Holm adjusts within each table. The **cluster** CI resamples whole digit sets (seeds of one digit set share data, so they are not independent); 10000 bootstrap draws.

**Exploratory** (`fashion`): not part of the pre-registered analysis.

## Blends

| k | Method | Pairs | Mean Δ | W/L/T | Sign test p (Holm) | Wilcoxon p (Holm) | 95% CI, pairs | 95% CI, cluster |
|---|---|---|---|---|---|---|---|---|
| 2 | multi | 25 | +6.3 | 22/3/0 | < 0.001 (< 0.001) | < 0.001 (< 0.001) | [+3.7, +9.0] | [+2.2, +11.3] |
| 3 | multi | 25 | +4.8 | 22/3/0 | < 0.001 (< 0.001) | < 0.001 (< 0.001) | [+2.7, +7.1] | [+1.2, +8.4] |
| 5 | multi | 25 | +5.6 | 22/3/0 | < 0.001 (< 0.001) | < 0.001 (< 0.001) | [+4.1, +7.1] | [+3.1, +8.1] |

## Other digits

| k | Method | Pairs | Mean Δ | W/L/T | Sign test p (Holm) | Wilcoxon p (Holm) | 95% CI, pairs | 95% CI, cluster |
|---|---|---|---|---|---|---|---|---|
| 1 | multi-sil | 25 | -1.8 | 4/17/4 | 0.007 (0.029) | < 0.001 (< 0.001) | [-2.4, -1.2] | [-2.6, -0.9] |
| 2 | multi | 25 | -0.9 | 8/17/0 | 0.108 (0.323) | 0.007 (0.022) | [-1.6, -0.3] | [-1.8, -0.1] |
| 3 | multi | 25 | +0.2 | 14/11/0 | 0.690 (0.849) | 1.000 (1.000) | [-1.2, +1.7] | [-2.7, +3.1] |
| 5 | multi | 25 | +1.1 | 15/10/0 | 0.424 (0.849) | 0.275 (0.550) | [-0.8, +3.0] | [-2.4, +4.2] |
