# Paired-difference statistics (seeds 0, 1, 2)

Method − single on the same k, digit set and seed, in AUROC points. Sign test and Wilcoxon are two-sided; Holm adjusts within each table. The **cluster** CI resamples whole digit sets (seeds of one digit set share data, so they are not independent); 10000 bootstrap draws.

**Exploratory** (`cifar10_3seeds`): not part of the pre-registered analysis.

## Blends

| k | Method | Pairs | Mean Δ | W/L/T | Sign test p (Holm) | Wilcoxon p (Holm) | 95% CI, pairs | 95% CI, cluster |
|---|---|---|---|---|---|---|---|---|
| 2 | multi | 15 | +0.4 | 8/6/1 | 0.791 (0.791) | 0.359 (0.359) | [-0.2, +1.2] | [-0.2, +1.3] |
| 3 | multi | 15 | +1.0 | 11/2/2 | 0.022 (0.067) | 0.004 (0.013) | [+0.5, +1.5] | [+0.4, +1.6] |
| 5 | multi | 15 | +0.4 | 11/4/0 | 0.118 (0.237) | 0.169 (0.338) | [-0.3, +1.0] | [-0.1, +0.9] |

## Other digits

| k | Method | Pairs | Mean Δ | W/L/T | Sign test p (Holm) | Wilcoxon p (Holm) | 95% CI, pairs | 95% CI, cluster |
|---|---|---|---|---|---|---|---|---|
| 2 | multi | 15 | -0.8 | 3/12/0 | 0.035 (0.070) | 0.004 (0.013) | [-1.4, -0.3] | [-1.4, -0.2] |
| 3 | multi | 15 | -0.4 | 2/12/1 | 0.013 (0.039) | 0.018 (0.036) | [-0.8, +0.0] | [-0.7, -0.1] |
| 5 | multi | 15 | -0.6 | 5/10/0 | 0.302 (0.302) | 0.083 (0.083) | [-1.1, -0.0] | [-1.2, +0.1] |
