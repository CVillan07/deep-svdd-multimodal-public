# Paired-difference statistics (seeds 0, 1, 2, 3, 4)

Method − single on the same k, digit set and seed, in AUROC points. Sign test and Wilcoxon are two-sided; Holm adjusts within each table. The **cluster** CI resamples whole digit sets (seeds of one digit set share data, so they are not independent); 10000 bootstrap draws.

**Exploratory** (`cifar10`): not part of the pre-registered analysis.

## Blends

| k | Method | Pairs | Mean Δ | W/L/T | Sign test p (Holm) | Wilcoxon p (Holm) | 95% CI, pairs | 95% CI, cluster |
|---|---|---|---|---|---|---|---|---|
| 2 | multi | 25 | +0.3 | 13/7/5 | 0.263 (0.263) | 0.287 (0.461) | [-0.1, +0.8] | [-0.1, +0.8] |
| 3 | multi | 25 | +0.7 | 18/5/2 | 0.011 (0.032) | 0.007 (0.022) | [+0.2, +1.2] | [+0.0, +1.4] |
| 5 | multi | 25 | +0.2 | 17/8/0 | 0.108 (0.216) | 0.230 (0.461) | [-0.2, +0.6] | [-0.1, +0.6] |

## Other digits

| k | Method | Pairs | Mean Δ | W/L/T | Sign test p (Holm) | Wilcoxon p (Holm) | 95% CI, pairs | 95% CI, cluster |
|---|---|---|---|---|---|---|---|---|
| 2 | multi | 25 | -0.7 | 6/17/2 | 0.035 (0.069) | 0.002 (0.005) | [-1.1, -0.3] | [-1.2, -0.2] |
| 3 | multi | 25 | -0.4 | 4/19/2 | 0.003 (0.008) | 0.016 (0.032) | [-0.7, -0.0] | [-0.8, +0.0] |
| 5 | multi | 25 | -0.3 | 8/17/0 | 0.108 (0.108) | 0.173 (0.173) | [-0.7, +0.0] | [-0.8, +0.1] |
