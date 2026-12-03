# Oracle-center control: MNIST, k = 5, seeds 0-4 (exploratory, 1 Dec)

75 runs. Paired differences in percentage points on the same digit set and seed. W/L/T: better / worse / within 0.1 points. Two-sided sign test and Wilcoxon, no Holm (one planned comparison each); 95% CI resamples whole digit sets.

## AUROC blends

| Comparison | Mean Δ | W/L/T | Sign test p | Wilcoxon p | 95% CI, cluster |
|---|---|---|---|---|---|
| oracle − single | +2.8 | 17/8/0 | 0.108 | 0.080 | [-2.6, +6.0] |
| oracle − multi | +4.0 | 17/8/0 | 0.108 | 0.007 | [+2.0, +5.9] |
| multi − single | -1.2 | 12/13/0 | 1.000 | 0.634 | [-6.2, +2.3] |

## AUROC other digits

| Comparison | Mean Δ | W/L/T | Sign test p | Wilcoxon p | 95% CI, cluster |
|---|---|---|---|---|---|
| oracle − single | +11.9 | 22/3/0 | 0.000 | 0.000 | [+5.7, +16.6] |
| oracle − multi | +5.8 | 17/7/1 | 0.064 | 0.003 | [+3.3, +9.9] |
| multi − single | +6.0 | 16/8/1 | 0.152 | 0.009 | [+1.5, +9.9] |

## P@k blends, 5% rate

| Comparison | Mean Δ | W/L/T | Sign test p | Wilcoxon p | 95% CI, cluster |
|---|---|---|---|---|---|
| oracle − single | +1.2 | 13/12/0 | 1.000 | 0.634 | [-5.3, +6.1] |
| oracle − multi | +7.1 | 19/6/0 | 0.015 | 0.003 | [+3.4, +11.0] |
| multi − single | -5.9 | 10/14/1 | 0.541 | 0.043 | [-12.6, -0.4] |

## Cluster purity (nearest center vs true class)

| Method | Initial | After training |
|---|---|---|
| multi | 0.61 | 0.51 |
| oracle | 0.80 | 0.69 |
