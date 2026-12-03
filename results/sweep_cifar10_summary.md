# Multimodal k-sweep on CIFAR-10 (exploratory)

150 runs. Mean ± std over digit sets × seeds. AUROC and P@k in percentage points.

## Results per k and method

| k | Method | K | Runs | AUROC other digits | AUROC blends | P@k other digits, 5% rate | P@k blends, 5% rate | Cluster purity (init) | Effective rank (final) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | multi | 2 | 25 | 54.1 ± 3.0 | 51.9 ± 3.6 | 8.5 ± 2.4 | 2.9 ± 1.5 | 0.61 ± 0.09 | 112.83 ± 22.49 |
| 2 | single | 1 | 25 | 54.8 ± 2.8 | 51.6 ± 3.3 | 8.9 ± 2.3 | 2.9 ± 1.2 | 0.50 ± 0.00 | 117.06 ± 1.59 |
| 3 | multi | 3 | 25 | 52.6 ± 4.7 | 52.2 ± 3.4 | 8.0 ± 3.6 | 3.4 ± 1.4 | 0.46 ± 0.07 | 113.33 ± 10.27 |
| 3 | single | 1 | 25 | 53.0 ± 5.1 | 51.5 ± 3.0 | 7.5 ± 3.5 | 3.1 ± 1.2 | 0.33 ± 0.00 | 114.98 ± 1.53 |
| 5 | multi | 5 | 25 | 48.4 ± 2.2 | 49.2 ± 0.8 | 5.4 ± 1.8 | 2.4 ± 0.6 | 0.29 ± 0.04 | 105.35 ± 23.77 |
| 5 | single | 1 | 25 | 48.7 ± 2.6 | 48.9 ± 0.9 | 5.4 ± 1.8 | 2.4 ± 0.7 | 0.20 ± 0.00 | 113.58 ± 1.38 |

## Paired difference: method − single (same digit set and seed)

Percentage points. W/L/T = runs where the method is better / worse / within 0.1 points.

| k | Method | Pairs | Δ AUROC other digits | W/L/T | Δ AUROC blends | W/L/T | Δ P@k blends, 5% | W/L/T |
|---|---|---|---|---|---|---|---|---|
| 2 | multi | 25 | -0.7 ± 1.0 | 6/17/2 | +0.3 ± 1.2 | 13/7/5 | +0.0 ± 1.0 | 8/13/4 |
| 3 | multi | 25 | -0.4 ± 0.9 | 4/19/2 | +0.7 ± 1.3 | 18/5/2 | +0.2 ± 0.7 | 11/11/3 |
| 5 | multi | 25 | -0.3 ± 1.0 | 8/17/0 | +0.2 ± 1.1 | 17/8/0 | +0.0 ± 0.7 | 9/10/6 |
