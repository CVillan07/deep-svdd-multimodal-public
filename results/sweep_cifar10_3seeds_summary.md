# Multimodal k-sweep on CIFAR-10 (exploratory)

90 runs. Mean ± std over digit sets × seeds. AUROC and P@k in percentage points.

## Results per k and method

| k | Method | K | Runs | AUROC other digits | AUROC blends | P@k other digits, 5% rate | P@k blends, 5% rate | Cluster purity (init) | Effective rank (final) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | multi | 2 | 15 | 54.4 ± 3.4 | 51.5 ± 3.8 | 8.6 ± 2.6 | 3.0 ± 1.7 | 0.61 ± 0.09 | 109.63 ± 28.95 |
| 2 | single | 1 | 15 | 55.2 ± 3.0 | 51.1 ± 3.2 | 9.2 ± 2.4 | 2.9 ± 1.3 | 0.50 ± 0.00 | 116.78 ± 1.63 |
| 3 | multi | 3 | 15 | 52.8 ± 4.9 | 52.0 ± 3.2 | 7.8 ± 3.5 | 3.2 ± 1.4 | 0.46 ± 0.08 | 111.94 ± 13.19 |
| 3 | single | 1 | 15 | 53.3 ± 5.2 | 51.0 ± 2.7 | 7.5 ± 3.6 | 3.2 ± 1.3 | 0.33 ± 0.00 | 114.90 ± 1.67 |
| 5 | multi | 5 | 15 | 48.4 ± 2.0 | 49.2 ± 0.9 | 5.4 ± 1.9 | 2.3 ± 0.6 | 0.30 ± 0.04 | 103.83 ± 26.91 |
| 5 | single | 1 | 15 | 49.0 ± 2.7 | 48.8 ± 0.9 | 5.5 ± 1.9 | 2.4 ± 0.7 | 0.20 ± 0.00 | 113.74 ± 1.42 |

## Paired difference: method − single (same digit set and seed)

Percentage points. W/L/T = runs where the method is better / worse / within 0.1 points.

| k | Method | Pairs | Δ AUROC other digits | W/L/T | Δ AUROC blends | W/L/T | Δ P@k blends, 5% | W/L/T |
|---|---|---|---|---|---|---|---|---|
| 2 | multi | 15 | -0.8 ± 1.1 | 3/12/0 | +0.4 ± 1.4 | 8/6/1 | +0.0 ± 1.1 | 5/8/2 |
| 3 | multi | 15 | -0.4 ± 0.8 | 2/12/1 | +1.0 ± 1.1 | 11/2/2 | +0.0 ± 0.5 | 5/8/2 |
| 5 | multi | 15 | -0.6 ± 1.1 | 5/10/0 | +0.4 ± 1.3 | 11/4/0 | -0.1 ± 0.8 | 4/6/5 |
