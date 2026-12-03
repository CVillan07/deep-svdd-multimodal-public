# Multimodal k-sweep on Fashion-MNIST (exploratory)

200 runs. Mean ± std over digit sets × seeds. AUROC and P@k in percentage points.

## Results per k and method

| k | Method | K | Runs | AUROC other digits | AUROC blends | P@k other digits, 5% rate | P@k blends, 5% rate | Cluster purity (init) | Effective rank (final) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | multi-sil | 2–3 | 25 | 90.1 ± 4.7 | – | 54.4 ± 18.8 | – | 1.00 ± 0.00 | 18.71 ± 7.59 |
| 1 | single | 1 | 25 | 91.9 ± 4.0 | – | 62.8 ± 15.0 | – | 1.00 ± 0.00 | 28.74 ± 0.63 |
| 2 | multi | 2 | 25 | 85.2 ± 4.5 | 91.1 ± 7.7 | 40.1 ± 11.5 | 51.2 ± 28.3 | 0.94 ± 0.06 | 4.79 ± 1.10 |
| 2 | single | 1 | 25 | 86.1 ± 4.5 | 84.8 ± 12.7 | 46.4 ± 8.8 | 32.4 ± 23.2 | 0.50 ± 0.00 | 28.79 ± 0.35 |
| 3 | multi | 3 | 25 | 84.6 ± 4.1 | 88.0 ± 6.3 | 37.4 ± 10.5 | 49.8 ± 11.4 | 0.87 ± 0.08 | 4.51 ± 0.71 |
| 3 | single | 1 | 25 | 84.4 ± 6.5 | 83.2 ± 8.2 | 38.2 ± 13.2 | 40.7 ± 17.2 | 0.33 ± 0.00 | 28.26 ± 0.48 |
| 5 | multi | 5 | 25 | 81.3 ± 7.7 | 80.6 ± 6.0 | 35.5 ± 11.6 | 36.6 ± 10.5 | 0.68 ± 0.08 | 5.34 ± 0.83 |
| 5 | single | 1 | 25 | 80.3 ± 7.7 | 75.0 ± 7.9 | 36.0 ± 17.1 | 28.0 ± 13.7 | 0.20 ± 0.00 | 27.00 ± 0.59 |

## Paired difference: method − single (same digit set and seed)

Percentage points. W/L/T = runs where the method is better / worse / within 0.1 points.

| k | Method | Pairs | Δ AUROC other digits | W/L/T | Δ AUROC blends | W/L/T | Δ P@k blends, 5% | W/L/T |
|---|---|---|---|---|---|---|---|---|
| 1 | multi-sil | 25 | -1.8 ± 1.6 | 4/17/4 | – | – | – | – |
| 2 | multi | 25 | -0.9 ± 1.6 | 8/17/0 | +6.3 ± 7.1 | 22/3/0 | +18.8 ± 18.7 | 22/3/0 |
| 3 | multi | 25 | +0.2 ± 3.8 | 14/11/0 | +4.8 ± 5.6 | 22/3/0 | +9.1 ± 13.7 | 21/4/0 |
| 5 | multi | 25 | +1.1 ± 5.0 | 15/10/0 | +5.6 ± 3.8 | 22/3/0 | +8.7 ± 7.8 | 23/2/0 |
