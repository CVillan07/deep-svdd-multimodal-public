# K = 1 check: MultiCenterTrainer vs the authors' Deep SVDD on MNIST

Pass = |AUROC difference| <= 0.5 points. Reference runs: `log/reproduction/`.

| Class | Seed | Ours | Authors | Diff | Center max diff | Score corr | Status |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 97.68 | 97.67 | +0.01 | 2.97e-02 | 0.999789 | PASS |
| 0 | 1 | 96.07 | 96.06 | +0.01 | 2.89e-02 | 0.999933 | PASS |
| 1 | 0 | 99.47 | 99.47 | -0.00 | 4.44e-03 | 0.999996 | PASS |
| 1 | 1 | 99.74 | 99.74 | -0.00 | 1.45e-02 | 0.999907 | PASS |
| 3 | 0 | 89.21 | 89.19 | +0.01 | 5.17e-03 | 0.999965 | PASS |
| 3 | 1 | 90.10 | 90.08 | +0.02 | 5.13e-02 | 0.999838 | PASS |
