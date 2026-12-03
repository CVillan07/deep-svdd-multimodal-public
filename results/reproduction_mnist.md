# Reproduction: One-Class Deep SVDD on mnist (AUROC %)

| Normal class | Seeds | Ours (mean ± std) | Paper Table 1 | Difference |
|---|---|---|---|---|
| 0 | 5 | 97.0 ± 0.7 | 98.0 ± 0.7 | -1.0 |
| 1 | 5 | 99.5 ± 0.1 | 99.7 ± 0.1 | -0.2 |
| 2 | 5 | 88.4 ± 2.2 | 91.7 ± 0.8 | -3.3 |
| 3 | 5 | 89.4 ± 0.7 | 91.9 ± 1.5 | -2.5 |
| 4 | 5 | 93.6 ± 1.0 | 94.9 ± 0.8 | -1.3 |
| 5 | 5 | 86.2 ± 2.1 | 88.5 ± 0.9 | -2.3 |
| 6 | 5 | 98.2 ± 0.4 | 98.3 ± 0.5 | -0.1 |
| 7 | 5 | 94.0 ± 1.0 | 94.6 ± 0.9 | -0.6 |
| 8 | 5 | 92.3 ± 1.2 | 93.9 ± 1.6 | -1.6 |
| 9 | 5 | 96.4 ± 0.5 | 96.5 ± 0.3 | -0.1 |

Runs: 50. Seeds: 0 1 2 3 4.

Hyperparameters shared by all runs:

- `dataset_name`: mnist
- `net_name`: mnist_LeNet
- `objective`: one-class
- `nu`: 0.1
- `device`: cuda
- `optimizer_name`: adam
- `lr`: 0.0001
- `n_epochs`: 150
- `lr_milestone`: [50]
- `batch_size`: 200
- `weight_decay`: 5e-07
- `pretrain`: True
- `ae_optimizer_name`: adam
- `ae_lr`: 0.0001
- `ae_n_epochs`: 150
- `ae_lr_milestone`: [50]
- `ae_batch_size`: 200
- `ae_weight_decay`: 0.0005
- `n_jobs_dataloader`: 0
