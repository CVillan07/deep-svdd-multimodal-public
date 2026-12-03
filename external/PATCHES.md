# Changes to the vendored authors' code

**Upstream:** https://github.com/lukasruff/Deep-SVDD-PyTorch
**Commit:** `1901612d595e23675fb75c4ebb563dd0ffebc21e` (2019-06-19)
**License:** MIT (see `Deep-SVDD-PyTorch/LICENSE`). Copyright Lukas Ruff.

The code was written for Python 3.7, `torch==0.4.1`, `torchvision==0.2.1`. Those versions cannot be installed on Python 3.12, so it is run on current PyTorch/torchvision (versions recorded in `env/`). The unmodified upstream code is the first git commit of this repository; every change since then is listed here and marked with a `[PATCH n]` comment in the source. **None of the patches changes the method, hyperparameters, preprocessing or learning-rate schedule.**

| # | File(s) | Change | Why |
|---|---|---|---|
| 1 | `src/datasets/mnist.py`, `src/datasets/cifar10.py` | `train_data` / `train_labels` / `test_data` / `test_labels` → `data` / `targets` | Modern torchvision renamed these attributes; the original raises `AttributeError`. MNIST labels are cast with `int(...)`, which matches what torchvision itself does. |
| 2 | `src/main.py` | Plotting uses `dataset.test_set.data` instead of `.test_data` | Same rename. The crash happened **before** results and model were saved, so a full run would lose its output. |
| 3 | `src/optim/ae_trainer.py`, `src/optim/deepSVDD_trainer.py` | `scheduler.get_lr()` → `scheduler.get_last_lr()` (logging only) | `get_lr()` is no longer the supported way to read the current learning rate. |
| 4 | `src/deepSVDD.py` | `torch.load(..., map_location=...)` | Lets a model trained on the GPU machine be loaded on a CPU-only machine and vice versa. |
| 5 | `src/datasets/mnist.py` | `Image.fromarray(img.numpy(), mode='L')` → `Image.fromarray(img.numpy())` | Current Pillow no longer accepts `mode=`; a 2-D uint8 array is already mode `'L'`, so the image is identical. |
| 6 | `src/utils/visualization/plot_images_grid.py` | Enabled the `Agg` matplotlib backend (the authors had it commented out) | Batch runs save figures without trying to open a window. |

## Deliberately *not* changed: learning-rate scheduler order

The trainers call `scheduler.step()` at the **start** of each epoch, before any `optimizer.step()`. Modern PyTorch prints a `UserWarning` about this order. It was left as is because it reproduces the original timing exactly: with milestone *m*, the learning rate drops for the epoch with 0-based index *m − 1* (epoch 50 of 150 for milestone 50), both under torch 0.4.1 and today. This was checked directly on the installed PyTorch with a toy optimizer (milestone 3 → LR drops during epoch index 2). Moving the call to the end of the epoch would silence the warning but shift the drop by one epoch. **The warning is expected and harmless.**

## Known differences from the paper (for the report)

- **Epoch counts:** the paper (§4.1) states DCAE 250 + 100 epochs and Deep SVDD 150 + 100 epochs (LR 1e-4 then 1e-5). The authors' README command uses AE 150 epochs and Deep SVDD 150 epochs, each with an LR milestone at 50. The reproduction uses the **README settings**, since those are the authors' released configuration.
- **Seeds:** the paper averages 10 seeds; this project uses 5 (0–4) for compute reasons.
- **Software:** PyTorch 2.x instead of 0.4.1. Numerical differences of this kind are expected to be small but are not zero.
- **Data loading on Windows:** `--n_jobs_dataloader` must stay 0, because the transforms use lambdas, which Windows worker processes cannot pickle.
