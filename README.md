# Deep SVDD under multimodal normality (COSI 126A final project)

Starting point: Ruff et al., *Deep One-Class Classification*, ICML 2018.
Research question: does single-center Deep SVDD degrade as "normal" data gains more modes, and does a multi-center variant fix it? Evaluated with AUROC plus analyst-style metrics (AUPRC, precision@k) at realistic anomaly rates.

## Results

All numbers are AUROC in percentage points. Δ is the **paired** difference multi − single on the same normal set and seed; W/L is wins/losses out of 25 pairs. The pre-registered analysis is MNIST with seeds 0–4 (`HYPOTHESIS.md`, committed before the sweep). Everything marked *exploratory* was run afterwards.

**Reproduction (MNIST, 10 classes × 5 seeds).** Mean AUROC 93.5 against the paper's 94.8 (−1.3). Every class is a little lower (−0.1 to −3.3), and 5 of 10 are within the paper's std. Likely causes: the README's shorter training schedule (150 + 150 epochs), PyTorch 2.x and 5 seeds instead of 10. `MultiCenterTrainer` with K = 1 matches the authors' trainer to within 0.02 AUROC points on 6 class × seed checks. Files: `results/reproduction_mnist.md`, `results/validate_k1_mnist.md`.

**Main k-sweep (MNIST, pre-registered, 200 runs + 75 control runs).**

| k | Single, blends | Δ blends (W/L) | Single, other digits | Δ other digits (W/L) | Cluster purity at init |
|---|---|---|---|---|---|
| 1 | – | – | 90.4 | −5.8 (1/24), multi-sil control | 1.00 |
| 2 | 79.2 | **+8.3** (22/3) | 89.6 | −0.2 (13/12) | 0.85 |
| 3 | 78.7 | **+6.5** (21/4) | 85.9 | +1.6 (14/11) | 0.73 |
| 5 | 82.2 | −1.2 (12/13) | 74.1 | +6.0 (16/8) | 0.61 |

- Multi-center clearly helps on between-mode blends at k = 2 and 3 (Holm-adjusted sign test p ≤ 0.006; cluster bootstrap CIs exclude 0). At k = 5 the blend gain is gone (CI −6.2 to +2.3), so the pre-registered k = 5 prediction (≥ 5 points, ≥ 20 of 25 wins) is not met, and the blend gap shrinks with k instead of growing.
- On other digits the advantage grows with k, as predicted (+6.0 at k = 5; Wilcoxon p = 0.009, Holm 0.071).
- Forcing extra centers on one-mode data hurts: `multi-sil` at k = 1 loses 5.8 points (1 of 25 wins).
- Controls at k = 3 (15 pairs, Δ blends vs single): K = 5 +9.8, silhouette-chosen K +6.6, K = 2 +3.0, no pretraining −14.4 (multi) and −16.1 (single). Pretraining matters far more than the number of centers.
- How well the k-means clusters match the true digits drops with k (purity 0.85, 0.73, 0.61), which tracks the shrinking blend gain.

Files: `results/sweep_summary.md` (all methods, means and paired differences), `results/sweep_stats.md` (sign test, Wilcoxon, Holm, bootstrap CIs), `results/figures/`.

**Exploratory follow-ups (after the pre-registered analysis):**

| Run | What it shows | Files |
|---|---|---|
| Seeds 5–9 added (MNIST) | Same picture with 10 seeds: Δ blends +9.8 / +3.6 / −0.9 at k = 2 / 3 / 5; other digits +6.4 at k = 5. | `sweep_10seeds_*`, `sweep_stats_10seeds.md` |
| K = 8, 10 at k = 5 (MNIST) | More centers don't rescue blends (−0.6, +2.3, n.s.) but help on other digits (+8.0, +11.5). | `sweep_k5more_*`, `sweep_stats_k5more.md` |
| Oracle centers at k = 5 (MNIST) | Centers at the true class means (uses labels, so a control). Oracle − k-means on blends +4.0 (CI +2.0 to +5.9); oracle − single +2.8 (CI −2.6 to +6.0, n.s.). Oracle purity is only 0.80. Center placement explains part of the k = 5 failure; overlapping digits in the embedding explain the rest. | `sweep_oracle_*`, `sweep_stats_oracle_k5.md` |
| Fashion-MNIST, k = 1, 2, 3, 5 | Multi-center wins on blends at every k, including k = 5: +6.3 / +4.8 / +5.6 (22 of 25 each, Holm p < 0.001). Purity is higher than on MNIST (0.94, 0.87, 0.68). | `sweep_fashion_*`, `sweep_stats_fashion.md` |
| CIFAR-10, k = 2, 3, 5 | Both methods are near chance (single 52.2 on other classes, 50.7 on blends), and gains are small (+0.3 / +0.7 / +0.2). A limitation of the setup, not a test of the hypothesis. | `sweep_cifar10_*`, `sweep_stats_cifar10.md` |

**In short:** one center fails on between-mode inputs when the normal data has a few well-separated modes, and k-means centers fix that. The fix works only as long as the pretrained embedding separates the modes; when the modes overlap (MNIST at k = 5, CIFAR-10), better centers help only partly or not at all.

## Repository layout

```
external/Deep-SVDD-PyTorch/   authors' code (MIT), vendored at upstream commit 1901612
external/PATCHES.md           every change made to it, and known differences from the paper
scripts/run_reproduction.py   runs the baseline grid (classes x seeds) with the authors' code
scripts/aggregate_reproduction.py  mean ± std AUROC per class vs paper Table 1
scripts/validate_k1.py        checks MultiCenterTrainer with K = 1 against the authors' runs
scripts/run_sweep.py          the multimodal k-sweep (single vs multi-center, controls), resumable
scripts/aggregate_sweep.py    per-k tables and paired differences vs single-center
scripts/stats_sweep.py        sign test, Wilcoxon, Holm and bootstrap CIs for the paired differences
scripts/stats_oracle.py       the same tests for the oracle-center control (MNIST, k = 5)
scripts/plot_*.py, make_tables.py  figures and tables in results/figures/
src/multi_center.py           MultiCenterTrainer: the multi-center modification
src/data/mnist_multi.py       k-class normal unions of MNIST, Fashion-MNIST or CIFAR-10, blended anomalies, anomaly-rate subsets
src/evaluate.py               AUROC per anomaly type, AUPRC and precision@k at set rates, effective rank
tests/                        unit tests (run each file directly with the venv's Python)
env/                          exact package versions per machine (pip freeze)
data/   log/   results/       downloaded datasets, per-run logs, summary tables
```

`data/` and `log/` are not committed; they are regenerated by the scripts.

## Code attribution

The course requires a clear statement of which code is ours and which is adapted. Every file falls into one of three groups:

| Origin | Files | Notes |
|---|---|---|
| **Original authors** (Ruff et al., MIT licence) | `external/Deep-SVDD-PyTorch/` | Vendored at upstream commit 1901612 from https://github.com/lukasruff/Deep-SVDD-PyTorch. The first commit is unmodified; every later change is listed in `external/PATCHES.md` (compatibility fixes only, no method changes). |
| **Student** | The multi-center method in `src/multi_center.py`: `MultiCenterTrainer.init_center_c` (k-means centers) and `MultiCenterTrainer.distance` (nearest-center distance), and `oracle_centers` (true class means, for the oracle control) | Written by the student. AI assistance on these methods is limited to explanation, review and debugging. |
| **AI-assisted infrastructure** (written with Claude, Anthropic; reviewed by the student) | `scripts/run_reproduction.py`, `scripts/aggregate_reproduction.py`, the compatibility patches in `external/PATCHES.md`, environment setup, `tests/`, the rest of `src/multi_center.py` (the `train`/`test` loops are copied from the authors' `DeepSVDDTrainer` and changed only to call `self.distance`), and later data loading (`src/data/`), evaluation metrics (`src/evaluate.py`), runners, configs and plots | Experiment plumbing only: running, splitting, scoring and summarizing. None of it implements the multi-center modification. |

The baseline network, autoencoder pretraining and Deep SVDD trainer are imported from `external/` unchanged and are not rewritten. Baseline and modification therefore share every component except how the centers are chosen and how distance is measured.

When a new file is added, its header docstring states which group it belongs to.

## Saved results

`log/` is not committed, because each run's `results.json` stores all 10,000 test scores (about 300 KB). The committed record of every run is in `results/`, written by the aggregation script:

- `results/reproduction_mnist.md`: per-class mean ± std AUROC next to the paper's Table 1, plus the hyperparameters shared by all runs. It also warns if any setting differs between runs.
- `results/reproduction_mnist.csv`: the same per-class summary, with each seed's AUROC.
- `results/reproduction_mnist_runs.csv`: one row per run with the seed, AUROC, train/test time, device and every hyperparameter from that run's `config.json`.
- `results/validate_k1_mnist.md`: the K = 1 check against the authors' trainer.
- `results/sweep_runs.csv`, `sweep_summary.md`, `sweep_stats.md`: the pre-registered MNIST k-sweep and its controls (one row per run; per-k summary and paired differences; significance tests).
- `results/sweep_<tag>_*` and `sweep_stats_<tag>.md`: the exploratory runs, with tags `10seeds`, `k5more`, `oracle`, `fashion` and `cifar10` (see Results above). `sweep_cifar10_3seeds_*` is an earlier CIFAR-10 summary with seeds 0–2 only, kept for the record.
- `results/figures/`: plots and table images used in the talk.

## Setup

PyTorch is installed separately on each machine, because the CPU and GPU builds differ. All commands are for Windows PowerShell, run from the project folder. They call the venv's Python directly, so no activation script (and no execution-policy change) is needed.

### This laptop (CPU only, for development and smoke tests)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Home PC with the RTX 3060 (full experiments)

1. Install the current **NVIDIA GeForce driver** from nvidia.com, **Python 3.12** from python.org, and **Git**.
2. Get this repository onto the PC (a private GitHub repo or a USB copy).
3. Create the environment, using the CUDA command from the selector at https://pytorch.org/get-started/locally/ (Stable, Windows, Pip, Python, the CUDA version it suggests):
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/<cuXXX from the selector>
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
4. Check that the GPU is visible:
   ```powershell
   .venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   This should print `True` and `NVIDIA GeForce RTX 3060`.
5. Record the versions: `.venv\Scripts\python.exe -m pip freeze > env\home-gpu-freeze.txt`

## Running the reproduction

Smoke test (3 + 3 epochs, a few minutes; checks the pipeline, not the numbers):
```powershell
.venv\Scripts\python.exe scripts\run_reproduction.py --classes 3 --seeds 0 --quick
```

Full MNIST baseline (10 classes × 5 seeds, README hyperparameters, 150 AE + 150 Deep SVDD epochs):
```powershell
.venv\Scripts\python.exe scripts\run_reproduction.py
.venv\Scripts\python.exe scripts\aggregate_reproduction.py
```

The runner skips runs that already have `results.json`, so you can stop it and restart it later. Each run's folder (`log/reproduction/mnist/class_<c>/seed_<s>/`) contains `log.txt`, `results.json` (AUROC and every test score), `model.tar`, `config.json`, image grids, and `stdout_stderr.txt`.

### Expected run time

Measured on the laptop CPU: about 3 s per autoencoder epoch and 2.6 s per Deep SVDD epoch on MNIST (the very first run was about 3× slower while files were cold), so **about 15 minutes per full run, or roughly 12–13 hours for the 50-run grid**. On an RTX 3050 (8 GB) (Python 3.12, PyTorch 2.14.1+cu130), a full run took **4.1 minutes, about 3.4 hours for the grid**. Use Python 3.12: under Python 3.15, `main.py` finished training and wrote all its outputs but then crashed on exit (0xC0000005), so the runner marked every run failed. Run the full grid on the GPU machine, and time its smoke test first to estimate the total. Per-sample image preprocessing runs on the CPU in this code, so the GPU speed-up will be smaller than the network size alone would suggest.

## Multimodal MNIST data

`src/data/mnist_multi.py` defines `MNISTMulti(root, normal_classes, n_blends=1000, blend_alpha=0.5, blend_seed=0)`, which has the same interface as the authors' datasets:

- **Normal** = the union of the k digits in `normal_classes`. Training uses only their training images.
- **Test anomalies** come in two types, recorded per sample in `test_types`:
  - *other digits*: the paper's anomalies;
  - *blends* (k ≥ 2 only): 50/50 pixel mixes of two test images from two different normal digits, i.e. inputs that lie between normal modes.
- **Preprocessing** is the authors' (GCN with L1 scale, then min-max scaling). The min and max are computed from the normal training images instead of hardcoded, so unions work too. For a single digit this gives the authors' table and the same tensors as their `MNIST_Dataset`; `tests/test_mnist_multi.py` checks both. Images are preprocessed once up front, which makes epochs faster than the authors' per-sample PIL pipeline.
- `class_combinations(k, n, seed)` returns the random k-digit normal sets for the sweep.
- `anomaly_rate_subsample(test_types, rate, ...)` returns test subsets with a chosen anomaly rate (for example 1%, 5% or 10%). It keeps all normal samples and draws anomalies; each model is scored once on the full test set, and these subsets are only used at evaluation time.

```powershell
.venv\Scripts\python.exe tests\test_mnist_multi.py
```

## Evaluation

`src/evaluate.py`, function `evaluate_run(trainer.test_scores, dataset.test_types, rates=(0.01, 0.05, 0.10), n_draws=10, seed=0)`, returns one flat dict per trained model:

- `auroc_other_digit`, `auroc_blend`: AUROC of normal vs each anomaly type on the full test set (`auroc_all` mixes both). `auroc_other_digit` is the number comparable to the paper.
- `auprc_<type>_r<rate>_mean/_std` and `p_at_k_<type>_r<rate>_mean/_std`: AUPRC and precision@k on test subsets where anomalies make up 1%, 5% or 10% (all normal samples kept, anomalies drawn at random, `n_draws` times). k = the number of anomalies in the subset, so 1.0 means the top of the ranking is all anomalies. AUPRC's chance level equals the rate, so compare it only within one rate.
- NaN where a metric does not apply: no blends when k = 1, or too few anomalies for a rate.

Use the same `seed` for every method so they are scored on identical subsets. For analysis there are also `embed` (embeddings of a loader), `effective_rank` (Roy & Vetterli 2007; low values mean near-collapse), `nearest_center` and `cluster_agreement` (purity, adjusted Rand index and cluster sizes of the k-means clusters vs the true digits; labels are used only here, never for training or choosing K).

```powershell
.venv\Scripts\python.exe tests\test_evaluate.py
```

## Running the k-sweep

`scripts/run_sweep.py` runs every combination of k (number of normal digits), digit set, seed and method, using the reproduction's hyperparameters. Defaults: k ∈ {1, 2, 3, 5}, 5 random digit sets per k, seeds 0–4, methods `single` (K = 1) and `multi` (K = k), giving 200 runs.

```powershell
.venv\Scripts\python.exe scripts\run_sweep.py --dry-run                                  # print the plan
.venv\Scripts\python.exe scripts\run_sweep.py --ks 2 --n-combos 1 --seeds 0 --quick      # smoke test
.venv\Scripts\python.exe scripts\run_sweep.py                                            # main sweep
.venv\Scripts\python.exe scripts\aggregate_sweep.py                                      # tables
```

Control methods, added with `--methods`: `multi-sil` (K chosen by the silhouette score, without labels; it cannot choose K = 1), `single-random` and `multi-random` (no autoencoder pretraining), and `K<n>` for a fixed, possibly wrong, K (e.g. `K2`, `K8`).

Planned control runs, after the main sweep. They reuse the main sweep's digit sets, seeds and cached pretraining, and skip runs that already exist:

```powershell
.venv\Scripts\python.exe scripts\run_sweep.py --ks 1 --methods single multi-sil                                    # extra centers on one-mode data
.venv\Scripts\python.exe scripts\run_sweep.py --ks 3 --methods single multi multi-sil single-random multi-random K2 K5   # init and K ablations
```

Significance tests on the paired differences (seeds 0–4 by default):

```powershell
.venv\Scripts\python.exe scripts\stats_sweep.py
```

Exploratory runs, done after the pre-registered analysis. `--tag` keeps their outputs apart from the pre-registered files:

```powershell
.venv\Scripts\python.exe scripts\run_sweep.py --ks 2 3 5 --seeds 5 6 7 8 9                                  # 10 seeds
.venv\Scripts\python.exe scripts\run_sweep.py --ks 1 --seeds 5 6 7 8 9 --methods single multi-sil
.venv\Scripts\python.exe scripts\aggregate_sweep.py --seeds 0 1 2 3 4 5 6 7 8 9 --tag 10seeds
.venv\Scripts\python.exe scripts\stats_sweep.py --seeds 0 1 2 3 4 5 6 7 8 9 --tag 10seeds
.venv\Scripts\python.exe scripts\run_sweep.py --ks 5 --methods K8 K10                # more centers at k = 5
.venv\Scripts\python.exe scripts\aggregate_sweep.py --tag k5more
.venv\Scripts\python.exe scripts\stats_sweep.py --tag k5more
.venv\Scripts\python.exe scripts\run_sweep.py --ks 5 --methods oracle                # oracle centers (uses labels)
.venv\Scripts\python.exe scripts\aggregate_sweep.py --tag oracle
.venv\Scripts\python.exe scripts\stats_oracle.py
.venv\Scripts\python.exe scripts\run_sweep.py --dataset fashion                      # Fashion-MNIST
.venv\Scripts\python.exe scripts\run_sweep.py --dataset fashion --ks 1 --methods multi-sil
.venv\Scripts\python.exe scripts\aggregate_sweep.py --dataset fashion
.venv\Scripts\python.exe scripts\stats_sweep.py --tag fashion
.venv\Scripts\python.exe scripts\run_sweep.py --dataset cifar10 --ks 2 3 5           # CIFAR-10
.venv\Scripts\python.exe scripts\aggregate_sweep.py --dataset cifar10
.venv\Scripts\python.exe scripts\stats_sweep.py --tag cifar10
```

Fashion-MNIST uses the MNIST network and settings; CIFAR-10 uses the authors' CIFAR-10 network and settings. Their runs go to `log/sweep_<dataset>/`.

How the comparison is kept fair: for each digit set and seed, the autoencoder is pretrained once and every pretrained method starts from the same weights (cached in `pretrained.pt`). All methods use `MultiCenterTrainer` (single = K = 1), all random number generators are reset before training so every method sees the same batches, and the test set and evaluation subsets are fixed per digit set. The summary reports both mean ± std per method and the **paired** difference to `single` on the same digit set and seed.

Each run writes `log/sweep/<full|smoke>/k<k>/d<digits>/seed_<s>/<method>/results.json` (all metrics, K, centers, effective rank, cluster purity before and after training, test scores). Finished runs are skipped on restart. If you change hyperparameters, delete the cached `pretrained.pt` files first.

## Checking the multi-center trainer

`src/multi_center.py` (`MultiCenterTrainer`) is the modification. Before it is used for any multimodal experiment, two checks must pass:

1. **Unit tests** (CPU, a few seconds, synthetic 2-D data):
   ```powershell
   .venv\Scripts\python.exe tests\test_multi_center.py
   ```
2. **K = 1 equals the authors' method on real MNIST.** With one center, k-means returns the mean of the initial embeddings, the authors' c, so the AUROC should match the reproduction run with the same class and seed:
   ```powershell
   .venv\Scripts\python.exe scripts\validate_k1.py --classes 3 --seeds 0 1 --quick   # vs log/smoke/, ~1 min
   .venv\Scripts\python.exe scripts\validate_k1.py --classes 0 1 --seeds 0 1         # vs log/reproduction/, full epochs
   ```
   It passes when |AUROC difference| ≤ 0.5 points, and also reports the largest center difference and the correlation of per-sample test scores. Results go to `results/validate_k1_mnist.md` (or `results/smoke_validate_k1_mnist.md` with `--quick`).

GPU training is not bit-for-bit repeatable: rerunning the authors' own code gives a center about 1e-3 away from its earlier run. So expect center differences of that size here too, with AUROC still equal to about two decimals. On the same pretrained network, the K = 1 k-means center and the authors' c agree to about 1e-7.

## Notes

- The `UserWarning` about `lr_scheduler.step()` order is expected; see `external/PATCHES.md` for why the original order is kept.
- Keep `--n_jobs_dataloader` at its default of 0 on Windows.
