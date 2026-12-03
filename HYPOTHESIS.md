# Hypothesis (stated before the main experiments)

> Written 2026-11-29, before any full-length multimodal run. Only pipeline smoke checks had been run at that point (3 + 3 or fewer epochs, k ≤ 3, a single digit set and seed each); none at k = 5. The commit date of this file is the record that the hypothesis came first (course outline, §D). Do not edit the predictions after the sweep starts; record any later thoughts in a separate section below, with a date.

## Notation

- **k** = number of normal digits, i.e. modes in the normal data (k ∈ {1, 2, 3, 5} in the sweep).
- **K** = number of centers the method uses. Single-center Deep SVDD has K = 1; the multi-center variant uses K = k.

## Hypothesis

Single-center Deep SVDD places its center c, the mean of the initial embeddings, between the modes of multimodal normal data. Training pulls every mode toward that one point, so inputs that lie *between* modes end up close to c and are under-detected. A multi-center variant, with one fixed k-means center per mode and the distance to the nearest center as loss and score, removes this weakness.

## Predictions

All comparisons are the **paired** difference multi − single on the same digit set and seed. Raw AUROC is not the test, because the task itself changes with k for both methods (a broader normal class, fewer other-digit anomalies).

1. **k = 1 (control):** no difference between the methods.
2. **Blends** (pixel mixes of two different normal digits): multi-center AUROC is higher for every k ≥ 2, and the gap grows with k.
3. **Other digits:** a smaller multi-center advantage, which also grows with k.
4. **At k = 5:** the blend advantage is at least **5** AUROC points (mean paired difference), and multi-center wins in at least **20 of 25** paired runs.

## What would disprove it

- The blend gap at k = 5 is within the seed-to-seed spread of the paired differences, or
- multi-center does worse than single-center on blends.

If prediction 1 fails (multi-center also wins at k = 1), the gain does not come from multimodality, and the explanation must be revisited.

## Added 2026-11-29 (still before any full-length multimodal run): extra centers on unimodal data

Prediction 1 holds by construction, because at k = 1 the multi-center method uses K = 1 and is identical to single-center. The control with real content is **`multi-sil` at k = 1**: K chosen by the silhouette score, which can only pick K ≥ 2, so the method is forced to use several centers on one-mode data.

- **Expectation:** no meaningful gain over single-center at k = 1 (paired Δ AUROC on other digits within the seed-to-seed spread).
- **If it does gain:** extra centers help for a reason other than multimodality (for example, they fit the within-digit variation better), and any gain at k ≥ 2 cannot be credited to multimodality alone.

The predictions above are unchanged by this addition.

## Evidence that will be used

`results/sweep_summary.md`, written by `scripts/aggregate_sweep.py` from the main sweep (k ∈ {1, 2, 3, 5}, 5 digit sets per k, seeds 0–4): the paired-difference table (mean ± std and wins/losses/ties) for AUROC on blends and on other digits, plus precision@k at a 5% anomaly rate.
