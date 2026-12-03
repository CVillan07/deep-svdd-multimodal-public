# Write-up checklist (report + slides)

Things to check before submitting. Tick them off as you go.

## LaTeX document setup
- [ ] Title override is in the preamble (`\renewcommand{\maketitle}` calling `\oldmaketitle`) and the title reads "COSI-126: Unsupervised Learning – Final Project" (plus the project title, if used).
- [ ] Page header no longer says "Homework": `\fancyhead[L]{...}` is set, and the long course name doesn't collide with your name on the right.
- [ ] `\HWno{3}` line is deleted.
- [ ] `\date{...}` is the due date or `\today`, not October 8, 2026.
- [ ] Abstract is no longer the placeholder `test`.
- [ ] `\usepackage{url}` (or `hyperref`) is in the preamble, so the GitHub `\url{...}` in the references compiles.
- [ ] Every figure and table has an informative caption and is referred to in the text (the assignment asks for this).

## References
- [ ] **Hu et al. (EACL 2021):** confirm the author list on the ACL Anthology page.
- [ ] **Pérez-Carrasco et al. (arXiv 2308.05011):** confirm the author list (currently shortened with "et al.").
- [ ] **McDermott et al. (arXiv 2401.06091):** confirm the authors; if it was published at NeurIPS 2024, cite the conference version.
- [ ] **Ghafoori & Leckie (SDM 2020):** add page numbers if you can find them.
- [ ] **Deep SAD pollution experiments:** check the actual pollution ratios in the paper before quoting any numbers.
- [ ] **Emmott et al.:** check how they define "relative frequency" of anomalies before quoting them.
- [ ] Delete the `% optional` entries you don't cite (Isolation Forest, Fashion-MNIST, CIFAR-10, UCI HAR).
- [ ] Every `\bibitem` is cited at least once with `\cite{...}`, and every `\cite` key exists.
- [ ] **Do not cite** PANDA (Reiss et al.) or the 2024 IEEE TNNLS contamination paper unless you've read and verified them.

## Claims to word carefully
- [ ] **AUROC does not change with the anomaly rate.** Don't say AUROC "gets worse" at low anomaly rates. Say AUROC *can't show* top-of-ranking alert quality, while AUPRC and precision@k can.
- [ ] **AUPRC's random baseline equals the anomaly rate:** always report the anomaly rate next to AUPRC, and never compare AUPRC across different rates.
- [ ] Justify AUPRC by the **use case** (analysts review the top alerts), not by "the data is imbalanced" alone. Cite McDermott et al.
- [ ] Single center = **untested assumption**, not an "error" by the authors. They never claimed to handle multimodal normal data.
- [ ] The ν-property proof is **correct for what it states**. The gap is that it says *how many* points fall outside, not *which* ones, and it was never tested with contaminated data.
- [ ] Props. 1–3 prevent **trivial** collapse, not near-collapse (Chong et al. 2020). Deep SAD fixes collapse only when labeled anomalies exist.
- [ ] Multi-center is **not your invention**. Cite the multi-sphere prior work; your contribution is the controlled "when does one center fail" sweep and its analysis.
- [ ] CIFAR bird/cat results are at most *consistent with* multimodality, not evidence for it.

## Reproduction section: differences to state openly
- [ ] Epochs: the paper says DCAE 250+100 and Deep SVDD 150+100; you used the authors' README settings (150 / 150, LR milestone at 50).
- [ ] 5 seeds instead of the paper's 10.
- [ ] PyTorch 2.x instead of 0.4.1, with the compatibility patches listed in `external/PATCHES.md` (no method changes).
- [ ] Report mean ± std per class next to paper Table 1; explain any gap over ~2 AUROC points rather than hiding it.
- [ ] Say which std you report (sample std, ddof = 1).

## Experiments and results
- [ ] Hypothesis is written down **before** the main results (the assignment requires this).
- [ ] Single- and multi-center models use the same encoder, pretraining, epochs, LR schedule and seeds (fair comparison).
- [ ] Ablations reported: pretrained vs random init × 1 vs K centers; K mis-specified; K estimated by silhouette.
- [ ] All runs reported, including ones that contradict the hypothesis; mean ± variability, not best run.
- [ ] Datasets: the feedback asked for **more than one dataset**; check the final set is described in Methods and appears in the results.
- [ ] Clearly separate the authors' contribution from yours in both the report and the slides.

## Code and reproducibility (graded too)
- [ ] README reproduction commands actually work from a fresh clone.
- [ ] Seeds and key hyperparameters are listed.
- [ ] Attribution: authors' code (MIT) is credited, and your own code is clearly separate.
- [ ] `results/` summary tables used in the report are committed.
