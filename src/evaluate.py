"""Evaluation metrics for the multimodal Deep SVDD experiments.

All metrics take anomaly SCORES (higher = more anomalous) and test LABELS (1 = anomaly), plus the
per-sample test TYPES from src/data/mnist_multi.py (normal / other digit / blend).

- `auroc`: area under the ROC curve. Comparable to the paper. It does not depend on the anomaly
  rate, so it cannot show how good the top of the ranking is when anomalies are rare.
- `auprc`: area under the precision-recall curve (sklearn's average precision). Its chance level
  equals the anomaly rate, so only compare AUPRC values computed at the same rate.
- `precision_at_k`: fraction of true anomalies among the k highest scores, i.e. what an analyst
  reviewing the top k alerts would find. In `evaluate_run`, k = the number of anomalies in the
  subset (also called R-precision), so a perfect ranking scores 1.
- `evaluate_run`: everything above for one trained model. AUROC on the full test set per anomaly
  type; AUPRC and precision@k on test subsets at realistic anomaly rates (1%, 5%, 10%), averaged
  over random draws. Scores are computed once on the full test set; the rates only change which
  samples are counted.
- `effective_rank`: Roy & Vetterli (2007) effective rank of the centered embeddings: exp of the
  entropy of the normalized singular values. Equals d for isotropic data in d dimensions and 1 for
  data on a line. A low value means the representation has (nearly) collapsed onto few directions.
- `embed`, `nearest_center`, `cluster_agreement`: helpers for the analysis (do the k-means centers
  correspond to the normal digits?). Digit labels are used ONLY here, to analyze a trained model,
  never to train or to choose K.

Attribution: AI-assisted (Claude), reviewed by the student.
"""
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, average_precision_score, roc_auc_score

from data.mnist_multi import TYPE_BLEND, TYPE_NAMES, TYPE_NORMAL, TYPE_OTHER_DIGIT, anomaly_rate_subsample

DEFAULT_RATES = (0.01, 0.05, 0.10)


# ---------------------------------------------------------------------------------------------
# Basic metrics
# ---------------------------------------------------------------------------------------------

def auroc(labels, scores) -> float:
    return float(roc_auc_score(np.asarray(labels), np.asarray(scores)))


def auprc(labels, scores) -> float:
    return float(average_precision_score(np.asarray(labels), np.asarray(scores)))


def precision_at_k(labels, scores, k: int) -> float:
    """Fraction of anomalies among the k highest-scoring samples.

    Ties are broken by a stable sort on the negated score, so the result is deterministic.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    assert 1 <= k <= len(labels), f"k={k} must be between 1 and {len(labels)}"
    top = np.argsort(-scores, kind="stable")[:k]
    return float(labels[top].mean())


# ---------------------------------------------------------------------------------------------
# One trained model
# ---------------------------------------------------------------------------------------------

def unpack_test_scores(test_scores, n_test: int):
    """Trainer output [(idx, label, score), ...] -> (labels, scores) arrays ordered by test index."""
    idx, labels, scores = (np.asarray(a) for a in zip(*test_scores))
    assert len(idx) == n_test and np.array_equal(np.sort(idx), np.arange(n_test)), \
        "test_scores must cover every test sample exactly once"
    order = np.argsort(idx)
    return labels[order].astype(np.int64), scores[order].astype(np.float64)


def evaluate_run(test_scores, test_types, rates=DEFAULT_RATES, n_draws: int = 10, seed: int = 0) -> dict:
    """All metrics for one trained model.

    Args:
        test_scores: `trainer.test_scores`, a list of (test index, label, score).
        test_types: `dataset.test_types` (TYPE_NORMAL / TYPE_OTHER_DIGIT / TYPE_BLEND per sample).
        rates: anomaly rates for the realistic-rate metrics.
        n_draws: random anomaly subsets per rate (metrics are averaged over them).
        seed: seed for the subsets. Keep it fixed so every method is scored on the same subsets.

    Returns a flat dict (easy to put in a table), with keys such as
        auroc_other_digit, auroc_blend, auroc_all,
        auprc_other_digit_r0.05_mean, auprc_other_digit_r0.05_std,
        p_at_k_blend_r0.01_mean, ...
    Metrics that cannot be computed (no blends for k = 1, or not enough anomalies for a rate) are NaN.
    """
    test_types = np.asarray(test_types)
    labels, scores = unpack_test_scores(test_scores, len(test_types))
    assert np.array_equal(labels, (test_types != TYPE_NORMAL).astype(np.int64)), \
        "labels disagree with test_types: are these scores from this dataset?"

    out = {"n_normal": int((test_types == TYPE_NORMAL).sum())}
    normal = test_types == TYPE_NORMAL
    out["auroc_all"] = auroc(labels, scores)
    for t in (TYPE_OTHER_DIGIT, TYPE_BLEND):
        name = TYPE_NAMES[t]
        out[f"n_{name}"] = int((test_types == t).sum())
        mask = normal | (test_types == t)
        out[f"auroc_{name}"] = auroc(labels[mask], scores[mask]) if out[f"n_{name}"] > 0 else float("nan")

        for rate in rates:
            key = f"{name}_r{rate:g}"
            try:
                subsets = anomaly_rate_subsample(test_types, rate, n_draws=n_draws, seed=seed, anomaly_types=(t,))
            except ValueError:  # no anomalies of this type, or too few for this rate
                for m in ("auprc", "p_at_k"):
                    out[f"{m}_{key}_mean"] = out[f"{m}_{key}_std"] = float("nan")
                continue
            ap = [auprc(labels[s], scores[s]) for s in subsets]
            pk = [precision_at_k(labels[s], scores[s], int(labels[s].sum())) for s in subsets]
            out[f"auprc_{key}_mean"], out[f"auprc_{key}_std"] = float(np.mean(ap)), float(np.std(ap))
            out[f"p_at_k_{key}_mean"], out[f"p_at_k_{key}_std"] = float(np.mean(pk)), float(np.std(pk))
    return out


# ---------------------------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------------------------

@torch.no_grad()
def embed(net, loader, device: str = "cpu"):
    """Embeddings of every sample in `loader` -> (Z (N, D) float64 numpy, indices (N,)), sorted by index."""
    net.eval()
    zs, ids = [], []
    for inputs, _, idx in loader:
        zs.append(net(inputs.to(device)).cpu().double())
        ids.append(idx.cpu())
    z, ids = torch.cat(zs).numpy(), torch.cat(ids).numpy()
    order = np.argsort(ids)
    return z[order], ids[order]


def effective_rank(z) -> float:
    """Roy & Vetterli (2007) effective rank of the centered embedding matrix z (N, D)."""
    z = np.asarray(z, dtype=np.float64)
    s = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
    total = s.sum()
    if total <= 1e-12 * max(1.0, np.abs(z).max()):  # all points identical: fully collapsed
        return 0.0
    p = s / total
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def nearest_center(z, centers) -> np.ndarray:
    """Index of the nearest center for each embedding (same rule as MultiCenterTrainer.distance)."""
    z, centers = np.asarray(z, dtype=np.float64), np.asarray(centers, dtype=np.float64)
    d2 = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return d2.argmin(axis=1)


def cluster_agreement(assignments, digits, n_clusters: int = None) -> dict:
    """How well cluster assignments match the true digits (analysis only).

    purity: fraction of samples whose cluster's most common digit is their own digit (1 = every
            cluster is a single digit; it can also be 1 with more clusters than digits).
    ari:    adjusted Rand index (1 = identical partitions, about 0 = chance).
    cluster_sizes: samples per cluster, to spot tiny or empty clusters (pass n_clusters = K so an
            empty last cluster still shows up as 0).
    """
    assignments, digits = np.asarray(assignments), np.asarray(digits)
    majority = sum(np.bincount(digits[assignments == c]).max() for c in np.unique(assignments))
    sizes = np.bincount(assignments, minlength=n_clusters or 0)
    return {"purity": float(majority / len(digits)), "ari": float(adjusted_rand_score(digits, assignments)),
            "cluster_sizes": sizes.tolist()}
