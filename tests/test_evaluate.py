"""Checks for src/evaluate.py on small synthetic inputs (CPU, a few seconds, no MNIST needed).

Run from the project folder:
    .venv\\Scripts\\python.exe tests\\test_evaluate.py

Attribution: AI-assisted (Claude), reviewed by the student.
"""
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.mnist_multi import TYPE_BLEND, TYPE_NORMAL, TYPE_OTHER_DIGIT  # noqa: E402
from evaluate import (auprc, auroc, cluster_agreement, effective_rank, embed, evaluate_run,  # noqa: E402
                      nearest_center, precision_at_k, unpack_test_scores)
from multi_center import MultiCenterTrainer  # noqa: E402


def as_test_scores(scores, types, shuffle_seed=0):
    """Build trainer-style [(idx, label, score)] in a shuffled order, like a real test loop."""
    labels = (np.asarray(types) != TYPE_NORMAL).astype(int)
    order = np.random.default_rng(shuffle_seed).permutation(len(scores))
    return [(int(i), int(labels[i]), float(scores[i])) for i in order]


def synthetic_types(n_normal=2000, n_other=2000, n_blend=500):
    return np.array([TYPE_NORMAL] * n_normal + [TYPE_OTHER_DIGIT] * n_other + [TYPE_BLEND] * n_blend)


# ---------------------------------------------------------------------------------------------
# Basic metrics
# ---------------------------------------------------------------------------------------------

def test_auroc_and_auprc_extremes():
    y = np.array([0, 0, 0, 1, 1])
    assert auroc(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == 1.0
    assert auroc(y, [0.9, 0.8, 0.7, 0.2, 0.1]) == 0.0
    assert auprc(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == 1.0


def test_auprc_chance_level_equals_anomaly_rate():
    rng = np.random.default_rng(0)
    y = (rng.random(200_000) < 0.05).astype(int)
    ap = auprc(y, rng.random(len(y)))
    assert abs(ap - 0.05) < 0.005, f"random scores should give AUPRC ~ rate 0.05, got {ap:.4f}"


def test_precision_at_k_by_hand():
    y = [0, 1, 0, 1, 1, 0]
    s = [0.9, 0.8, 0.1, 0.7, 0.2, 0.3]   # ranking: idx0(0) idx1(1) idx3(1) idx5(0) idx4(1) idx2(0)
    assert precision_at_k(y, s, 1) == 0.0
    assert math.isclose(precision_at_k(y, s, 3), 2 / 3)
    assert precision_at_k(y, s, 6) == 0.5


def test_precision_at_k_ties_are_deterministic():
    y, s = [1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]
    assert precision_at_k(y, s, 2) == precision_at_k(y, s, 2) == 0.5


# ---------------------------------------------------------------------------------------------
# evaluate_run
# ---------------------------------------------------------------------------------------------

def test_unpack_reorders_by_index():
    types = synthetic_types(10, 5, 0)
    scores = np.arange(15, dtype=float)
    labels, s = unpack_test_scores(as_test_scores(scores, types), 15)
    assert np.array_equal(s, scores) and np.array_equal(labels, (types != TYPE_NORMAL).astype(int))


def test_per_type_auroc_separates_anomaly_types():
    # Other digits score high (caught); blends score as low as normals' bottom (missed).
    types = synthetic_types()
    rng = np.random.default_rng(1)
    scores = np.where(types == TYPE_NORMAL, rng.uniform(1, 2, len(types)),
                      np.where(types == TYPE_OTHER_DIGIT, rng.uniform(3, 4, len(types)), rng.uniform(0, 0.5, len(types))))
    r = evaluate_run(as_test_scores(scores, types), types, n_draws=3)
    assert r["auroc_other_digit"] == 1.0, r["auroc_other_digit"]
    assert r["auroc_blend"] == 0.0, r["auroc_blend"]
    assert 0.0 < r["auroc_all"] < 1.0
    assert r["p_at_k_other_digit_r0.05_mean"] == 1.0 and r["p_at_k_blend_r0.05_mean"] == 0.0
    assert r["n_normal"] == 2000 and r["n_other_digit"] == 2000 and r["n_blend"] == 500


def test_random_scores_give_chance_metrics():
    types = synthetic_types(n_normal=20000, n_other=20000, n_blend=0)
    scores = np.random.default_rng(2).random(len(types))
    r = evaluate_run(as_test_scores(scores, types), types, n_draws=20)
    assert abs(r["auroc_other_digit"] - 0.5) < 0.02
    for rate in (0.01, 0.05, 0.10):
        ap = r[f"auprc_other_digit_r{rate:g}_mean"]
        assert abs(ap - rate) < 0.4 * rate + 0.003, f"rate {rate}: AUPRC {ap:.4f} should be near chance"


def test_no_blends_gives_nan_not_error():
    types = synthetic_types(500, 500, 0)
    r = evaluate_run(as_test_scores(np.arange(1000.0), types), types, n_draws=2)
    assert math.isnan(r["auroc_blend"]) and math.isnan(r["auprc_blend_r0.05_mean"])
    assert not math.isnan(r["auroc_other_digit"])


def test_rate_needing_too_many_anomalies_is_nan():
    types = synthetic_types(n_normal=1000, n_other=50, n_blend=0)   # 10% would need 111 anomalies
    r = evaluate_run(as_test_scores(np.arange(1050.0), types), types, n_draws=2)
    assert math.isnan(r["auprc_other_digit_r0.1_mean"]) and not math.isnan(r["auprc_other_digit_r0.01_mean"])


def test_evaluate_run_is_deterministic():
    types = synthetic_types(1000, 1000, 300)
    scores = np.random.default_rng(3).random(len(types))
    a = evaluate_run(as_test_scores(scores, types, 0), types, seed=5)
    b = evaluate_run(as_test_scores(scores, types, 1), types, seed=5)   # different input order
    assert a == b


def test_mismatched_labels_are_caught():
    types = synthetic_types(10, 10, 0)
    bad = [(i, 0, 0.0) for i in range(20)]   # every label 0
    try:
        evaluate_run(bad, types)
    except AssertionError:
        return
    raise AssertionError("labels that disagree with test_types should raise")


# ---------------------------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------------------------

def test_effective_rank():
    rng = np.random.default_rng(4)
    iso = rng.standard_normal((20000, 8))
    assert 7.5 < effective_rank(iso) <= 8.0, effective_rank(iso)
    line = rng.standard_normal((1000, 1)) @ rng.standard_normal((1, 8))
    assert abs(effective_rank(line) - 1.0) < 1e-6, effective_rank(line)
    assert math.isclose(effective_rank(iso * 1000), effective_rank(iso), rel_tol=1e-9), "should be scale-free"
    assert effective_rank(np.ones((50, 8)) * 3.0) == 0.0, "identical points = fully collapsed"


def test_nearest_center_matches_trainer_distance():
    torch.manual_seed(0)
    z, centers = torch.randn(64, 5), torch.randn(4, 5)
    t = MultiCenterTrainer(n_centers=4, device="cpu")
    t.c = centers
    ours = nearest_center(z.numpy(), centers.numpy())
    d_min = t.distance(z)
    picked = ((z - centers[torch.from_numpy(ours)]) ** 2).sum(dim=1)
    assert torch.allclose(picked, d_min, atol=1e-5), "nearest_center disagrees with MultiCenterTrainer.distance"


def test_cluster_agreement():
    digits = np.array([1] * 50 + [4] * 30 + [7] * 20)
    perfect = np.array([2] * 50 + [0] * 30 + [1] * 20)          # same partition, different cluster ids
    r = cluster_agreement(perfect, digits)
    assert r["purity"] == 1.0 and math.isclose(r["ari"], 1.0) and r["cluster_sizes"] == [30, 20, 50]
    merged = np.array([0] * 80 + [1] * 20)                       # digits 1 and 4 share a cluster
    r = cluster_agreement(merged, digits)
    assert math.isclose(r["purity"], 0.7) and r["ari"] < 1.0
    assert cluster_agreement(merged, digits, n_clusters=3)["cluster_sizes"] == [80, 20, 0]


def test_embed_returns_sorted_by_index():
    x = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    ds = TensorDataset(x, torch.zeros(10), torch.arange(10))
    net = torch.nn.Linear(3, 2, bias=False)
    z, ids = embed(net, DataLoader(ds, batch_size=4, shuffle=True))
    assert np.array_equal(ids, np.arange(10)) and z.shape == (10, 2)
    assert np.allclose(z, net(x).detach().double().numpy())


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:
            failed += 1
            msg = f"{type(e).__name__}: {e}"
            if not isinstance(e, AssertionError):
                msg += "\n" + "".join(traceback.format_exception(e)[-3:])
            print(f"FAIL  {name}\n      {msg}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
