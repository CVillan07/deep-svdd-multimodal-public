"""Checks for src/data/mnist_multi.py. Needs MNIST in data/ (downloaded by the reproduction runs).

Run from the project folder (CPU, under a minute):
    .venv\\Scripts\\python.exe tests\\test_mnist_multi.py

Attribution: AI-assisted (Claude), reviewed by the student.
"""
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.mnist_multi import (MNISTMulti, TYPE_BLEND, TYPE_NORMAL, TYPE_OTHER_DIGIT,  # noqa: E402
                              anomaly_rate_subsample, class_combinations)
from datasets.mnist import MNIST_Dataset  # noqa: E402  (authors' one-vs-rest dataset)

DATA = str(ROOT / "data")

# The authors' hardcoded (min, max) after GCN, per digit (external/.../src/datasets/mnist.py).
AUTHORS_MIN_MAX = [(-0.8826567065619495, 9.001545489292527), (-0.6661464580883915, 20.108062262467364),
                   (-0.7820454743183202, 11.665100841080346), (-0.7645772083211267, 12.895051191467457),
                   (-0.7253923114302238, 12.683235701611533), (-0.7698501867861425, 13.103278415430502),
                   (-0.778418217980696, 10.457837397569108), (-0.7129780970522351, 12.057777597673047),
                   (-0.8280402650205075, 10.581538445782988), (-0.7369959242164307, 10.697039838804978)]

_cache = {}


def ds(normal_classes, **kw):
    key = (tuple(normal_classes), tuple(sorted(kw.items())))
    if key not in _cache:
        _cache[key] = MNISTMulti(DATA, normal_classes, **kw)
    return _cache[key]


# ---------------------------------------------------------------------------------------------
# k = 1 must be the authors' dataset
# ---------------------------------------------------------------------------------------------

def test_min_max_matches_authors_table_for_every_digit():
    for d in range(10):
        lo, hi = ds([d]).min_max
        a_lo, a_hi = AUTHORS_MIN_MAX[d]
        assert abs(lo - a_lo) < 1e-5 and abs(hi - a_hi) < 1e-4, \
            f"digit {d}: computed ({lo}, {hi}) vs authors ({a_lo}, {a_hi})"


def test_k1_tensors_match_authors_dataset():
    ours, theirs = ds([3]), MNIST_Dataset(DATA, normal_class=3)
    assert len(ours.train_set) == len(theirs.train_set), "train set sizes differ"
    assert len(ours.test_set) == len(theirs.test_set), "k = 1 test set should have no blends"
    for name, a, b in [("train", ours.train_set, theirs.train_set), ("test", ours.test_set, theirs.test_set)]:
        for i in list(range(0, len(a), max(1, len(a) // 300))):  # ~300 evenly spaced samples
            xa, ya, ia = a[i]
            xb, yb, _ = b[i]
            assert xa.shape == xb.shape == (1, 28, 28), f"{name}[{i}] shape {tuple(xa.shape)} vs {tuple(xb.shape)}"
            assert ya == yb, f"{name}[{i}] label {ya} vs authors {yb}"
            assert ia == i, f"{name}[{i}] returned index {ia}"
            assert torch.allclose(xa, xb, atol=1e-5), \
                f"{name}[{i}] pixels differ, max diff {float((xa - xb).abs().max())}"


# ---------------------------------------------------------------------------------------------
# Unions of k digits
# ---------------------------------------------------------------------------------------------

def test_union_train_set_is_exactly_the_normal_digits():
    d = ds([1, 4, 7])
    assert set(np.unique(d.train_digits)) == {1, 4, 7}
    expected = sum(len(ds([c]).train_set) for c in (1, 4, 7))
    assert len(d.train_set) == expected, f"train size {len(d.train_set)} vs sum of digits {expected}"
    x = d.train_set.images
    assert abs(float(x.min())) < 1e-6 and abs(float(x.max()) - 1.0) < 1e-6, "train images not scaled to [0, 1]"
    assert all(int(d.train_set[i][1]) == 0 for i in range(0, len(d.train_set), 997)), "train labels must be 0"


def test_union_test_labels_and_types():
    d = ds([1, 4, 7])
    labels = d.test_set.labels.numpy()
    real = d.test_types != TYPE_BLEND
    is_normal_digit = np.isin(d.test_digits[real], [1, 4, 7])
    assert np.array_equal(labels[real] == 0, is_normal_digit), "label 0 must mean 'one of the normal digits'"
    assert np.array_equal(d.test_types[real] == TYPE_NORMAL, is_normal_digit)
    assert np.all(d.test_types[real][~is_normal_digit] == TYPE_OTHER_DIGIT)
    assert real.sum() == 10000, "every real MNIST test image should be in the test set"


def test_blends():
    d = ds([1, 4, 7], n_blends=500)
    blend = d.test_types == TYPE_BLEND
    assert blend.sum() == 500 and len(d.blend_pairs) == 500
    assert np.all(d.test_set.labels.numpy()[blend] == 1), "blends must be labelled anomalous"
    assert np.all(d.test_digits[blend] == -1)
    src = d.test_digits[d.blend_pairs]                      # digits of the two source images
    assert np.all(src[:, 0] != src[:, 1]), "a blend must mix two DIFFERENT normal digits"
    assert np.all(np.isin(src, [1, 4, 7])), "blend sources must be normal digits"
    pair_set = {tuple(sorted(p)) for p in src.tolist()}
    assert pair_set == {(1, 4), (1, 7), (4, 7)}, f"not every digit pair is used: {pair_set}"


def test_blend_pixels_are_the_mix_of_the_sources():
    from data.mnist_multi import gcn_l1, min_max_scale, to_unit
    from torchvision.datasets import MNIST
    d = ds([1, 4, 7], n_blends=500)
    raw = MNIST(DATA, train=False, download=False).data
    first_blend = int(np.flatnonzero(d.test_types == TYPE_BLEND)[0])
    a, b = d.blend_pairs[0]
    mix = 0.5 * to_unit(raw[a:a + 1]) + 0.5 * to_unit(raw[b:b + 1])
    expected = min_max_scale(gcn_l1(mix), *d.min_max)[0]
    assert torch.allclose(d.test_set[first_blend][0], expected, atol=1e-5), "blend image is not the 50/50 mix"


def test_blends_deterministic_and_seed_dependent():
    a = ds([2, 5], n_blends=200, blend_seed=3).blend_pairs
    b = MNISTMulti(DATA, [2, 5], n_blends=200, blend_seed=3).blend_pairs
    c = ds([2, 5], n_blends=200, blend_seed=4).blend_pairs
    assert np.array_equal(a, b), "same blend_seed gave different blends"
    assert not np.array_equal(a, c), "different blend_seed gave identical blends"


def test_no_blends_for_k1():
    d = ds([3], n_blends=1000)
    assert not np.any(d.test_types == TYPE_BLEND), "k = 1 has no 'between modes', so no blends"


def test_works_with_dataloader():
    train_loader, test_loader = ds([1, 4, 7]).loaders(batch_size=200)
    x, y, idx = next(iter(train_loader))
    assert x.shape == (200, 1, 28, 28) and x.dtype == torch.float32
    assert y.shape == (200,) and idx.shape == (200,)
    assert isinstance(train_loader, DataLoader) and isinstance(test_loader, DataLoader)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------

def test_class_combinations():
    for k in (1, 2, 3, 5):
        combos = class_combinations(k, 5, seed=0)
        assert len(combos) == 5 and len(set(combos)) == 5, f"k={k}: {combos}"
        assert all(len(c) == k and list(c) == sorted(c) for c in combos)
        assert combos == class_combinations(k, 5, seed=0), "not deterministic"
    assert class_combinations(10, 5) == [tuple(range(10))]


def test_anomaly_rate_subsample():
    d = ds([1, 4, 7])
    n_normal = int((d.test_types == TYPE_NORMAL).sum())
    for rate in (0.01, 0.05, 0.10):
        draws = anomaly_rate_subsample(d.test_types, rate, n_draws=5, seed=0)
        assert len(draws) == 5
        for idx in draws:
            types = d.test_types[idx]
            assert (types == TYPE_NORMAL).sum() == n_normal, "every normal sample must be kept"
            assert set(types[types != TYPE_NORMAL]) <= {TYPE_OTHER_DIGIT}, "default pool is other digits only"
            assert len(set(idx.tolist())) == len(idx), "an anomaly was drawn twice"
            achieved = (types != TYPE_NORMAL).mean()
            assert abs(achieved - rate) < 0.002, f"rate {rate}: achieved {achieved:.4f}"
        assert not all(np.array_equal(draws[0], x) for x in draws[1:]), "draws should differ"
    blends = anomaly_rate_subsample(d.test_types, 0.05, n_draws=1, anomaly_types=(TYPE_BLEND,))[0]
    assert set(d.test_types[blends]) == {TYPE_NORMAL, TYPE_BLEND}


def test_fashion_source():
    from torchvision.datasets import FashionMNIST
    f, m = MNISTMulti(DATA, [7, 8], n_blends=100, source="fashion"), ds([7, 8], n_blends=100)
    raw_train = FashionMNIST(DATA, train=True, download=False)
    assert len(f.train_set) == int(np.isin(raw_train.targets.numpy(), [7, 8]).sum())
    assert set(f.train_digits.tolist()) == {7, 8}
    assert (f.test_types == TYPE_BLEND).sum() == 100
    assert f.min_max != m.min_max, "Fashion-MNIST must get its own min/max, not MNIST's"
    # same pipeline: the scaled training images span exactly [0, 1]
    x = f.train_set.images
    assert abs(float(x.min())) < 1e-6 and abs(float(x.max()) - 1) < 1e-6
    # the default source is still MNIST
    assert m.source == "mnist" and f.source == "fashion"


def test_cifar10_k1_matches_authors_dataset():
    from datasets.cifar10 import CIFAR10_Dataset
    for c in (3, 8):
        ours, theirs = MNISTMulti(DATA, [c], source="cifar10"), CIFAR10_Dataset(DATA, normal_class=c)
        # the authors hardcode min/max per class; ours is computed from the training data
        n =theirs.test_set.transform.transforms[-1]
        assert abs(ours.min_max[0] - n.mean[0]) < 1e-3 and abs(ours.min_max[1] - (n.mean[0] + n.std[0])) < 1e-3, \
            (c, ours.min_max, n.mean[0], n.std[0])
        assert len(ours.train_set) == len(theirs.train_set) == 5000
        for i in (0, 1234, 4999):
            a, b = ours.train_set[i][0], theirs.train_set[i][0]
            assert a.shape == b.shape == (3, 32, 32)
            assert torch.allclose(a, b, atol=1e-4), (c, i, float((a - b).abs().max()))
        for i in (0, 5000, 9999):
            assert torch.allclose(ours.test_set[i][0], theirs.test_set[i][0], atol=1e-4)
            assert ours.test_set[i][1] == theirs.test_set[i][1]


def test_cifar10_union_and_blends():
    d = MNISTMulti(DATA, [0, 9], n_blends=50, source="cifar10")
    assert len(d.train_set) == 10000 and set(d.train_digits.tolist()) == {0, 9}
    assert len(d.test_set) == 10050 and (d.test_types == TYPE_BLEND).sum() == 50
    assert d.test_set[10000][0].shape == (3, 32, 32)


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
