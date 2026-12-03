"""Checks for src/multi_center.py. Runs on the CPU in a few seconds, on tiny synthetic data.

Run from the project folder:
    .venv\\Scripts\\python.exe tests\\test_multi_center.py

Every test prints PASS, FAIL (with the reason) or TODO (the student method is not written yet).
The exit code is 0 only when every test passes.

Attribution: AI-assisted (Claude), reviewed by the student.
"""
import sys
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from multi_center import MultiCenterTrainer, oracle_centers  # noqa: E402  (also puts the authors' src/ on the path)
from base.base_net import BaseNet  # noqa: E402
from optim.deepSVDD_trainer import DeepSVDDTrainer  # noqa: E402

DEVICE = "cpu"
EPS = 0.1
BLOB_MEANS = torch.tensor([[5.0, 5.0], [-5.0, 5.0], [0.0, -5.0]])


# ---------------------------------------------------------------------------------------------
# Tiny fixtures: bias-free linear nets, three well-separated 2-D blobs, a dataset with loaders()
# ---------------------------------------------------------------------------------------------

class LinearNet(BaseNet):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.fc = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        with torch.no_grad():
            self.fc.weight.copy_(weight)
        self.rep_dim = weight.shape[0]

    def forward(self, x):
        return self.fc(x)


def identity_net():
    """Embedding = input, so k-means centers should land on the blob means."""
    return LinearNet(torch.eye(2))


def random_net(seed=0):
    """4-D embedding; the last coordinate is scaled down so its center values fall inside (-eps, eps)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(4, 2, generator=g)
    w[3] *= 1e-3
    return LinearNet(w)


def blobs(n_per_blob=100, std=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.cat([m + std * torch.randn(n_per_blob, 2, generator=g) for m in BLOB_MEANS])


class TinyDataset:
    """Same interface as the authors' BaseADDataset: loaders() returns (train, test) loaders
    whose batches are (inputs, labels, idx). Label 1 = anomaly."""

    def __init__(self):
        x_train = blobs(seed=0)
        x_test_normal = blobs(n_per_blob=30, seed=1)
        x_test_anom = torch.tensor([[20.0, 20.0], [-20.0, -20.0], [20.0, -20.0], [0.0, 0.0]]).repeat(5, 1)
        x_test = torch.cat([x_test_normal, x_test_anom])
        y_train = torch.zeros(len(x_train), dtype=torch.long)
        y_test = torch.cat([torch.zeros(len(x_test_normal)), torch.ones(len(x_test_anom))]).long()
        self.train_set = TensorDataset(x_train, y_train, torch.arange(len(x_train)))
        self.test_set = TensorDataset(x_test, y_test, torch.arange(len(x_test)))

    def loaders(self, batch_size, shuffle_train=True, shuffle_test=False, num_workers=0):
        return (DataLoader(self.train_set, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers),
                DataLoader(self.test_set, batch_size=batch_size, shuffle=shuffle_test, num_workers=num_workers))


def train_loader():
    return TinyDataset().loaders(batch_size=64, shuffle_train=False)[0]


def trainer(k, seed=0, **kw):
    return MultiCenterTrainer(n_centers=k, kmeans_seed=seed, device=DEVICE, **kw)


# ---------------------------------------------------------------------------------------------
# init_center_c
# ---------------------------------------------------------------------------------------------

def test_centers_shape_dtype_device():
    c = trainer(3).init_center_c(train_loader(), random_net())
    assert isinstance(c, torch.Tensor), f"expected a torch.Tensor, got {type(c)}"
    assert c.shape == (3, 4), f"expected shape (3, 4), got {tuple(c.shape)}"
    assert c.dtype == torch.float32, f"expected float32, got {c.dtype}"
    assert c.device.type == DEVICE, f"expected device {DEVICE}, got {c.device}"


def test_k1_center_matches_authors():
    net, loader = random_net(), train_loader()
    c_authors = DeepSVDDTrainer('one-class', 0.0, None, 0.1, device=DEVICE).init_center_c(loader, net)
    c_ours = trainer(1).init_center_c(loader, net)
    assert c_ours.shape == (1, 4), f"with K = 1 expected shape (1, 4), got {tuple(c_ours.shape)}"
    assert torch.allclose(c_ours[0], c_authors, atol=1e-4), \
        f"K = 1 center {c_ours[0].tolist()} differs from the authors' c {c_authors.tolist()}"


def test_eps_rule_applied_to_every_center():
    c = trainer(3).init_center_c(train_loader(), random_net())
    nonzero = c[c != 0]
    assert torch.all(nonzero.abs() >= EPS - 1e-6), \
        f"some center coordinates are inside (-eps, eps): {c.tolist()}"
    # The fixture scales coordinate 3 down, so every center must have been pushed to +-eps there.
    assert torch.allclose(c[:, 3].abs(), torch.full((3,), EPS)), \
        f"coordinate 3 should be +-{EPS} for every center, got {c[:, 3].tolist()}"


def test_centers_deterministic_given_seed():
    a = trainer(3, seed=7).init_center_c(train_loader(), random_net())
    b = trainer(3, seed=7).init_center_c(train_loader(), random_net())
    assert torch.equal(a, b), "same kmeans_seed gave different centers"


def test_centers_find_the_modes():
    c = trainer(3).init_center_c(train_loader(), identity_net())
    # Match each blob mean to its closest center; all three should be close and distinct.
    d = torch.cdist(BLOB_MEANS, c)
    nearest = d.argmin(dim=1)
    assert len(set(nearest.tolist())) == 3, f"two blobs share a center: centers {c.tolist()}"
    assert torch.all(d.min(dim=1).values < 0.5), f"centers {c.tolist()} are not near the blob means"


def test_init_does_not_compute_gradients():
    net = random_net()
    trainer(2).init_center_c(train_loader(), net)
    assert all(p.grad is None for p in net.parameters()), "init_center_c should not compute gradients"


# ---------------------------------------------------------------------------------------------
# distance
# ---------------------------------------------------------------------------------------------

def test_distance_k1_matches_authors():
    t = trainer(1)
    t.c = torch.tensor([[0.3, -0.2, 0.5, 0.1]])
    out = torch.randn(16, 4)
    expected = torch.sum((out - t.c[0]) ** 2, dim=1)
    got = t.distance(out)
    assert got.shape == (16,), f"expected shape (16,), got {tuple(got.shape)}"
    assert torch.allclose(got, expected, atol=1e-5), "K = 1 distance differs from the authors' formula"


def test_distance_is_squared_min_over_centers():
    torch.manual_seed(0)
    t = trainer(3)
    t.c = torch.randn(3, 4)
    out = torch.randn(32, 4)
    expected = torch.stack([torch.sum((out - t.c[k]) ** 2, dim=1) for k in range(3)], dim=1).min(dim=1).values
    got = t.distance(out)
    assert got.shape == (32,), f"expected shape (32,), got {tuple(got.shape)}"
    assert torch.allclose(got, expected, atol=1e-5), "distance is not the squared distance to the nearest center"


def test_distance_gradient_points_to_nearest_center():
    torch.manual_seed(1)
    t = trainer(3)
    t.c = torch.randn(3, 4)
    out = torch.randn(8, 4, requires_grad=True)
    t.distance(out).sum().backward()
    assert out.grad is not None, "distance is not differentiable with respect to the embeddings"
    nearest = torch.cdist(out.detach(), t.c).argmin(dim=1)
    expected = 2 * (out.detach() - t.c[nearest])
    assert torch.allclose(out.grad, expected, atol=1e-4), \
        "gradient should be 2 * (embedding - nearest center) for each point"


# ---------------------------------------------------------------------------------------------
# oracle_centers (the oracle-center control)
# ---------------------------------------------------------------------------------------------

def oracle_fixture():
    """Embeddings of the three blobs through random_net, with the blob index as the class.
    Classes are given as 7, 2, 5 (not 0, 1, 2) and the rows are shuffled, to test the order rule."""
    x = blobs(seed=0)
    with torch.no_grad():
        z = random_net()(x).numpy()
    classes = np.repeat(np.array([7, 2, 5]), 100)
    perm = np.random.default_rng(0).permutation(len(z))
    return z[perm], classes[perm]


def test_oracle_shape_and_dtype():
    z, classes = oracle_fixture()
    c = oracle_centers(z, classes)
    assert isinstance(c, np.ndarray), f"expected a numpy array, got {type(c)}"
    assert c.shape == (3, 4), f"expected shape (3, 4), got {c.shape}"
    assert c.dtype == np.float32, f"expected float32, got {c.dtype}"


def test_oracle_rows_are_class_means_in_sorted_order():
    z, classes = oracle_fixture()
    c = oracle_centers(z, classes)
    for row, cls in enumerate([2, 5, 7]):
        expected = z[classes == cls].mean(axis=0)
        keep = np.abs(expected) >= EPS  # coordinates the eps rule leaves alone
        assert np.allclose(c[row, keep], expected[keep], atol=1e-5), \
            f"row {row} should be the mean of class {cls}: got {c[row].tolist()}, expected {expected.tolist()}"


def test_oracle_eps_rule():
    z, classes = oracle_fixture()
    c = oracle_centers(z, classes)
    assert np.allclose(np.abs(c[:, 3]), EPS), f"coordinate 3 should be +-{EPS} for every center, got {c[:, 3].tolist()}"
    nonzero = c[c != 0]
    assert np.all(np.abs(nonzero) >= EPS - 1e-6), f"some coordinates are inside (-eps, eps): {c.tolist()}"


def test_oracle_one_class_matches_authors():
    net, loader = random_net(), train_loader()
    c_authors = DeepSVDDTrainer('one-class', 0.0, None, 0.1, device=DEVICE).init_center_c(loader, net)
    with torch.no_grad():
        z = torch.cat([net(x) for x, _, _ in loader]).numpy()
    c = oracle_centers(z, np.zeros(len(z), dtype=int))
    assert c.shape == (1, 4), f"one class should give shape (1, 4), got {c.shape}"
    assert np.allclose(c[0], c_authors.numpy(), atol=1e-4), \
        f"one-class oracle center {c[0].tolist()} differs from the authors' c {c_authors.tolist()}"


# ---------------------------------------------------------------------------------------------
# End to end: the adapted train/test loops with the student's methods
# ---------------------------------------------------------------------------------------------

def test_train_keeps_centers_fixed_and_test_runs():
    data, net = TinyDataset(), identity_net()
    t = trainer(3, n_epochs=2, lr=1e-3, batch_size=64)
    t.c = t.init_center_c(data.loaders(batch_size=64)[0], net)
    before = t.c.clone()
    net = t.train(data, net)
    assert torch.equal(t.c, before), "the centers changed during training; they must stay fixed"
    t.test(data, net)
    assert 0.0 <= t.test_auc <= 1.0, f"test AUC out of range: {t.test_auc}"
    assert t.test_auc > 0.9, f"3 centers on 3 separated blobs should detect the far points, AUC = {t.test_auc:.3f}"


def main():
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    counts = {"PASS": 0, "FAIL": 0, "TODO": 0}
    for name, fn in tests:
        try:
            fn()
            status, msg = "PASS", ""
        except NotImplementedError as e:
            status, msg = "TODO", str(e)
        except Exception as e:
            status = "FAIL"
            msg = f"{type(e).__name__}: {e}"
            if not isinstance(e, AssertionError):
                msg += "\n" + "".join(traceback.format_exception(e)[-3:])
        counts[status] += 1
        print(f"{status:4}  {name}" + (f"\n      {msg}" if msg else ""))
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['TODO']} not written yet")
    sys.exit(0 if counts["PASS"] == len(tests) else 1)


if __name__ == "__main__":
    main()
