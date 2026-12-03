"""MNIST with multimodal normal data: the normal class is a union of k digits.

This generalizes the authors' one-vs-rest MNIST_Dataset (external/.../src/datasets/mnist.py):

- **Normal (label 0):** every digit in `normal_classes`. The training set is the training images of
  those digits only, as in the paper.
- **Anomalies (label 1), two kinds in the test set:**
    - *other digits*: test images of every digit not in `normal_classes` (the paper's anomalies);
    - *blends* (only when k >= 2): pixel blends `alpha * a + (1 - alpha) * b` of two test images
      from two DIFFERENT normal digits. These lie "between" normal modes, which is where a single
      center is expected to fail. They are built from test images, never from training images.
- **Preprocessing** is the authors' exactly: ToTensor ([0, 1]), global contrast normalization with
  the L1 scale, then min-max scaling with the min and max over the (GCN'd) TRAINING images of the
  normal digits. The authors hardcode those two numbers per digit; here they are computed from the
  training data, so they are also defined for unions. For k = 1 they reproduce the authors' table
  and the dataset matches MNIST_Dataset (checked by tests/test_mnist_multi.py).
- Images are preprocessed once up front (vectorized) instead of per sample through PIL, which is
  much faster and gives the same tensors up to float32 rounding.

Each test sample also has a *type* (`TYPE_NORMAL`, `TYPE_OTHER_DIGIT`, `TYPE_BLEND`) and a source
digit (-1 for blends), so evaluation can report results per anomaly type. Training digits are kept
in `train_digits` for analysis only (for example cluster purity); no method may use them.

Also here: `class_combinations` (the random k-digit normal sets for the sweep) and
`anomaly_rate_subsample` (test subsets at realistic anomaly rates such as 1%, 5%, 10%).

Attribution: AI-assisted (Claude), reviewed by the student. Preprocessing follows the authors'
MNIST_Dataset and global_contrast_normalization (MIT).
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10, MNIST, FashionMNIST

# Fashion-MNIST has MNIST's format (28 x 28 grayscale, 10 classes), so the same preprocessing, blends
# and network apply. CIFAR-10 (32 x 32 RGB) gets the authors' CIFAR-10 preprocessing, which is the same
# recipe: GCN-L1 over all pixels and channels, then one min and one max for all three channels.
# Both were added 2026-11-30 as extra datasets (exploratory).
SOURCES = {"mnist": MNIST, "fashion": FashionMNIST, "cifar10": CIFAR10}


def raw_tensors(raw):
    """torchvision dataset -> (uint8 images (N, H, W) or (N, H, W, C), int64 labels (N,))."""
    x = raw.data if torch.is_tensor(raw.data) else torch.from_numpy(raw.data)
    return x, torch.as_tensor(raw.targets, dtype=torch.long)

ROOT = Path(__file__).resolve().parents[2]
AUTHORS_SRC = ROOT / "external" / "Deep-SVDD-PyTorch" / "src"
if str(AUTHORS_SRC) not in sys.path:
    sys.path.insert(0, str(AUTHORS_SRC))

from base.torchvision_dataset import TorchvisionDataset  # noqa: E402

TYPE_NORMAL, TYPE_OTHER_DIGIT, TYPE_BLEND = 0, 1, 2
TYPE_NAMES = {TYPE_NORMAL: "normal", TYPE_OTHER_DIGIT: "other_digit", TYPE_BLEND: "blend"}


# ---------------------------------------------------------------------------------------------
# Preprocessing (vectorized version of the authors' per-sample transforms)
# ---------------------------------------------------------------------------------------------

def to_unit(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 (N, H, W) or (N, H, W, C) -> float32 (N, C, H, W) in [0, 1], like transforms.ToTensor()."""
    x = x_uint8.unsqueeze(1) if x_uint8.dim() == 3 else x_uint8.permute(0, 3, 1, 2)
    return x.to(torch.float32).div(255)


def gcn_l1(x: torch.Tensor) -> torch.Tensor:
    """Global contrast normalization with the L1 scale, per sample (authors' preprocessing.py)."""
    flat = x.reshape(x.shape[0], -1)
    flat = flat - flat.mean(dim=1, keepdim=True)
    flat = flat / flat.abs().mean(dim=1, keepdim=True)
    return flat.reshape(x.shape)


def min_max_scale(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """transforms.Normalize([lo] * C, [hi - lo] * C): one lo and hi for every channel, as the authors."""
    return (x - torch.tensor(lo, dtype=torch.float32)) / torch.tensor(hi - lo, dtype=torch.float32)


class IndexedTensorDataset(Dataset):
    """Returns (image, label, index), the triple the authors' trainers expect."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        assert len(images) == len(labels)
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], int(self.labels[index]), index


# ---------------------------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------------------------

class MNISTMulti(TorchvisionDataset):
    """MNIST where 'normal' is the union of `normal_classes` (k digits).

    Args:
        root: folder holding torchvision's MNIST download (the project's data/ folder).
        normal_classes: the k normal digits, e.g. (1, 4, 7).
        n_blends: number of between-mode blended anomalies added to the test set (ignored for k = 1).
        blend_alpha: mixing weight of the first image in each blend (0.5 = equal mix).
        blend_seed: seed for choosing blend pairs; fixed per experiment so every method sees the
            same test set.
        source: "mnist" (default) or "fashion" (Fashion-MNIST; "digits" then means clothing classes).

    Attributes (beyond train_set / test_set / loaders() from the authors' base class):
        normal_classes, outlier_classes, min_max (lo, hi),
        train_digits (N_train,), test_types (N_test,), test_digits (N_test,),
        blend_pairs (n_blends, 2) test-set positions of the two source images of each blend.
    """

    def __init__(self, root: str, normal_classes, n_blends: int = 1000, blend_alpha: float = 0.5,
                 blend_seed: int = 0, source: str = "mnist"):
        super().__init__(root)
        assert source in SOURCES, f"source must be one of {sorted(SOURCES)}"
        self.source = source
        normal_classes = tuple(sorted(int(c) for c in normal_classes))
        assert len(normal_classes) >= 1 and len(set(normal_classes)) == len(normal_classes), normal_classes
        assert all(0 <= c <= 9 for c in normal_classes), normal_classes
        assert 0.0 < blend_alpha < 1.0, "blend_alpha must be strictly between 0 and 1"

        self.n_classes = 2  # 0: normal, 1: outlier (same convention as the authors)
        self.normal_classes = normal_classes
        self.outlier_classes = [c for c in range(10) if c not in normal_classes]
        self.blend_alpha = blend_alpha
        self.blend_seed = blend_seed

        train_x, train_y = raw_tensors(SOURCES[source](root=self.root, train=True, download=True))
        test_x, test_y = raw_tensors(SOURCES[source](root=self.root, train=False, download=True))

        # --- training set: normal digits only ---
        train_mask = torch.isin(train_y, torch.tensor(normal_classes))
        x_train = gcn_l1(to_unit(train_x[train_mask]))
        lo, hi = float(x_train.min()), float(x_train.max())
        self.min_max = (lo, hi)
        self.train_digits = train_y[train_mask].numpy().copy()
        self.train_set = IndexedTensorDataset(min_max_scale(x_train, lo, hi),
                                              torch.zeros(len(x_train), dtype=torch.long))

        # --- test set: all real test images, then the blends ---
        test_digits = test_y.numpy().copy()
        is_normal = np.isin(test_digits, normal_classes)
        x_test_unit = to_unit(test_x)
        types = np.where(is_normal, TYPE_NORMAL, TYPE_OTHER_DIGIT)

        self.blend_pairs = np.zeros((0, 2), dtype=np.int64)
        if len(normal_classes) >= 2 and n_blends > 0:
            self.blend_pairs = self._choose_blend_pairs(test_digits, normal_classes, n_blends, blend_seed)
            a = x_test_unit[torch.from_numpy(self.blend_pairs[:, 0])]
            b = x_test_unit[torch.from_numpy(self.blend_pairs[:, 1])]
            x_blend = blend_alpha * a + (1.0 - blend_alpha) * b
            x_test_unit = torch.cat([x_test_unit, x_blend])
            types = np.concatenate([types, np.full(len(x_blend), TYPE_BLEND)])
            test_digits = np.concatenate([test_digits, np.full(len(x_blend), -1)])

        self.test_types = types.astype(np.int64)
        self.test_digits = test_digits.astype(np.int64)
        x_test = min_max_scale(gcn_l1(x_test_unit), lo, hi)
        self.test_set = IndexedTensorDataset(x_test, torch.from_numpy((self.test_types != TYPE_NORMAL).astype(np.int64)))

    @staticmethod
    def _choose_blend_pairs(test_digits, normal_classes, n_blends, seed):
        """Each blend: pick two different normal digits uniformly, then one test image of each."""
        rng = np.random.default_rng(seed)
        pools = {c: np.flatnonzero(test_digits == c) for c in normal_classes}
        pairs = np.empty((n_blends, 2), dtype=np.int64)
        for i in range(n_blends):
            c1, c2 = rng.choice(normal_classes, size=2, replace=False)
            pairs[i] = rng.choice(pools[c1]), rng.choice(pools[c2])
        return pairs

    def summary(self) -> str:
        counts = {TYPE_NAMES[t]: int((self.test_types == t).sum()) for t in TYPE_NAMES}
        return (f"MNISTMulti[{self.source}] normal={self.normal_classes} train={len(self.train_set)} "
                f"test={len(self.test_set)} {counts} min_max=({self.min_max[0]:.4f}, {self.min_max[1]:.4f})")


# ---------------------------------------------------------------------------------------------
# Experiment helpers
# ---------------------------------------------------------------------------------------------

def class_combinations(k: int, n: int, seed: int = 0):
    """`n` distinct random k-digit normal sets (sorted tuples), deterministic given the seed.

    If there are fewer than `n` possible sets (k = 9 has 10, k = 10 has 1), all of them are returned.
    """
    assert 1 <= k <= 10
    all_sets = list(itertools.combinations(range(10), k))
    if len(all_sets) <= n:
        return all_sets
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(all_sets), size=n, replace=False)
    return [all_sets[i] for i in sorted(chosen)]


def anomaly_rate_subsample(test_types, rate: float, n_draws: int = 10, seed: int = 0,
                           anomaly_types=(TYPE_OTHER_DIGIT,)):
    """Test-set index subsets with a realistic anomaly rate.

    Keeps every normal test sample and draws anomalies (only of `anomaly_types`) without replacement
    so that anomalies / total = `rate` (rounded to a whole number of samples). Repeated `n_draws`
    times with different random subsets, so metrics can be averaged over draws.

    Returns a list of `n_draws` sorted index arrays into the test set. Model scores do not depend on
    the test set, so a model is scored once on the full test set and metrics are computed on these
    subsets afterwards.
    """
    assert 0.0 < rate < 1.0
    test_types = np.asarray(test_types)
    normal_idx = np.flatnonzero(test_types == TYPE_NORMAL)
    pool = np.flatnonzero(np.isin(test_types, anomaly_types))
    n_anom = int(round(rate / (1.0 - rate) * len(normal_idx)))
    if n_anom < 1:
        raise ValueError(f"rate {rate} gives no anomalies with {len(normal_idx)} normal samples")
    if n_anom > len(pool):
        raise ValueError(f"rate {rate} needs {n_anom} anomalies but only {len(pool)} are available")
    rng = np.random.default_rng(seed)
    return [np.sort(np.concatenate([normal_idx, rng.choice(pool, size=n_anom, replace=False)]))
            for _ in range(n_draws)]
