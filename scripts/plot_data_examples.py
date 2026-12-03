"""Picture of the data for one k = 2 digit set: normal training images and the blend anomalies.

Uses the same MNISTMulti dataset and blend seed as scripts/run_sweep.py, so the blends shown are
ones the models were tested on. Images are shown as raw pixels in [0, 1] (before the authors'
contrast normalization) so they are easy to read; black ink on white.

Writes results/figures/data_examples.png. Example:
    .venv\\Scripts\\python.exe scripts\\plot_data_examples.py --digits 2 7

Attribution: AI-assisted (Claude), reviewed by the student.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import MNIST

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.mnist_multi import MNISTMulti  # noqa: E402

N_COLS = 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--digits", type=int, nargs=2, default=[2, 7], help="the two normal digits")
    parser.add_argument("--seed", type=int, default=0, help="which training examples to show")
    args = parser.parse_args()
    a, b = sorted(args.digits)

    data_root = str(ROOT / "data")
    ds = MNISTMulti(data_root, (a, b), n_blends=1000, blend_alpha=0.5, blend_seed=0)  # as in run_sweep.py
    train_raw = MNIST(root=data_root, train=True, download=False)
    test_raw = MNIST(root=data_root, train=False, download=False)
    train_img = train_raw.data.numpy() / 255.0
    test_img = test_raw.data.numpy() / 255.0
    train_lab = train_raw.targets.numpy()

    rng = np.random.default_rng(args.seed)
    rows = []
    for d in (a, b):
        idx = rng.choice(np.flatnonzero(train_lab == d), N_COLS, replace=False)
        rows.append((f"Normal (training): digit {d}", [train_img[i] for i in idx]))
    pairs = ds.blend_pairs[:N_COLS]
    rows.append(("Blend anomalies (test)", [0.5 * test_img[i] + 0.5 * test_img[j] for i, j in pairs]))

    fig, axes = plt.subplots(len(rows), N_COLS, figsize=(N_COLS * 1.1, len(rows) * 1.35))
    for r, (label, imgs) in enumerate(rows):
        for c, img in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_title(label, loc="left", fontsize=12, pad=4)
    fig.tight_layout(h_pad=1.2)
    out = ROOT / "results" / "figures" / "data_examples.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
