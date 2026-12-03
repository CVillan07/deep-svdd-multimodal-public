"""Diagram of how Deep SVDD works (plain textbook style), for the slides and the report.

Input: normal training images (real MNIST 3s). Then the network phi. Then the feature space,
where training pulls every point toward one fixed center c, and a new input's squared distance
from c is its anomaly score. The feature-space points are illustrative, not real embeddings.

Two layouts:
    portrait  (default)     results/figures/deep_svdd_diagram.png            slide 4 of the deck
    landscape (--landscape) results/figures/deep_svdd_diagram_landscape.png  the report (left to right)

Example:
    .venv\\Scripts\\python.exe scripts\\plot_deep_svdd_diagram.py --landscape

Attribution: AI-assisted (Claude), reviewed by the student.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon
from torchvision.datasets import MNIST

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "deep_svdd_diagram.png"
OUT_LANDSCAPE = ROOT / "results" / "figures" / "deep_svdd_diagram_landscape.png"

plt.rcParams.update({"font.size": 13, "mathtext.fontset": "dejavuserif"})


class MyMNIST(MNIST):
    """Same as MNIST, but reads data/MyMNIST/raw (the folder the authors' loader downloads to)."""


def load_mnist():
    cls = MNIST if (ROOT / "data" / "MNIST" / "raw").exists() else MyMNIST
    return cls(root=str(ROOT / "data"), train=True, download=False)


def down_arrow(ax, x, y0, y1):
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))


def right_arrow(ax, y, x0, x1):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))


def draw_feature_space(ax, c, box, rng_seed=1):
    """Points pulled toward one center c inside the box (x0, y0, w, h); returns nothing."""
    x0, y0, w, h = box
    ax.add_patch(plt.Rectangle((x0, y0), w, h, fill=False, lw=0.8, color="0.5"))
    pts = c + np.random.default_rng(rng_seed).normal(0, 0.75, size=(60, 2))
    ax.add_patch(Circle(c, 2.0, fill=False, lw=1.3, color="black"))
    ax.scatter(pts[:, 0], pts[:, 1], s=18, color="tab:blue", alpha=0.8, linewidths=0, zorder=3)
    ax.plot(*c, marker="x", ms=13, mew=3, color="tab:red", zorder=5)
    ax.text(c[0] - 0.55, c[1] - 0.6, "$c$", fontsize=18, color="tab:red", zorder=6)


def portrait(threes) -> None:
    fig, ax = plt.subplots(figsize=(6, 9.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 16)
    ax.set_aspect("equal")
    ax.axis("off")

    # Input: normal training images.
    ax.text(5, 15.4, "Normal training images", ha="center", fontsize=14)
    for i, img in enumerate(threes):
        x0 = 1.0 + i * 2.1
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, extent=(x0, x0 + 1.8, 13.0, 14.8))
        ax.add_patch(plt.Rectangle((x0, 13.0), 1.8, 1.8, fill=False, lw=0.8, color="black"))
    down_arrow(ax, 5, 12.8, 11.9)

    # Network: an encoder drawn as a narrowing trapezoid.
    ax.add_patch(Polygon([(2.4, 11.7), (7.6, 11.7), (6.1, 9.6), (3.9, 9.6)], closed=True,
                         facecolor="0.92", edgecolor="black", lw=1.2))
    ax.text(5, 10.65, r"network $\phi(x;\,W)$", ha="center", va="center", fontsize=14)
    down_arrow(ax, 5, 9.4, 8.5)

    # Feature space: points pulled toward one fixed center c.
    ax.text(5, 8.05, "Feature space", ha="center", fontsize=14)
    c = np.array([4.4, 4.3])
    draw_feature_space(ax, c, (0.4, 0.4, 9.2, 7.3))
    for start in [(1.2, 7.0), (1.0, 1.4), (7.4, 1.1)]:
        end = c + (np.array(start) - c) * 0.5
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="->", lw=1.1, color="0.45", ls="--"))
    ax.text(1.6, 0.7, "training pulls points toward $c$", fontsize=11, color="0.3", va="bottom")

    # A new input far from c.
    t = np.array([8.4, 6.3])
    ax.plot([c[0], t[0]], [c[1], t[1]], color="black", lw=1.2, ls=":", zorder=4)
    ax.plot(*t, marker="o", ms=9, mfc="white", mec="black", mew=1.6, zorder=5)
    ax.text(t[0], t[1] + 0.45, "new input $x$", ha="center", fontsize=12)
    ax.text(5, -0.45, r"anomaly score $= \|\phi(x;\,W) - c\|^2$", ha="center", va="top", fontsize=14)

    ax.set_ylim(-1.3, 16)
    fig.subplots_adjust(0.02, 0.01, 0.98, 0.99)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"Wrote {OUT}")


def landscape(threes) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 24)
    ax.set_ylim(-1.0, 9.4)
    ax.set_aspect("equal")
    ax.axis("off")

    # Input: a 2 x 2 grid of normal training images.
    ax.text(3.0, 7.3, "Normal training\nimages", ha="center", va="bottom", fontsize=14)
    for i, img in enumerate(threes):
        x0, y0 = 1.0 + (i % 2) * 2.1, 4.4 - (i // 2) * 2.1
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, extent=(x0, x0 + 1.8, y0, y0 + 1.8))
        ax.add_patch(plt.Rectangle((x0, y0), 1.8, 1.8, fill=False, lw=0.8, color="black"))
    right_arrow(ax, 4.4, 5.2, 6.2)

    # Network: the trapezoid narrows from left to right.
    ax.add_patch(Polygon([(6.4, 6.8), (6.4, 2.0), (9.6, 3.3), (9.6, 5.5)], closed=True,
                         facecolor="0.92", edgecolor="black", lw=1.2))
    ax.text(8.0, 4.4, "network\n" + r"$\phi(x;\,W)$", ha="center", va="center", fontsize=14)
    right_arrow(ax, 4.4, 9.8, 10.8)

    # Feature space.
    ax.text(17.25, 8.75, "Feature space", ha="center", fontsize=14)
    c = np.array([16.3, 4.4])
    draw_feature_space(ax, c, (11.0, 0.2, 12.5, 8.3))
    for start in [(11.8, 7.9), (11.8, 1.2)]:
        end = c + (np.array(start) - c) * 0.5
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="->", lw=1.1, color="0.45", ls="--"))
    ax.text(12.3, 0.45, "training pulls points toward $c$", fontsize=11, color="0.3", va="bottom")

    # A new input far from c.
    t = np.array([21.3, 6.9])
    ax.plot([c[0], t[0]], [c[1], t[1]], color="black", lw=1.2, ls=":", zorder=4)
    ax.plot(*t, marker="o", ms=9, mfc="white", mec="black", mew=1.6, zorder=5)
    ax.text(t[0], t[1] + 0.45, "new input $x$", ha="center", fontsize=12)
    ax.text(17.25, -0.25, r"anomaly score $= \|\phi(x;\,W) - c\|^2$", ha="center", va="top", fontsize=14)

    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(OUT_LANDSCAPE, dpi=200, facecolor="white")
    print(f"Wrote {OUT_LANDSCAPE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--landscape", action="store_true", help="write the left-to-right version for the report")
    args = parser.parse_args()
    mnist = load_mnist()
    threes = mnist.data[mnist.targets == 3][:4].numpy() / 255.0
    (landscape if args.landscape else portrait)(threes)


if __name__ == "__main__":
    main()
