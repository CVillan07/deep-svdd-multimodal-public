"""Diagram of multi-center Deep SVDD (plain textbook style), for the slides and the report.

Mirrors scripts/plot_deep_svdd_diagram.py so the two can be compared: same layout, but the
normal data has three kinds (real MNIST 0s, 2s and 7s), k-means on the starting features gives one
fixed center per kind, training pulls each point toward its NEAREST center, and the anomaly score is
the squared distance to the nearest center. A blend between kinds is far from every center.
The feature-space points are illustrative, not real embeddings.

Two layouts:
    portrait  (default)     results/figures/multi_center_diagram.png            slide 10 of the deck
    landscape (--landscape) results/figures/multi_center_diagram_landscape.png  the report (left to right)

Example:
    .venv\\Scripts\\python.exe scripts\\plot_multi_center_diagram.py --landscape

Attribution: AI-assisted (Claude), reviewed by the student.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

from plot_deep_svdd_diagram import down_arrow, load_mnist, right_arrow

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "multi_center_diagram.png"
OUT_LANDSCAPE = ROOT / "results" / "figures" / "multi_center_diagram_landscape.png"
DIGITS = (0, 2, 7)

plt.rcParams.update({"font.size": 13, "mathtext.fontset": "dejavuserif"})


def draw_centers(ax, centers, blend):
    """One fixed center per kind with its points, and a blend joined to its nearest center."""
    rng = np.random.default_rng(2)
    for j, c in enumerate(centers):
        pts = c + rng.normal(0, 0.42, size=(22, 2))
        ax.add_patch(Circle(c, 1.15, fill=False, lw=1.3, color="black"))
        ax.scatter(pts[:, 0], pts[:, 1], s=16, color="tab:blue", alpha=0.8, linewidths=0, zorder=3)
        ax.plot(*c, marker="x", ms=11, mew=2.6, color="tab:red", zorder=5)
        ax.text(c[0] + 0.25, c[1] + 0.25, f"$c_{j + 1}$", fontsize=16, color="tab:red", zorder=6)
    near = centers[np.argmin(((centers - blend) ** 2).sum(axis=1))]
    ax.plot([near[0], blend[0]], [near[1], blend[1]], color="black", lw=1.2, ls=":", zorder=4)
    ax.plot(*blend, marker="o", ms=9, mfc="white", mec="black", mew=1.6, zorder=5)
    ax.text(blend[0], blend[1] + 0.45, "a blend", ha="center", fontsize=12)


def portrait(imgs) -> None:
    fig, ax = plt.subplots(figsize=(6, 9.5))
    ax.set_xlim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")

    # Input: normal training images of three kinds.
    ax.text(5, 15.4, "Normal training images: three kinds", ha="center", fontsize=14)
    for i, img in enumerate(imgs):
        x0 = 0.55 + i * 1.5
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, extent=(x0, x0 + 1.3, 13.3, 14.6))
        ax.add_patch(plt.Rectangle((x0, 13.3), 1.3, 1.3, fill=False, lw=0.8, color="black"))
    down_arrow(ax, 5, 12.8, 11.9)

    # Network: unchanged from the original.
    ax.add_patch(Polygon([(2.4, 11.7), (7.6, 11.7), (6.1, 9.6), (3.9, 9.6)], closed=True,
                         facecolor="0.92", edgecolor="black", lw=1.2))
    ax.text(5, 10.65, r"network $\phi(x;\,W)$", ha="center", va="center", fontsize=14)
    down_arrow(ax, 5, 9.4, 8.5)

    # Feature space: one fixed center per kind, from k-means on the starting features.
    ax.text(5, 8.05, "Feature space", ha="center", fontsize=14)
    ax.add_patch(plt.Rectangle((0.4, 0.4), 9.2, 7.3, fill=False, lw=0.8, color="0.5"))
    draw_centers(ax, np.array([[2.4, 5.5], [7.4, 5.3], [4.9, 2.7]]), np.array([4.9, 4.75]))
    ax.text(5, 7.25, "k-means gives one fixed center per kind", ha="center", fontsize=11, color="0.3")
    ax.text(5, 0.6, "each point is pulled to its nearest center", ha="center", va="bottom", fontsize=11,
            color="0.3")
    ax.text(5, -0.45, r"anomaly score $= \min_j\, \|\phi(x;\,W) - c_j\|^2$", ha="center", va="top",
            fontsize=14)

    ax.set_ylim(-1.3, 16)
    fig.subplots_adjust(0.02, 0.01, 0.98, 0.99)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"Wrote {OUT}")


def landscape(imgs) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 24)
    ax.set_ylim(-1.0, 9.4)
    ax.set_aspect("equal")
    ax.axis("off")

    # Input: one row per kind (0s, 2s, 7s), two images each.
    ax.text(3.0, 7.3, "Normal training\nimages: three kinds", ha="center", va="bottom", fontsize=14)
    for i, img in enumerate(imgs):
        x0, y0 = 1.5 + (i % 2) * 1.6, 5.4 - (i // 2) * 1.6
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, extent=(x0, x0 + 1.4, y0, y0 + 1.4))
        ax.add_patch(plt.Rectangle((x0, y0), 1.4, 1.4, fill=False, lw=0.8, color="black"))
    right_arrow(ax, 4.4, 5.2, 6.2)

    # Network: unchanged from the original.
    ax.add_patch(Polygon([(6.4, 6.8), (6.4, 2.0), (9.6, 3.3), (9.6, 5.5)], closed=True,
                         facecolor="0.92", edgecolor="black", lw=1.2))
    ax.text(8.0, 4.4, "network\n" + r"$\phi(x;\,W)$", ha="center", va="center", fontsize=14)
    right_arrow(ax, 4.4, 9.8, 10.8)

    # Feature space.
    ax.text(17.25, 8.75, "Feature space", ha="center", fontsize=14)
    ax.add_patch(plt.Rectangle((11.0, 0.2), 12.5, 8.3, fill=False, lw=0.8, color="0.5"))
    draw_centers(ax, np.array([[14.0, 5.6], [20.5, 5.6], [17.25, 2.5]]), np.array([17.25, 5.0]))
    ax.text(17.25, 7.75, "k-means gives one fixed center per kind", ha="center", fontsize=11, color="0.3")
    ax.text(17.25, 0.4, "each point is pulled to its nearest center", ha="center", va="bottom", fontsize=11,
            color="0.3")
    ax.text(17.25, -0.25, r"anomaly score $= \min_j\, \|\phi(x;\,W) - c_j\|^2$", ha="center", va="top",
            fontsize=14)

    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(OUT_LANDSCAPE, dpi=200, facecolor="white")
    print(f"Wrote {OUT_LANDSCAPE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--landscape", action="store_true", help="write the left-to-right version for the report")
    args = parser.parse_args()
    mnist = load_mnist()
    imgs = [mnist.data[mnist.targets == d][i].numpy() / 255.0 for d in DIGITS for i in range(2)]
    (landscape if args.landscape else portrait)(imgs)


if __name__ == "__main__":
    main()
