"""Illustrative map for the talk's opening (slides 2 and 4 of the story deck).

One person's week of location pings around three places (home, office, gym), drawn over the
street-map background in results/figures/map_background.png. Slide 4 highlights the main road
through the middle as the "highway" and marks the average of all pings, which lands on it.
Synthetic pings, for illustration only: not project data. Coordinates are background-image pixels.

Writes results/figures/story_map_routine.png and story_map_average.png (transparent background).
Example:
    .venv\\Scripts\\python.exe scripts\\plot_story_map.py

Attribution: AI-assisted (Claude), reviewed by the student.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

FIG = Path(__file__).resolve().parents[1] / "results" / "figures"
BACKGROUND = FIG / "map_background.png"

# Place: center (x, y) in pixels, number of pings, spread (sx, sy). The counts are chosen so the
# average of all pings lands on the highway at (190, 270).
PLACES = {
    "Home": ((72, 178), 30, (7, 9)),
    "Office": ((318, 145), 55, (12, 12)),
    "Gym": ((150, 378), 90, (16, 8)),
}
HIGHWAY = np.array([(62, 269), (120, 270), (215, 270), (260, 237), (305, 205), (362, 172)])
PING, ACCENT, ROAD = "tab:blue", "tab:red", "#f2b705"
HALO = [pe.withStroke(linewidth=4, foreground="white")]


def pings(rng):
    pts = []
    for (cx, cy), n, (sx, sy) in PLACES.values():
        p = rng.normal(0, 1, size=(n, 2)) * (sx, sy)
        pts.append(p - p.mean(axis=0) + (cx, cy))  # each cluster centered exactly on its place
    return np.vstack(pts)


def base(ax, img, pts):
    ax.imshow(img, zorder=0)
    ax.scatter(pts[:, 0], pts[:, 1], s=16, color=PING, alpha=0.6, linewidths=0, zorder=3)
    for name, ((cx, cy), _, (sx, sy)) in PLACES.items():
        ax.text(cx, cy - 2.4 * sy - 4, name, ha="center", va="bottom", fontsize=15, fontweight="bold",
                color="0.1", path_effects=HALO, zorder=4)
    ax.set_xlim(0, img.width)
    ax.set_ylim(img.height, 0)
    ax.axis("off")


def save(fig, name):
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(FIG / name, dpi=300, transparent=True)
    plt.close(fig)


def main() -> None:
    # The background is black lines on opaque white: turn white into transparency so the map
    # lines sit directly on the slide (alpha = darkness, color = near-black).
    rgb = np.asarray(Image.open(BACKGROUND).convert("RGB")).astype(np.float32)
    alpha = 255 - rgb.min(axis=2)
    lines = np.dstack([np.full(alpha.shape, 30.0)] * 3 + [alpha]).astype(np.uint8)
    img = Image.fromarray(lines, "RGBA")
    size = (img.width / 70, img.height / 70)
    pts = pings(np.random.default_rng(3))

    fig, ax = plt.subplots(figsize=size)
    base(ax, img, pts)
    save(fig, "story_map_routine.png")

    mean = pts.mean(axis=0)
    fig, ax = plt.subplots(figsize=size)
    ax.plot(HIGHWAY[:, 0], HIGHWAY[:, 1], color=ROAD, lw=9, alpha=0.55, solid_capstyle="round",
            solid_joinstyle="round", zorder=1)
    ax.text(95, 262, "highway", ha="center", va="bottom", fontsize=12, style="italic",
            fontweight="bold", color="#8a6500", path_effects=HALO, zorder=4)
    base(ax, img, pts)
    ax.scatter(*mean, marker="X", s=380, color=ACCENT, edgecolor="white", linewidth=2, zorder=5)
    ax.annotate("Average location:\nnever visited", mean, xytext=(150, 225), ha="center",
                fontsize=13, color=ACCENT, fontweight="bold", path_effects=HALO,
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=1.5), zorder=5)
    save(fig, "story_map_average.png")
    print(f"Wrote story_map_routine.png and story_map_average.png to {FIG} (average at {mean.round(1)})")


if __name__ == "__main__":
    main()
