"""Tables styled like the Google Slides template: the verdict (slide 17) and the supporting evidence
for "why it fades" (slide 16).

The template uses Chakra Petch for titles, Fira Code for body text, black outlines and black
"highlighter" boxes with white text for key words. Here: a black header row in Chakra Petch
SemiBold, a thin black grid, Fira Code body text, and (in the verdict table) each verdict set as a
black highlight label. Fonts live in fonts/ (Google Fonts, SIL Open Font License); if missing, the
closest Windows fonts are used.

Writes results/figures/tables/verdict_slide_table.png and supporting_slide_table.png. Example:
    .venv\\Scripts\\python.exe scripts\\plot_verdict_slide_table.py

Attribution: AI-assisted (Claude), reviewed by the student.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "tables"
for ttf in (ROOT / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(ttf))
_names = {f.name for f in font_manager.fontManager.ttflist}
HEAD_FONT = "Chakra Petch" if "Chakra Petch" in _names else "Bahnschrift"
BODY_FONT = "Fira Code" if "Fira Code" in _names else "Consolas"
PAD, LW, HEAD_H = 0.15, 1.6, 0.55


def draw(name, header, rows, widths, row_h, highlight_last=False):
    """A template-style table. rows: tuples of cell strings ('\\n' for line breaks)."""
    W, H = sum(widths), HEAD_H + sum(row_h)
    fig = plt.figure(figsize=(W + 2 * PAD, H + 2 * PAD))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-PAD, W + PAD)
    ax.set_ylim(-PAD, H + PAD)
    ax.axis("off")
    xs = [sum(widths[:i]) for i in range(len(widths) + 1)]

    ax.add_patch(plt.Rectangle((0, H - HEAD_H), W, HEAD_H, facecolor="black", edgecolor="black", lw=LW))
    for c, h in enumerate(header):
        ax.text(xs[c] + 0.15, H - HEAD_H / 2, h, ha="left", va="center", color="white",
                fontsize=17, family=HEAD_FONT, weight="semibold")
    y = H - HEAD_H
    for row, rh in zip(rows, row_h):
        y -= rh
        ax.plot([0, W], [y, y], color="black", lw=LW)
        for c, cell in enumerate(row):
            hl = highlight_last and c == len(row) - 1
            ax.text(xs[c] + 0.15, y + rh / 2, cell, ha="left", va="center", fontsize=13, family=BODY_FONT,
                    linespacing=1.35, color="white" if hl else "black",
                    bbox=dict(boxstyle="square,pad=0.25", facecolor="black", edgecolor="black") if hl else None)
    ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, edgecolor="black", lw=LW * 1.4))
    for x in xs[1:-1]:
        ax.plot([x, x], [0, H], color="black", lw=LW)
    fig.savefig(OUT / name, dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT / name}")


def paired(df, method, col):
    keys = ["k", "digits", "seed"]
    m = df[df.method == method][keys + [col]].merge(df[df.method == "single"][keys + [col]], on=keys,
                                                    suffixes=("", "_s"))
    return 100 * (m[col] - m[col + "_s"])


def main() -> None:
    # Slide 17: the verdict (the other-digits prediction is left for questions).
    draw("verdict_slide_table.png", ["Prediction", "Result (multi – single)", "Verdict"], [
        ("One kind of normal:\nextra centers don't help", "forced extra centers:\n−5.8, won 1 of 25", "Holds"),
        ("Several kinds: one center\nper kind wins on blends",
         "k=2: +8.3 (22/25)\nk=3: +6.5 (21/25)\nk=5: −1.2 (12/25)", "Holds at k = 2, 3\nnot at k = 5"),
        ("More kinds:\nthe win grows", "+8.3 → +6.5 → −1.2", "Does not hold"),
        ("k = 5: at least +5,\n≥ 20 of 25 wins", "−1.2, 12 of 25", "Does not hold"),
    ], [3.3, 3.3, 2.6], [0.8, 1.15, 0.8, 0.8], highlight_last=True)

    # Slide 16: evidence behind "why it fades" that is not in the k = 3 controls plot.
    df = pd.read_csv(ROOT / "results" / "sweep_runs.csv")
    k1 = paired(df[df.k == 1], "multi-sil", "auroc_other_digit")
    pur = {k: df[(df.k == k) & (df.method == "multi")].purity_init.mean() for k in [2, 3, 5]}
    draw("supporting_slide_table.png", ["Evidence", "Result"], [
        ("Extra centers on one kind\nof normal (k = 1)",
         f"{k1.mean():.1f} AUROC on other digits,\nworse in {(k1 < -0.1).sum()} of {len(k1)} runs".replace("-", "−")),
        ("Cluster purity at K = k\n(how well centers match digits)",
         f"k=2: {pur[2]:.2f}  k=3: {pur[3]:.2f}  k=5: {pur[5]:.2f}"),
    ], [3.9, 4.3], [0.85, 0.85])


if __name__ == "__main__":
    main()
