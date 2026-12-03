"""Result tables as PNG images in standard LaTeX (booktabs) style, for the slides.

Computer Modern font, no vertical lines, top/mid/bottom rules, grouped column headings with
\\cmidrule-style underlines. In the comparison tables the best value is set in bold, as is usual in
papers; the reproduction table has no bolding.

Reads results/reproduction_mnist.csv and results/sweep_runs.csv and writes PNGs to
results/figures/tables/:
    table_reproduction.png   ours vs the paper per digit (no bolding)
    table_auroc_by_k.png     mean AUROC single vs multi per k (better method bold per pair)
    table_paired.png         paired difference multi - single per k (largest gain bold per column)
    table_precision.png      precision@n on blends at 1/5/10% rates (better method bold per pair)
    table_controls.png       k = 3 controls vs single center (best value bold per column)

Example:
    .venv\\Scripts\\python.exe scripts\\make_tables.py

Attribution: AI-assisted (Claude), reviewed by the student.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "tables"

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.unicode_minus": False, "axes.formatter.use_mathtext": True})
ROW_H, FONT = 0.34, 13


def num(v, sign=False, std=None, bold=False):
    """A number in math mode: real minus sign, optional +, optional \\pm std, optional bold."""
    s = f"{v:+.1f}" if sign else f"{v:.1f}"
    if std is not None:
        s += rf" \pm {std:.1f}"
    return rf"$\mathbf{{{s}}}$" if bold else f"${s}$"


def booktabs(name, widths, header, rows, groups=None, align=None, body_h=None):
    """Draw a booktabs table. widths: column widths (inches); groups: [(label, first_col, n_cols)];
    body_h: height of each body row (inches), larger for cells with line breaks."""
    n_head = 2 if groups else 1
    rh = body_h or ROW_H
    W, H = sum(widths) + 0.2, ROW_H * n_head + rh * len(rows) + 0.35
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    x0 = [0.1 + sum(widths[:i]) for i in range(len(widths))]
    cx = [x + w / 2 for x, w in zip(x0, widths)]
    align = align or ["c"] * len(widths)

    def put(text, col, y):
        x = {"l": x0[col] + 0.08, "c": cx[col], "r": x0[col] + widths[col] - 0.08}[align[col]]
        family = "cmr10"
        if text.startswith(r"$\mathbf{") and text.endswith("}$"):
            # Bold cells are drawn as text in Computer Modern bold (cmb10), LaTeX's \textbf face,
            # with only \pm left as math.
            text, family = text[len(r"$\mathbf{"):-2].replace(r" \pm ", r" $\pm$ "), "cmb10"
        elif text.startswith("$") and text.endswith("$") and all(ch in "0123456789./+" for ch in text[1:-1]):
            text = text[1:-1]  # plain numbers as cmr10 text, matching the bold cells' text rendering
        ax.text(x, y, text, ha={"l": "left", "c": "center", "r": "right"}[align[col]], va="center",
                fontsize=FONT, family=family)

    def rule(y, lw, xa=0.1, xb=W - 0.1):
        ax.plot([xa, xb], [y, y], color="black", lw=lw, solid_capstyle="butt")

    y = H - 0.15
    rule(y, 1.1)  # \toprule
    y -= ROW_H / 2 + 0.02
    if groups:
        for label, first, n in groups:
            xa, xb = x0[first], x0[first + n - 1] + widths[first + n - 1]
            ax.text((xa + xb) / 2, y, label, ha="center", va="center", fontsize=FONT)
            rule(y - ROW_H / 2 + 0.03, 0.6, xa + 0.06, xb - 0.06)  # \cmidrule
        y -= ROW_H
    for c, h in enumerate(header):
        put(h, c, y)
    y -= ROW_H / 2 + 0.02
    rule(y, 0.7)  # \midrule
    y -= rh / 2 + 0.03
    for row in rows:
        for c, cell in enumerate(row):
            put(cell, c, y)
        y -= rh
    rule(y + rh / 2 - 0.02, 1.1)  # \bottomrule
    fig.savefig(OUT / name, dpi=250, facecolor="white")
    plt.close(fig)


def paired(df, method, col):
    keys = ["k", "digits", "seed"]
    m = df[df.method == method][keys + [col]].merge(df[df.method == "single"][keys + [col]], on=keys,
                                                    suffixes=("", "_s"))
    return 100 * (m[col] - m[col + "_s"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Reproduction vs the paper (no bolding).
    rep = pd.read_csv(ROOT / "results" / "reproduction_mnist.csv")
    rows = [[f"${int(r.normal_class)}$", num(r.auroc_mean, std=r.auroc_std), num(r.paper_mean, std=r.paper_std),
             num(r.diff_vs_paper, sign=True)] for _, r in rep.iterrows()]
    rows.append(["Mean", num(rep.auroc_mean.mean()), num(rep.paper_mean.mean()),
                 num(rep.auroc_mean.mean() - rep.paper_mean.mean(), sign=True)])
    booktabs("table_reproduction.png", [0.9, 1.6, 1.6, 1.3], ["Digit", "Ours", "Paper", "Difference"], rows,
             groups=[("AUROC (%)", 1, 2)])

    df = pd.read_csv(ROOT / "results" / "sweep_runs.csv")
    main_runs = df[df.method.isin(["single", "multi"])]

    # 2. Mean AUROC per k.
    rows = []
    for k in [1, 2, 3, 5]:
        row = [f"${k}$"]
        for col in ["auroc_other_digit", "auroc_blend"]:
            s = main_runs[(main_runs.k == k) & (main_runs.method == "single")][col] * 100
            m = main_runs[(main_runs.k == k) & (main_runs.method == "multi")][col] * 100
            if s.isna().all():
                row += ["$-$", "$-$"]
            elif m.empty:  # k = 1: multi uses K = 1, identical to single
                row += [num(s.mean(), std=s.std()), "same ($K=1$)"]
            else:
                better = m.mean() > s.mean()
                row += [num(s.mean(), std=s.std(), bold=not better), num(m.mean(), std=m.std(), bold=better)]
        rows.append(row)
    booktabs("table_auroc_by_k.png", [0.6, 1.6, 1.6, 1.6, 1.6],
             ["$k$", "Single", "Multi", "Single", "Multi"], rows,
             groups=[("Other digits", 1, 2), ("Blends", 3, 2)])

    # 3. Paired difference multi - single.
    stats = []
    for k in [2, 3, 5]:
        sub = main_runs[main_runs.k == k]
        b, o = paired(sub, "multi", "auroc_blend"), paired(sub, "multi", "auroc_other_digit")
        stats.append((k, b, o))
    best_b = max(range(3), key=lambda i: stats[i][1].mean())
    best_o = max(range(3), key=lambda i: stats[i][2].mean())
    rows = []
    for i, (k, b, o) in enumerate(stats):
        wb, wo = f"{(b > 0.1).sum()}/{len(b)}", f"{(o > 0.1).sum()}/{len(o)}"
        rows.append([f"${k}$", num(b.mean(), sign=True, std=b.std(), bold=i == best_b),
                     rf"$\mathbf{{{wb}}}$" if i == best_b else f"${wb}$",
                     num(o.mean(), sign=True, std=o.std(), bold=i == best_o),
                     rf"$\mathbf{{{wo}}}$" if i == best_o else f"${wo}$"])
    booktabs("table_paired.png", [0.6, 1.7, 1.2, 1.7, 1.2],
             ["$k$", r"$\Delta$ AUROC", "Wins", r"$\Delta$ AUROC", "Wins"], rows,
             groups=[("Blends", 1, 2), ("Other digits", 3, 2)])

    # 3b. Blends only: exactly the numbers on the run-by-run plot (results/figures/verdict_paired_diff.png).
    rows = []
    for i, (k, b, _) in enumerate(stats):
        wb = f"{(b > 0.1).sum()}/{len(b)}"
        rows.append([f"${k}$", num(b.mean(), sign=True, std=b.std(), bold=i == best_b),
                     rf"$\mathbf{{{wb}}}$" if i == best_b else f"${wb}$"])
    booktabs("table_paired_blends.png", [0.6, 2.2, 1.6],
             ["$k$", r"$\Delta$ AUROC on blends", "Multi wins"], rows)

    # 4. Precision@n on blends.
    rows = []
    for k in [2, 3, 5]:
        row = [f"${k}$"]
        for r in [0.01, 0.05, 0.1]:
            col = f"p_at_k_blend_r{r}_mean"
            s = 100 * main_runs[(main_runs.k == k) & (main_runs.method == "single")][col].mean()
            m = 100 * main_runs[(main_runs.k == k) & (main_runs.method == "multi")][col].mean()
            row += [num(s, bold=s > m), num(m, bold=m > s)]
        rows.append(row)
    booktabs("table_precision.png", [0.6] + [0.95] * 6,
             ["$k$", "Single", "Multi", "Single", "Multi", "Single", "Multi"], rows,
             groups=[("1% rate", 1, 2), ("5% rate", 3, 2), ("10% rate", 5, 2)])

    # 5. k = 3 controls.
    k3 = df[df.k == 3]
    variants = [("K5", "$K=5$ (too many)"), ("multi-sil", "$K$ by silhouette"), ("multi", "$K=3$ (true $k$)"),
                ("K2", "$K=2$ (too few)"), ("multi-random", "Multi, random init"),
                ("single-random", "Single, random init")]
    vals = []
    for m, label in variants:
        b, o = paired(k3, m, "auroc_blend"), paired(k3, m, "auroc_other_digit")
        vals.append((label, b.mean(), (b > 0.1).sum(), len(b), o.mean(), k3[k3.method == m].purity_init.mean()))
    best = [max(range(len(vals)), key=lambda i: key(vals[i])) for key in
            (lambda v: v[1], lambda v: v[2] / v[3], lambda v: v[4], lambda v: v[5])]
    rows = []
    for i, (label, b, w, n, o, pur) in enumerate(vals):
        wins = f"{w}/{n}"
        rows.append([label, num(b, sign=True, bold=i == best[0]),
                     rf"$\mathbf{{{wins}}}$" if i == best[1] else f"${wins}$",
                     num(o, sign=True, bold=i == best[2]),
                     rf"$\mathbf{{{pur:.2f}}}$" if i == best[3] else f"${pur:.2f}$"])
    booktabs("table_controls.png", [2.2, 1.4, 1.0, 1.4, 1.0],
             ["Variant ($k=3$)", r"$\Delta$ blends", "Wins", r"$\Delta$ other", "Purity"], rows,
             align=["l", "c", "c", "c", "c"])

    # 6. The experiment design (for the dedicated experiment slide).
    design = [
        ["Normal data", "$k$ MNIST digits, $k \\in \\{1, 2, 3, 5\\}$"],
        ["Repeats", "5 random digit sets per $k$, 5 seeds each"],
        ["Compared", "single center vs one center per kind ($K = k$)"],
        ["Held fixed", "same data, same pretrained network, same test set"],
        ["Anomalies", "other digits, and 1,000 blends of two normal digits"],
        ["Measured", "AUROC; % of top alerts that are real (1, 5, 10% rates)"],
        ["Test", "paired difference, multi $-$ single, per digit set and seed"],
        ["Runs", "200 main runs, plus 75 control runs"],
    ]
    booktabs("table_design.png", [1.6, 5.4], ["What", "How"], design, align=["l", "l"])

    # 7. The verdict: each prediction against its result (wording reviewed by the student).
    verdict = [
        ["One kind of normal:\nextra centers don't help", "forced extra centers: $-5.8$,\nwon 1 of 25", "Holds"],
        ["Several kinds: one center\nper kind wins on blends", "$k=2$: $+8.3$ (22/25), $k=3$: $+6.5$ (21/25),\n$k=5$: $-1.2$ (12/25)",
         "Holds at $k = 2, 3$,\nnot at $k = 5$"],
        ["More kinds: the win grows", "${+}8.3 \\rightarrow {+}6.5 \\rightarrow {-}1.2$", "Does not hold"],
        ["$k = 5$: at least $+5$,\n$\\geq 20$ of 25 wins", "$-1.2$, 12 of 25", "Does not hold"],
    ]  # the other-digits prediction is left for questions (not set up earlier in the talk)
    booktabs("table_verdict.png", [2.9, 3.6, 2.0], ["Prediction", "Result (multi $-$ single)", "Verdict"],
             verdict, align=["l", "l", "l"], body_h=0.62)

    # 8. Supporting evidence for slide 16, computed from the runs: the k = 1 control and purity at K = k.
    k1 = paired(df[df.k == 1], "multi-sil", "auroc_other_digit")
    pur = {k: df[(df.k == k) & (df.method == "multi")].purity_init.mean() for k in [2, 3, 5]}
    support = [
        ["Extra centers on one kind\nof normal ($k=1$)",
         f"${k1.mean():+.1f}$ AUROC on other digits,\nworse in {(k1 < -0.1).sum()} of {len(k1)} runs".replace("+-", "-")],
        ["Cluster purity at $K=k$\n(how well centers match digits)",
         f"$k=2$: {pur[2]:.2f}, $k=3$: {pur[3]:.2f}, $k=5$: {pur[5]:.2f}"],
    ]
    booktabs("table_supporting.png", [3.4, 3.9], ["Evidence", "Result"], support, align=["l", "l"], body_h=0.62)
    print(f"Wrote 8 tables to {OUT}")


if __name__ == "__main__":
    main()
