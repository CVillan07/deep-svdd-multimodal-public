"""Figures for the slides and report from the k-sweep (results/sweep_runs.csv).

Writes PNGs to results/figures/:
    exhibit_a_auroc_vs_k.png       mean AUROC vs k, single vs multi, other digits and blends
    exhibit_b_precision.png        precision@k on blends at 1, 5, 10% anomaly rates, per k
    exhibit_c_controls.png         k = 3 controls: paired difference in blend AUROC vs single
    verdict_paired_diff.png        every paired difference multi - single on blends, per k,
                                   with the k = 5 prediction threshold (+5 points)

Plain matplotlib style (white background, boxed axes, default colors); captions belong in the
slide or report text. Run scripts/aggregate_sweep.py first. Example:
    .venv\\Scripts\\python.exe scripts\\plot_sweep.py

Attribution: AI-assisted (Claude), reviewed by the student.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"

SINGLE, MULTI, GREY = "tab:blue", "tab:orange", "tab:gray"
KS = [1, 2, 3, 5]

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def paired(df: pd.DataFrame, method: str, col: str) -> pd.DataFrame:
    """method − single on the same k, digit set and seed, in percentage points."""
    keys = ["k", "digits", "seed"]
    a = df[df.method == method][keys + [col]]
    b = df[df.method == "single"][keys + [col]]
    m = a.merge(b, on=keys, suffixes=("", "_single"))
    m["diff"] = 100 * (m[col] - m[col + "_single"])
    return m


def exhibit_a(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col, title, ks in [(axes[0], "auroc_other_digit", "Other digits", KS),
                               (axes[1], "auroc_blend", "Blends", [2, 3, 5])]:
        for method, color, label, dx in [("single", SINGLE, "Single center", -0.04),
                                         ("multi", MULTI, "Multi-center (K = k)", 0.04)]:
            g = df[df.method == method].groupby("k")[col].agg(["mean", "std"]).dropna() * 100
            if method == "multi" and col == "auroc_other_digit":
                # At k = 1 multi uses K = 1 and is identical to single by construction.
                g.loc[1] = df[(df.method == "single") & (df.k == 1)][col].agg(["mean", "std"]) * 100
                g = g.sort_index()
            ax.errorbar(g.index + dx, g["mean"], yerr=g["std"], color=color, marker="o",
                        capsize=4, label=label)
        ax.set_title(title)
        ax.set_xticks(ks)
        ax.set_xlabel("k (number of normal digits)")
        ax.set_ylabel("AUROC (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "exhibit_a_auroc_vs_k.png", dpi=150)
    plt.close(fig)


def exhibit_b(df: pd.DataFrame) -> None:
    rates = [0.01, 0.05, 0.1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    x = np.arange(len(rates))
    for ax, k in zip(axes, [2, 3, 5]):
        for i, (method, color, label) in enumerate([("single", SINGLE, "Single center"),
                                                    ("multi", MULTI, "Multi-center")]):
            sub = df[(df.method == method) & (df.k == k)]
            means = [100 * sub[f"p_at_k_blend_r{r}_mean"].mean() for r in rates]
            ax.bar(x + (i - 0.5) * 0.38, means, width=0.38, color=color, label=label)
        ax.set_xticks(x, [f"{int(r * 100)}%" for r in rates])
        ax.set_title(f"k = {k}")
        ax.set_xlabel("Anomaly rate")
        ax.set_ylabel("Precision@n on blends (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "exhibit_b_precision.png", dpi=150)
    plt.close(fig)


def exhibit_c(df: pd.DataFrame) -> None:
    variants = [("single-random", "Single, random init"), ("multi-random", "Multi, random init"),
                ("K2", "K = 2"), ("multi", "K = 3 (true k)"),
                ("multi-sil", "K by silhouette"), ("K5", "K = 5")]
    k3 = df[df.k == 3]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for yi, (m, label) in enumerate(variants):
        d = paired(k3, m, "auroc_blend")["diff"]
        color = GREY if "random" in m else MULTI
        ax.errorbar(d.mean(), yi, xerr=d.std(), fmt="o", color=color, capsize=4)
        ax.annotate(f"{d.mean():+.1f} ({(d > 0.1).sum()}/{len(d)})", (d.mean(), yi),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=11)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(range(len(variants)), [v[1] for v in variants])
    ax.set_ylim(-0.6, len(variants) - 0.3)
    ax.set_xlabel("Δ AUROC on blends vs single center (points)")
    ax.set_title("k = 3 controls (mean ± std, wins in parentheses)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "exhibit_c_controls.png", dpi=150)
    plt.close(fig)


def verdict(df: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, k in enumerate([2, 3, 5]):
        p = paired(df[df.k == k], "multi", "auroc_blend")["diff"].to_numpy()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(p)), p, s=25, color=MULTI, alpha=0.7)
        ax.errorbar(i + 0.25, p.mean(), yerr=p.std(), fmt="s", color="black", capsize=4)
        ax.annotate(f"{p.mean():+.1f}\n{(p > 0.1).sum()}/{len(p)} wins", (i + 0.25, p.mean()),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=11,
                    bbox=dict(fc="white", ec="none", pad=1))
    ax.axhline(0, color="black", lw=1)
    ax.plot([1.7, 2.45], [5, 5], color="tab:red", ls="--", lw=1.2, label="Prediction at k = 5 (≥ +5)")
    ax.set_xticks([0, 1, 2], ["k = 2", "k = 3", "k = 5"])
    ax.set_xlim(-0.5, 2.8)
    ax.set_ylabel("Δ AUROC on blends,\nmulti − single (points)")
    ax.set_title("Paired difference per digit set and seed")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "verdict_paired_diff.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "results" / "sweep_runs.csv")
    exhibit_a(df)
    exhibit_b(df)
    exhibit_c(df)
    verdict(df)
    print(f"Wrote 4 figures to {OUT}")


if __name__ == "__main__":
    main()
