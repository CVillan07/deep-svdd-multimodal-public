"""Summarize the k-sweep (scripts/run_sweep.py) into tables.

Reads log/sweep/<full|smoke>/k*/d*/seed_*/<method>/results.json and writes:
    results/sweep_runs.csv      one row per run: every scalar metric, K, digits, seed, timings
    results/sweep_summary.md    per k and method: mean ± std over all digit sets and seeds, and the
                                PAIRED difference of each method minus `single` on the same digit
                                set and seed (with wins / losses / ties)
With --quick the files are results/smoke_sweep_* (not committed).

The std mixes two sources of variation: different digit sets and different seeds. The per-run CSV
keeps both apart for finer analysis.

Example:
    .venv\\Scripts\\python.exe scripts\\aggregate_sweep.py

Attribution: AI-assisted (Claude), reviewed by the student.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# (column, label, scale) shown in the summary; scale 100 turns 0-1 into percentage points.
SHOWN = [("auroc_other_digit", "AUROC other digits", 100), ("auroc_blend", "AUROC blends", 100),
         ("p_at_k_other_digit_r0.05_mean", "P@k other digits, 5% rate", 100),
         ("p_at_k_blend_r0.05_mean", "P@k blends, 5% rate", 100),
         ("purity_init", "Cluster purity (init)", 1), ("erank_final", "Effective rank (final)", 1)]
SKIP = {"test_scores", "centers", "silhouette_curve", "hyperparameters", "cluster_sizes_init", "cluster_sizes_final"}


def load_runs(base: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(base.glob("k*/d*/seed_*/*/results.json")):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        row = {k: v for k, v in r.items() if k not in SKIP}
        row["digits"] = "".join(str(d) for d in r["digits"])
        row["hyperparameters"] = json.dumps(r["hyperparameters"], sort_keys=True)
        rows.append(row)
    return pd.DataFrame(rows)


def planned_sets(k: int, n: int = 5, seed: int = 0):
    """The digit sets run_sweep plans for k (same rule as data.mnist_multi.class_combinations)."""
    all_sets = list(itertools.combinations(range(10), k))
    if len(all_sets) <= n:
        return all_sets
    chosen = np.random.default_rng(seed).choice(len(all_sets), size=n, replace=False)
    return [all_sets[i] for i in sorted(chosen)]


def fmt(mean, std, scale):
    if np.isnan(mean):
        return "–"
    return f"{scale * mean:.1f} ± {scale * std:.1f}" if scale == 100 else f"{mean:.2f} ± {std:.2f}"


# The main sweep and the controls planned before the results (README, HYPOTHESIS.md).
PREREGISTERED_METHODS = {"single", "multi", "multi-sil", "single-random", "multi-random", "K2", "K5"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="summarize log/sweep/smoke/")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)),
                        help="seeds to include (default 0-4: the pre-registered analysis)")
    parser.add_argument("--tag", default="",
                        help="write sweep_<tag>_runs.csv / _summary.md instead (use for exploratory seed sets)")
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "fashion", "cifar10"],
                        help="reads log/sweep_<dataset>/ and writes sweep_<dataset>[_<tag>]_* (mnist: log/sweep/, sweep_*)")
    args = parser.parse_args()

    sweep_name = "sweep" if args.dataset == "mnist" else f"sweep_{args.dataset}"
    base = ROOT / "log" / sweep_name / ("smoke" if args.quick else "full")
    df = load_runs(base)
    if df.empty:
        print(f"No results under {base}")
        return
    # Seeds beyond 0-4 were added after the pre-registered analysis; they never enter the default
    # outputs (sweep_runs.csv / sweep_summary.md), which the figures and tables are built from.
    df = df[df["seed"].isin(args.seeds)]
    if args.dataset != "mnist":
        # Keep only the planned digit sets: log/sweep_cifar10 also holds the one-off timing run
        # (digits 4, 5, 8), which is not part of the grid.
        planned = {(k, "".join(map(str, c))) for k in df["k"].unique() for c in planned_sets(int(k))}
        df = df[[(k, d) in planned for k, d in zip(df["k"], df["digits"])]]
    if not args.tag and args.dataset == "mnist":
        if sorted(args.seeds) != list(range(5)):
            parser.error("non-default --seeds needs a --tag, so the pre-registered files are not overwritten")
        # Methods added after 2026-11-30 (e.g. K8, K10 at k = 5) are exploratory: --tag outputs only.
        df = df[df["method"].isin(PREREGISTERED_METHODS)]
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    stem = ("smoke_" if args.quick else "") + sweep_name + (f"_{args.tag}" if args.tag else "")
    df.sort_values(["k", "digits", "seed", "method"]).to_csv(out_dir / f"{stem}_runs.csv", index=False)

    title = {"mnist": "", "fashion": " on Fashion-MNIST (exploratory)", "cifar10": " on CIFAR-10 (exploratory)"}
    lines = [f"# Multimodal k-sweep{title[args.dataset]}{' (quick 3 + 3 epochs: pipeline check only)' if args.quick else ''}", "",
             f"{len(df)} runs. Mean ± std over digit sets × seeds. AUROC and P@k in percentage points.", ""]
    if df["hyperparameters"].nunique() > 1:
        lines += ["**Warning: runs used different hyperparameters** (see the `hyperparameters` column).", ""]

    # Per k and method
    lines += ["## Results per k and method", "",
              "| k | Method | K | Runs | " + " | ".join(lbl for _, lbl, _ in SHOWN) + " |",
              "|---|---|---|---|" + "---|" * len(SHOWN)]
    for (k, method), g in df.groupby(["k", "method"], sort=True):
        ks = sorted(g["n_centers"].unique())
        kcol = str(ks[0]) if len(ks) == 1 else f"{min(ks)}–{max(ks)}"
        cells = [fmt(g[c].mean(), g[c].std(ddof=1) if len(g) > 1 else 0.0, s) for c, _, s in SHOWN]
        lines.append(f"| {k} | {method} | {kcol} | {len(g)} | " + " | ".join(cells) + " |")

    # Paired differences vs single
    if "single" in set(df["method"]):
        base_runs = df[df["method"] == "single"].set_index(["k", "digits", "seed"])
        paired = [("auroc_other_digit", "Δ AUROC other digits"), ("auroc_blend", "Δ AUROC blends"),
                  ("p_at_k_blend_r0.05_mean", "Δ P@k blends, 5%")]
        lines += ["", "## Paired difference: method − single (same digit set and seed)", "",
                  "Percentage points. W/L/T = runs where the method is better / worse / within 0.1 points.", "",
                  "| k | Method | Pairs | " + " | ".join(f"{lbl} | W/L/T" for _, lbl in paired) + " |",
                  "|---|---|---|" + "---|---|" * len(paired)]
        for (k, method), g in df[df["method"] != "single"].groupby(["k", "method"], sort=True):
            g = g.set_index(["k", "digits", "seed"])
            common = g.index.intersection(base_runs.index)
            cells = []
            for col, _ in paired:
                d = 100 * (g.loc[common, col] - base_runs.loc[common, col]).dropna()
                if d.empty:
                    cells += ["–", "–"]
                    continue
                std = d.std(ddof=1) if len(d) > 1 else 0.0
                cells += [f"{d.mean():+.1f} ± {std:.1f}",
                          f"{(d > 0.1).sum()}/{(d < -0.1).sum()}/{(d.abs() <= 0.1).sum()}"]
            lines.append(f"| {k} | {method} | {len(common)} | " + " | ".join(cells) + " |")

    (out_dir / f"{stem}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {stem}_runs.csv and {stem}_summary.md in {out_dir}")


if __name__ == "__main__":
    main()
