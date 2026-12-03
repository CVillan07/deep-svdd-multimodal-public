"""Paired statistics for the oracle-center control (MNIST, k = 5, seeds 0-4; exploratory, 1 Dec).

Compares oracle (centers at the true class means of the initial embeddings) with single and with
multi (k-means centers) on the same digit set and seed. The oracle - multi comparison is the point
of the control: it isolates where the centers are placed. Each comparison is one planned test, so
no Holm correction across them; the cluster CI resamples whole digit sets (10,000 draws).

Reads results/sweep_oracle_runs.csv (scripts/aggregate_sweep.py --tag oracle) and writes
results/sweep_stats_oracle_k5.md.

Example:
    .venv\\Scripts\\python.exe scripts\\stats_oracle.py

Attribution: AI-assisted (Claude), reviewed by the student.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [("auroc_blend", "AUROC blends"), ("auroc_other_digit", "AUROC other digits"),
           ("p_at_k_blend_r0.05_mean", "P@k blends, 5% rate")]
PAIRS = [("oracle", "single"), ("oracle", "multi"), ("multi", "single")]


def paired(df, a, b, col, n_boot=10000):
    w = df.pivot_table(index=["digits", "seed"], columns="method", values=col)
    d = 100 * (w[a] - w[b])
    wins, losses = int((d > 0.1).sum()), int((d < -0.1).sum())
    p_sign = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    p_wil = wilcoxon(d).pvalue
    rng = np.random.default_rng(0)
    sets = d.index.get_level_values(0).unique()
    boots = [np.concatenate([d.loc[s].values for s in rng.choice(sets, len(sets))]).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    ties = len(d) - wins - losses
    return f"{d.mean():+.1f} | {wins}/{losses}/{ties} | {p_sign:.3f} | {p_wil:.3f} | [{lo:+.1f}, {hi:+.1f}]"


def main():
    df = pd.read_csv(ROOT / "results" / "sweep_oracle_runs.csv", dtype={"digits": str})
    df = df[(df["k"] == 5) & df["method"].isin(["single", "multi", "oracle"]) & df["seed"].isin(range(5))]
    lines = ["# Oracle-center control: MNIST, k = 5, seeds 0-4 (exploratory, 1 Dec)", "",
             f"{len(df)} runs. Paired differences in percentage points on the same digit set and seed. "
             "W/L/T: better / worse / within 0.1 points. Two-sided sign test and Wilcoxon, no Holm "
             "(one planned comparison each); 95% CI resamples whole digit sets.", ""]
    for col, label in COLUMNS:
        lines += [f"## {label}", "", "| Comparison | Mean Δ | W/L/T | Sign test p | Wilcoxon p | 95% CI, cluster |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {a} − {b} | {paired(df, a, b, col)} |" for a, b in PAIRS]
        lines.append("")
    lines += ["## Cluster purity (nearest center vs true class)", "", "| Method | Initial | After training |", "|---|---|---|"]
    for m in ["multi", "oracle"]:
        g = df[df["method"] == m]
        lines.append(f"| {m} | {g['purity_init'].mean():.2f} | {g['purity_final'].mean():.2f} |")
    out = ROOT / "results" / "sweep_stats_oracle_k5.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
