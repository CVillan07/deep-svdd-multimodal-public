"""Significance tests and confidence intervals for the paired k-sweep differences.

For each k and each method compared with `single` (same k, digit set and seed), on blends and on
other digits:
    - mean paired difference (AUROC points) and wins / losses / ties (|diff| <= 0.1 = tie)
    - sign test (two-sided binomial test on wins vs losses, ties dropped)
    - Wilcoxon signed-rank test (two-sided)
    - 95% bootstrap CIs for the mean difference, two ways:
        pairs:   resample the individual pairs (treats all pairs as independent)
        cluster: resample whole digit sets, keeping all their seeds together. Seeds of one digit set
                 share the data, so they are not independent; this CI is the honest one.
    - Holm-adjusted p-values within each family of tests (one family per anomaly type and seed set)

Reads results/sweep_runs.csv. By default only seeds 0-4 are used: that is the pre-registered
analysis in HYPOTHESIS.md. Extra seeds (5-9) are exploratory and are analysed with --seeds.

Writes results/sweep_stats.md (or results/sweep_stats_<tag>.md with --tag). Example:
    .venv\\Scripts\\python.exe scripts\\stats_sweep.py
    .venv\\Scripts\\python.exe scripts\\stats_sweep.py --seeds 0 1 2 3 4 5 6 7 8 9 --tag 10seeds
(with --tag, reads results/sweep_<tag>_runs.csv written by aggregate_sweep.py --tag)

Attribution: AI-assisted (Claude), reviewed by the student.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
TIE = 0.1          # AUROC points, as in aggregate_sweep.py
N_BOOT = 10000
COLS = [("auroc_blend", "Blends"), ("auroc_other_digit", "Other digits")]


def paired(df, method, col):
    keys = ["k", "digits", "seed"]
    a = df[df.method == method][keys + [col]]
    b = df[df.method == "single"][keys + [col]]
    m = a.merge(b, on=keys, suffixes=("", "_s")).dropna()
    m["diff"] = 100 * (m[col] - m[col + "_s"])
    return m


def boot_ci(m, rng, cluster):
    d = m["diff"].to_numpy()
    if cluster:
        groups = [g["diff"].to_numpy() for _, g in m.groupby("digits")]
        means = []
        for _ in range(N_BOOT):
            pick = rng.integers(0, len(groups), len(groups))
            means.append(np.concatenate([groups[i] for i in pick]).mean())
    else:
        means = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    runs = ROOT / "results" / (f"sweep_{args.tag}_runs.csv" if args.tag else "sweep_runs.csv")
    df = pd.read_csv(runs)
    df = df[df.seed.isin(args.seeds)]
    rng = np.random.default_rng(0)
    methods = [m for m in df.method.unique() if m != "single"]

    lines = [f"# Paired-difference statistics (seeds {', '.join(map(str, sorted(args.seeds)))})", "",
             "Method − single on the same k, digit set and seed, in AUROC points. Sign test and Wilcoxon are "
             "two-sided; Holm adjusts within each table. The **cluster** CI resamples whole digit sets "
             f"(seeds of one digit set share data, so they are not independent); {N_BOOT} bootstrap draws.",
             ""]
    if args.tag and not args.tag[0].isdigit():
        # Tagged runs on other datasets or methods (fashion, cifar10_*, oracle) were never pre-registered.
        lines += [f"**Exploratory** (`{args.tag}`): not part of the pre-registered analysis.", ""]
    elif sorted(args.seeds) == list(range(5)):
        lines += ["These are the seeds of the pre-registered analysis (HYPOTHESIS.md).", ""]
    else:
        lines += ["**Exploratory:** includes seeds beyond the pre-registered 0–4.", ""]

    for col, label in COLS:
        rows = []
        for k in sorted(df.k.unique()):
            for method in sorted(methods):
                m = paired(df[df.k == k], method, col)
                if m.empty:
                    continue
                d = m["diff"].to_numpy()
                w, l = int((d > TIE).sum()), int((d < -TIE).sum())
                p_sign = binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
                p_wil = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                ci_p, ci_c = boot_ci(m, rng, False), boot_ci(m, rng, True)
                rows.append(dict(k=k, method=method, n=len(d), mean=d.mean(), w=w, l=l, t=len(d) - w - l,
                                 p_sign=p_sign, p_wil=p_wil, ci_p=ci_p, ci_c=ci_c))
        if not rows:
            continue
        adj_sign, adj_wil = holm(np.array([r["p_sign"] for r in rows])), holm(np.array([r["p_wil"] for r in rows]))
        lines += [f"## {label}", "",
                  "| k | Method | Pairs | Mean Δ | W/L/T | Sign test p (Holm) | Wilcoxon p (Holm) | 95% CI, pairs | 95% CI, cluster |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r, a_s, a_w in zip(rows, adj_sign, adj_wil):
            lines.append(f"| {r['k']} | {r['method']} | {r['n']} | {r['mean']:+.1f} | {r['w']}/{r['l']}/{r['t']} | "
                         f"{fmt_p(r['p_sign'])} ({fmt_p(a_s)}) | {fmt_p(r['p_wil'])} ({fmt_p(a_w)}) | "
                         f"[{r['ci_p'][0]:+.1f}, {r['ci_p'][1]:+.1f}] | [{r['ci_c'][0]:+.1f}, {r['ci_c'][1]:+.1f}] |")
        lines.append("")

    out = ROOT / "results" / (f"sweep_stats_{args.tag}.md" if args.tag else "sweep_stats.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
