"""Summarize reproduction runs and compare them with Table 1 of Ruff et al. (2018).

Reads log/<group>/<dataset>/class_<c>/seed_<s>/results.json (and config.json), computes
the mean and standard deviation of test AUROC per normal class, and writes:
    results/<group>_<dataset>.csv       (one row per class, plus the raw per-seed AUROCs)
    results/<group>_<dataset>_runs.csv  (one row per run: AUROC, timings, every hyperparameter)
    results/<group>_<dataset>.md        (table with the paper's numbers, the difference,
                                         and the hyperparameters shared by all runs)

log/ is not committed (results.json holds all 10,000 test scores, ~300 KB per run), so the
_runs.csv file is the committed record of each run's seed, hyperparameters and outcome.

Std is the sample standard deviation (ddof=1); the paper does not say which it used.

Example:
    python scripts/aggregate_reproduction.py                  # MNIST reproduction
    python scripts/aggregate_reproduction.py --dataset cifar10
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# config.json fields that are machine-specific paths or unused, so not worth recording.
CONFIG_SKIP = {"xp_path", "data_path", "load_config", "load_model"}

# Table 1, One-Class Deep SVDD column (AUROC %, mean and std over 10 seeds).
PAPER_ONE_CLASS = {
    "mnist": [(98.0, 0.7), (99.7, 0.1), (91.7, 0.8), (91.9, 1.5), (94.9, 0.8),
              (88.5, 0.9), (98.3, 0.5), (94.6, 0.9), (93.9, 1.6), (96.5, 0.3)],
    "cifar10": [(61.7, 4.1), (65.9, 2.1), (50.8, 0.8), (59.1, 1.4), (60.9, 1.1),
                (65.7, 2.5), (67.7, 2.6), (67.3, 0.9), (75.9, 1.2), (73.1, 1.2)],
}
CLASS_NAMES = {
    "mnist": [str(i) for i in range(10)],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer",
                "dog", "frog", "horse", "ship", "truck"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(PAPER_ONE_CLASS), default="mnist")
    parser.add_argument("--group", default="reproduction", help="subfolder of log/ (e.g. reproduction, smoke)")
    args = parser.parse_args()

    base = ROOT / "log" / args.group / args.dataset
    rows = []
    run_rows = []
    for c in range(10):
        aucs = []
        for f in sorted((base / f"class_{c}").glob("seed_*/results.json")):
            with open(f, encoding="utf-8") as fh:
                res = json.load(fh)
            aucs.append(100.0 * res["test_auc"])
            run = dict(normal_class=CLASS_NAMES[args.dataset][c], run_dir=f.parent.name,
                       auroc=round(100.0 * res["test_auc"], 4),
                       train_time_s=round(res["train_time"], 1), test_time_s=round(res["test_time"], 1))
            cfg_file = f.parent / "config.json"
            if cfg_file.exists():
                with open(cfg_file, encoding="utf-8") as fh:
                    cfg = json.load(fh)
                run.update({k: (str(v) if isinstance(v, list) else v)
                            for k, v in cfg.items() if k not in CONFIG_SKIP})
            run_rows.append(run)
        if not aucs:
            continue
        paper_mean, paper_std = PAPER_ONE_CLASS[args.dataset][c]
        mean = float(np.mean(aucs))
        rows.append(dict(
            normal_class=CLASS_NAMES[args.dataset][c],
            n_seeds=len(aucs),
            auroc_mean=round(mean, 2),
            auroc_std=round(float(np.std(aucs, ddof=1)), 2) if len(aucs) > 1 else float("nan"),
            paper_mean=paper_mean,
            paper_std=paper_std,
            diff_vs_paper=round(mean - paper_mean, 2),
            per_seed=" ".join(f"{a:.2f}" for a in aucs),
        ))

    if not rows:
        print(f"No results found under {base}")
        return

    df = pd.DataFrame(rows)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    stem = f"{args.group}_{args.dataset}"
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    runs = pd.DataFrame(run_rows)
    runs.to_csv(out_dir / f"{stem}_runs.csv", index=False)

    # Hyperparameters: list the ones shared by every run; flag any that vary (other than
    # class/seed, which vary by design), so a mixed-settings grid can't go unnoticed.
    by_design = {"normal_class", "run_dir", "auroc", "train_time_s", "test_time_s", "seed"}
    hp_cols = [k for k in runs.columns if k not in by_design]
    shared = {k: runs[k].iloc[0] for k in hp_cols if runs[k].nunique(dropna=False) == 1}
    varying = [k for k in hp_cols if k not in shared]

    lines = [
        f"# Reproduction: One-Class Deep SVDD on {args.dataset} (AUROC %)",
        "",
        "| Normal class | Seeds | Ours (mean ± std) | Paper Table 1 | Difference |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['normal_class']} | {r['n_seeds']} | {r['auroc_mean']:.1f} ± {r['auroc_std']:.1f} "
                     f"| {r['paper_mean']:.1f} ± {r['paper_std']:.1f} | {r['diff_vs_paper']:+.1f} |")
    lines += ["", f"Runs: {len(runs)}. Seeds: {' '.join(str(s) for s in sorted(runs['seed'].unique()))}."
              if "seed" in runs else f"Runs: {len(runs)}.", "",
              "Hyperparameters shared by all runs:", ""]
    lines += [f"- `{k}`: {v}" for k, v in shared.items()]
    if varying:
        lines += ["", f"**Warning: these settings differ between runs:** {', '.join(varying)} "
                      f"(see `{stem}_runs.csv`)."]
    (out_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nWrote {stem}.csv, {stem}_runs.csv and {stem}.md in {out_dir}")


if __name__ == "__main__":
    main()
