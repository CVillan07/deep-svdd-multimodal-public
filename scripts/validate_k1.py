"""Check that MultiCenterTrainer with K = 1 reproduces the authors' Deep SVDD on real MNIST.

With one center, k-means returns the mean of the initial embeddings, which is exactly the authors'
center c (Eq. 4), and the nearest-center distance is their distance. So for the same normal class,
seed and hyperparameters, our trainer should give the same AUROC as the reproduction run. This
must hold before any multimodal experiment is trusted.

For each (class, seed) this script follows the authors' main.py step by step, in the same order
so the random number streams line up: seed random/numpy/torch -> load the dataset -> build the
network -> pretrain the autoencoder (authors' code, unchanged) -> train and test with
MultiCenterTrainer(n_centers=1). It then compares with the reproduction run of the same class
and seed:
    - AUROC difference (pass if within --tolerance AUROC points, default 0.5)
    - the center: max |our k-means center - authors' c|
    - per-sample test scores: Pearson correlation and max absolute difference

References:   full runs  -> log/reproduction/mnist/class_<c>/seed_<s>/
              --quick    -> log/smoke/mnist/class_<c>/seed_<s>/   (from run_reproduction.py --quick)
Our runs:     log/validate_k1/<full|smoke>/mnist/class_<c>/seed_<s>/  (log.txt, results.json)
Summary:      results/validate_k1_mnist.{md,csv}  (or results/smoke_validate_k1_mnist.* with --quick)

Examples (from the project folder):
    .venv\\Scripts\\python.exe scripts\\validate_k1.py --classes 3 --seeds 0 --quick   # ~1 min
    .venv\\Scripts\\python.exe scripts\\validate_k1.py --classes 0 1 --seeds 0 1       # ~4 min per run on GPU

Attribution: AI-assisted (Claude), reviewed by the student. Uses the student's MultiCenterTrainer.
"""
import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from multi_center import MultiCenterTrainer  # noqa: E402  (also puts the authors' src/ on the path)
from run_reproduction import CONFIGS  # noqa: E402  (same hyperparameters as the reproduction)
from datasets.main import load_dataset  # noqa: E402
from deepSVDD import DeepSVDD  # noqa: E402


def set_up_logging(log_file: Path):
    """Route the authors' root-logger output to this run's log file only."""
    logger = logging.getLogger()
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)
    return logger


def run_k1(normal_class, seed, cfg, device, data_path, xp_path):
    """One run, mirroring external/Deep-SVDD-PyTorch/src/main.py with our trainer swapped in."""
    logger = set_up_logging(xp_path / "log.txt")
    logger.info("validate_k1: class %d, seed %d, device %s, MultiCenterTrainer(n_centers=1)",
                normal_class, seed, device)

    # Same seeding as main.py
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = load_dataset("mnist", str(data_path), normal_class)
    deep_svdd = DeepSVDD("one-class", 0.1)
    deep_svdd.set_network(cfg["net"])
    deep_svdd.pretrain(dataset, optimizer_name="adam", lr=cfg["ae_lr"], n_epochs=cfg["ae_n_epochs"],
                       lr_milestones=(cfg["ae_lr_milestone"],), batch_size=cfg["ae_batch_size"],
                       weight_decay=cfg["ae_weight_decay"], device=device, n_jobs_dataloader=0)

    trainer = MultiCenterTrainer(n_centers=1, kmeans_seed=seed, nu=0.1, optimizer_name="adam", lr=cfg["lr"],
                                 n_epochs=cfg["n_epochs"], lr_milestones=(cfg["lr_milestone"],),
                                 batch_size=cfg["batch_size"], weight_decay=cfg["weight_decay"],
                                 device=device, n_jobs_dataloader=0)
    net = trainer.train(dataset, deep_svdd.net)
    trainer.test(dataset, net)

    results = dict(test_auc=trainer.test_auc, train_time=trainer.train_time, test_time=trainer.test_time,
                   centers=trainer.c.cpu().tolist(), test_scores=trainer.test_scores)
    with open(xp_path / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh)
    return results


def compare(ours, ref_dir: Path):
    """Compare our run with the authors' run of the same class and seed (None if not available)."""
    ref_file = ref_dir / "results.json"
    if not ref_file.exists():
        return None
    with open(ref_file, encoding="utf-8") as fh:
        ref = json.load(fh)
    out = dict(ref_auroc=100.0 * ref["test_auc"])
    out["diff_auroc"] = 100.0 * ours["test_auc"] - out["ref_auroc"]

    # Per-sample scores, matched by test-set index
    ref_scores = {i: s for i, _, s in ref["test_scores"]}
    pairs = np.array([(s, ref_scores[i]) for i, _, s in ours["test_scores"] if i in ref_scores])
    out["score_corr"] = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
    out["score_max_abs_diff"] = float(np.max(np.abs(pairs[:, 0] - pairs[:, 1])))

    # Center: the authors save c (a list) in model.tar
    out["center_max_abs_diff"] = float("nan")
    model_file = ref_dir / "model.tar"
    if model_file.exists():
        try:
            ref_c = np.asarray(torch.load(model_file, map_location="cpu", weights_only=True)["c"])
            out["center_max_abs_diff"] = float(np.max(np.abs(np.asarray(ours["centers"][0]) - ref_c)))
        except Exception as e:  # a missing or unreadable model file should not hide the AUROC check
            print(f"    (could not read the reference center from {model_file}: {e})")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classes", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--quick", action="store_true", help="3 + 3 epochs, compared with log/smoke/")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tolerance", type=float, default=0.5, help="max |AUROC difference| in points")
    args = parser.parse_args()

    cfg = dict(CONFIGS["mnist"])
    group = "smoke" if args.quick else "reproduction"
    if args.quick:
        cfg.update(n_epochs=3, ae_n_epochs=3)
    out_group = "smoke" if args.quick else "full"
    data_path = ROOT / "data"

    rows = []
    for c in args.classes:
        for s in args.seeds:
            xp_path = ROOT / "log" / "validate_k1" / out_group / "mnist" / f"class_{c}" / f"seed_{s}"
            xp_path.mkdir(parents=True, exist_ok=True)
            print(f"class {c} seed {s}: running K = 1 on {args.device} ...", flush=True)
            start = time.time()
            ours = run_k1(c, s, cfg, args.device, data_path, xp_path)
            row = dict(normal_class=c, seed=s, device=args.device, auroc=100.0 * ours["test_auc"],
                       minutes=round((time.time() - start) / 60, 1))
            cmp = compare(ours, ROOT / "log" / group / "mnist" / f"class_{c}" / f"seed_{s}")
            if cmp is None:
                row["status"] = "NO REFERENCE"
                print(f"    AUROC {row['auroc']:.2f}  (no reference run in log/{group}/ yet)")
            else:
                row.update(cmp)
                row["status"] = "PASS" if abs(cmp["diff_auroc"]) <= args.tolerance else "FAIL"
                print(f"    {row['status']}  AUROC {row['auroc']:.2f} vs authors {cmp['ref_auroc']:.2f} "
                      f"(diff {cmp['diff_auroc']:+.2f}), center max diff {cmp['center_max_abs_diff']:.2e}, "
                      f"score corr {cmp['score_corr']:.6f}")
            rows.append(row)

    df = pd.DataFrame(rows)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    stem = ("smoke_" if args.quick else "") + "validate_k1_mnist"
    df.to_csv(out_dir / f"{stem}.csv", index=False)

    lines = [f"# K = 1 check: MultiCenterTrainer vs the authors' Deep SVDD on MNIST"
             f"{' (quick, 3 + 3 epochs)' if args.quick else ''}", "",
             f"Pass = |AUROC difference| <= {args.tolerance} points. Reference runs: `log/{group}/`.", "",
             "| Class | Seed | Ours | Authors | Diff | Center max diff | Score corr | Status |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] == "NO REFERENCE":
            lines.append(f"| {r['normal_class']} | {r['seed']} | {r['auroc']:.2f} | – | – | – | – | NO REFERENCE |")
        else:
            lines.append(f"| {r['normal_class']} | {r['seed']} | {r['auroc']:.2f} | {r['ref_auroc']:.2f} | "
                         f"{r['diff_auroc']:+.2f} | {r['center_max_abs_diff']:.2e} | {r['score_corr']:.6f} | "
                         f"{r['status']} |")
    (out_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nWrote {stem}.csv and {stem}.md in {out_dir}")

    statuses = set(df["status"])
    sys.exit(1 if "FAIL" in statuses or "NO REFERENCE" in statuses else 0)


if __name__ == "__main__":
    main()
