"""Run the Deep SVDD reproduction grid with the authors' (patched) code.

Loops over normal classes x seeds and calls external/Deep-SVDD-PyTorch/src/main.py
with the hyperparameters from the authors' README. Each run writes to
log/reproduction/<dataset>/class_<c>/seed_<s>/. Runs that already have a
results.json are skipped, so an interrupted grid can simply be restarted.

Examples (run from the project root, with the venv active):
    python scripts/run_reproduction.py                      # MNIST, classes 0-9, seeds 0-4
    python scripts/run_reproduction.py --classes 3 --seeds 0 --quick   # ~3 min smoke test
    python scripts/run_reproduction.py --dataset cifar10 --classes 0 1
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "external" / "Deep-SVDD-PyTorch" / "src"

# Hyperparameters from the authors' README (lukasruff/Deep-SVDD-PyTorch).
CONFIGS = {
    "mnist": dict(net="mnist_LeNet", lr=1e-4, n_epochs=150, lr_milestone=50, batch_size=200,
                  weight_decay=0.5e-6, ae_lr=1e-4, ae_n_epochs=150, ae_lr_milestone=50,
                  ae_batch_size=200, ae_weight_decay=0.5e-3),
    "cifar10": dict(net="cifar10_LeNet", lr=1e-4, n_epochs=150, lr_milestone=50, batch_size=200,
                    weight_decay=0.5e-6, ae_lr=1e-4, ae_n_epochs=350, ae_lr_milestone=250,
                    ae_batch_size=200, ae_weight_decay=0.5e-6),
}


def build_command(dataset, cfg, normal_class, seed, xp_path, data_path, objective, device):
    return [
        sys.executable, "main.py", dataset, cfg["net"], str(xp_path), str(data_path),
        "--objective", objective,
        "--device", device,
        "--seed", str(seed),
        "--lr", str(cfg["lr"]),
        "--n_epochs", str(cfg["n_epochs"]),
        "--lr_milestone", str(cfg["lr_milestone"]),
        "--batch_size", str(cfg["batch_size"]),
        "--weight_decay", str(cfg["weight_decay"]),
        "--pretrain", "True",
        "--ae_lr", str(cfg["ae_lr"]),
        "--ae_n_epochs", str(cfg["ae_n_epochs"]),
        "--ae_lr_milestone", str(cfg["ae_lr_milestone"]),
        "--ae_batch_size", str(cfg["ae_batch_size"]),
        "--ae_weight_decay", str(cfg["ae_weight_decay"]),
        "--normal_class", str(normal_class),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(CONFIGS), default="mnist")
    parser.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--objective", choices=["one-class", "soft-boundary"], default="one-class")
    parser.add_argument("--device", default="cuda", help="cuda or cpu (main.py falls back to cpu if no GPU)")
    parser.add_argument("--quick", action="store_true",
                        help="3 AE + 3 Deep SVDD epochs, written under log/smoke/ (pipeline check only)")
    parser.add_argument("--log-root", type=Path, default=ROOT / "log")
    parser.add_argument("--data-path", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    cfg = dict(CONFIGS[args.dataset])
    group = "reproduction"
    if args.quick:
        cfg.update(n_epochs=3, ae_n_epochs=3)
        group = "smoke"
    if args.objective != "one-class":
        group += "_" + args.objective

    args.data_path.mkdir(parents=True, exist_ok=True)
    runs = [(c, s) for c in args.classes for s in args.seeds]
    failures = []
    for i, (c, s) in enumerate(runs, 1):
        xp_path = args.log_root / group / args.dataset / f"class_{c}" / f"seed_{s}"
        if (xp_path / "results.json").exists():
            print(f"[{i}/{len(runs)}] class {c} seed {s}: already done, skipping")
            continue
        xp_path.mkdir(parents=True, exist_ok=True)
        cmd = build_command(args.dataset, cfg, c, s, xp_path, args.data_path, args.objective, args.device)
        print(f"[{i}/{len(runs)}] class {c} seed {s}: running ...", flush=True)
        start = time.time()
        with open(xp_path / "stdout_stderr.txt", "w", encoding="utf-8") as out:
            proc = subprocess.run(cmd, cwd=SRC, stdout=out, stderr=subprocess.STDOUT)
        minutes = (time.time() - start) / 60
        if proc.returncode != 0 or not (xp_path / "results.json").exists():
            failures.append((c, s))
            print(f"    FAILED after {minutes:.1f} min, see {xp_path / 'stdout_stderr.txt'}")
        else:
            print(f"    done in {minutes:.1f} min")

    if failures:
        print(f"\n{len(failures)} run(s) failed: {failures}")
        sys.exit(1)
    print("\nAll runs finished.")


if __name__ == "__main__":
    main()
