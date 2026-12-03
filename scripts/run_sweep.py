"""Run the multimodal k-sweep: single-center vs multi-center Deep SVDD on k-digit normal sets.

Grid: for each k in --ks, the digit sets from `class_combinations(k, --n-combos)`, each seed in
--seeds, and each method in --methods. Hyperparameters are the reproduction's (imported from
run_reproduction.py), so the baseline settings are identical everywhere.

Design choices that keep the comparison fair (paired):
- For one (digit set, seed), the autoencoder is pretrained ONCE and every pretrained method starts
  from the same weights. Pretraining is cached in pretrained.pt next to the runs.
- Every method is trained with the student's MultiCenterTrainer; single-center = K = 1, which
  scripts/validate_k1.py checks against the authors' trainer.
- Before Deep SVDD training, all RNGs are reset to the seed, so every method sees the same batches.
- The test set (real test images + 1,000 blends with a fixed blend seed) and the evaluation subsets
  (fixed seed) are identical for every method and seed of a digit set.

Methods:
    single          pretrained, K = 1 (the original Deep SVDD)
    multi           pretrained, K = k (the true number of normal digits)
    multi-sil       pretrained, K chosen WITHOUT labels: best silhouette score of k-means on the
                    initial training embeddings, K in 2..--max-k-sil (silhouette cannot pick K = 1)
    single-random   no pretraining (random init), K = 1
    multi-random    no pretraining (random init), K = k
    K<n>            pretrained, fixed K = n (e.g. K2, K8: mis-specified K)
    oracle          pretrained, K = k centers at the TRUE class means of the initial embeddings
                    (student's oracle_centers; uses labels, so it is a control, not a method;
                    exploratory, added after the talk)

Output, one folder per run (log/ is not committed):
    log/sweep/<full|smoke>/k<k>/d<digits>/seed_<s>/pretrained.pt, pretrain_log.txt
    log/sweep/<full|smoke>/k<k>/d<digits>/seed_<s>/<method>/log.txt, results.json
results.json holds every metric from src/evaluate.py, K, the centers, effective rank and cluster
agreement of the train embeddings before and after training, timings, the hyperparameters, and the
test scores. Runs with a results.json are skipped, so the sweep can be stopped and restarted.
Summarize with scripts/aggregate_sweep.py.

Examples (from the project folder):
    .venv\\Scripts\\python.exe scripts\\run_sweep.py --dry-run                     # print the plan
    .venv\\Scripts\\python.exe scripts\\run_sweep.py --ks 2 --n-combos 1 --seeds 0 --quick   # smoke test
    .venv\\Scripts\\python.exe scripts\\run_sweep.py                               # main sweep
    .venv\\Scripts\\python.exe scripts\\run_sweep.py --ks 3 --methods multi-sil single-random multi-random K2 K5
    .venv\\Scripts\\python.exe scripts\\run_sweep.py --dataset fashion            # same sweep on Fashion-MNIST

Attribution: AI-assisted (Claude), reviewed by the student. Uses the student's MultiCenterTrainer.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from multi_center import MultiCenterTrainer, oracle_centers  # noqa: E402  (also puts the authors' src/ on the path)
from data.mnist_multi import MNISTMulti, class_combinations  # noqa: E402
from evaluate import cluster_agreement, effective_rank, embed, evaluate_run, nearest_center, unpack_test_scores  # noqa: E402
from run_reproduction import CONFIGS  # noqa: E402
from validate_k1 import set_up_logging  # noqa: E402
from deepSVDD import DeepSVDD  # noqa: E402
from networks.main import build_network  # noqa: E402

METHODS = {
    "single": dict(pretrain=True, K="1"),
    "multi": dict(pretrain=True, K="k"),
    "multi-sil": dict(pretrain=True, K="silhouette"),
    "single-random": dict(pretrain=False, K="1"),
    "multi-random": dict(pretrain=False, K="k"),
    "oracle": dict(pretrain=True, K="k", oracle=True),
}


def method_spec(name):
    if name in METHODS:
        return METHODS[name]
    m = re.fullmatch(r"K(\d+)", name)
    if m and int(m.group(1)) >= 1:
        return dict(pretrain=True, K=m.group(1))
    raise ValueError(f"unknown method {name!r}; use one of {sorted(METHODS)} or K<n>")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_k_silhouette(z, seed, max_k, n_sub=5000):
    """K in 2..max_k with the best silhouette score of k-means on (a subsample of) z. No labels."""
    rng = np.random.default_rng(seed)
    zs = z[rng.choice(len(z), size=min(n_sub, len(z)), replace=False)]
    curve = {}
    for kk in range(2, max_k + 1):
        labels = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit_predict(zs)
        curve[kk] = float(silhouette_score(zs, labels))
    return max(curve, key=curve.get), curve


def get_pretrained(dataset, seed, cfg, device, seed_dir):
    """Pretrain the autoencoder once per (digit set, seed); cache the weights."""
    path = seed_dir / "pretrained.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    logger = set_up_logging(seed_dir / "pretrain_log.txt")
    logger.info("Pretraining for normal digits %s, seed %d, device %s", dataset.normal_classes, seed, device)
    seed_everything(seed)
    model = DeepSVDD("one-class", 0.1)
    model.set_network(cfg["net"])
    model.pretrain(dataset, optimizer_name="adam", lr=cfg["ae_lr"], n_epochs=cfg["ae_n_epochs"],
                   lr_milestones=(cfg["ae_lr_milestone"],), batch_size=cfg["ae_batch_size"],
                   weight_decay=cfg["ae_weight_decay"], device=device, n_jobs_dataloader=0)
    state = {"net_dict": {k: v.cpu() for k, v in model.net.state_dict().items()}}
    torch.save(state, path)
    return state


def run_method(name, k, digits, seed, dataset, pretrained, cfg, args, out_dir):
    spec = method_spec(name)
    logger = set_up_logging(out_dir / "log.txt")
    logger.info("Method %s (%s), normal digits %s, seed %d, device %s", name, spec, digits, seed, args.device)
    start = time.time()

    seed_everything(seed)
    net = build_network(cfg["net"])
    if spec["pretrain"]:
        net.load_state_dict(pretrained["net_dict"])
    net = net.to(args.device)

    # Initial embeddings: for the silhouette choice of K and for the before-training analysis.
    train_loader_fixed, _ = dataset.loaders(batch_size=cfg["batch_size"], shuffle_train=False)
    z0, ids = embed(net, train_loader_fixed, args.device)
    silhouette = None
    if spec["K"] == "k":
        n_centers = k
    elif spec["K"] == "silhouette":
        n_centers, silhouette = choose_k_silhouette(z0, seed, args.max_k_sil)
        logger.info("Silhouette choice: K = %d, curve %s", n_centers, silhouette)
    else:
        n_centers = int(spec["K"])

    trainer = MultiCenterTrainer(n_centers=n_centers, kmeans_seed=seed, nu=0.1, optimizer_name="adam", lr=cfg["lr"],
                                 n_epochs=cfg["n_epochs"], lr_milestones=(cfg["lr_milestone"],),
                                 batch_size=cfg["batch_size"], weight_decay=cfg["weight_decay"],
                                 device=args.device, n_jobs_dataloader=0)
    digits_train = dataset.train_digits[ids]
    if spec.get("oracle"):
        # Centers set here, so trainer.train skips k-means (it only initializes when c is None).
        oracle = oracle_centers(z0, digits_train)
        assert oracle.shape == (n_centers, z0.shape[1]), f"oracle centers have shape {oracle.shape}"
        trainer.c = torch.tensor(oracle, dtype=torch.float32, device=args.device)
        logger.info("Oracle centers: the true class means of the initial embeddings (%d)", n_centers)
    seed_everything(seed)  # identical batch order for every method
    net = trainer.train(dataset, net)
    trainer.test(dataset, net)

    centers = trainer.c.detach().cpu().numpy()
    z1, _ = embed(net, train_loader_fixed, args.device)
    agree0 = cluster_agreement(nearest_center(z0, centers), digits_train, n_clusters=n_centers)
    agree1 = cluster_agreement(nearest_center(z1, centers), digits_train, n_clusters=n_centers)
    metrics = evaluate_run(trainer.test_scores, dataset.test_types, n_draws=args.eval_draws, seed=0)
    _, scores = unpack_test_scores(trainer.test_scores, len(dataset.test_types))

    results = dict(
        dataset=dataset.source, k=k, digits=list(digits), seed=seed, method=name, pretrain=spec["pretrain"], n_centers=n_centers,
        **metrics,
        erank_init=effective_rank(z0), erank_final=effective_rank(z1),
        purity_init=agree0["purity"], ari_init=agree0["ari"], cluster_sizes_init=agree0["cluster_sizes"],
        purity_final=agree1["purity"], ari_final=agree1["ari"], cluster_sizes_final=agree1["cluster_sizes"],
        silhouette_curve=silhouette, train_time=trainer.train_time, test_time=trainer.test_time,
        minutes_total=(time.time() - start) / 60, device=args.device, quick=args.quick,
        hyperparameters=cfg, n_blends=args.n_blends, blend_alpha=args.blend_alpha, eval_draws=args.eval_draws,
        centers=centers.tolist(), test_scores=scores.tolist(),
    )
    with open(out_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5])
    parser.add_argument("--n-combos", type=int, default=5, help="digit sets per k (k = 1 has only 10)")
    parser.add_argument("--combo-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--methods", nargs="+", default=["single", "multi"])
    parser.add_argument("--quick", action="store_true", help="3 + 3 epochs, written under log/sweep/smoke/")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-blends", type=int, default=1000)
    parser.add_argument("--blend-alpha", type=float, default=0.5)
    parser.add_argument("--eval-draws", type=int, default=10)
    parser.add_argument("--max-k-sil", type=int, default=8)
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "fashion", "cifar10"],
                        help="fashion = Fashion-MNIST (MNIST network and hyperparameters); cifar10 = the authors' "
                             "CIFAR-10 network and settings; written under log/sweep_<dataset>/")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = parser.parse_args()
    for m in args.methods:
        method_spec(m)  # fail early on a typo

    cfg = dict(CONFIGS["cifar10" if args.dataset == "cifar10" else "mnist"])
    if args.quick:
        cfg.update(n_epochs=3, ae_n_epochs=3)
    base = ROOT / "log" / ("sweep" if args.dataset == "mnist" else f"sweep_{args.dataset}") / ("smoke" if args.quick else "full")

    plan = [(k, combo) for k in args.ks for combo in class_combinations(k, args.n_combos, seed=args.combo_seed)]
    n_runs = len(plan) * len(args.seeds) * len(args.methods)
    print(f"Sweep: {len(plan)} digit sets x {len(args.seeds)} seeds x {len(args.methods)} methods = {n_runs} runs "
          f"({'quick 3+3' if args.quick else str(cfg['ae_n_epochs']) + '+' + str(cfg['n_epochs'])} epochs, "
          f"{args.dataset}, {args.device}) -> {base}")
    for k, combo in plan:
        print(f"  k={k}: digits {combo}")
    if args.dry_run:
        return

    done = 0
    for k, combo in plan:
        combo_dir = base / f"k{k}" / ("d" + "".join(str(c) for c in combo))
        dataset = None
        for seed in args.seeds:
            seed_dir = combo_dir / f"seed_{seed}"
            todo = [m for m in args.methods if not (seed_dir / m / "results.json").exists()]
            done += len(args.methods) - len(todo)
            if not todo:
                continue
            if dataset is None:
                dataset = MNISTMulti(str(ROOT / "data"), combo, n_blends=args.n_blends,
                                     blend_alpha=args.blend_alpha, blend_seed=0, source=args.dataset)
            seed_dir.mkdir(parents=True, exist_ok=True)
            pretrained = None
            if any(method_spec(m)["pretrain"] for m in todo):
                t = time.time()
                print(f"k={k} digits {combo} seed {seed}: pretraining ...", flush=True)
                pretrained = get_pretrained(dataset, seed, cfg, args.device, seed_dir)
                print(f"    pretrained in {(time.time() - t) / 60:.1f} min", flush=True)
            for m in todo:
                out_dir = seed_dir / m
                out_dir.mkdir(parents=True, exist_ok=True)
                r = run_method(m, k, combo, seed, dataset, pretrained, cfg, args, out_dir)
                done += 1
                print(f"    [{done}/{n_runs}] {m:13s} K={r['n_centers']}  AUROC other {100 * r['auroc_other_digit']:.2f}"
                      f"  blend {100 * r['auroc_blend']:.2f}  ({r['minutes_total']:.1f} min)", flush=True)
    print(f"\nAll {n_runs} runs done. Summarize with: scripts\\aggregate_sweep.py{' --quick' if args.quick else ''}")


if __name__ == "__main__":
    main()
