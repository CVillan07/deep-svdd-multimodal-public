"""Multi-center Deep SVDD: the project's modification of Ruff et al. (2018).

Single-center Deep SVDD pulls every normal embedding toward one fixed center c (Eq. 4, c = mean of
the initial embeddings). Here the centers are K fixed points found by k-means on the initial
embeddings, and both the training loss and the anomaly score use the squared distance to the
NEAREST center. With K = 1, k-means returns the mean, so this must reproduce the authors' trainer.

Everything else (network, autoencoder pretraining, optimizer, LR schedule) is the authors' code,
imported unchanged from external/Deep-SVDD-PyTorch.

Attribution
-----------
- STUDENT: `init_center_c` and `distance` (the two methods marked TODO), and `oracle_centers`
  (the oracle-center control, added 2026-11-30 after the talk).
- AI-ASSISTED (Claude), adapted from the authors' DeepSVDDTrainer (MIT): the import setup,
  `__init__`, and the `train` / `test` loops, which are the authors' one-class loops with
  `torch.sum((outputs - self.c) ** 2, dim=1)` replaced by `self.distance(outputs)`.
"""
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from torch.utils.data.dataloader import DataLoader
from sklearn.cluster import KMeans

# The authors' modules use top-level imports (`from base.base_trainer import ...`), so their src/
# folder has to be on the import path.
ROOT = Path(__file__).resolve().parents[1]
AUTHORS_SRC = ROOT / "external" / "Deep-SVDD-PyTorch" / "src"
if str(AUTHORS_SRC) not in sys.path:
    sys.path.insert(0, str(AUTHORS_SRC))

from base.base_dataset import BaseADDataset  # noqa: E402
from base.base_net import BaseNet  # noqa: E402
from optim.deepSVDD_trainer import DeepSVDDTrainer  # noqa: E402


def oracle_centers(z: np.ndarray, classes: np.ndarray, eps: float = 0.1) -> np.ndarray:
    """STUDENT TODO. Oracle centers: one center per true normal class, at that class's mean embedding.

    This is a control, not a method: it uses the training LABELS, which an unsupervised detector
    never has. It asks whether multi-center fails at k = 5 because k-means puts the centers in the
    wrong places (then oracle centers bring the blend gain back) or for another reason (then they
    don't). The runner (`scripts/run_sweep.py --methods oracle`) calls this on the same initial
    embeddings k-means sees, sets the result as the trainer's fixed centers, then trains as usual.

    Args:
        z: initial embeddings of the training set, shape (N, D), float.
        classes: the true class of each row of z, shape (N,), int (e.g. digits 2 and 7).
        eps: the paper's eps rule, as in `init_center_c`.
    Returns:
        float32 array of shape (K, D), K = number of distinct classes in `classes`.

    Contract (checked by tests/test_multi_center.py):
      - One row per distinct class, in SORTED class order (row 0 = smallest class label).
      - Row j = the mean of the rows of z whose class is the j-th class.
      - Apply the eps rule to every center: a coordinate with 0 < |value| < eps becomes +eps or
        -eps, keeping its sign (same rule as in `init_center_c`).
      - With a single class the result equals the authors' single center c (the overall mean + eps).
    """
    #Pick the Unique Classes
    unique_classes = np.unique(classes)
    c = []

    #Find the True average for each unique class
    for num in unique_classes:
        avg = z[classes == num]
        avg = np.mean(avg, axis = 0)
        c.append(avg)

    #Turn list into NP array
    c = np.array(c)
    
    # 4. eps rule (same as the authors'; it works on a (K, D) tensor too)
    c[(abs(c) < eps) & (c < 0)] = -eps
    c[(abs(c) < eps) & (c > 0)] = eps

    return c.astype(np.float32)
    




class MultiCenterTrainer(DeepSVDDTrainer):
    """One-Class Deep SVDD with K fixed centers and nearest-center distance.

    `self.c` holds the centers as a (K, rep_dim) tensor. It is set once by `init_center_c`,
    before training, and never updated afterwards (like c in the original method).
    """

    def __init__(self, n_centers: int, kmeans_seed: int = 0, nu: float = 0.1, optimizer_name: str = 'adam',
                 lr: float = 0.001, n_epochs: int = 150, lr_milestones: tuple = (), batch_size: int = 128,
                 weight_decay: float = 1e-6, device: str = 'cuda', n_jobs_dataloader: int = 0):
        # Only the One-Class objective is supported; R stays 0 and the centers start unset.
        super().__init__('one-class', 0.0, None, nu, optimizer_name, lr, n_epochs, lr_milestones, batch_size,
                         weight_decay, device, n_jobs_dataloader)
        assert n_centers >= 1, "n_centers must be at least 1."
        self.n_centers = n_centers
        self.kmeans_seed = kmeans_seed

    # ------------------------------------------------------------------------------------------
    # STUDENT CODE
    # ------------------------------------------------------------------------------------------

    def init_center_c(self, train_loader: DataLoader, net: BaseNet, eps=0.1):
        """Find K fixed centers by k-means on the initial embeddings of the training data.

        Called once by `train`, after pretraining and before the first epoch.

        Contract (checked by tests/test_multi_center.py):
          - Embed every training sample with `net`, the way the parent's `init_center_c` does:
            `net.eval()`, `torch.no_grad()`, batches from `train_loader` are `(inputs, labels, idx)`,
            and inputs go to `self.device`.
          - Run k-means with `self.n_centers` clusters. Make it deterministic with `self.kmeans_seed`.
          - Apply the paper's eps rule to EVERY center: a coordinate with 0 < |value| < eps is moved
            to +eps or -eps, keeping its sign (see the parent method for why).
          - Return a float32 tensor of shape (n_centers, net.rep_dim) on `self.device`.
          - With n_centers = 1 the result must match the parent's single center c.

        Questions to answer in the report: why fix the centers instead of learning them? What would
        happen to a center whose cluster is tiny or empty?
        """
                # 1. Embed every training sample with the pretrained encoder
        net.eval()
        embeddings = []
        with torch.no_grad():
            for data in train_loader:
                inputs, _, _ = data
                inputs = inputs.to(self.device)
                outputs = net(inputs)
                embeddings.append(outputs.cpu())        # Moves tensor to CPU memory
        Z = torch.cat(embeddings, dim=0).numpy()         #shape (N, D)

        # 2. k-means on the embeddings
        kmeans = KMeans(n_clusters=self.n_centers, n_init=10, random_state=self.kmeans_seed)   
        kmeans.fit(Z)

        # 3. Centers back to torch, shape (K, D)
        c = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=self.device)   # blank E

        # 4. eps rule (same as the authors'; it works on a (K, D) tensor too)
        c[(abs(c) < eps) & (c < 0)] = -eps
        c[(abs(c) < eps) & (c > 0)] = eps
        return c

    def distance(self, outputs: torch.Tensor) -> torch.Tensor:
        """Squared Euclidean distance from each embedding to its nearest center.

        Args:
            outputs: embeddings, shape (batch, rep_dim).
        Returns:
            shape (batch,): for each row, min over k of ||outputs[i] - self.c[k]||^2.

        Contract (checked by tests/test_multi_center.py):
          - Differentiable: training backpropagates through it. Only the nearest center gets a
            gradient for each point, the same as in the multi-center papers we cite.
          - With one center it must equal the authors' `torch.sum((outputs - c) ** 2, dim=1)`.
          - Use SQUARED distance, so the K = 1 case matches the original loss exactly.
        """

        diff = outputs.unsqueeze(1) - self.c.unsqueeze(0) #Gets to (B,K,D)
        sq_dist = (diff ** 2).sum(dim=2)   #B,K
        return sq_dist.min(dim = 1).values #B

    # ------------------------------------------------------------------------------------------
    # AUTHORS' LOOPS (adapted): identical to DeepSVDDTrainer.train/test for the one-class
    # objective, except that distance is computed by self.distance(outputs).
    # ------------------------------------------------------------------------------------------

    def train(self, dataset: BaseADDataset, net: BaseNet):
        logger = logging.getLogger()
        net = net.to(self.device)
        train_loader, _ = dataset.loaders(batch_size=self.batch_size, num_workers=self.n_jobs_dataloader)
        optimizer = optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay,
                               amsgrad=self.optimizer_name == 'amsgrad')
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=self.lr_milestones, gamma=0.1)

        if self.c is None:
            logger.info('Initializing %d centers...' % self.n_centers)
            self.c = self.init_center_c(train_loader, net)
            logger.info('Centers initialized.')

        logger.info('Starting training...')
        start_time = time.time()
        net.train()
        for epoch in range(self.n_epochs):
            # Same scheduler order as the patched authors' trainer (external/PATCHES.md, patch 3),
            # so the LR timing matches the baseline exactly.
            scheduler.step()
            if epoch in self.lr_milestones:
                logger.info('  LR scheduler: new learning rate is %g' % float(scheduler.get_last_lr()[0]))

            loss_epoch = 0.0
            n_batches = 0
            epoch_start_time = time.time()
            for data in train_loader:
                inputs, _, _ = data
                inputs = inputs.to(self.device)
                optimizer.zero_grad()
                outputs = net(inputs)
                loss = torch.mean(self.distance(outputs))
                loss.backward()
                optimizer.step()
                loss_epoch += loss.item()
                n_batches += 1

            logger.info('  Epoch {}/{}\t Time: {:.3f}\t Loss: {:.8f}'
                        .format(epoch + 1, self.n_epochs, time.time() - epoch_start_time, loss_epoch / n_batches))

        self.train_time = time.time() - start_time
        logger.info('Training time: %.3f' % self.train_time)
        logger.info('Finished training.')
        return net

    def test(self, dataset: BaseADDataset, net: BaseNet):
        logger = logging.getLogger()
        net = net.to(self.device)
        _, test_loader = dataset.loaders(batch_size=self.batch_size, num_workers=self.n_jobs_dataloader)

        logger.info('Starting testing...')
        start_time = time.time()
        idx_label_score = []
        net.eval()
        with torch.no_grad():
            for data in test_loader:
                inputs, labels, idx = data
                inputs = inputs.to(self.device)
                scores = self.distance(net(inputs))
                idx_label_score += list(zip(idx.cpu().data.numpy().tolist(),
                                            labels.cpu().data.numpy().tolist(),
                                            scores.cpu().data.numpy().tolist()))

        self.test_time = time.time() - start_time
        logger.info('Testing time: %.3f' % self.test_time)
        self.test_scores = idx_label_score

        _, labels, scores = zip(*idx_label_score)
        self.test_auc = roc_auc_score(np.array(labels), np.array(scores))
        logger.info('Test set AUC: {:.2f}%'.format(100. * self.test_auc))
        logger.info('Finished testing.')
