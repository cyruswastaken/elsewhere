"""Training loop for a geocell classifier on cached embeddings.

Each epoch:
  1. shuffle the training embeddings and run mini-batch AdamW on cross-entropy
     between predicted cell logits and the true cell of each image;
  2. predict the validation set (top-1 cell -> that cell's centroid) and
     compute geographic metrics.
The epoch with the lowest validation median error is kept ("early stopping"
by model selection), which guards against overfitting.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from ml.evaluation.metrics import geo_metrics
from ml.geo.geocells import Geocells
from ml.models.heads import CellClassifier
from ml.training.data import SplitData


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    hidden: int = 0
    dropout: float = 0.0
    seed: int = 42
    # Optional geographic soft labels: target mass on cell c proportional to
    # exp(-dist(true location, centroid c) / geo_tau_km). 0 disables.
    geo_tau_km: float = 0.0
    class_balance: float = 0.0  # 0 = off; 1 = full inverse-frequency weighting of countries
    extra: dict = field(default_factory=dict)


@torch.no_grad()
def predict_cells(model: CellClassifier, x: np.ndarray, device: str, top_k: int = 5,
                  batch: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Top-k cell ids and their softmax probabilities."""
    model.eval()
    ids, probs = [], []
    for s in range(0, len(x), batch):
        logits = model(torch.from_numpy(x[s:s + batch]).to(device))
        p, i = logits.softmax(dim=1).topk(top_k, dim=1)
        ids.append(i.cpu().numpy())
        probs.append(p.cpu().numpy())
    return np.concatenate(ids), np.concatenate(probs)


def evaluate_classifier(model, cells: Geocells, data: SplitData, device: str) -> dict:
    top_ids, _ = predict_cells(model, data.x, device, top_k=1)
    plat, plon = cells.centroid(top_ids[:, 0])
    return geo_metrics(plat, plon, data.lat, data.lon, cells.country(top_ids[:, 0]), data.country)


def _batch_soft_targets(xyz: torch.Tensor, centroids_xyz: torch.Tensor, tau_km: float) -> torch.Tensor:
    """Geographic soft labels for one batch, computed on the fly.

    Precomputing them for every image would need N x C floats (6.5 GB for
    270k images x 6k cells), so each batch gets softmax(-distance / tau).
    """
    from ml.geo.distance import EARTH_RADIUS_KM

    dist = torch.arccos((xyz @ centroids_xyz.T).clamp(-1, 1)) * EARTH_RADIUS_KM
    return torch.softmax(-dist / tau_km, dim=1)


def train_classifier(cells: Geocells, train: SplitData, val: SplitData, cfg: TrainConfig,
                     writer: SummaryWriter | None = None, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    y = torch.from_numpy(cells.assign(train.lat, train.lon))
    x = torch.from_numpy(train.x)
    use_soft = cfg.geo_tau_km > 0
    if use_soft:
        from ml.geo.distance import latlon_to_xyz

        pts_xyz = torch.from_numpy(latlon_to_xyz(train.lat, train.lon)).float()
        centroids_xyz = torch.from_numpy(latlon_to_xyz(cells.classes["lat"].to_numpy(),
                                                       cells.classes["lon"].to_numpy())).float().to(device)

    # Optional per-sample weights that down-weight over-represented countries.
    sample_w = None
    if cfg.class_balance > 0:
        _, inv, counts = np.unique(train.country.astype(str), return_inverse=True, return_counts=True)
        w = (1.0 / counts[inv]) ** cfg.class_balance
        sample_w = torch.from_numpy((w / w.mean()).astype(np.float32))

    model = CellClassifier(x.shape[1], cells.num_classes, cfg.hidden, cfg.dropout).to(device)
    model.set_normalisation(x.mean(0).to(device), x.std(0).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * int(np.ceil(len(x) / cfg.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
    ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing, reduction="none")

    best, best_state, history = None, None, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = torch.from_numpy(rng.permutation(len(x)))
        total = 0.0
        for s in range(0, len(x), cfg.batch_size):
            b = perm[s:s + cfg.batch_size]
            logits = model(x[b].to(device))
            target = (_batch_soft_targets(pts_xyz[b].to(device), centroids_xyz, cfg.geo_tau_km)
                      if use_soft else y[b].to(device))
            loss = ce(logits, target)
            if sample_w is not None:
                loss = loss * sample_w[b].to(device)
            loss = loss.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        val_m = evaluate_classifier(model, cells, val, device)
        val_m.update(epoch=epoch, train_loss=total / len(x), seconds=time.perf_counter() - t0)
        history.append(val_m)
        if writer is not None:
            writer.add_scalar("train/loss", val_m["train_loss"], epoch)
            for k in ("median_km", "mean_km", "geoscore", "country_acc", "acc@25km", "acc@750km"):
                writer.add_scalar(f"val/{k}", val_m[k], epoch)
        if best is None or val_m["median_km"] < best["median_km"]:
            best, best_state = val_m, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best, history
