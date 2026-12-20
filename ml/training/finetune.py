"""Partial fine-tuning of the CLIP image encoder for geolocation.

What is trained
---------------
CLIP ViT-B/32 has 12 transformer blocks. We unfreeze only the LAST block (plus
the final layer norm and projection) and train it jointly with the geocell
head. Everything else stays frozen.

Why only the last block?
  * 4 GB of VRAM: gradients and optimizer state are only needed for ~7M of the
    ~88M parameters, and frozen blocks need no stored activations.
  * Early blocks hold generic visual features (edges, textures) that transfer
    as-is; the last block decides which high-level cues end up in the
    embedding, which is where "road markings, vegetation, architecture" vs
    "this car's bonnet" gets weighted.
  * The OSV-5M paper found unfreezing the last block to be an efficient
    alternative to full fine-tuning.

Augmentations (training only)
-----------------------------
  * keep the top 75% of the frame (removes most dashcam bonnets/mounts)
  * random resized crop and mild colour jitter: the model cannot rely on exact
    framing or a camera's colour rendition, both photographer signatures
  * NO horizontal flip: driving side and text direction are geographic cues.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ml.datasets.osv5m import OSV5M_ROOT
from ml.evaluation.metrics import geo_metrics
from ml.features.backbones import CropTopThen
from ml.geo.distance import EARTH_RADIUS_KM, latlon_to_xyz
from ml.geo.geocells import Geocells
from ml.models.heads import CellClassifier

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class FinetuneConfig:
    epochs: int = 3
    batch_size: int = 64
    lr_backbone: float = 1e-5
    lr_head: float = 1e-4
    weight_decay: float = 0.05
    geo_tau_km: float = 40.0
    crop_top: float = 0.75
    workers: int = 6
    seed: int = 42
    max_train_images: int | None = None  # for quick smoke tests


def train_transform(crop_top: float):
    aug = T.Compose([
        T.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.75, 1.333),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    return CropTopThen(crop_top, aug) if crop_top < 1 else aug


def eval_transform(crop_top: float):
    base = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    return CropTopThen(crop_top, base) if crop_top < 1 else base


class GeoImages(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.lat = df["latitude"].to_numpy(np.float32)
        self.lon = df["longitude"].to_numpy(np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(OSV5M_ROOT / self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.lat[i], self.lon[i]


class GeoCLIP(nn.Module):
    """CLIP image encoder -> L2-normalised embedding -> geocell logits."""

    def __init__(self, visual: nn.Module, head: CellClassifier):
        super().__init__()
        self.visual = visual
        self.head = head

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.visual(x), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x).float())


def freeze_all_but_last_block(visual: nn.Module) -> list[nn.Parameter]:
    for p in visual.parameters():
        p.requires_grad = False
    trainable = list(visual.transformer.resblocks[-1].parameters()) + list(visual.ln_post.parameters())
    if isinstance(visual.proj, nn.Parameter):
        trainable.append(visual.proj)
    for p in trainable:
        p.requires_grad = True
    return trainable


def soft_targets(lat: torch.Tensor, lon: torch.Tensor, centroids_xyz: torch.Tensor, tau_km: float) -> torch.Tensor:
    """Geographic soft labels computed on the GPU per batch: softmax(-distance / tau)."""
    lat_r, lon_r = torch.deg2rad(lat), torch.deg2rad(lon)
    p = torch.stack([torch.cos(lat_r) * torch.cos(lon_r), torch.cos(lat_r) * torch.sin(lon_r), torch.sin(lat_r)], 1)
    dist = torch.arccos((p @ centroids_xyz.T).clamp(-1, 1)) * EARTH_RADIUS_KM
    return torch.softmax(-dist / tau_km, dim=1)


@torch.no_grad()
def evaluate(model: GeoCLIP, loader: DataLoader, cells: Geocells, device: str,
             true_country: np.ndarray) -> tuple[dict, np.ndarray]:
    model.eval()
    preds, embs = [], []
    for x, _, _ in loader:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            e = model.embed(x.to(device, non_blocking=True))
            logits = model.head(e.float())
        preds.append(logits.argmax(1).cpu().numpy())
        embs.append(e.float().cpu().numpy().astype(np.float16))
    pred = np.concatenate(preds)
    ds = loader.dataset
    plat, plon = cells.centroid(pred)
    return geo_metrics(plat, plon, ds.lat, ds.lon, cells.country(pred), true_country), np.concatenate(embs)


def finetune(model: GeoCLIP, cells: Geocells, train_df: pd.DataFrame, val_df: pd.DataFrame,
             cfg: FinetuneConfig, device: str, writer=None, log=print):
    torch.manual_seed(cfg.seed)
    if cfg.max_train_images:
        train_df = train_df.sample(n=min(cfg.max_train_images, len(train_df)), random_state=cfg.seed)

    train_loader = DataLoader(GeoImages(train_df, train_transform(cfg.crop_top)), batch_size=cfg.batch_size,
                              shuffle=True, num_workers=cfg.workers, pin_memory=False, drop_last=True,
                              persistent_workers=False)
    val_loader = DataLoader(GeoImages(val_df, eval_transform(cfg.crop_top)), batch_size=256,
                            num_workers=cfg.workers, pin_memory=False, persistent_workers=False)
    # Windows-specific choices (both crashed the first full runs):
    #  * pin_memory off: two loaders with pinned memory -> "CUDA error: resource already mapped"
    #  * workers not persistent: 2 x 6 live worker processes, each importing torch,
    #    exhausted the Windows commit limit (error 1455, "paging file too small").
    #    Non-persistent workers mean only one loader's workers exist at a time.
    val_country = val_df["country"].to_numpy(dtype=object)

    backbone_params = freeze_all_but_last_block(model.visual)
    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": cfg.lr_backbone},
        {"params": model.head.parameters(), "lr": cfg.lr_head},
    ], weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg.lr_backbone, cfg.lr_head],
                                                total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    centroids = torch.from_numpy(latlon_to_xyz(cells.classes["lat"].to_numpy(),
                                               cells.classes["lon"].to_numpy())).float().to(device)

    m0, _ = evaluate(model, val_loader, cells, device, val_country)
    log(f"epoch 0 (before fine-tuning): val median {m0['median_km']:.0f} km, country {m0['country_acc']:.3f}")
    best, best_state, history = m0 | {"epoch": 0}, copy.deepcopy(model.state_dict()), [m0 | {"epoch": 0}]

    step = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        model.visual.eval()  # no dropout/batchnorm in CLIP, but keep frozen parts deterministic
        t0, total, seen = time.perf_counter(), 0.0, 0
        for x, lat, lon in train_loader:
            x = x.to(device, non_blocking=True)
            target = soft_targets(lat.to(device), lon.to(device), centroids, cfg.geo_tau_km)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(x)
            loss = torch.sum(-target * torch.log_softmax(logits.float(), dim=1), dim=1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(x)
            seen += len(x)
            step += 1
            if writer is not None and step % 50 == 0:
                writer.add_scalar("train/loss", loss.item(), step)
            if step % 500 == 0:
                log(f"  epoch {epoch} step {step}/{steps} loss {total / seen:.3f} "
                    f"({seen / (time.perf_counter() - t0):.0f} img/s)")
        m, _ = evaluate(model, val_loader, cells, device, val_country)
        m.update(epoch=epoch, train_loss=total / seen, epoch_seconds=time.perf_counter() - t0)
        history.append(m)
        if writer is not None:
            for k in ("median_km", "mean_km", "country_acc", "acc@25km", "geoscore"):
                writer.add_scalar(f"val/{k}", m[k], epoch)
        log(f"epoch {epoch}: val median {m['median_km']:.0f} km, country {m['country_acc']:.3f}, "
            f"@25km {m['acc@25km']:.3f}, {m['epoch_seconds'] / 60:.1f} min")
        if m["median_km"] < best["median_km"]:
            best, best_state = m, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best, history
