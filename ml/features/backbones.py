"""Pretrained image encoders used as frozen feature extractors.

A backbone maps an image to a fixed-length vector (an "embedding"). We never
train these weights in the baseline: the knowledge comes from pretraining, and
only small heads on top of the vectors are trained (transfer learning).

clip_vitb32  OpenCLIP ViT-B/32 trained on LAION-2B image-text pairs. 512-d.
             Same backbone as the OSV-5M paper's ViT-B-32 row, so results
             are comparable.
resnet50     torchvision ResNet-50 trained on ImageNet-1k classification,
             with the final classification layer removed. 2048-d.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn


@dataclass
class Backbone:
    name: str
    model: nn.Module
    preprocess: Callable  # PIL image -> tensor (C, H, W), exactly what the model was trained with
    dim: int
    encode: Callable[[torch.Tensor], torch.Tensor]


class CropTopThen:
    """Keep only the top `fraction` of the image height, then apply `preprocess`.

    Dashcam frames often show the vehicle's bonnet or a mount at the bottom;
    those pixels identify the photographer, not the place (Phase 2, D13).
    A class (not a lambda) so DataLoader workers on Windows can pickle it.
    """

    def __init__(self, fraction: float, preprocess: Callable):
        self.fraction = fraction
        self.preprocess = preprocess

    def __call__(self, im):
        w, h = im.size
        return self.preprocess(im.crop((0, 0, w, int(round(h * self.fraction)))))


def load_backbone(name: str, device: str = "cpu") -> Backbone:
    # Variant "<base>_top75" = same model, applied to the top 75% of the frame.
    if name.endswith("_top75"):
        base = load_backbone(name[: -len("_top75")], device)
        return Backbone(name, base.model, CropTopThen(0.75, base.preprocess), base.dim, base.encode)

    # Fine-tuned encoder from scripts/finetune.py: "ft_<run name>".
    if name.startswith("ft_"):
        import open_clip
        import yaml

        from ml.training.data import EXPERIMENTS_DIR
        from ml.training.finetune import eval_transform

        run = EXPERIMENTS_DIR / name[3:]
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        model = open_clip.create_model("ViT-B-32", pretrained=None)
        state = torch.load(run / "checkpoints" / "visual.pt", map_location="cpu")
        model.visual.load_state_dict({k: v.float() for k, v in state.items()})
        visual = model.visual.to(device).eval()
        crop = cfg.get("finetune", {}).get("crop_top", 0.75)
        return Backbone(name, visual, eval_transform(crop), 512, visual)

    if name == "clip_vitb32":
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        model = model.to(device).eval()
        return Backbone(name, model, preprocess, 512, model.encode_image)

    if name == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.fc = nn.Identity()  # keep the 2048-d pooled features, drop the 1000-class layer
        model = model.to(device).eval()
        return Backbone(name, model, weights.transforms(), 2048, model)

    raise ValueError(f"unknown backbone {name!r}; choose clip_vitb32 or resnet50")
