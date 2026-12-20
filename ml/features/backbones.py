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


def load_backbone(name: str, device: str = "cpu") -> Backbone:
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
