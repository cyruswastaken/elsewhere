"""Prediction heads trained on top of frozen embeddings."""

from __future__ import annotations

import torch
from torch import nn


class CellClassifier(nn.Module):
    """Embedding -> logits over geocells.

    hidden == 0  : a single linear layer ("linear probe"). Tests how much location
                   information is linearly readable from the frozen features.
    hidden > 0   : one hidden layer MLP (Linear -> GELU -> Dropout -> Linear),
                   able to combine features non-linearly.

    Inputs are standardised with the training-set mean/std, stored as buffers
    so they travel with the checkpoint and inference uses identical scaling.
    """

    def __init__(self, dim: int, num_classes: int, hidden: int = 0, dropout: float = 0.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        if hidden > 0:
            self.net = nn.Sequential(
                nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, num_classes)
            )
        else:
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def set_normalisation(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)
