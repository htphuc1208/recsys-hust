from __future__ import annotations

import torch
from torch import nn

from src.models.neural_content.numerics import safe_cosine


class RankingHead(nn.Module):
    def __init__(self, dimension, extra_dim=0, mode="learned_mlp", dropout=0.1):
        super().__init__()
        self.mode = mode
        if mode not in ["dot_product", "cosine_similarity", "learned_mlp"]:
            raise ValueError("Invalid ranking head")
        self.mlp = nn.Sequential(
            nn.Linear(dimension * 4 + extra_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, user, candidate, extra):
        if self.mode == "dot_product":
            return (user.float() * candidate.float()).sum(-1) / candidate.shape[-1] ** 0.5
        if self.mode == "cosine_similarity":
            return safe_cosine(user, candidate)
        return self.mlp(
            torch.cat(
                [user, candidate, user * candidate, torch.abs(user - candidate), extra], dim=-1
            )
        ).squeeze(-1)
