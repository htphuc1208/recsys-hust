from __future__ import annotations

import torch
from torch import nn


def masked_softmax(scores, mask, dim=-1):
    scores = scores.float()
    mask = mask.bool()
    masked = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(masked, dim=dim) * mask
    return weights / weights.sum(dim=dim, keepdim=True).clamp_min(1e-12)


class AdaptiveFusion(nn.Module):
    def __init__(self, dimension, groups, mode="attention_fusion"):
        super().__init__()
        self.mode = mode
        self.logits = nn.Parameter(torch.zeros(groups))
        self.attention = nn.Sequential(
            nn.Linear(dimension, dimension), nn.Tanh(), nn.Linear(dimension, 1)
        )
        self.concat = nn.Linear(groups * dimension, dimension)
        if mode not in ["weighted_sum", "concatenation", "gated_fusion", "attention_fusion"]:
            raise ValueError("Unknown feature fusion mode")

    def forward(self, features, mask):
        features = features * mask.unsqueeze(-1)
        if self.mode == "concatenation":
            weights = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
            result = self.concat(features.flatten(-2))
        else:
            logits = self.logits.expand(mask.shape)
            if self.mode in ["attention_fusion", "gated_fusion"]:
                logits = logits + self.attention(features).squeeze(-1)
            if self.mode == "gated_fusion":
                weights = torch.sigmoid(logits.float()) * mask
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
            else:
                weights = masked_softmax(logits, mask)
            result = (features * weights.unsqueeze(-1)).sum(-2)
        return result * mask.any(-1, keepdim=True), weights
