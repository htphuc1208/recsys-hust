from __future__ import annotations

import torch
from torch import nn

from src.models.neural_content.fusion import masked_softmax


class EntityEncoder(nn.Module):
    def __init__(
        self,
        entity_dim,
        type_count,
        dimension,
        type_dim=16,
        source_dim=8,
        pooling="attention",
        metadata=True,
    ):
        super().__init__()
        self.pooling, self.metadata = pooling, metadata
        self.types = nn.Embedding(type_count, type_dim, padding_idx=0)
        self.sources = nn.Embedding(3, source_dim, padding_idx=0)
        extra = type_dim + source_dim + 7 if metadata else 0
        self.project = nn.Sequential(
            nn.Linear(entity_dim + extra, 128), nn.GELU(), nn.Linear(128, dimension)
        )
        self.attention = nn.Linear(dimension, 1)
        if pooling not in ["mean", "confidence", "attention"]:
            raise ValueError("Invalid entity pooling")

    def forward(self, features):
        mask = features["mask"]
        vectors = features["vectors"] * features["vector_mask"].unsqueeze(-1)
        if self.metadata:
            types = features["types"]
            types = torch.where((types >= 0) & (types < self.types.num_embeddings), types, 1)
            values = torch.cat(
                [
                    vectors,
                    self.types(types),
                    self.sources(features["sources"]),
                    features["metadata"],
                    features["vector_mask"].unsqueeze(-1),
                ],
                dim=-1,
            )
        else:
            values = vectors
            mask = mask & features["vector_mask"]
        values = self.project(values)
        if self.pooling == "attention":
            weights = masked_softmax(self.attention(torch.tanh(values)).squeeze(-1), mask)
        elif self.pooling == "confidence":
            # Missing confidence uses uniform weight rather than silently discarding entity.
            weights = (
                torch.where(features["metadata"][..., 1].bool(), features["metadata"][..., 0], 1.0)
                * mask
            )
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        else:
            weights = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
        return (values * weights.unsqueeze(-1)).sum(-2), mask.any(-1)
