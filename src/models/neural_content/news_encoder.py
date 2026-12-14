from __future__ import annotations

import torch
from torch import nn

from src.models.neural_content.entity_encoder import EntityEncoder
from src.models.neural_content.fusion import AdaptiveFusion


class Projection(nn.Module):
    def __init__(self, input_dim, dimension, dropout, mode="linear"):
        super().__init__()
        self.mode = mode
        if mode == "none":
            if input_dim != dimension:
                raise ValueError("No projection requires hidden_dim == semantic_dim")
            self.layers = nn.Identity()
        elif mode == "mlp":
            self.layers = nn.Sequential(
                nn.Linear(input_dim, dimension), nn.GELU(), nn.Linear(dimension, dimension)
            )
        elif mode in ["linear", "residual"]:
            self.layers = nn.Linear(input_dim, dimension)
        else:
            raise ValueError("Invalid projection mode")
        self.residual = nn.Linear(dimension, dimension) if mode == "residual" else None
        self.norm = nn.LayerNorm(dimension) if mode != "none" else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, value):
        value = self.layers(value)
        if self.residual is not None:
            value = value + self.residual(torch.nn.functional.gelu(value))
        return self.dropout(self.norm(value))


class NewsEncoder(nn.Module):
    def __init__(
        self,
        semantic_dim,
        category_count,
        subcategory_count,
        type_count,
        entity_dim=100,
        hidden_dim=256,
        dropout=0.1,
        groups=None,
        fusion="attention_fusion",
        projection="linear",
        shared_projection=False,
        entity_pooling="attention",
        entity_metadata=True,
        normalize_metadata_groups=False,
        **kwargs,
    ):
        super().__init__()
        self.groups = groups or [
            "title",
            "abstract",
            "category",
            "subcategory",
            "title_entities",
            "abstract_entities",
        ]
        allowed = {
            "title",
            "abstract",
            "category",
            "subcategory",
            "title_entities",
            "abstract_entities",
        }
        if not self.groups or not set(self.groups) <= allowed:
            raise ValueError("Invalid news feature groups")
        self.title = Projection(semantic_dim, hidden_dim, dropout, projection)
        self.abstract = (
            self.title
            if shared_projection
            else Projection(semantic_dim, hidden_dim, dropout, projection)
        )
        self.category = nn.Embedding(category_count, 32, padding_idx=0)
        self.subcategory = nn.Embedding(subcategory_count, 64, padding_idx=0)
        self.category_project = nn.Linear(32, hidden_dim)
        self.subcategory_project = nn.Linear(64, hidden_dim)
        self.entity = EntityEncoder(
            entity_dim, type_count, hidden_dim, pooling=entity_pooling, metadata=entity_metadata
        )
        self.fusion = AdaptiveFusion(hidden_dim, len(self.groups), fusion)
        self.metadata_norms = nn.ModuleDict(
            {
                group: nn.LayerNorm(hidden_dim)
                for group in self.groups
                if normalize_metadata_groups and group not in ["title", "abstract"]
            }
        )
        self.metadata_dropout = nn.Dropout(dropout)

    def forward(self, features):
        values, masks = [], []
        for group in self.groups:
            if group in ["title", "abstract"]:
                if group not in features:
                    raise ValueError(f"Missing semantic field required by model: {group}")
                value, mask = getattr(self, group)(features[group]), features[group + "_mask"]
            elif group in ["category", "subcategory"]:
                ids = features[group]
                embedding = getattr(self, group)
                ids = torch.where((ids >= 0) & (ids < embedding.num_embeddings), ids, 1)
                value = getattr(self, group + "_project")(embedding(ids))
                # 0=padding, 1=unknown: neither carries a fitted content category.
                mask = ids > 1
            else:
                value, mask = self.entity(features[group])
            if group in self.metadata_norms:
                value = self.metadata_dropout(self.metadata_norms[group](value))
            values.append(value)
            masks.append(mask)
        value, weights = self.fusion(torch.stack(values, dim=-2), torch.stack(masks, dim=-1))
        return value * features["valid"].unsqueeze(-1), weights
