from __future__ import annotations

import torch
from torch import nn

from src.models.neural_content.fusion import masked_softmax
from src.models.neural_content.numerics import fp32_matmul, safe_normalize


def recency_positions(mask):
    """Newest valid element is zero, independent of left/right/interspersed padding."""
    return (torch.flip(torch.cumsum(torch.flip(mask.long(), [-1]), -1), [-1]) - 1).clamp_min(
        0
    ) * mask


class UserEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim=256,
        max_history_length=50,
        num_interests=4,
        transformer_layers=2,
        attention_heads=4,
        feedforward_dim=512,
        dropout=0.1,
        user_encoder="multi_interest_attention",
        recency="learnable_position_embedding",
        decay=0.1,
        empty_history="learned_content_prior",
        **kwargs,
    ):
        super().__init__()
        self.mode, self.recency, self.decay = user_encoder, recency, decay
        if self.mode not in [
            "mean_pooling",
            "recency_weighted_pooling",
            "additive_attention",
            "self_attention",
            "multi_interest_attention",
        ]:
            raise ValueError("Invalid user encoder")
        if recency not in ["none", "learnable_position_embedding", "exponential_recency"]:
            raise ValueError("Invalid recency encoding")
        if empty_history not in ["learned_content_prior", "metadata_prior", "baseline_zero_score"]:
            raise ValueError("Invalid empty-history fallback")
        self.empty_history = empty_history
        if max_history_length is None and (
            recency != "none"
            or (
                transformer_layers > 0
                and user_encoder in ["self_attention", "multi_interest_attention"]
            )
        ):
            raise ValueError("Unbounded history requires no positions or history Transformer")
        self.position = nn.Embedding(max_history_length or 1, hidden_dim)
        self.transformer = None
        if transformer_layers > 0 and user_encoder in [
            "self_attention",
            "multi_interest_attention",
        ]:
            layer = nn.TransformerEncoderLayer(
                hidden_dim,
                attention_heads,
                feedforward_dim,
                dropout,
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                layer, transformer_layers, enable_nested_tensor=False
            )
        self.attention = nn.Linear(hidden_dim, 1)
        k = num_interests if user_encoder == "multi_interest_attention" else 1
        self.queries = nn.Parameter(torch.randn(k, hidden_dim) / hidden_dim**0.5)
        # A nonzero unit prior avoids the singular gradient at a zero cosine query.
        self.prior = nn.Parameter(torch.full((hidden_dim,), hidden_dim**-0.5))

    def forward(self, history, mask):
        positions = recency_positions(mask).clamp_max(self.position.num_embeddings - 1)
        values = history
        if self.recency == "learnable_position_embedding":
            values = values + self.position(positions) * mask.unsqueeze(-1)
        values = values * mask.unsqueeze(-1)
        if self.transformer is not None:
            safe = mask.clone()
            safe[:, 0] |= ~safe.any(-1)
            values = self.transformer(values, src_key_padding_mask=~safe)
            values = values * mask.unsqueeze(-1)
        if self.mode == "multi_interest_attention":
            logits = fp32_matmul(self.queries, values.transpose(-1, -2)) / values.shape[-1] ** 0.5
            if self.recency == "exponential_recency":
                logits = logits - self.decay * positions[:, None]
            weights = masked_softmax(logits, mask[:, None, :])
            interests = fp32_matmul(weights, values)
        else:
            logits = torch.zeros_like(mask, dtype=values.dtype)
            if self.mode in ["additive_attention", "self_attention"]:
                logits = self.attention(torch.tanh(values)).squeeze(-1)
            if self.mode == "recency_weighted_pooling" or self.recency == "exponential_recency":
                logits = logits - self.decay * positions
            weights = masked_softmax(logits, mask)
            interests = (weights.unsqueeze(-1) * values).sum(1, keepdim=True)
        empty = ~mask.any(-1)
        fallback = (
            self.prior
            if self.empty_history == "learned_content_prior"
            else torch.zeros_like(self.prior)
        )
        interests = torch.where(empty[:, None, None], fallback[None, None], interests)
        normalized = safe_normalize(interests)
        gram = fp32_matmul(normalized, normalized.transpose(-1, -2))
        k = interests.shape[1]
        offdiag = ~torch.eye(k, device=gram.device, dtype=torch.bool)
        eligible = mask.sum(-1) >= max(k, 2)
        diversity = (
            (gram.square() * offdiag).sum((-1, -2)) / max(k * (k - 1), 1) * eligible
        ).sum() / eligible.sum().clamp_min(1)
        return interests, values, diversity
