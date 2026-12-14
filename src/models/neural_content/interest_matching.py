from __future__ import annotations

import torch
from torch import nn

from src.models.neural_content.fusion import masked_softmax
from src.models.neural_content.numerics import fp32_matmul


class CandidateMatcher(nn.Module):
    def __init__(
        self, dimension, mode="learnable_interest_attention", candidate_history_attention=False
    ):
        super().__init__()
        self.mode, self.use_history = mode, candidate_history_attention
        self.query = nn.Linear(dimension, dimension, bias=False)
        if mode not in [
            "mean_interest_score",
            "max_interest_score",
            "softmax_interest_score",
            "learnable_interest_attention",
        ]:
            raise ValueError("Invalid candidate matcher")

    def forward(self, candidates, interests, history, history_mask):
        similarity = (
            fp32_matmul(candidates, interests.transpose(-1, -2)) / candidates.shape[-1] ** 0.5
        )
        if self.mode == "mean_interest_score":
            weights = torch.ones_like(similarity) / interests.shape[1]
        elif self.mode == "max_interest_score":
            weights = torch.nn.functional.one_hot(similarity.argmax(-1), interests.shape[1]).to(
                candidates.dtype
            )
        else:
            logits = (
                similarity
                if self.mode == "softmax_interest_score"
                else fp32_matmul(self.query(candidates), interests.transpose(-1, -2))
                / candidates.shape[-1] ** 0.5
            )
            weights = torch.softmax(logits.float(), dim=-1)
        user = fp32_matmul(weights, interests)
        stats = torch.stack(
            [similarity.mean(-1), similarity.max(-1).values, (similarity * weights).sum(-1)], dim=-1
        )
        history_score = torch.zeros_like(similarity[..., 0])
        if self.use_history:
            logits = (
                fp32_matmul(candidates, history.transpose(-1, -2)) / candidates.shape[-1] ** 0.5
            )
            attention = masked_softmax(logits, history_mask[:, None, :])
            context = fp32_matmul(attention, history)
            history_score = (context.float() * candidates.float()).sum(-1) / candidates.shape[
                -1
            ] ** 0.5
            user = (user + context) / 2
        return user, torch.cat([stats, history_score.unsqueeze(-1)], dim=-1)
