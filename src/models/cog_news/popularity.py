"""Time-aware news popularity (PP-Rec, Qi et al., ACL 2021) for cold-start news.

86% of MIND-Large Test candidates never appear in training, so a purely personalized
matching score has nothing collaborative to lean on for them. PP-Rec adds a *popularity*
score predicted from the news content and its recency, and lets a user-specific gate
decide how much each user relies on it:

    p_content = MLP_c(n)                     (clickability predicted from the text)
    p_recency = MLP_r(r),  r = Emb(bucket(age))
    θ         = σ(W_θ [n ; r])               p = θ · p_content + (1 − θ) · p_recency
    η(u)      = σ(w_η · u + b_η)             s = (1 − η) · s_personal + η · p

Deviation from the paper: PP-Rec also uses a near-real-time CTR term, which needs the
labels of the impressions just before the prediction time; those do not exist for MIND
Test, so it is dropped (the CA-Gate popularity branch covers train-click popularity).

MIND has no publish time, so the age of a news item at an impression is measured from
the first impression log in which it was shown (label-free, and causal because that
first appearance is never later than the impression being scored).
"""

from __future__ import annotations

import torch
import torch.nn as nn

NEVER_SEEN = 2**62  # first-seen sentinel for news that never appears in impression logs


def recency_bucket(age_seconds: torch.Tensor, num_buckets: int) -> torch.Tensor:
    """Bucket 0 = unknown age; 1.. = half-octave buckets of the age in hours."""
    hours = age_seconds.to(torch.float32).clamp_min(0.0) / 3600.0
    bucket = (1 + torch.floor(2.0 * torch.log2(1.0 + hours))).long()
    bucket = bucket.clamp(1, max(1, num_buckets - 1))
    return torch.where(age_seconds >= 0, bucket, torch.zeros_like(bucket))


def candidate_recency(
    first_seen: torch.Tensor, items: torch.Tensor, times: torch.Tensor, num_buckets: int
) -> torch.Tensor:
    """Recency bucket of every candidate ``items [B, N]`` at its row's time ``times [B]``.

    Unknown impression time (< 0), padding ids and never-seen news map to bucket 0, as do
    news first shown *after* the row's time (possible for in-batch negatives).
    """
    seen = first_seen[items.clamp(0, first_seen.numel() - 1)]
    times = times.to(seen.dtype).unsqueeze(1).expand_as(seen)
    age = times - seen
    unknown = (times < 0) | (seen >= NEVER_SEEN) | (items < 0)
    age = torch.where(unknown, torch.full_like(age, -1), age)
    return recency_bucket(age, num_buckets)


class TimeAwarePopularity(nn.Module):
    """``p = θ · MLP_c(n) + (1 − θ) · MLP_r(Emb(bucket))`` with a content/recency gate θ."""

    def __init__(
        self,
        dim: int,
        num_buckets: int = 32,
        recency_dim: int = 64,
        hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_buckets = num_buckets
        self.recency = nn.Embedding(num_buckets, recency_dim)
        self.content = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.recency_head = nn.Sequential(
            nn.Linear(recency_dim, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1)
        )
        self.gate = nn.Linear(dim + recency_dim, 1)

    def forward(
        self, candidates: torch.Tensor, buckets: torch.Tensor | None = None
    ) -> torch.Tensor:
        if buckets is None:
            buckets = torch.zeros(candidates.shape[:-1], dtype=torch.long, device=candidates.device)
        recency = self.recency(buckets).to(candidates.dtype)
        p_content = self.content(candidates).squeeze(-1)
        p_recency = self.recency_head(recency).squeeze(-1)
        theta = torch.sigmoid(self.gate(torch.cat([candidates, recency], dim=-1))).squeeze(-1)
        return theta * p_content + (1.0 - theta) * p_recency
