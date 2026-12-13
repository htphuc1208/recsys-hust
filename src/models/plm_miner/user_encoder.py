"""MINER Multi-Interest User Encoder (Li et al., Findings ACL 2022).

Given history news embeddings ``H [B, L, D]`` and candidate embeddings ``C [B, N, D]``:

1. **Poly-Attention with Category-Aware Weighting** (MINER Eq. 1–2, Eq. 5):
   ``K`` learnable interest codes ``c_k`` extract ``K`` user interest vectors over the
   reading history, biased toward history articles sharing the candidate's category:
   ``alpha_{n,k,j} = softmax_j(c_k^T tanh(W_p h_j) + lambda * cos(b(cat_j), b(cat_n)))``.
2. **Target-Aware Interest Aggregation** (MINER-weighted, §3.3):
   Scores ``s_k = u_k^T e_c`` are weighted by candidate affinity
   ``w_k = softmax_k(u_k^T GELU(W_e e_c))``, yielding ``s_miner = sum_k w_k s_k``.
3. **Disagreement Regularization** (MINER Eq. 3):
   Penalizes positive pairwise cosine similarity among distinct interest vectors so
   the ``K`` interests specialize across distinct topics.
4. **Content Prior Bias** (optional, 1 linear projection ``w_b^T e_c``):
   Captures intrinsic content clickability directly from the PLM vector, ensuring
   meaningful scores even for cold-start users with empty reading history (no NaN,
   no flat-zero ties).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MINERUserEncoder(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_interests: int = 16,
        num_categories: int = 0,
        category_dim: int = 64,
        content_prior: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.num_interests = num_interests
        self.dropout = nn.Dropout(dropout)
        self.codes = nn.Parameter(torch.randn(num_interests, dim) * 0.02)
        self.poly_proj = nn.Linear(dim, dim)
        self.interest_query = nn.Linear(dim, dim)  # MINER-weighted: W_e

        if num_categories > 0:
            # index 0 = unknown category (zero vector -> cosine 0, i.e. no bias)
            self.category_embedding: nn.Embedding | None = nn.Embedding(
                num_categories + 1, category_dim, padding_idx=0
            )
            self.category_lambda: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
        else:
            self.category_embedding = None
            self.category_lambda = None

        self.content_prior: nn.Linear | None = (
            nn.Linear(dim, 1, bias=False) if content_prior else None
        )

    def _poly_logits(self, history: torch.Tensor) -> torch.Tensor:
        return torch.einsum("kd,bld->bkl", self.codes, torch.tanh(self.poly_proj(history)))

    def base_interests(self, history: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Candidate-independent poly-attention interests ``[B, K, D]`` (MINER Eq. 1–2)."""
        logits = self._poly_logits(history)
        logits = logits.masked_fill(~valid.unsqueeze(1), torch.finfo(logits.dtype).min)
        alpha = torch.softmax(logits, dim=-1) * valid.unsqueeze(1).to(logits.dtype)
        return torch.einsum("bkl,bld->bkd", alpha, history)

    def _category_bias(
        self, history_categories: torch.Tensor | None, candidate_categories: torch.Tensor | None
    ) -> torch.Tensor | None:
        if (
            self.category_embedding is None
            or self.category_lambda is None
            or history_categories is None
            or candidate_categories is None
        ):
            return None
        hist = F.normalize(self.category_embedding(history_categories.clamp_min(0)), dim=-1)
        cand = F.normalize(self.category_embedding(candidate_categories.clamp_min(0)), dim=-1)
        return self.category_lambda * torch.einsum("bnc,blc->bnl", cand, hist)  # [B, N, L]

    def _poly_score(
        self,
        history: torch.Tensor,
        valid: torch.Tensor,
        candidates: torch.Tensor,
        base: torch.Tensor,
        category_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.dim)
        if category_bias is None:
            scores = torch.einsum("bnd,bkd->bnk", candidates, base) * scale
            query = F.gelu(self.interest_query(candidates))
            pick = torch.softmax(torch.einsum("bnd,bkd->bnk", query, base) * scale, dim=-1)
            return (pick * scores).sum(-1)

        logits = self._poly_logits(history).unsqueeze(1) + category_bias.unsqueeze(2)
        hidden = ~valid[:, None, None, :]
        logits = logits.masked_fill(hidden, torch.finfo(logits.dtype).min)
        alpha = torch.softmax(logits, dim=-1).masked_fill(hidden, 0.0)
        # Factor out the D dot product before weighting by alpha: algebraically identical to
        # materializing [B, N, K, D] = alpha @ history, with ~10x fewer flops and much lower RAM.
        cand_hist = torch.einsum("bnd,bld->bnl", candidates, history) * scale
        scores = torch.einsum("bnkl,bnl->bnk", alpha, cand_hist)
        query = F.gelu(self.interest_query(candidates))
        query_hist = torch.einsum("bnd,bld->bnl", query, history) * scale
        pick = torch.softmax(torch.einsum("bnkl,bnl->bnk", alpha, query_hist), dim=-1)
        return (pick * scores).sum(-1)

    def forward(
        self,
        history: torch.Tensor,
        mask: torch.Tensor,
        candidates: torch.Tensor,
        history_categories: torch.Tensor | None = None,
        candidate_categories: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(scores [B, N], disagreement scalar)``."""
        valid = mask.bool()
        has_history = valid.any(dim=1)
        hist = self.dropout(history) * valid.unsqueeze(-1).to(history.dtype)

        base = self.base_interests(hist, valid)
        category_bias = self._category_bias(history_categories, candidate_categories)
        s_poly = self._poly_score(hist, valid, candidates, base, category_bias)
        scores = s_poly * has_history.to(s_poly.dtype).unsqueeze(1)

        if self.content_prior is not None:
            scores = scores + self.content_prior(candidates).squeeze(-1)

        return scores, self.disagreement(base, has_history)

    @staticmethod
    def disagreement(interests: torch.Tensor, has_history: torch.Tensor) -> torch.Tensor:
        """Mean positive pairwise cosine between distinct interest vectors (MINER Eq. 3)."""
        if not bool(has_history.any()):
            return interests.sum() * 0.0
        normed = F.normalize(interests[has_history].float(), dim=-1)
        cosine = torch.einsum("bkd,bjd->bkj", normed, normed)
        k = cosine.shape[-1]
        off_diagonal = cosine.masked_select(
            ~torch.eye(k, dtype=torch.bool, device=cosine.device).unsqueeze(0).expand_as(cosine)
        )
        return F.relu(off_diagonal).mean()
