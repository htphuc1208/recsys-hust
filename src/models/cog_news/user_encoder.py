"""MI-CASRec: Multi-Interest, Candidate-Aware sequential user encoder (+ PP-Rec popularity).

Given history embeddings ``H0 [B, L, D]`` (left-aligned, oldest → newest, padded) and
candidate embeddings ``C [B, N, D]``:

1. Transformer over ``H0 + recency_embedding`` → contextual states ``H`` (bidirectional:
   the model scores candidates given the *whole* history, it does not predict every next
   click as SASRec does, so a causal mask would only remove information).
2. Poly attention (MINER, Li et al. Findings-ACL 2022, Eq. 1–2) — ``K`` learnable codes
   ``c_k`` attend over ``H``: ``w_j = softmax_j(c_kᵀ tanh(W h_j) + λ·cos(b_j, b_c))``.
   The second term is MINER's *category-aware attention weighting* (Eq. 5), with learned
   category embeddings ``b`` instead of frozen GloVe vectors; it makes the interests
   candidate-specific. Interest scores ``s_k = e_kᵀ c`` are aggregated with MINER's best
   variant, *target-aware attention*: ``s = Σ_k softmax_k(e_kᵀ gelu(W_e c)) · s_k``.
   Disagreement regularization keeps interests distinct (see ``disagreement``).
3. Candidate-aware target attention (DIN-style) with a learnable recency decay::

       α_t(c) ∝ exp(⟨W_q c, W_k h_t⟩ / √D − γ · log(1 + L_valid − 1 − t))

4. Long-term user residual (LSTUR-style) ``r_u`` with user-ID dropout during training so
   the model never depends on it (25.7% of Dev users are cold).
5. Optional PP-Rec popularity (``popularity.py``): ``s = (1 − η(u)) s_personal + η(u) p``.

Rows with an empty history never produce NaN: their sequence terms are exactly 0, leaving
the user residual and the popularity score.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cog_news.popularity import TimeAwarePopularity


class MICASRecUserEncoder(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        max_len: int = 50,
        layers: int = 2,
        heads: int = 8,
        num_interests: int = 16,
        num_users: int = 0,
        user_dropout: float = 0.25,
        dropout: float = 0.1,
        num_categories: int = 0,
        category_dim: int = 64,
        popularity: bool = False,
        recency_buckets: int = 32,
    ):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.num_interests = num_interests
        self.user_dropout = user_dropout
        self.recency = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.codes = nn.Parameter(torch.randn(num_interests, dim) * 0.02)
        self.poly_proj = nn.Linear(dim, dim)
        self.interest_query = nn.Linear(dim, dim)  # MINER-weighted: W_e
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.log_gamma = nn.Parameter(torch.tensor(math.log(0.1)))
        self.user_embedding = nn.Embedding(num_users + 1, dim, padding_idx=0) if num_users else None
        if self.user_embedding is not None:
            nn.init.zeros_(self.user_embedding.weight)
        if num_categories > 0:
            # index 0 = unknown category (zero vector -> cosine 0, i.e. no bias)
            self.category_embedding: nn.Embedding | None = nn.Embedding(
                num_categories + 1, category_dim, padding_idx=0
            )
            self.category_lambda: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
        else:
            self.category_embedding = None
            self.category_lambda = None
        self.popularity: TimeAwarePopularity | None = (
            TimeAwarePopularity(dim, recency_buckets, dropout=dropout) if popularity else None
        )
        self.popularity_gate: nn.Linear | None = nn.Linear(dim, 1) if popularity else None
        self.mix = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))
        self.temperature = nn.Parameter(torch.tensor(1.0))  # legacy aggregation only

    # ------------------------------------------------------------------
    def encode_history(
        self, history: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (states [B, L, D], recency index [B, L], has_history [B])."""
        batch, length, _ = history.shape
        valid = mask.bool()
        lengths = valid.sum(dim=1)
        has_history = lengths > 0
        positions = torch.arange(length, device=history.device).unsqueeze(0)
        recency = (lengths.unsqueeze(1) - 1 - positions).clamp(0, self.max_len - 1)
        x = history + self.recency(recency)
        # Empty rows: unmask one position so attention is defined, zero it afterwards.
        padding = ~valid
        padding[~has_history, 0] = False
        states = self.transformer(x, src_key_padding_mask=padding)
        states = states * valid.unsqueeze(-1).to(states.dtype)
        return states, recency, has_history

    def base_interests(self, states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Candidate-independent poly-attention interests ``[B, K, D]`` (MINER Eq. 1–2)."""
        logits = self._poly_logits(states)
        logits = logits.masked_fill(~valid.unsqueeze(1), torch.finfo(logits.dtype).min)
        alpha = torch.softmax(logits, dim=-1) * valid.unsqueeze(1).to(logits.dtype)
        return torch.einsum("bkl,bld->bkd", alpha, states)

    def _poly_logits(self, states: torch.Tensor) -> torch.Tensor:
        return torch.einsum("kd,bld->bkl", self.codes, torch.tanh(self.poly_proj(states)))

    def _category_bias(
        self, history_categories: torch.Tensor | None, candidate_categories: torch.Tensor | None
    ) -> torch.Tensor | None:
        embedding = getattr(self, "category_embedding", None)
        if embedding is None or history_categories is None or candidate_categories is None:
            return None
        hist = F.normalize(embedding(history_categories.clamp_min(0)), dim=-1)
        cand = F.normalize(embedding(candidate_categories.clamp_min(0)), dim=-1)
        return self.category_lambda * torch.einsum("bnc,blc->bnl", cand, hist)  # [B, N, L]

    def _poly_score(
        self,
        states: torch.Tensor,
        valid: torch.Tensor,
        candidates: torch.Tensor,
        base: torch.Tensor,
        category_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        query_layer = getattr(self, "interest_query", None)
        if category_bias is None:
            scores = torch.einsum("bnd,bkd->bnk", candidates, base)
            if query_layer is None:  # checkpoints trained before the MINER-weighted aggregation
                pick = torch.softmax(scores / self.temperature.clamp_min(0.05), dim=-1)
            else:
                query = F.gelu(query_layer(candidates))
                pick = torch.softmax(torch.einsum("bnd,bkd->bnk", query, base), dim=-1)
            return (pick * scores).sum(-1)

        logits = self._poly_logits(states).unsqueeze(1) + category_bias.unsqueeze(2)
        hidden = ~valid[:, None, None, :]
        logits = logits.masked_fill(hidden, torch.finfo(logits.dtype).min)
        alpha = torch.softmax(logits, dim=-1).masked_fill(hidden, 0.0)
        # Factor out the D dot product before weighting by alpha: algebraically identical to
        # materializing interests [B, N, K, D] = alpha @ states, with ~10x fewer flops on CPU.
        cand_hist = torch.einsum("bnd,bld->bnl", candidates, states)
        scores = torch.einsum("bnkl,bnl->bnk", alpha, cand_hist)
        if query_layer is None:
            pick = torch.softmax(scores / self.temperature.clamp_min(0.05), dim=-1)
        else:
            query = F.gelu(query_layer(candidates))
            query_hist = torch.einsum("bnd,bld->bnl", query, states)
            pick = torch.softmax(torch.einsum("bnkl,bnl->bnk", alpha, query_hist), dim=-1)
        return (pick * scores).sum(-1)

    def forward(
        self,
        history: torch.Tensor,
        mask: torch.Tensor,
        candidates: torch.Tensor,
        user_ids: torch.Tensor | None = None,
        history_categories: torch.Tensor | None = None,
        candidate_categories: torch.Tensor | None = None,
        candidate_recency: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (scores [B, N], disagreement loss scalar)."""
        valid = mask.bool()
        states, recency, has_history = self.encode_history(history, valid)

        base = self.base_interests(states, valid)
        category_bias = self._category_bias(history_categories, candidate_categories)
        s_poly = self._poly_score(states, valid, candidates, base, category_bias)

        # Candidate-aware target attention with recency decay.
        attn = torch.einsum("bnd,bld->bnl", self.query(candidates), self.key(states))
        attn = attn / math.sqrt(self.dim) - self.log_gamma.exp() * torch.log1p(
            recency.to(attn.dtype)
        ).unsqueeze(1)
        # Mask with the *attention* dtype's minimum: under fp16 autocast the logits are half
        # precision while ``states`` may be float32 (float32 min overflows half).
        attn = attn.masked_fill(~valid.unsqueeze(1), torch.finfo(attn.dtype).min)
        alpha = torch.softmax(attn, dim=-1) * valid.unsqueeze(1).to(attn.dtype)
        target_user = torch.einsum("bnl,bld->bnd", alpha, states)
        s_target = (target_user * candidates).sum(-1)

        seq_present = has_history.to(s_poly.dtype).unsqueeze(1)
        scores = self.mix[0] * s_poly * seq_present + self.mix[1] * s_target * seq_present

        residual = None
        if self.user_embedding is not None and user_ids is not None:
            index = (user_ids + 1).clamp(0, self.user_embedding.num_embeddings - 1)
            index = torch.where(user_ids < 0, torch.zeros_like(index), index)
            if self.training and self.user_dropout > 0:
                drop = torch.rand(index.shape, device=index.device) < self.user_dropout
                index = index.masked_fill(drop, 0)
            residual = self.user_embedding(index)
            scores = scores + self.mix[2] * (candidates * residual.unsqueeze(1)).sum(-1)

        popularity = getattr(self, "popularity", None)
        if popularity is not None and self.popularity_gate is not None:
            summary = base.mean(dim=1) * seq_present  # [B, D]; zeros for empty history
            if residual is not None:
                summary = summary + residual
            eta = torch.sigmoid(self.popularity_gate(summary))  # [B, 1]
            scores = (1.0 - eta) * scores + eta * popularity(candidates, candidate_recency)

        return scores, self.disagreement(base, has_history)

    @staticmethod
    def disagreement(interests: torch.Tensor, has_history: torch.Tensor) -> torch.Tensor:
        """Mean positive pairwise cosine between distinct interests.

        MINER (Eq. 3) minimizes the plain mean cosine over all K² pairs; the ReLU and the
        off-diagonal mean follow the project roadmap (only overlapping interests are
        penalized, the constant diagonal term is dropped).
        """
        if not bool(has_history.any()):
            return interests.sum() * 0.0
        normed = F.normalize(interests[has_history].float(), dim=-1)
        cosine = torch.einsum("bkd,bjd->bkj", normed, normed)
        k = cosine.shape[-1]
        off_diagonal = cosine.masked_select(
            ~torch.eye(k, dtype=torch.bool, device=cosine.device).unsqueeze(0).expand_as(cosine)
        )
        return F.relu(off_diagonal).mean()
