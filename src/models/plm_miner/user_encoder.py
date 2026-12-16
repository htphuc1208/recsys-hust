"""User Encoders for PLM-CAMINER / PLM-MINER and SOTA News-Rec ablations.

Includes:
1. ``MINERUserEncoder`` — MINER Poly-Attention + Category-Aware Weighting + Target-Aware
   Aggregation + Disagreement Regularization + Content Prior Bias, optionally upgraded with:
   - Learnable Recency Position Embedding (distance from most recent click),
   - 1-Layer Pre-LN History Self-Attention (short-term session context),
   - CAUM Direct Candidate-to-History Cross-Attention (SIGIR 2022) fused via a learnable gate.
2. ``NRMSUserEncoder`` — Standard Neural News Recommendation baseline (Wu et al., EMNLP 2019 /
   PLM-NR SIGIR 2021): Multi-Head Self-Attention + Additive Attention Pooling.
3. ``MeanPoolUserEncoder`` — Single-vector mean-pooling ablation isolating Multi-Interest value.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.plm_miner.news_encoder import AdditiveAttentionPooling


class MINERUserEncoder(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_interests: int = 16,
        num_categories: int = 0,
        category_dim: int = 64,
        content_prior: bool = True,
        dropout: float = 0.1,
        recency_embedding: bool = False,
        max_history: int = 50,
        history_self_attn: bool = False,
        self_attn_heads: int = 4,
        candidate_cross_attn: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_interests = num_interests
        self.max_history = max_history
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

        self.recency_emb: nn.Embedding | None = (
            nn.Embedding(max_history + 1, dim, padding_idx=0) if recency_embedding else None
        )
        if self.recency_emb is not None:
            nn.init.normal_(self.recency_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.recency_emb.weight[0].zero_()

        if history_self_attn:
            self.hist_norm: nn.LayerNorm | None = nn.LayerNorm(dim)
            self.hist_attn: nn.MultiheadAttention | None = nn.MultiheadAttention(
                embed_dim=dim,
                num_heads=self_attn_heads,
                dropout=dropout,
                batch_first=True,
            )
        else:
            self.hist_norm = None
            self.hist_attn = None

        if candidate_cross_attn:
            self.caum_query: nn.Linear | None = nn.Linear(dim, dim)
            self.caum_key: nn.Linear | None = nn.Linear(dim, dim)
            self.caum_gate: nn.Parameter | None = nn.Parameter(torch.tensor(0.5))
        else:
            self.caum_query = None
            self.caum_key = None
            self.caum_gate = None

        self.content_prior: nn.Linear | None = (
            nn.Linear(dim, 1, bias=False) if content_prior else None
        )

    def _contextualize_history(
        self, history: torch.Tensor, valid: torch.Tensor, has_history: torch.Tensor
    ) -> torch.Tensor:
        """Apply dropout, optional recency embedding (distance from newest click), and self-attn."""
        hist = self.dropout(history) * valid.unsqueeze(-1).to(history.dtype)
        if self.recency_emb is not None:
            lengths = valid.long().sum(dim=1, keepdim=True)  # [B, 1]
            pos = torch.arange(history.shape[1], device=history.device).unsqueeze(0)
            recency_idx = torch.where(
                valid,
                (lengths - pos).clamp(1, self.max_history),
                torch.zeros_like(pos),
            )
            hist = (hist + self.recency_emb(recency_idx).to(hist.dtype)) * valid.unsqueeze(-1).to(
                hist.dtype
            )

        if self.hist_attn is not None and self.hist_norm is not None and bool(has_history.any()):
            h_active = hist[has_history]
            v_active = valid[has_history]
            normed = self.hist_norm(h_active)
            attn_out, _ = self.hist_attn(
                normed,
                normed,
                normed,
                key_padding_mask=~v_active,
                need_weights=False,
            )
            updated = hist.clone()
            updated[has_history] = (h_active + self.dropout(attn_out)) * v_active.unsqueeze(-1).to(
                hist.dtype
            )
            hist = updated
        return hist

    def _poly_logits(self, history: torch.Tensor) -> torch.Tensor:
        return torch.einsum("kd,bld->bkl", self.codes, torch.tanh(self.poly_proj(history)))

    def base_interests(self, history: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Candidate-independent poly-attention interests ``[B, K, D]`` (MINER Eq. 1–2)."""
        logits = self._poly_logits(history)
        logits = logits.masked_fill(~valid.unsqueeze(1), torch.finfo(logits.dtype).min)
        alpha = torch.softmax(logits, dim=-1) * valid.unsqueeze(1).to(logits.dtype)
        return torch.einsum("bkl,bld->bkd", alpha, history)

    def encode_contextualized_interests(
        self, history: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(interests [B, K, D], interest_salience [B, K])`` for multi-interest retrieval."""
        has_history = valid.any(dim=1)
        hist = self._contextualize_history(history, valid, has_history)
        logits = self._poly_logits(hist)
        masked = logits.masked_fill(~valid.unsqueeze(1), torch.finfo(logits.dtype).min)
        alpha = torch.softmax(masked, dim=-1) * valid.unsqueeze(1).to(logits.dtype)
        interests = torch.einsum("bkl,bld->bkd", alpha, hist)
        # Interest salience = peak pre-softmax affinity to any valid article in the user's history.
        salience = masked.max(dim=-1).values
        return interests, salience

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

    def _caum_score(
        self,
        history: torch.Tensor,
        valid: torch.Tensor,
        candidates: torch.Tensor,
        category_bias: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CAUM direct candidate-to-history cross-attention score & weights ``([B, N], [B, N, L])``."""
        assert self.caum_query is not None and self.caum_key is not None
        scale = 1.0 / math.sqrt(self.dim)
        q = self.caum_query(candidates)
        k = self.caum_key(history)
        attn_logits = torch.einsum("bnd,bld->bnl", q, k) * scale
        if category_bias is not None:
            attn_logits = attn_logits + category_bias
        hidden = ~valid[:, None, :]
        attn_logits = attn_logits.masked_fill(hidden, torch.finfo(attn_logits.dtype).min)
        gamma = torch.softmax(attn_logits, dim=-1).masked_fill(hidden, 0.0)
        cand_hist = torch.einsum("bnd,bld->bnl", candidates, history) * scale
        return (gamma * cand_hist).sum(dim=-1), gamma

    def candidate_history_weights(
        self,
        history: torch.Tensor,
        mask: torch.Tensor,
        candidates: torch.Tensor,
        history_categories: torch.Tensor | None = None,
        candidate_categories: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``[B, N, L]`` attention weights linking each candidate to historical clicks."""
        valid = mask.bool()
        has_history = valid.any(dim=1)
        hist = self._contextualize_history(history, valid, has_history)
        category_bias = self._category_bias(history_categories, candidate_categories)
        if self.caum_query is not None and self.caum_key is not None:
            _, gamma = self._caum_score(hist, valid, candidates, category_bias)
            return gamma
        # Fallback for pure MINER without CAUM: candidate-history dot similarity masked to valid.
        scale = 1.0 / math.sqrt(self.dim)
        logits = torch.einsum("bnd,bld->bnl", candidates, hist) * scale
        if category_bias is not None:
            logits = logits + category_bias
        hidden = ~valid[:, None, :]
        return torch.softmax(logits.masked_fill(hidden, torch.finfo(logits.dtype).min), dim=-1).masked_fill(
            hidden, 0.0
        )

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
        hist = self._contextualize_history(history, valid, has_history)

        base = self.base_interests(hist, valid)
        category_bias = self._category_bias(history_categories, candidate_categories)
        s_user = self._poly_score(hist, valid, candidates, base, category_bias)
        if self.caum_query is not None and self.caum_gate is not None:
            s_caum, _ = self._caum_score(hist, valid, candidates, category_bias)
            s_user = s_user + self.caum_gate * s_caum

        scores = s_user * has_history.to(s_user.dtype).unsqueeze(1)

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


class MeanPoolUserEncoder(nn.Module):
    """Single-vector mean-pooling user encoder (ablation isolating Multi-Interest value)."""

    def __init__(self, dim: int = 256, content_prior: bool = True, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_interests = 1
        self.dropout = nn.Dropout(dropout)
        self.content_prior: nn.Linear | None = (
            nn.Linear(dim, 1, bias=False) if content_prior else None
        )

    def base_interests(self, history: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        weights = valid.to(history.dtype)
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_vec = (history * weights.unsqueeze(-1)).sum(dim=1) / denom
        return mean_vec.unsqueeze(1)  # [B, 1, D]

    def forward(
        self,
        history: torch.Tensor,
        mask: torch.Tensor,
        candidates: torch.Tensor,
        **_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mask.bool()
        has_history = valid.any(dim=1)
        hist = self.dropout(history) * valid.unsqueeze(-1).to(history.dtype)
        user_vec = self.base_interests(hist, valid).squeeze(1)  # [B, D]
        scale = 1.0 / math.sqrt(self.dim)
        scores = torch.einsum("bnd,bd->bn", candidates, user_vec) * scale
        scores = scores * has_history.to(scores.dtype).unsqueeze(1)
        if self.content_prior is not None:
            scores = scores + self.content_prior(candidates).squeeze(-1)
        return scores, scores.sum() * 0.0


class NRMSUserEncoder(nn.Module):
    """NRMS User Encoder (Wu et al., EMNLP 2019 / PLM-NR SIGIR 2021): MHSA + Additive Attention."""

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        content_prior: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.num_interests = 1
        self.dropout = nn.Dropout(dropout)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(dim)
        self.pool = AdditiveAttentionPooling(dim, 256)
        self.content_prior: nn.Linear | None = (
            nn.Linear(dim, 1, bias=False) if content_prior else None
        )

    def base_interests(self, history: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        has_history = valid.any(dim=1)
        out = torch.zeros(history.shape[0], self.dim, device=history.device, dtype=history.dtype)
        if bool(has_history.any()):
            h_act = history[has_history]
            v_act = valid[has_history]
            attn_out, _ = self.attn(
                h_act, h_act, h_act, key_padding_mask=~v_act, need_weights=False
            )
            ctx = self.norm(h_act + self.dropout(attn_out))
            out[has_history] = self.pool(ctx, v_act).to(out.dtype)
        return out.unsqueeze(1)  # [B, 1, D]

    def forward(
        self,
        history: torch.Tensor,
        mask: torch.Tensor,
        candidates: torch.Tensor,
        **_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mask.bool()
        has_history = valid.any(dim=1)
        hist = self.dropout(history) * valid.unsqueeze(-1).to(history.dtype)
        user_vec = self.base_interests(hist, valid).squeeze(1)
        scale = 1.0 / math.sqrt(self.dim)
        scores = torch.einsum("bnd,bd->bn", candidates, user_vec) * scale
        scores = scores * has_history.to(scores.dtype).unsqueeze(1)
        if self.content_prior is not None:
            scores = scores + self.content_prior(candidates).squeeze(-1)
        return scores, scores.sum() * 0.0


class CAUMUserEncoder(nn.Module):
    """Candidate-Aware User Modeling baseline (CAUM-inspired) without MINER poly-attention."""

    def __init__(
        self,
        dim: int = 256,
        num_categories: int = 0,
        category_dim: int = 64,
        content_prior: bool = True,
        dropout: float = 0.1,
        recency_embedding: bool = True,
        max_history: int = 50,
    ):
        super().__init__()
        self.dim = dim
        self.num_interests = 1
        self.max_history = max_history
        self.dropout = nn.Dropout(dropout)
        self.caum_query = nn.Linear(dim, dim)
        self.caum_key = nn.Linear(dim, dim)

        if num_categories > 0:
            self.category_embedding: nn.Embedding | None = nn.Embedding(
                num_categories + 1, category_dim, padding_idx=0
            )
            self.category_lambda: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
        else:
            self.category_embedding = None
            self.category_lambda = None

        self.recency_emb: nn.Embedding | None = (
            nn.Embedding(max_history + 1, dim, padding_idx=0) if recency_embedding else None
        )
        if self.recency_emb is not None:
            nn.init.normal_(self.recency_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.recency_emb.weight[0].zero_()

        self.content_prior: nn.Linear | None = (
            nn.Linear(dim, 1, bias=False) if content_prior else None
        )

    def forward(
        self,
        history: torch.Tensor,
        mask: torch.Tensor,
        candidates: torch.Tensor,
        history_categories: torch.Tensor | None = None,
        candidate_categories: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mask.bool()
        has_history = valid.any(dim=1)
        hist = self.dropout(history) * valid.unsqueeze(-1).to(history.dtype)
        if self.recency_emb is not None:
            lengths = valid.long().sum(dim=1, keepdim=True)
            pos = torch.arange(history.shape[1], device=history.device).unsqueeze(0)
            recency_idx = torch.where(
                valid,
                (lengths - pos).clamp(1, self.max_history),
                torch.zeros_like(pos),
            )
            hist = (hist + self.recency_emb(recency_idx).to(hist.dtype)) * valid.unsqueeze(-1).to(
                hist.dtype
            )

        scale = 1.0 / math.sqrt(self.dim)
        q = self.caum_query(candidates)
        k = self.caum_key(hist)
        attn_logits = torch.einsum("bnd,bld->bnl", q, k) * scale
        if (
            self.category_embedding is not None
            and self.category_lambda is not None
            and history_categories is not None
            and candidate_categories is not None
        ):
            h_cat = F.normalize(self.category_embedding(history_categories.clamp_min(0)), dim=-1)
            c_cat = F.normalize(self.category_embedding(candidate_categories.clamp_min(0)), dim=-1)
            attn_logits = attn_logits + self.category_lambda * torch.einsum(
                "bnc,blc->bnl", c_cat, h_cat
            )
        hidden = ~valid[:, None, :]
        attn_logits = attn_logits.masked_fill(hidden, torch.finfo(attn_logits.dtype).min)
        gamma = torch.softmax(attn_logits, dim=-1).masked_fill(hidden, 0.0)
        cand_hist = torch.einsum("bnd,bld->bnl", candidates, hist) * scale
        scores = (gamma * cand_hist).sum(dim=-1) * has_history.to(cand_hist.dtype).unsqueeze(1)
        if self.content_prior is not None:
            scores = scores + self.content_prior(candidates).squeeze(-1)
        return scores, scores.sum() * 0.0
