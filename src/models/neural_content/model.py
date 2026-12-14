from __future__ import annotations

import torch
from torch import nn

from src.models.neural_content.interest_matching import CandidateMatcher
from src.models.neural_content.news_encoder import NewsEncoder
from src.models.neural_content.numerics import (
    fp32_matmul,
    masked_similarity_summary,
    safe_normalize,
)
from src.models.neural_content.ranking_head import RankingHead
from src.models.neural_content.user_encoder import UserEncoder


class NeuralContentModel(nn.Module):
    """Content-only ranker. No trainable user, news or Wikidata ID embeddings."""

    def __init__(
        self,
        semantic_dim,
        category_count,
        subcategory_count,
        type_count,
        entity_dim=100,
        hidden_dim=256,
        candidate_chunk_size=32,
        matching="learnable_interest_attention",
        candidate_history_attention=False,
        ranking="learned_mlp",
        lexical_dim=0,
        time_context=False,
        dropout=0.1,
        **kwargs,
    ):
        super().__init__()
        self.architecture = dict(
            semantic_dim=semantic_dim,
            category_count=category_count,
            subcategory_count=subcategory_count,
            type_count=type_count,
            entity_dim=entity_dim,
            hidden_dim=hidden_dim,
            candidate_chunk_size=candidate_chunk_size,
            matching=matching,
            candidate_history_attention=candidate_history_attention,
            ranking=ranking,
            lexical_dim=lexical_dim,
            time_context=time_context,
            dropout=dropout,
            **kwargs,
        )
        if candidate_chunk_size < 1:
            raise ValueError("candidate_chunk_size must be positive")
        self.chunk_size, self.time_context, self.lexical_dim = (
            candidate_chunk_size,
            time_context,
            lexical_dim,
        )
        self.news = NewsEncoder(
            semantic_dim,
            category_count,
            subcategory_count,
            type_count,
            entity_dim,
            hidden_dim,
            dropout,
            **kwargs,
        )
        self.user = UserEncoder(hidden_dim=hidden_dim, dropout=dropout, **kwargs)
        self.matcher = CandidateMatcher(hidden_dim, matching, candidate_history_attention)
        # Four interest/history scores, history length/missing, candidate lengths,
        # semantic field masks, plus optional lexical and cyclic time context.
        self.ranker = RankingHead(
            hidden_dim, 16 + lexical_dim + (6 if time_context else 0), ranking, dropout
        )
        self.frozen_inactive_parameters = []
        if kwargs.get("freeze_inactive_modules", False):
            self._freeze_inactive_modules()

    def _freeze_inactive_modules(self):
        """Keep legacy construction/RNG, but explicitly freeze unused branches.

        Opt-in for new full-training configurations. Existing Stage 2/2.1
        configurations and checkpoint parameter counts remain unchanged.
        """
        active = set()

        def use(module):
            active.update(id(parameter) for parameter in module.parameters())

        def parameter(value):
            active.add(id(value))

        for group in self.news.groups:
            if group in ["title", "abstract"]:
                use(getattr(self.news, group))
            elif group in ["category", "subcategory"]:
                use(getattr(self.news, group))
                use(getattr(self.news, group + "_project"))
            else:
                entity = self.news.entity
                use(entity.project)
                if entity.metadata:
                    use(entity.types)
                    use(entity.sources)
                if entity.pooling == "attention":
                    parameter(entity.attention.weight)
            if group in self.news.metadata_norms:
                use(self.news.metadata_norms[group])
        fusion = self.news.fusion
        if fusion.mode == "concatenation":
            use(fusion.concat)
        elif len(self.news.groups) > 1:
            parameter(fusion.logits)
            if fusion.mode in ["attention_fusion", "gated_fusion"]:
                use(fusion.attention)
                # A common softmax bias cancels exactly across feature groups.
                if fusion.mode == "attention_fusion":
                    active.discard(id(fusion.attention[-1].bias))
        if self.user.recency == "learnable_position_embedding":
            use(self.user.position)
        if self.user.transformer is not None:
            use(self.user.transformer)
        if self.user.mode == "multi_interest_attention":
            parameter(self.user.queries)
        elif self.user.mode in ["additive_attention", "self_attention"]:
            use(self.user.attention)
        if self.user.empty_history == "learned_content_prior":
            parameter(self.user.prior)
        if self.matcher.mode == "learnable_interest_attention" and self.user.queries.shape[0] > 1:
            use(self.matcher.query)
        if self.ranker.mode == "learned_mlp":
            use(self.ranker.mlp)
            # One common score offset is unidentifiable under ranking objectives.
            active.discard(id(self.ranker.mlp[-1].bias))
        for name, value in self.named_parameters():
            if id(value) not in active:
                value.requires_grad_(False)
                self.frozen_inactive_parameters.append(name)

    def forward(self, batch, return_features=False):
        history, _ = self.news(batch["history"])
        candidates, fusion_weights = self.news(batch["candidates"])
        interests, encoded_history, diversity = self.user(history, batch["history_mask"])
        scores, matching_features = [], []
        for start in range(0, candidates.shape[1], self.chunk_size):
            stop = start + self.chunk_size
            candidate = candidates[:, start:stop]
            user, stats = self.matcher(candidate, interests, encoded_history, batch["history_mask"])
            if self.ranker.mode != "learned_mlp" and not return_features:
                # Cosine/dot heads do not consume the raw-semantic/metadata extras.
                # Keep the matcher unchanged so scores, gradients and RNG agree.
                score = self.ranker(user, candidate, None)
                if self.user.empty_history == "baseline_zero_score":
                    score = score * batch["history_mask"].any(-1, keepdim=True)
                scores.append(score * batch["candidates"]["valid"][:, start:stop])
                continue
            length = batch["history_mask"].sum(-1).float()
            context = torch.stack([torch.log1p(length), length == 0], dim=-1)
            context = context[:, None, :].expand(-1, candidate.shape[1], -1)
            lengths = batch["candidates"].get("lengths")
            news_lengths = (
                torch.log1p(lengths[:, start:stop].float())
                if lengths is not None
                else torch.zeros((*candidate.shape[:2], 2), device=candidate.device)
            )
            news_lengths = news_lengths * torch.tensor(
                [g in self.news.groups for g in ["title", "abstract"]], device=news_lengths.device
            )
            mask_fields = []
            semantic_matches = []
            for field in ["title", "abstract"]:
                mask = batch["candidates"].get(
                    field + "_mask", torch.zeros_like(batch["candidate_mask"])
                )
                mask_fields.append(mask[:, start:stop].float() * (field in self.news.groups))
                if (
                    field in self.news.groups
                    and field in batch["history"]
                    and field in batch["candidates"]
                ):
                    historical = safe_normalize(batch["history"][field])
                    current = safe_normalize(batch["candidates"][field][:, start:stop])
                    valid = batch["history_mask"] & batch["history"][field + "_mask"]
                    similarities = fp32_matmul(current, historical.transpose(-1, -2))
                    mean, maximum = masked_similarity_summary(similarities, valid)
                    semantic_matches.extend(
                        [mean * mask[:, start:stop], maximum * mask[:, start:stop]]
                    )
                else:
                    semantic_matches.extend([torch.zeros_like(stats[..., 0])] * 2)
            metadata_matches = []
            for field in ["category", "subcategory"]:
                if field not in self.news.groups or field not in batch["candidates"]:
                    metadata_matches.append(torch.zeros_like(stats[..., 0]))
                    continue
                current = batch["candidates"][field][:, start:stop]
                previous = batch["history"][field]
                valid = batch["history_mask"] & (previous > 1)
                same = (
                    (current[:, :, None] == previous[:, None, :])
                    & valid[:, None, :]
                    & (current[:, :, None] > 1)
                )
                metadata_matches.append(
                    same.float().sum(-1)
                    / valid.sum(-1, keepdim=True).clamp_min(1)
                    * (field in self.news.groups)
                )
            extra = torch.cat(
                [
                    stats,
                    context,
                    news_lengths,
                    torch.stack(mask_fields, -1),
                    torch.stack(semantic_matches + metadata_matches, -1),
                    batch["lexical"][:, start:stop],
                ],
                dim=-1,
            )
            if self.time_context:
                extra = torch.cat(
                    [extra, batch["time_context"][:, None, :].expand(-1, candidate.shape[1], -1)],
                    -1,
                )
            score = self.ranker(user, candidate, extra)
            if self.user.empty_history == "baseline_zero_score":
                score = score * batch["history_mask"].any(-1, keepdim=True)
            # Missing metadata and unmapped news have an explicit zero-score fallback.
            score = score * batch["candidates"]["valid"][:, start:stop]
            scores.append(score)
            if return_features:
                matching_features.append(extra)
        return {
            "scores": torch.cat(scores, dim=1).masked_fill(~batch["candidate_mask"], 0),
            "diversity_loss": diversity,
            "interests": interests,
            "fusion_weights": fusion_weights,
            "matching_features": torch.cat(matching_features, 1) if return_features else None,
        }
