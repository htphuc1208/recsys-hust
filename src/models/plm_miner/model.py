"""End-to-end PLM-MINER model: News Encoder -> MINER User Encoder -> Multi-Negative CE Loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.plm_miner.user_encoder import MINERUserEncoder


class PLMMINERModel(nn.Module):
    """Single-stage end-to-end news recommender.

    During training, history and candidate ids are concatenated and passed through
    ``news_encoder`` once per step (in-batch deduplication guarantees every unique news
    article in the batch is encoded only once). During evaluation, a precomputed
    ``table`` of all catalog news embeddings is looked up in O(1).
    """

    def __init__(
        self,
        news_encoder: nn.Module,
        user_encoder: MINERUserEncoder,
        item_category: torch.Tensor | None = None,
        disagreement_weight: float = 0.05,
        in_batch_negatives: bool = True,
    ):
        super().__init__()
        self.news_encoder = news_encoder
        self.user_encoder = user_encoder
        self.register_buffer("item_category", item_category)
        self.disagreement_weight = disagreement_weight
        self.in_batch_negatives = in_batch_negatives

    def _category_inputs(
        self, history: torch.Tensor, candidates: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if self.item_category is None:
            return {}
        hist = self.item_category[history.clamp_min(0)]
        return {
            "history_categories": torch.where(history >= 0, hist, torch.zeros_like(hist)),
            "candidate_categories": self.item_category[candidates.clamp_min(0)],
        }

    def score(
        self,
        history: torch.Tensor,
        candidates: torch.Tensor,
        table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = history >= 0
        if table is None:
            joined = torch.cat([history.clamp_min(0), candidates.clamp_min(0)], dim=1)
            embedded = self.news_encoder(joined)
            hist_emb = embedded[:, : history.shape[1]]
            cand_emb = embedded[:, history.shape[1] :]
        else:
            hist_emb = table[history.clamp_min(0)]
            cand_emb = table[candidates.clamp_min(0)]
        hist_emb = hist_emb * mask.unsqueeze(-1).to(hist_emb.dtype)
        extra = self._category_inputs(history, candidates)
        return self.user_encoder(hist_emb, mask, cand_emb, **extra)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        history, candidates = batch["history"], batch["candidates"]
        width = candidates.shape[1]
        if self.in_batch_negatives and candidates.shape[0] > 1:
            positives = candidates[:, 0]
            extra = positives.unsqueeze(0).expand(candidates.shape[0], -1)
            all_candidates = torch.cat([candidates, extra], dim=1)
        else:
            all_candidates = candidates

        logits, disagreement = self.score(history, all_candidates)
        if all_candidates.shape[1] > width:
            block = logits[:, width:].float()
            extra_items = all_candidates[:, width:]
            # Mask own positive and any positive belonging to the same impression.
            invalid = extra_items == candidates[:, :1]
            rows = batch.get("row")
            if rows is not None:
                invalid = invalid | (rows.unsqueeze(1) == rows.unsqueeze(0))
            logits = torch.cat(
                [logits[:, :width].float(), block.masked_fill(invalid, float("-inf"))], dim=1
            )

        target = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        ce = F.cross_entropy(logits.float(), target)
        loss = ce + self.disagreement_weight * disagreement
        return loss, {"ce": float(ce.detach()), "disagreement": float(disagreement.detach())}
