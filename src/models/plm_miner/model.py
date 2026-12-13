"""End-to-end PLM-CAMINER / PLM-MINER model: News Encoder -> User Encoder -> CE + Dis + Aux Loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PLMMINERModel(nn.Module):
    """Single-stage end-to-end news recommender.

    During training, history and candidate ids are concatenated and passed through
    ``news_encoder`` once per step (in-batch deduplication guarantees every unique news
    article in the batch is encoded only once). Optionally adds an auxiliary subcategory
    classification loss (``aux_subcat_weight``) to sharpen the 256d news embeddings.
    During evaluation, a precomputed ``table`` of all catalog news embeddings is looked up in O(1).
    """

    def __init__(
        self,
        news_encoder: nn.Module,
        user_encoder: nn.Module,
        item_category: torch.Tensor | None = None,
        item_subcategory: torch.Tensor | None = None,
        num_subcategories: int = 0,
        disagreement_weight: float = 0.05,
        aux_subcat_weight: float = 0.0,
        in_batch_negatives: bool = False,
    ):
        super().__init__()
        self.news_encoder = news_encoder
        self.user_encoder = user_encoder
        self.register_buffer("item_category", item_category)
        self.register_buffer("item_subcategory", item_subcategory)
        self.disagreement_weight = float(disagreement_weight)
        self.aux_subcat_weight = float(aux_subcat_weight)
        self.in_batch_negatives = bool(in_batch_negatives)
        dim = int(getattr(user_encoder, "dim", getattr(news_encoder, "dim", 256)))
        if self.aux_subcat_weight > 0.0 and item_subcategory is not None and num_subcategories > 0:
            self.aux_subcat_head: nn.Linear | None = nn.Linear(dim, num_subcategories)
        else:
            self.aux_subcat_head = None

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

    def _encode_joined(
        self,
        history: torch.Tensor,
        candidates: torch.Tensor,
        table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        mask = history >= 0
        if table is None:
            joined = torch.cat([history.clamp_min(0), candidates.clamp_min(0)], dim=1)
            embedded = self.news_encoder(joined)
            hist_emb = embedded[:, : history.shape[1]]
            cand_emb = embedded[:, history.shape[1] :]
            return hist_emb * mask.unsqueeze(-1).to(hist_emb.dtype), cand_emb, joined, embedded
        hist_emb = table[history.clamp_min(0)] * mask.unsqueeze(-1).to(table.dtype)
        cand_emb = table[candidates.clamp_min(0)]
        return hist_emb, cand_emb, None, None

    def score(
        self,
        history: torch.Tensor,
        candidates: torch.Tensor,
        table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = history >= 0
        hist_emb, cand_emb, _, _ = self._encode_joined(history, candidates, table=table)
        extra = self._category_inputs(history, candidates)
        return self.user_encoder(hist_emb, mask, cand_emb, **extra)

    def _aux_subcat_loss(
        self, joined_ids: torch.Tensor | None, joined_emb: torch.Tensor | None
    ) -> torch.Tensor:
        if (
            self.aux_subcat_head is None
            or self.item_subcategory is None
            or joined_ids is None
            or joined_emb is None
        ):
            device = joined_emb.device if joined_emb is not None else self.item_category.device  # type: ignore[union-attr]
            return torch.zeros((), device=device)
        flat_ids = joined_ids.reshape(-1)
        flat_emb = joined_emb.reshape(-1, joined_emb.shape[-1])
        unique_ids, inverse = torch.unique(flat_ids, return_inverse=True)
        # Pick one embedding per unique item id (all occurrences are identical from dedup encoder).
        first_pos = torch.zeros(unique_ids.shape[0], dtype=torch.long, device=flat_ids.device)
        first_pos.scatter_(0, inverse, torch.arange(flat_ids.shape[0], device=flat_ids.device))
        subcats = self.item_subcategory[unique_ids]  # 1-indexed (0 = unknown)
        valid = subcats > 0
        if not bool(valid.any()):
            return flat_emb.sum() * 0.0
        logits = self.aux_subcat_head(flat_emb[first_pos[valid]].float())
        return F.cross_entropy(logits, subcats[valid] - 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        history, candidates = batch["history"], batch["candidates"]
        width = candidates.shape[1]
        if self.in_batch_negatives and candidates.shape[0] > 1:
            positives = candidates[:, 0]
            extra = positives.unsqueeze(0).expand(candidates.shape[0], -1)
            all_candidates = torch.cat([candidates, extra], dim=1)
        else:
            all_candidates = candidates

        mask = history >= 0
        hist_emb, cand_emb, joined_ids, joined_emb = self._encode_joined(history, all_candidates)
        extra_inputs = self._category_inputs(history, all_candidates)
        logits, disagreement = self.user_encoder(hist_emb, mask, cand_emb, **extra_inputs)

        if all_candidates.shape[1] > width:
            block = logits[:, width:].float()
            extra_items = all_candidates[:, width:]
            # Mask own positive, same impression, user's history items, and duplicate extra ids.
            invalid = extra_items == candidates[:, :1]
            rows = batch.get("row")
            if rows is not None:
                invalid = invalid | (rows.unsqueeze(1) == rows.unsqueeze(0))
            in_history = (extra_items.unsqueeze(2) == history.unsqueeze(1)).any(dim=2)
            invalid = invalid | in_history
            # Deduplicate repeated positive IDs across columns (keep only first occurrence).
            pos_vec = candidates[:, 0]
            dup_col = (pos_vec.unsqueeze(0) == pos_vec.unsqueeze(1)).tril(diagonal=-1).any(dim=1)
            invalid = invalid | dup_col.unsqueeze(0)
            logits = torch.cat(
                [logits[:, :width].float(), block.masked_fill(invalid, float("-inf"))], dim=1
            )

        target = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        ce = F.cross_entropy(logits.float(), target)
        loss = ce + self.disagreement_weight * disagreement
        stats = {"ce": float(ce.detach()), "disagreement": float(disagreement.detach())}
        if self.aux_subcat_head is not None and self.aux_subcat_weight > 0.0:
            aux = self._aux_subcat_loss(joined_ids, joined_emb)
            loss = loss + self.aux_subcat_weight * aux
            stats["aux_subcat"] = float(aux.detach())
        return loss, stats
