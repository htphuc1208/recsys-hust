"""CoG-News network: news encoder (+ optional graph) → MI-CASRec user encoder → scores."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cog_news.graph_encoder import NewsEntityGraph, NewsEntityGraphEncoder
from src.models.cog_news.popularity import candidate_recency
from src.models.cog_news.user_encoder import MICASRecUserEncoder

_NEVER_CACHED = -(2**62)


class CoGNewsModel(nn.Module):
    """Two operating modes.

    * ``text`` (stage 1): items are encoded on the fly by ``news_encoder`` (PLM with
      in-batch dedup, or the feature encoder) — end-to-end fine-tuning.
    * ``graph`` (stage 2): a frozen text table is refined by the RGAT once per step and
      every history/candidate id is looked up in the graph-enhanced table.

    Cache-accelerated news encoding (SpeedyFeed/SpeedyRec, Xiao et al. 2021, Algorithm 2),
    used in ``text`` mode when ``history_cache`` is set: at training step ``t`` the cache
    is consulted with probability ``p_t = 1 − exp(−β t)``; news whose cached embedding is
    at most ``γ`` steps old are looked up (no gradient), every other news of the batch
    (history *and* candidates) is encoded by the PLM with gradient and written back.
    Paper defaults: β = 2e-3, γ = 20. Single-GPU additions, both off by default:
    ``cache_max_encode`` caps the news encoded per step (candidates first, then random
    history news; the rest fall back to their cached embedding) and ``cache_refresh_*``
    re-encodes the whole catalog in eval mode so that fallback stays recent.
    """

    def __init__(
        self,
        user_encoder: MICASRecUserEncoder,
        news_encoder: nn.Module | None = None,
        graph_encoder: NewsEntityGraphEncoder | None = None,
        graph: NewsEntityGraph | None = None,
        text_table: torch.Tensor | None = None,
        disagreement_weight: float = 0.05,
        in_batch_negatives: bool = True,
        history_cache: torch.Tensor | None = None,
        item_category: torch.Tensor | None = None,
        item_first_seen: torch.Tensor | None = None,
        recency_buckets: int = 32,
        log_item_prior: torch.Tensor | None = None,
        in_batch_logq: bool = False,
        cache_beta: float = 2e-3,
        cache_expire_steps: int = 20,
        cache_max_encode: int | None = None,
        cache_refresh_steps: int | None = None,
        cache_refresh_at: tuple[int, ...] | list[int] = (),
    ):
        super().__init__()
        self.user_encoder = user_encoder
        self.news_encoder = news_encoder
        self.graph_encoder = graph_encoder
        self.graph = graph
        self.register_buffer("text_table", text_table.float() if text_table is not None else None)
        self.register_buffer(
            "history_cache", history_cache.float() if history_cache is not None else None
        )
        self.register_buffer("cache_step", None)
        self.register_buffer("item_category", item_category)
        self.register_buffer("item_first_seen", item_first_seen)
        self.register_buffer("log_item_prior", log_item_prior)
        self.recency_buckets = recency_buckets
        self.disagreement_weight = disagreement_weight
        self.in_batch_negatives = in_batch_negatives
        self.in_batch_logq = in_batch_logq
        self.cache_beta = cache_beta
        self.cache_expire_steps = cache_expire_steps
        self.cache_max_encode = cache_max_encode
        self.cache_refresh_steps = cache_refresh_steps
        self.cache_refresh_at = tuple(int(step) for step in cache_refresh_at)
        self.cache_clock = 0
        self.cache_stats = {"encoded": 0, "looked_up": 0}

    @property
    def mode(self) -> str:
        return "graph" if self.graph_encoder is not None and self.graph is not None else "text"

    def item_table(self) -> torch.Tensor:
        assert self.graph_encoder is not None and self.graph is not None
        assert self.text_table is not None
        return self.graph_encoder(self.text_table, self.graph)

    def embed(self, item_ids: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
        safe = item_ids.clamp_min(0)
        if table is not None:
            return table[safe]
        assert self.news_encoder is not None
        return self.news_encoder(safe)

    # -- SpeedyFeed cache ---------------------------------------------------
    def _embed_with_cache(
        self, history: torch.Tensor, candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.history_cache is not None and self.news_encoder is not None
        device = history.device
        num_hist = history.numel()
        flat = torch.cat([history.reshape(-1), candidates.reshape(-1)])
        unique, inverse = torch.unique(flat.clamp_min(0), return_inverse=True)
        needed = torch.zeros(unique.numel(), dtype=torch.bool, device=device)
        needed[inverse[flat >= 0]] = True  # padding positions need no embedding
        is_candidate = torch.zeros_like(needed)
        is_candidate[inverse[num_hist:]] = True
        if self.cache_step is None or self.cache_step.numel() != self.history_cache.shape[0]:
            self.cache_step = torch.full(
                (self.history_cache.shape[0],), _NEVER_CACHED, dtype=torch.long, device=device
            )
        clock = self.cache_clock
        fresh = torch.zeros_like(needed)
        lookup_probability = 1.0 - math.exp(-self.cache_beta * clock)
        if self.cache_expire_steps > 0 and float(torch.rand(())) < lookup_probability:
            fresh = (clock - self.cache_step[unique]) <= self.cache_expire_steps
        encode = needed & ~fresh
        budget = self.cache_max_encode
        if budget is not None and int(encode.sum()) > budget:
            priority = torch.rand(unique.numel(), device=device) + 2.0 * is_candidate.float()
            keep = torch.topk(priority.masked_fill(~encode, -1.0), int(budget)).indices
            encode = torch.zeros_like(encode)
            encode[keep] = True
        embeddings = self.history_cache[unique]
        index = encode.nonzero(as_tuple=True)[0]
        if index.numel():
            encoded = self.news_encoder(unique[index])
            embeddings = embeddings.to(encoded.dtype).index_put((index,), encoded)
            with torch.no_grad():
                self.history_cache[unique[index]] = encoded.detach().to(self.history_cache.dtype)
                self.cache_step[unique[index]] = clock
        self.cache_stats["encoded"] += int(index.numel())
        self.cache_stats["looked_up"] += int(needed.sum()) - int(index.numel())
        self.cache_clock += 1
        out = embeddings[inverse]
        return (
            out[:num_hist].reshape(*history.shape, -1),
            out[num_hist:].reshape(*candidates.shape, -1),
        )

    def cache_refresh_due(self) -> bool:
        if self.history_cache is None or self.news_encoder is None or not self.training:
            return False
        clock = self.cache_clock
        periodic = bool(self.cache_refresh_steps) and clock % int(self.cache_refresh_steps) == 0
        return clock > 0 and (periodic or clock in self.cache_refresh_at)

    @torch.no_grad()
    def refresh_history_cache(self) -> None:
        """Re-encode every news (eval mode) as the fallback for budget-skipped news."""
        assert self.history_cache is not None and self.news_encoder is not None
        was_training = self.news_encoder.training
        self.news_encoder.eval()
        table = self.news_encoder.encode_all()  # type: ignore[operator]
        self.news_encoder.train(was_training)
        self.history_cache.copy_(table.to(self.history_cache.dtype))

    # -- scoring ------------------------------------------------------------
    def _side_inputs(
        self, history: torch.Tensor, candidates: torch.Tensor, times: torch.Tensor | None
    ) -> dict[str, torch.Tensor]:
        inputs: dict[str, torch.Tensor] = {}
        if self.item_category is not None:
            hist = self.item_category[history.clamp_min(0)]
            inputs["history_categories"] = torch.where(history >= 0, hist, torch.zeros_like(hist))
            inputs["candidate_categories"] = self.item_category[candidates.clamp_min(0)]
        if self.item_first_seen is not None and times is not None:
            inputs["candidate_recency"] = candidate_recency(
                self.item_first_seen, candidates, times, self.recency_buckets
            )
        return inputs

    def score(
        self,
        history: torch.Tensor,
        candidates: torch.Tensor,
        users: torch.Tensor | None = None,
        table: torch.Tensor | None = None,
        times: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = history >= 0
        if table is None and self.news_encoder is not None and self.history_cache is not None:
            if self.training:
                hist_emb, cand_emb = self._embed_with_cache(history, candidates)
            else:
                cand_emb = self.embed(candidates)
                hist_emb = self.history_cache[history.clamp_min(0)].to(cand_emb.dtype)
        elif table is None and self.news_encoder is not None:
            # Encode history and candidates in one call so the PLM sees each news once.
            joined = torch.cat([history.clamp_min(0), candidates.clamp_min(0)], dim=1)
            embedded = self.embed(joined)
            hist_emb, cand_emb = embedded[:, : history.shape[1]], embedded[:, history.shape[1] :]
        else:
            hist_emb, cand_emb = self.embed(history, table), self.embed(candidates, table)
        hist_emb = hist_emb * mask.unsqueeze(-1).to(hist_emb.dtype)
        extra = self._side_inputs(history, candidates, times)
        return self.user_encoder(hist_emb, mask, cand_emb, users, **extra)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        history, candidates, users = batch["history"], batch["candidates"], batch["user"]
        times = batch.get("time")
        table = self.item_table() if self.mode == "graph" else None
        width = candidates.shape[1]
        if self.in_batch_negatives and candidates.shape[0] > 1:
            positives = candidates[:, 0]
            extra = positives.unsqueeze(0).expand(candidates.shape[0], -1)
            all_candidates = torch.cat([candidates, extra], dim=1)
        else:
            all_candidates = candidates
        logits, disagreement = self.score(history, all_candidates, users, table, times)
        if all_candidates.shape[1] > width:
            block = logits[:, width:].float()
            extra_items = all_candidates[:, width:]
            if self.in_batch_logq and self.log_item_prior is not None:
                # logQ correction (Yi et al., RecSys 2019): in-batch negatives are drawn in
                # proportion to click popularity; subtract log q_j, centred per batch so the
                # block keeps its average weight next to the same-impression negatives.
                log_q = self.log_item_prior[extra_items.clamp_min(0)].float()
                block = block - (log_q - log_q.mean())
            # Mask the row's own positive, other rows' copies of it, and every positive that
            # comes from the *same impression* (another click of this user = not a negative).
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
