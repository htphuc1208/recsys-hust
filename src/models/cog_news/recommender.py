"""CoG-News recommender: precomputed news table + MI-CASRec user encoder on CPU.

After GPU training the full news table (``num_items × dim``, PLM + RGAT) is exported once,
so offline evaluation (Dev / 2.37M Test) and online serving never run the PLM: scoring an
impression is one small user-encoder forward pass.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.base import BaseRecommender
from src.models.cog_news.popularity import candidate_recency
from src.models.cog_news.user_encoder import MICASRecUserEncoder


class CoGNewsRecommender(BaseRecommender):
    def __init__(
        self,
        news_table: np.ndarray | None = None,
        user_encoder: MICASRecUserEncoder | None = None,
        max_history: int = 50,
        num_known_users: int = 0,
        training_config: dict[str, Any] | None = None,
        item_category: np.ndarray | None = None,
        item_first_seen: np.ndarray | None = None,
        recency_buckets: int = 32,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.news_table = (
            np.ascontiguousarray(news_table, dtype=np.float32) if news_table is not None else None
        )
        self.user_encoder = user_encoder.cpu().eval() if user_encoder is not None else None
        self.max_history = max_history
        self.num_known_users = num_known_users
        self.training_config = training_config or {}
        self.training_summary: dict[str, Any] = {}
        # Category ids (+1, 0 = unknown) for MINER category-aware attention and the first
        # impression time of every news for the PP-Rec recency term.
        self.item_category = (
            np.asarray(item_category, dtype=np.int64) if item_category is not None else None
        )
        self.item_first_seen = (
            np.asarray(item_first_seen, dtype=np.int64) if item_first_seen is not None else None
        )
        self.recency_buckets = recency_buckets
        self.is_fitted = news_table is not None and user_encoder is not None

    # -- BaseRecommender ------------------------------------------------
    @property
    def num_items(self) -> int:
        return 0 if self.news_table is None else int(self.news_table.shape[0])

    @property
    def item_factors(self) -> np.ndarray | None:
        """Exposed for FAISS retrieval (inner product with ``encode_history``)."""
        return self.news_table

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> Any:
        raise NotImplementedError(
            "CoG-News trains from impressions: use fit_from_path() or "
            "python -m src.models.cog_news.train --config <yaml>."
        )

    def fit_from_path(self, train_path: str | Path) -> CoGNewsRecommender:
        from src.models.cog_news.train import train_cog_news

        config = dict(self.training_config)
        config.setdefault("data", {})["train_impressions"] = str(train_path)
        trained = train_cog_news(config)
        self.__dict__.update(trained.__dict__)
        return self

    def _history_tensor(self, history: Any) -> torch.Tensor:
        items = np.asarray(history if history is not None else [], dtype=np.int64)
        valid = items[(items >= 0) & (items < self.num_items)][-self.max_history :]
        if valid.size == 0:
            return torch.full((1, 1), -1, dtype=torch.long)
        return torch.from_numpy(np.ascontiguousarray(valid, dtype=np.int64)).unsqueeze(0)

    def _user_tensor(self, user_ids: np.ndarray | None) -> torch.Tensor | None:
        if user_ids is None or np.asarray(user_ids).size == 0:
            return None
        user = int(np.asarray(user_ids).reshape(-1)[0])
        if user >= self.num_known_users:
            user = -1
        return torch.tensor([user], dtype=torch.long)

    def predict(
        self,
        user_ids: np.ndarray | None,
        item_ids: np.ndarray,
        history_item_idxs: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if not self.is_fitted or self.news_table is None or self.user_encoder is None:
            raise RuntimeError("CoGNewsRecommender is not trained.")
        candidates = np.asarray(item_ids, dtype=np.int64).reshape(-1)
        scores = np.zeros(candidates.size, dtype=np.float64)
        valid = (candidates >= 0) & (candidates < self.num_items)
        if not valid.any():
            return scores
        history = self._history_tensor(history_item_idxs)
        mask = history >= 0
        table = torch.from_numpy(self.news_table)
        hist_emb = table[history.clamp_min(0)] * mask.unsqueeze(-1).float()
        cand_ids = torch.from_numpy(candidates[valid]).unsqueeze(0)
        cand_emb = table[cand_ids]
        side = self._side_inputs(history, cand_ids, _impression_time(kwargs))
        with torch.no_grad():
            output, _ = self.user_encoder(
                hist_emb, mask, cand_emb, self._user_tensor(user_ids), **side
            )
        scores[valid] = output[0].numpy().astype(np.float64)
        if (~valid).any():
            scores[~valid] = scores[valid].min() - 1.0
        return scores

    def _side_inputs(
        self, history: torch.Tensor, cand_ids: torch.Tensor, impression_time: int | None
    ) -> dict[str, torch.Tensor]:
        side: dict[str, torch.Tensor] = {}
        categories = getattr(self, "item_category", None)
        if categories is not None:
            table = torch.from_numpy(categories)
            hist = table[history.clamp_min(0)]
            side["history_categories"] = torch.where(history >= 0, hist, torch.zeros_like(hist))
            side["candidate_categories"] = table[cand_ids]
        first_seen = getattr(self, "item_first_seen", None)
        if first_seen is not None:
            time = -1 if impression_time is None else int(impression_time)
            side["candidate_recency"] = candidate_recency(
                torch.from_numpy(first_seen),
                cand_ids,
                torch.tensor([time], dtype=torch.long),
                int(getattr(self, "recency_buckets", 32)),
            )
        return side

    def signal_mask(self, user_idx: int | None, items: np.ndarray, history: Any) -> np.ndarray:
        """Content-based embeddings cover every catalog item, cold ones included."""
        has_history = history is not None and len(history) > 0
        known = user_idx is not None and 0 <= user_idx < self.num_known_users
        inside = (items >= 0) & (items < self.num_items)
        return inside if (has_history or known) else np.zeros(items.size, dtype=bool)

    def encode_history(self, history_item_idxs: Any) -> np.ndarray:
        """Single query vector for ANN retrieval: mean of the poly-attention interests."""
        assert self.news_table is not None and self.user_encoder is not None
        history = self._history_tensor(history_item_idxs)
        mask = history >= 0
        if not bool(mask.any()):
            return np.zeros(self.news_table.shape[1], dtype=np.float32)
        table = torch.from_numpy(self.news_table)
        with torch.no_grad():
            states, _, _ = self.user_encoder.encode_history(table[history.clamp_min(0)], mask)
            interests = self.user_encoder.base_interests(states, mask)
        return interests.mean(dim=1)[0].numpy().astype(np.float32)

    def recommend(
        self,
        user_ids: np.ndarray,
        top_k: int = 10,
        filter_seen: bool = True,
        user_histories: dict[int, list[int]] | None = None,
    ) -> dict[int, list[int]]:
        catalog = np.arange(self.num_items, dtype=np.int64)
        result: dict[int, list[int]] = {}
        for user in np.asarray(user_ids).reshape(-1):
            history = (user_histories or {}).get(int(user), [])
            scores = self.predict(np.array([user]), catalog, history_item_idxs=history)
            if filter_seen and history:
                scores[np.asarray([h for h in history if 0 <= h < self.num_items])] = -np.inf
            result[int(user)] = catalog[np.argsort(-scores, kind="stable")[:top_k]].tolist()
        return result


def _impression_time(kwargs: dict[str, Any]) -> int | None:
    """Impression time (unix s) from ``impression_time=`` or a serving ``context``."""
    value = kwargs.get("impression_time")
    if value is None:
        context = kwargs.get("context") or {}
        value = context.get("impression_time", context.get("timestamp"))
    if value is None:
        return None
    if hasattr(value, "timestamp"):  # datetime: naive values are read as UTC
        import calendar

        return int(calendar.timegm(value.utctimetuple()))
    return int(value)
