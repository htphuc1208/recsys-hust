"""PLM-MINER recommender: precomputed PLM news table + MINER multi-interest user encoder.

After GPU training, the entire catalog (including cold/unseen news articles) is encoded
once into ``news_table`` (``num_items x dim``). Offline evaluation (Dev / Test) and online
serving run purely on CPU without invoking the PLM, scoring 100 candidates in ~2 ms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.base import BaseRecommender
from src.models.plm_miner.user_encoder import MINERUserEncoder


class PLMMINERRecommender(BaseRecommender):
    def __init__(
        self,
        news_table: np.ndarray | None = None,
        user_encoder: MINERUserEncoder | None = None,
        max_history: int = 50,
        training_config: dict[str, Any] | None = None,
        item_category: np.ndarray | None = None,
        popular_items_fallback: list[int] | None = None,
        item_scores: dict[int, float] | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.news_table = (
            np.ascontiguousarray(news_table, dtype=np.float32) if news_table is not None else None
        )
        self.user_encoder = user_encoder.cpu().eval() if user_encoder is not None else None
        self.max_history = max_history
        self.training_config = training_config or {}
        self.training_summary: dict[str, Any] = {}
        self.item_category = (
            np.asarray(item_category, dtype=np.int64) if item_category is not None else None
        )
        self.popular_items_fallback: list[int] = list(popular_items_fallback or [])
        self.item_scores: dict[int, float] = dict(item_scores or {})
        self.is_fitted = news_table is not None and user_encoder is not None

    @property
    def num_items(self) -> int:
        return 0 if self.news_table is None else int(self.news_table.shape[0])

    @property
    def item_factors(self) -> np.ndarray | None:
        """Exposed for FAISS retrieval (inner product against ``encode_history``)."""
        return self.news_table

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> Any:
        raise NotImplementedError(
            "PLM-MINER trains from impressions: use fit_from_path() or "
            "python -m src.models.plm_miner.train --config <yaml>."
        )

    def fit_from_path(self, train_path: str | Path) -> PLMMINERRecommender:
        from src.models.plm_miner.train import train_plm_miner

        config = dict(self.training_config)
        config.setdefault("data", {})["train_impressions"] = str(train_path)
        trained = train_plm_miner(config)
        self.__dict__.update(trained.__dict__)
        return self

    def _history_tensor(self, history: Any) -> torch.Tensor:
        items = np.asarray(history if history is not None else [], dtype=np.int64)
        valid = items[(items >= 0) & (items < self.num_items)][-self.max_history :]
        if valid.size == 0:
            return torch.full((1, 1), -1, dtype=torch.long)
        return torch.from_numpy(np.ascontiguousarray(valid, dtype=np.int64)).unsqueeze(0)

    def _category_inputs(
        self, history: torch.Tensor, cand_ids: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if self.item_category is None:
            return {}
        table = torch.from_numpy(self.item_category)
        hist = table[history.clamp_min(0)]
        return {
            "history_categories": torch.where(history >= 0, hist, torch.zeros_like(hist)),
            "candidate_categories": table[cand_ids],
        }

    def predict(
        self,
        user_ids: np.ndarray | None,
        item_ids: np.ndarray,
        history_item_idxs: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if not self.is_fitted or self.news_table is None or self.user_encoder is None:
            raise RuntimeError("PLMMINERRecommender is not trained.")
        candidates = np.asarray(item_ids, dtype=np.int64).reshape(-1)
        scores = np.zeros(candidates.size, dtype=np.float64)
        valid = (candidates >= 0) & (candidates < self.num_items)
        if not valid.any():
            return scores

        history = self._history_tensor(history_item_idxs)
        mask = history >= 0
        if not bool(mask.any()) and self.user_encoder.content_prior is None and self.item_scores:
            scores[valid] = [self.item_scores.get(int(i), 0.0) for i in candidates[valid]]
            if (~valid).any():
                scores[~valid] = scores[valid].min() - 1.0
            return scores

        table = torch.from_numpy(self.news_table)
        hist_emb = table[history.clamp_min(0)] * mask.unsqueeze(-1).float()
        cand_ids = torch.from_numpy(candidates[valid]).unsqueeze(0)
        cand_emb = table[cand_ids]
        extra = self._category_inputs(history, cand_ids)
        with torch.no_grad():
            output, _ = self.user_encoder(hist_emb, mask, cand_emb, **extra)
        scores[valid] = output[0].numpy().astype(np.float64)
        if (~valid).any():
            scores[~valid] = scores[valid].min() - 1.0
        return scores

    def encode_history(self, history_item_idxs: Any) -> np.ndarray:
        """Query vector for FAISS ANN retrieval: mean of the K MINER interest vectors."""
        assert self.news_table is not None and self.user_encoder is not None
        history = self._history_tensor(history_item_idxs)
        mask = history >= 0
        if not bool(mask.any()):
            return np.zeros(self.news_table.shape[1], dtype=np.float32)
        table = torch.from_numpy(self.news_table)
        with torch.no_grad():
            hist_emb = table[history.clamp_min(0)] * mask.unsqueeze(-1).float()
            interests = self.user_encoder.base_interests(hist_emb, mask)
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
