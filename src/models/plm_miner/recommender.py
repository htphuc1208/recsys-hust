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


class PLMMINERRecommender(BaseRecommender):
    def __init__(
        self,
        news_table: np.ndarray | None = None,
        user_encoder: Any | None = None,
        max_history: int = 50,
        training_config: dict[str, Any] | None = None,
        item_category: np.ndarray | None = None,
        popular_items_fallback: list[int] | None = None,
        item_scores: dict[int, float] | None = None,
        observed_item_mask: np.ndarray | None = None,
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
        self.observed_item_mask: np.ndarray | None = (
            np.asarray(observed_item_mask, dtype=bool) if observed_item_mask is not None else None
        )
        self.is_fitted = news_table is not None and user_encoder is not None

    @property
    def num_items(self) -> int:
        return 0 if self.news_table is None else int(self.news_table.shape[0])

    @property
    def item_factors(self) -> np.ndarray | None:
        """Exposed for FAISS retrieval (inner product against ``encode_history``)."""
        return self.news_table

    @property
    def indexable_item_mask(self) -> np.ndarray | None:
        """All catalog rows with valid PLM embeddings are indexable, including cold items.

        Kept strictly separate from ``observed_item_mask`` (which tracks items seen in training
        clicks/history) so cold-start items still enter the FAISS retrieval index.
        """
        if self.news_table is None:
            return None
        return np.isfinite(self.news_table).all(axis=1)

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

    def predict_batch(
        self,
        histories: list[Any],
        candidate_lists: list[list[int] | np.ndarray],
        *,
        batch_size: int = 256,
        device: str | torch.device | None = None,
    ) -> list[np.ndarray]:
        """Exact batched scoring over multiple impressions (uses CUDA automatically when available)."""
        if not self.is_fitted or self.news_table is None or self.user_encoder is None:
            raise RuntimeError("PLMMINERRecommender is not trained.")
        if len(histories) != len(candidate_lists):
            raise ValueError("histories and candidate_lists must have the same length.")
        if not histories:
            return []

        if device is None:
            target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            target = torch.device(device)

        results: list[np.ndarray] = [
            np.zeros(len(cands), dtype=np.float64) for cands in candidate_lists
        ]
        needs_model: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        content_prior_is_none = getattr(self.user_encoder, "content_prior", None) is None

        for idx, (hist_raw, cand_raw) in enumerate(zip(histories, candidate_lists, strict=True)):
            cands = np.asarray(cand_raw, dtype=np.int64).reshape(-1)
            if cands.size == 0:
                continue
            valid_c = (cands >= 0) & (cands < self.num_items)
            if not valid_c.any():
                continue
            hist_arr = np.asarray(hist_raw if hist_raw is not None else [], dtype=np.int64)
            valid_h = hist_arr[(hist_arr >= 0) & (hist_arr < self.num_items)][-self.max_history :]
            if valid_h.size == 0 and content_prior_is_none and self.item_scores:
                scores = results[idx]
                scores[valid_c] = [self.item_scores.get(int(i), 0.0) for i in cands[valid_c]]
                if (~valid_c).any():
                    scores[~valid_c] = scores[valid_c].min() - 1.0
                continue
            needs_model.append((idx, valid_h, cands[valid_c], valid_c))

        if not needs_model:
            return results

        # Bucket by (candidate_count, history_count) to minimize padding overhead;
        # each item retains its original index so output order is unchanged.
        needs_model.sort(key=lambda item: (item[2].size, item[1].size))

        orig_device = next(self.user_encoder.parameters()).device
        table_t = torch.from_numpy(self.news_table).to(target)
        cat_t = (
            torch.from_numpy(self.item_category).to(target)
            if self.item_category is not None
            else None
        )
        self.user_encoder.to(target).eval()
        try:
            with torch.no_grad():
                for start in range(0, len(needs_model), batch_size):
                    chunk = needs_model[start : start + batch_size]
                    bsz = len(chunk)
                    max_h = max(1, max(item[1].size for item in chunk))
                    max_c = max(item[2].size for item in chunk)

                    hist_ids = torch.full((bsz, max_h), -1, dtype=torch.long)
                    cand_ids = torch.zeros((bsz, max_c), dtype=torch.long)
                    for row_i, (_, vh, vc, _) in enumerate(chunk):
                        if vh.size > 0:
                            hist_ids[row_i, : vh.size] = torch.from_numpy(vh)
                        cand_ids[row_i, : vc.size] = torch.from_numpy(vc)

                    hist_ids = hist_ids.to(target)
                    cand_ids = cand_ids.to(target)
                    mask = hist_ids >= 0
                    hist_emb = table_t[hist_ids.clamp_min(0)] * mask.unsqueeze(-1).float()
                    cand_emb = table_t[cand_ids]
                    extra: dict[str, torch.Tensor] = {}
                    if cat_t is not None:
                        h_cat = cat_t[hist_ids.clamp_min(0)]
                        extra["history_categories"] = torch.where(
                            mask, h_cat, torch.zeros_like(h_cat)
                        )
                        extra["candidate_categories"] = cat_t[cand_ids]

                    output, _ = self.user_encoder(hist_emb, mask, cand_emb, **extra)
                    out_np = output.float().cpu().numpy()
                    for row_i, (orig_idx, _, vc, valid_c) in enumerate(chunk):
                        scores = results[orig_idx]
                        scores[valid_c] = out_np[row_i, : vc.size].astype(np.float64)
                        if (~valid_c).any():
                            scores[~valid_c] = scores[valid_c].min() - 1.0
        finally:
            self.user_encoder.to(orig_device).eval()

        return results

    def encode_history(self, history_item_idxs: Any) -> np.ndarray:
        """Single query vector for FAISS ANN retrieval: mean of the user encoder's interests."""
        assert self.news_table is not None and self.user_encoder is not None
        history = self._history_tensor(history_item_idxs)
        mask = history >= 0
        if not bool(mask.any()):
            return np.zeros(self.news_table.shape[1], dtype=np.float32)
        table = torch.from_numpy(self.news_table)
        with torch.no_grad():
            hist_emb = table[history.clamp_min(0)] * mask.unsqueeze(-1).float()
            if hasattr(self.user_encoder, "encode_contextualized_interests"):
                interests, _ = self.user_encoder.encode_contextualized_interests(hist_emb, mask)
            else:
                interests = self.user_encoder.base_interests(hist_emb, mask)
        return interests.mean(dim=1)[0].numpy().astype(np.float32)

    def encode_history_multi_interest(
        self, history_item_idxs: Any, num_vectors: int = 4
    ) -> np.ndarray:
        """Multi-interest query matrix ``[M, D]`` for FAISS retrieval without collapsing interests.

        Selects up to ``num_vectors`` highest-salience interest vectors from the user encoder
        (deduplicating near-identical directions with cosine > 0.92). Falls back cleanly to a
        single row ``[1, D]`` for single-vector encoders (MeanPool / NRMS).
        """
        assert self.news_table is not None and self.user_encoder is not None
        history = self._history_tensor(history_item_idxs)
        mask = history >= 0
        if not bool(mask.any()):
            return np.zeros((0, self.news_table.shape[1]), dtype=np.float32)
        table = torch.from_numpy(self.news_table)
        with torch.no_grad():
            hist_emb = table[history.clamp_min(0)] * mask.unsqueeze(-1).float()
            if hasattr(self.user_encoder, "encode_contextualized_interests"):
                interests_t, salience_t = self.user_encoder.encode_contextualized_interests(
                    hist_emb, mask
                )
                salience = salience_t[0].numpy()
            else:
                interests_t = self.user_encoder.base_interests(hist_emb, mask)
                salience = np.arange(interests_t.shape[1], 0, -1, dtype=np.float32)
        vectors = interests_t[0].numpy().astype(np.float32)
        if vectors.shape[0] <= 1 or num_vectors <= 1:
            return vectors.mean(axis=0, keepdims=True).astype(np.float32)

        order = np.argsort(-salience, kind="stable")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normed = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 1e-8)
        selected: list[int] = []
        for idx in order.tolist():
            if norms[idx, 0] <= 1e-8:
                continue
            if selected and any(float(normed[idx] @ normed[prev]) > 0.92 for prev in selected):
                continue
            selected.append(idx)
            if len(selected) >= num_vectors:
                break
        if not selected:
            return vectors.mean(axis=0, keepdims=True).astype(np.float32)
        return np.ascontiguousarray(vectors[selected], dtype=np.float32)

    def explain_top_history(
        self, history_item_idxs: Any, candidate_item_idxs: np.ndarray | list[int]
    ) -> list[int | None]:
        """Return the highest-attention historical ``item_idx`` explaining each candidate."""
        candidates = np.asarray(candidate_item_idxs, dtype=np.int64).reshape(-1)
        if not self.is_fitted or self.news_table is None or self.user_encoder is None:
            return [None] * int(candidates.size)
        history = self._history_tensor(history_item_idxs)
        mask = history >= 0
        if not bool(mask.any()) or not candidates.size:
            return [None] * int(candidates.size)
        valid = (candidates >= 0) & (candidates < self.num_items)
        if not valid.any():
            return [None] * int(candidates.size)
        table = torch.from_numpy(self.news_table)
        hist_emb = table[history.clamp_min(0)] * mask.unsqueeze(-1).float()
        cand_ids = torch.from_numpy(candidates[valid]).unsqueeze(0)
        cand_emb = table[cand_ids]
        extra = self._category_inputs(history, cand_ids)
        with torch.no_grad():
            if hasattr(self.user_encoder, "candidate_history_weights"):
                weights = self.user_encoder.candidate_history_weights(
                    hist_emb, mask, cand_emb, **extra
                )[0].numpy()
            else:
                sim = torch.einsum("bnd,bld->bnl", cand_emb, hist_emb)[0].numpy()
                weights = np.where(mask[0].numpy()[None, :], sim, -np.inf)
        hist_np = history[0].numpy()
        best_positions = np.argmax(weights, axis=1)
        result: list[int | None] = [None] * int(candidates.size)
        valid_indices = np.flatnonzero(valid)
        for out_pos, h_pos in zip(valid_indices.tolist(), best_positions.tolist(), strict=True):
            item_val = int(hist_np[h_pos])
            result[out_pos] = item_val if item_val >= 0 else None
        return result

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
