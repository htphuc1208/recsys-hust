"""Adaptive Gating Hybrid Recommender (P1 & P2 Core Contribution).

Fuses Collaborative Filtering (BPR/MF), Sequential (SASRec), and Content/Popularity
recommendation streams through an adaptive neural gating network or static ablation weights.
"""

import pickle
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch

from src.common.seed import set_seed
from src.models.base import BaseRecommender
from src.models.baselines.popularity import PopularityRecommender
from src.models.bpr import BPRRecommender
from src.models.hybrid.fusion import (
    branch_signal_mask,
    masked_standardize,
    renormalize_weights,
)
from src.models.hybrid.gating import AdaptiveGatingNetwork
from src.models.sequential.recommender import SASRecRecommender

HybridMode = Literal["adaptive", "static", "no_cf", "no_seq", "no_content"]


class AdaptiveGatingHybrid(BaseRecommender):
    """Core Contribution Recommender: Adaptive Gating Multi-Branch Hybrid.

    Integrates:
      1. Collaborative Filtering (BPRRecommender) -> Long-term preferences
      2. Sequential Model (SASRecRecommender)      -> Short-term dynamic interest
      3. Content / Item Baseline (Popularity)      -> Cold-start / Broad popularity
    Gated dynamically by AdaptiveGatingNetwork with full support for ablation studies.
    """

    def __init__(
        self,
        mode: HybridMode = "adaptive",
        embedding_dim: int = 64,
        static_weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
        normalize_branch_scores: bool = True,
        cf_checkpoint: str | Path | None = None,
        seq_checkpoint: str | Path | None = None,
        content_checkpoint: str | Path | None = None,
        cf_params: dict[str, Any] | None = None,
        seq_params: dict[str, Any] | None = None,
        content_params: dict[str, Any] | None = None,
        seed: int = 42,
        device: str | None = None,
        gate_impressions: str | Path | None = None,
        gate_sample_size: int | None = 50_000,
        gate_epochs: int = 3,
        gate_learning_rate: float = 1e-3,
        gate_batch_impressions: int = 256,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.mode: HybridMode = mode
        # Gate is trained only when held-out (temporal-val) impressions are provided;
        # until then adaptive mode falls back to static weights instead of random Xavier.
        self.gate_impressions = str(gate_impressions) if gate_impressions else None
        self.gate_sample_size = gate_sample_size
        self.gate_epochs = gate_epochs
        self.gate_learning_rate = gate_learning_rate
        self.gate_batch_impressions = gate_batch_impressions
        self.gate_trained = False
        self.gate_training_summary: dict[str, Any] = {}
        self.embedding_dim = embedding_dim
        self.static_weights = static_weights
        self.normalize_branch_scores = normalize_branch_scores
        self.seed = seed

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load or initialize branch sub-models
        self.cf_model: BaseRecommender = (
            BaseRecommender.load(cf_checkpoint)
            if cf_checkpoint
            else BPRRecommender(embedding_dim=embedding_dim, seed=seed, **(cf_params or {}))
        )
        self.seq_model: BaseRecommender = (
            BaseRecommender.load(seq_checkpoint)
            if seq_checkpoint
            else SASRecRecommender(embedding_dim=embedding_dim, seed=seed, **(seq_params or {}))
        )
        self.content_model: BaseRecommender = (
            BaseRecommender.load(content_checkpoint)
            if content_checkpoint
            else PopularityRecommender(**(content_params or {}))
        )

        # Gating network
        self.gating_network = AdaptiveGatingNetwork(
            embedding_dim=embedding_dim,
            hidden_dim=32,
            dropout_rate=0.1,
        ).to(self.device)

        # Expose item factors for FAISS indexing compatibility
        self.item_factors: np.ndarray | None = None
        self.popular_items_fallback: list[int] = []

        # If seq_model is not pre-fitted but cf_model is loaded, align item factors
        if (
            getattr(self.cf_model, "is_fitted", False)
            and hasattr(self.cf_model, "item_factors")
            and self.cf_model.item_factors is not None
        ):
            if not getattr(self.seq_model, "is_fitted", False):
                self.seq_model.num_items = len(self.cf_model.item_factors)
                self.seq_model.item_factors = self.cf_model.item_factors
                self.seq_model.is_fitted = True

    @property
    def user_factors(self) -> np.ndarray | None:
        """Expose CF user factors for FAISS vector index queries."""
        if hasattr(self.cf_model, "user_factors") and self.cf_model.user_factors is not None:
            return self.cf_model.user_factors
        return None

    def _get_branch_mask(self) -> torch.Tensor:
        """Return boolean mask tensor for active branches: [CF, SEQ, CONTENT]."""
        if self.mode == "no_cf":
            return torch.tensor([False, True, True], dtype=torch.bool)
        if self.mode == "no_seq":
            return torch.tensor([True, False, True], dtype=torch.bool)
        if self.mode == "no_content":
            return torch.tensor([True, True, False], dtype=torch.bool)
        return torch.tensor([True, True, True], dtype=torch.bool)

    def fit(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None
    ) -> "AdaptiveGatingHybrid":
        """Fit individual branch recommenders and calibrate gating network."""
        set_seed(self.seed)

        # 1. Fit sub-models if not already loaded from checkpoint
        if not getattr(self.cf_model, "is_fitted", False):
            self.cf_model.fit(train_df, val_df)
        if not getattr(self.seq_model, "is_fitted", False):
            self.seq_model.fit(train_df, val_df)
        if not getattr(self.content_model, "is_fitted", False):
            self.content_model.fit(train_df, val_df)

        # 2. Sync popular items fallback from sub-models
        self.popular_items_fallback = getattr(self.content_model, "popular_items", []) or getattr(
            self.cf_model, "popular_items_fallback", []
        )

        # 3. Cache combined item factors from sequential / CF branches
        if hasattr(self.seq_model, "item_factors") and self.seq_model.item_factors is not None:
            self.item_factors = self.seq_model.item_factors
        elif hasattr(self.cf_model, "item_factors") and self.cf_model.item_factors is not None:
            self.item_factors = self.cf_model.item_factors

        self.is_fitted = True

        # 4. Actually train the gating network on held-out impressions (bug #1 of the audit).
        if self.mode == "adaptive" and getattr(self, "gate_impressions", None):
            self.fit_gate(self.gate_impressions)
        return self

    def predict(
        self,
        user_ids: np.ndarray | None,
        item_ids: np.ndarray,
        history_item_idxs: list[int] | tuple[int, ...] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute hybrid recommendation score through adaptive gating or static ablation weights."""
        if not self.is_fitted:
            raise RuntimeError("AdaptiveGatingHybrid model must be fitted before predict().")

        candidates = np.asarray(item_ids, dtype=int)
        n_candidates = len(candidates)
        if n_candidates == 0:
            return np.array([], dtype=float)

        user_idx = self._first_user(user_ids)
        z_scores, available = self._branch_scores(user_ids, candidates, history_item_idxs, kwargs)
        weights = self._branch_weights(user_idx, candidates, history_item_idxs, available)
        return (weights * z_scores).sum(axis=1)

    # ------------------------------------------------------------------
    # Fusion internals
    # ------------------------------------------------------------------
    @staticmethod
    def _first_user(user_ids: np.ndarray | None) -> int | None:
        if user_ids is None:
            return None
        arr = np.asarray(user_ids).reshape(-1)
        return int(arr[0]) if arr.size else None

    def _branches(self) -> tuple[BaseRecommender, BaseRecommender, BaseRecommender]:
        return self.cf_model, self.seq_model, self.content_model

    def _branch_scores(
        self,
        user_ids: np.ndarray | None,
        candidates: np.ndarray,
        history_item_idxs: Any,
        kwargs: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (N, 3) fused-ready branch scores and the (N, 3) signal-availability mask."""
        user_idx = self._first_user(user_ids)
        branch_mask = self._get_branch_mask().cpu().numpy()
        normalize = getattr(self, "normalize_branch_scores", True)
        scores = np.zeros((candidates.size, 3), dtype=np.float64)
        available = np.zeros((candidates.size, 3), dtype=bool)
        for column, model in enumerate(self._branches()):
            if not branch_mask[column]:
                continue
            raw = np.asarray(
                model.predict(user_ids, candidates, history_item_idxs=history_item_idxs, **kwargs),
                dtype=np.float64,
            ).reshape(-1)
            signal = branch_signal_mask(model, user_idx, candidates, history_item_idxs)
            available[:, column] = signal
            if normalize:
                scores[:, column] = masked_standardize(raw, signal)
            else:
                scores[:, column] = np.where(signal, raw, 0.0)
        return scores, available

    def _static_weight_vector(self) -> np.ndarray:
        weights = np.asarray(self.static_weights, dtype=np.float64)
        weights = weights * self._get_branch_mask().cpu().numpy()
        return weights / weights.sum() if weights.sum() > 0 else np.full(3, 1.0 / 3.0)

    def _gate_inputs(
        self, user_idx: int | None, candidates: np.ndarray, history_item_idxs: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        """User/candidate representations consumed by the gating MLP."""
        user_repr = None
        if hasattr(self.seq_model, "encode_history") and history_item_idxs:
            user_repr = self.seq_model.encode_history(history_item_idxs)
        elif (
            getattr(self.cf_model, "user_factors", None) is not None
            and user_idx is not None
            and 0 <= user_idx < len(self.cf_model.user_factors)
        ):
            user_repr = self.cf_model.user_factors[user_idx]
        if user_repr is None:
            user_repr = np.zeros(self.embedding_dim, dtype=np.float32)

        item_repr = np.zeros((candidates.size, self.embedding_dim), dtype=np.float32)
        for source in (self.seq_model, self.cf_model):
            factors = getattr(source, "item_factors", None)
            if factors is None:
                continue
            valid = (candidates >= 0) & (candidates < len(factors))
            observed = getattr(source, "observed_item_mask", None)
            if observed is not None and len(observed) == len(factors):
                valid[valid] &= np.asarray(observed, dtype=bool)[candidates[valid]]
            item_repr[valid] = factors[candidates[valid]]
            break
        return np.asarray(user_repr, dtype=np.float32), item_repr

    def _branch_weights(
        self,
        user_idx: int | None,
        candidates: np.ndarray,
        history_item_idxs: Any,
        available: np.ndarray,
    ) -> np.ndarray:
        if self.mode != "adaptive" or not getattr(self, "gate_trained", False):
            base = np.tile(self._static_weight_vector(), (candidates.size, 1))
            return renormalize_weights(base, available)

        user_repr, item_repr = self._gate_inputs(user_idx, candidates, history_item_idxs)
        if self.gating_network.training:  # avoid a module walk on every request
            self.gating_network.eval()
        with torch.no_grad():
            weights = self.gating_network(
                torch.from_numpy(user_repr).to(self.device).float(),
                torch.from_numpy(item_repr).to(self.device).float(),
                branch_mask=torch.from_numpy(available).to(self.device),
            )
        return renormalize_weights(weights.cpu().numpy(), available)

    # ------------------------------------------------------------------
    # Gate training (listwise softmax over each held-out impression)
    # ------------------------------------------------------------------
    def fit_gate(
        self,
        impressions_path: str | Path,
        sample_size: int | None = None,
        epochs: int | None = None,
    ) -> dict[str, Any]:
        """Train the gating MLP with frozen branches on held-out impressions.

        Loss: multi-positive listwise cross-entropy
        ``-mean_{pos} log softmax_j(sum_k w_k(u, j) z_k(u, j))`` per impression, where the
        softmax runs over the impression's candidates and ``w`` is masked by branch signal.
        """
        import pyarrow.dataset as ds

        set_seed(self.seed)
        sample_size = sample_size if sample_size is not None else self.gate_sample_size
        epochs = epochs if epochs is not None else self.gate_epochs
        dataset = ds.dataset(str(impressions_path), format="parquet")
        columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels"]

        user_reprs: list[np.ndarray] = []
        cand_lists: list[np.ndarray] = []
        z_lists: list[np.ndarray] = []
        mask_lists: list[np.ndarray] = []
        label_lists: list[np.ndarray] = []
        for batch in dataset.to_batches(columns=columns, batch_size=2048):
            rows = batch.to_pydict()
            for i in range(len(rows["user_idx"])):
                labels = np.asarray(rows["labels"][i] or [], dtype=np.float32)
                if labels.size < 2 or labels.sum() == 0 or labels.sum() == labels.size:
                    continue
                candidates = np.asarray(rows["candidate_item_idxs"][i], dtype=np.int64)
                history = rows["history_item_idxs"][i] or []
                user_idx = int(rows["user_idx"][i])
                users = np.array([user_idx], dtype=np.int64)
                z, available = self._branch_scores(users, candidates, history, {})
                user_repr, _ = self._gate_inputs(user_idx, candidates, history)
                user_reprs.append(user_repr)
                cand_lists.append(candidates)
                z_lists.append(z.astype(np.float32))
                mask_lists.append(available)
                label_lists.append(labels)
                if sample_size is not None and len(label_lists) >= sample_size:
                    break
            if sample_size is not None and len(label_lists) >= sample_size:
                break
        if not label_lists:
            raise ValueError("Không có impression hợp lệ để huấn luyện gate.")

        network = self.gating_network
        optimizer = torch.optim.AdamW(network.parameters(), lr=self.gate_learning_rate)
        rng = np.random.default_rng(self.seed)
        num = len(label_lists)
        history_loss: list[float] = []
        for _epoch in range(int(epochs)):
            network.train()
            order = rng.permutation(num)
            total, steps = 0.0, 0
            for start in range(0, num, self.gate_batch_impressions):
                index = order[start : start + self.gate_batch_impressions]
                loss = self._gate_batch_loss(
                    [user_reprs[i] for i in index],
                    [cand_lists[i] for i in index],
                    [z_lists[i] for i in index],
                    [mask_lists[i] for i in index],
                    [label_lists[i] for i in index],
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.item())
                steps += 1
            history_loss.append(total / max(1, steps))
        network.eval()
        self.gate_trained = True
        mean_mask = np.concatenate(mask_lists).mean(axis=0)
        self.gate_training_summary = {
            "impressions_path": str(impressions_path),
            "train_impressions": num,
            "epochs": int(epochs),
            "loss_per_epoch": [round(value, 6) for value in history_loss],
            "branch_signal_rate": {
                name: round(float(rate), 4)
                for name, rate in zip(("cf", "seq", "content"), mean_mask, strict=True)
            },
        }
        return self.gate_training_summary

    def _gate_batch_loss(
        self,
        user_reprs: list[np.ndarray],
        cand_lists: list[np.ndarray],
        z_lists: list[np.ndarray],
        mask_lists: list[np.ndarray],
        label_lists: list[np.ndarray],
    ) -> torch.Tensor:
        sizes = [len(c) for c in cand_lists]
        segment = np.repeat(np.arange(len(sizes)), sizes)
        flat_candidates = np.concatenate(cand_lists)
        _, item_repr = self._gate_inputs(None, flat_candidates, None)
        user = torch.from_numpy(np.stack(user_reprs)).to(self.device).float()[segment]
        items = torch.from_numpy(item_repr).to(self.device).float()
        mask = torch.from_numpy(np.concatenate(mask_lists)).to(self.device)
        z = torch.from_numpy(np.concatenate(z_lists)).to(self.device).float()
        weights = self.gating_network(user, items, branch_mask=mask)
        weights = weights * mask.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        fused = (weights * z).sum(dim=1)

        max_size = max(sizes)
        padded = torch.full((len(sizes), max_size), float("-inf"), device=self.device)
        positions = torch.from_numpy(np.concatenate([np.arange(size) for size in sizes])).to(
            self.device
        )
        seg_t = torch.from_numpy(segment).to(self.device)
        padded[seg_t, positions] = fused
        labels = torch.zeros((len(sizes), max_size), device=self.device)
        labels[seg_t, positions] = torch.from_numpy(np.concatenate(label_lists)).to(self.device)
        log_probs = torch.log_softmax(padded, dim=1).masked_fill(labels == 0, 0.0)
        return -(log_probs.sum(dim=1) / labels.sum(dim=1)).mean()

    def recommend(
        self,
        user_ids: np.ndarray,
        top_k: int = 10,
        filter_seen: bool = True,
        user_histories: dict[int, list[int]] | None = None,
        **kwargs: Any,
    ) -> dict[int, list[int]]:
        """Generate top-K recommendations for target users."""
        recs: dict[int, list[int]] = {}
        total_items = len(self.item_factors) if self.item_factors is not None else 1000
        all_candidates = np.arange(total_items, dtype=int)

        for u in user_ids:
            u_int = int(u)
            history = user_histories.get(u_int, []) if user_histories else []
            scores = self.predict(
                user_ids=np.array([u_int]),
                item_ids=all_candidates,
                history_item_idxs=history,
            )

            seen = (
                getattr(self.cf_model, "user_seen_items", {}).get(u_int, set())
                if filter_seen
                else set()
            )
            if filter_seen and seen:
                seen_idx = [i for i in seen if 0 <= i < total_items]
                scores[seen_idx] = -np.inf

            top_idx = np.argpartition(-scores, min(top_k, total_items - 1))[:top_k]
            sorted_top = top_idx[np.argsort(-scores[top_idx])]
            recs[u_int] = [int(x) for x in sorted_top.tolist()]

        return recs

    def save(self, path: Any) -> None:
        """Serialize hybrid recommender to disk."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Any) -> "AdaptiveGatingHybrid":
        """Deserialize hybrid recommender from disk."""
        file_path = Path(path)
        with open(file_path, "rb") as f:
            model = pickle.load(f)
        return model
