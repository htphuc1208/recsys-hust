from __future__ import annotations

import numpy as np
import torch

from src.models.base import BaseRecommender
from src.models.neural_content.collator import ImpressionCollator, move_batch


class NeuralContentRecommender(BaseRecommender):
    def __init__(self, model=None, feature_store=None, lexical=None, device="cpu", **kwargs):
        super().__init__(**kwargs)
        self.model, self.feature_store, self.device = model, feature_store, device
        self.collator = (
            ImpressionCollator(feature_store, lexical, time_context=model.time_context)
            if feature_store and model
            else None
        )
        self.is_fitted = model is not None and feature_store is not None
        self.num_items = feature_store.n_items if feature_store else 0

    def fit(self, train_df, val_df=None):
        raise ValueError(
            "NCB-V2 requires impression-level training; use its CLI train --config ..."
        )

    @torch.inference_mode()
    def predict(self, user_ids, item_ids, history_item_idxs=None, **kwargs):
        if not self.is_fitted:
            raise RuntimeError("Load a trained NCB-V2 checkpoint and matching feature store first")
        users, items = np.asarray(user_ids).reshape(-1), np.asarray(item_ids).reshape(-1)
        if users.size not in [1, len(items)]:
            raise ValueError("Invalid user/candidate mapping")
        if users.size > 1 and len(set(users.tolist())) > 1:
            raise ValueError("Supply one impression/user at a time, with its explicit history")
        if history_item_idxs is None:
            raise ValueError(
                "Explicit impression history required; never reconstruct from future train clicks"
            )
        if len(items) == 0:
            return np.empty(0, dtype=np.float32)
        self.model.to(self.device).eval()
        row = {
            "impression_id": 0,
            "user_idx": int(users[0]),
            "history_ids": list(history_item_idxs),
            "candidate_ids": items.tolist(),
            "labels": None,
            "timestamp": kwargs.get("timestamp"),
        }
        # Match dataset history truncation/deduplication for project evaluator and submission.
        from src.models.neural_content.utils import ordered_history

        row["history_ids"] = ordered_history(
            row["history_ids"],
            self.model.architecture.get(
                "max_history_length", self.model.user.position.num_embeddings
            ),
        )
        chunk = int(self.config.get("inference_candidate_chunk_size", 256))
        if chunk <= 0:
            raise ValueError("inference_candidate_chunk_size must be positive")
        scores = []
        for start in range(0, len(items), chunk):
            current = dict(row, candidate_ids=items[start : start + chunk].tolist())
            batch = move_batch(self.collator([current]), self.device)
            with torch.autocast(
                device_type=torch.device(self.device).type,
                dtype=torch.float16,
                enabled=torch.device(self.device).type == "cuda"
                and self.config.get("precision", "fp16") == "fp16",
            ):
                prediction = self.model(batch)
            scores.append(prediction["scores"][0].float().cpu().numpy())
        return np.concatenate(scores)

    def recommend(
        self, user_ids, top_k=10, filter_seen=True, user_histories=None, candidate_item_idxs=None
    ):
        if user_histories is None:
            raise ValueError("Explicit user_histories required")
        candidates = (
            np.arange(self.num_items)
            if candidate_item_idxs is None
            else np.asarray(candidate_item_idxs)
        )
        result = {}
        for user in user_ids:
            history = user_histories.get(int(user), [])
            available = candidates[~np.isin(candidates, history)] if filter_seen else candidates
            scores = self.predict([user], available, history_item_idxs=history)
            result[int(user)] = available[np.argsort(-scores, kind="stable")[:top_k]].tolist()
        return result

    def __getstate__(self):
        """Small portable inference pickle; external features are never embedded."""
        if self.collator.lexical is not None and not self.config.get("lexical_path"):
            raise ValueError("Provide lexical_path when exporting an adapter with lexical features")
        state = self.__dict__.copy()
        state["_store_descriptor"] = {
            "metadata_dir": str(self.feature_store.metadata_dir),
            "semantic_dir": str(self.feature_store.semantic_dir),
            "fields": list(self.feature_store.semantic),
            "mapping_hash": self.feature_store.mapping_hash,
            "expected_semantic": self.feature_store.expected_semantic,
            "active_groups": self.feature_store.active_groups,
            "required_items": self.feature_store.required_items,
        }
        state["_architecture"] = self.model.architecture
        state["_store_hash"] = self.feature_store.manifest_hash
        from src.models.neural_content.utils import file_hash

        state["_lexical_hash"] = (
            file_hash(self.config["lexical_path"]) if self.config.get("lexical_path") else None
        )
        lexical = self.collator.lexical
        if lexical is not None:
            matcher = getattr(lexical, "matcher", lexical)
            state["_lexical_runtime"] = {
                "settings": {
                    name: getattr(matcher, name)
                    for name in ["max_history", "recency", "decay", "active_groups"]
                    if hasattr(matcher, name)
                },
                "mean": getattr(lexical, "mean", None),
                "scale": getattr(lexical, "scale", None),
            }
        state["_weights"] = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        state["model"], state["feature_store"], state["collator"], state["device"] = (
            None,
            None,
            None,
            "cpu",
        )
        return state

    def __setstate__(self, state):
        import pickle
        from pathlib import Path

        from src.models.neural_content.feature_store import NewsFeatureStore
        from src.models.neural_content.model import NeuralContentModel

        descriptor, architecture, weights = (
            state.pop("_store_descriptor"),
            state.pop("_architecture"),
            state.pop("_weights"),
        )
        self.__dict__.update(state)
        self.feature_store = NewsFeatureStore(**descriptor)
        if self.feature_store.manifest_hash != state["_store_hash"]:
            raise ValueError("Inference feature store manifest mismatch")
        self.model = NeuralContentModel(**architecture).eval()
        self.model.load_state_dict(weights)
        lexical = None
        if self.config.get("lexical_path"):
            from src.models.neural_content.utils import file_hash

            if file_hash(self.config["lexical_path"]) != state["_lexical_hash"]:
                raise ValueError("Inference lexical artifact mismatch")
            with Path(self.config["lexical_path"]).open("rb") as stream:
                lexical = pickle.load(stream)["matcher"]
            runtime = state.get("_lexical_runtime", {})
            for name, value in runtime.get("settings", {}).items():
                setattr(lexical, name, value)
            if runtime.get("mean") is not None:
                from src.features.neural_content_lexical_cache import CachedLexicalFeatures

                lexical = CachedLexicalFeatures(
                    lexical, [], expected_lexical_hash=state["_lexical_hash"]
                )
                lexical.mean = np.asarray(runtime["mean"], dtype=np.float32)
                lexical.scale = np.asarray(runtime["scale"], dtype=np.float32)
                if (
                    lexical.mean.shape != (len(lexical.names),)
                    or lexical.scale.shape != lexical.mean.shape
                    or not (lexical.scale > 0).all()
                ):
                    raise ValueError("Invalid inference lexical normalization")
        self.collator = ImpressionCollator(
            self.feature_store, lexical, time_context=self.model.time_context
        )
