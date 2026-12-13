"""CA-Gate: Cold-Aware, reliability-gated hybrid meta-ranker.

Replaces the old gate (fed only with SASRec ID vectors, which are all-zero exactly where
the decision matters) with a gate that sees *why* a branch may be unreliable:

context φ(u, i, impression) per candidate, per branch k:
    availability m_k, masked z-score z_k, rank percentile, impression signal rate,
    impression score dispersion (branch confidence)
global:
    known user, has history, log history length, log train clicks of the item,
    zero-click (catalog-cold) item, log train clicks of the user, log #candidates

score(u, i) = Σ_k w_k(φ) · (softplus(a_k) · z_k + b_k),  w = masked softmax(MLP(φ))

Branches without signal get w_k = 0 (hard masking). The gate is trained with a
multi-positive listwise softmax loss on Temporal Val (Day 6) impressions while every
branch stays frozen (branches are fit on Sub-Train only).

Optional label-free branch ``exposure`` (:class:`ExposurePrior`): inverse causal exposure
counts from impression logs, equally fresh on Val, Dev and Test — unlike the click prior,
whose Sub-Train counts go stale (``reports/cog_news_progress.md`` §4c, Full Dev).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.seed import set_seed
from src.features.exposure import ExposureTable
from src.models.base import BaseRecommender
from src.models.hybrid.fusion import branch_signal_mask, masked_standardize

PER_BRANCH_FEATURES = 5
GLOBAL_FEATURES = 7


class PopularityPrior(BaseRecommender):
    """log1p(train clicks) prior — the safety net for empty-history users."""

    def __init__(self, click_counts: np.ndarray | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.click_counts = (
            np.asarray(click_counts, dtype=np.float64) if click_counts is not None else None
        )
        self.is_fitted = click_counts is not None

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> PopularityPrior:
        items = train_df["item_idx"].to_numpy(dtype=np.int64)
        if "label" in train_df.columns:
            items = items[train_df["label"].to_numpy() == 1]
        items = items[items >= 0]
        self.click_counts = np.bincount(items).astype(np.float64)
        self.is_fitted = True
        return self

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray, **kwargs: Any) -> np.ndarray:
        assert self.click_counts is not None
        items = np.asarray(item_ids, dtype=np.int64).reshape(-1)
        scores = np.zeros(items.size, dtype=np.float64)
        valid = (items >= 0) & (items < self.click_counts.size)
        scores[valid] = np.log1p(self.click_counts[items[valid]])
        return scores

    def signal_mask(self, user_idx: int | None, items: np.ndarray, history: Any) -> np.ndarray:
        return items >= 0  # zero clicks is itself information ("not popular yet")

    def recommend(self, user_ids: np.ndarray, top_k: int = 10, filter_seen: bool = True):
        assert self.click_counts is not None
        top = np.argsort(-self.click_counts, kind="stable")[:top_k].tolist()
        return {int(user): list(top) for user in np.asarray(user_ids).reshape(-1)}


class ExposurePrior(BaseRecommender):
    """Label-free causal prior: ``-log1p`` of decayed exposures before the impression.

    Exposures (how often a news was shown as a candidate, ``src.features.exposure``) read only
    impression logs, so the prior is as fresh on Test as on Val. On all 431,517 Temporal Val
    impressions *more* exposure means *fewer* clicks inside an impression (AUC 0.456 for
    +exposure): broad stories are shown to everyone, niche ones only to targeted users. Hence
    the minus sign: with a 6 h half-life (chosen on Val) the prior reaches AUC 0.544 / NDCG@10
    0.295 on Val, vs 0.533 / 0.285 for log1p(Sub-Train clicks).
    """

    def __init__(self, table: ExposureTable | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.table = table
        self.is_fitted = table is not None

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> ExposurePrior:
        if self.table is None:
            raise ValueError(
                "ExposurePrior needs an ExposureTable (python -m src.features.exposure)"
            )
        self.is_fitted = True
        return self

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray, **kwargs: Any) -> np.ndarray:
        items = np.asarray(item_ids, dtype=np.int64).reshape(-1)
        time = _impression_seconds(kwargs)
        if self.table is None or time is None:
            return np.full(items.size, np.nan)  # no impression time -> no signal (gate masks NaN)
        return -np.log1p(self.table.query(items, time))

    def signal_mask(self, user_idx: int | None, items: np.ndarray, history: Any) -> np.ndarray:
        upper = self.table.num_items if self.table is not None else 0
        return (items >= 0) & (items < upper)  # zero exposure so far is itself information

    def recommend(self, user_ids: np.ndarray, top_k: int = 10, filter_seen: bool = True):
        raise NotImplementedError("ExposurePrior scores candidates at an impression time only")


class ColdAwareGateNetwork(nn.Module):
    """MLP over reliability context → per-branch logits + per-branch affine calibration."""

    def __init__(self, num_branches: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        input_dim = num_branches * PER_BRANCH_FEATURES + GLOBAL_FEATURES
        self.num_branches = num_branches
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_branches),
        )
        self.scale = nn.Parameter(torch.full((num_branches,), math.log(math.e - 1.0)))
        self.bias = nn.Parameter(torch.zeros(num_branches))

    def forward(
        self, context: torch.Tensor, z: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.mlp(context).masked_fill(~mask, -1e9)
        weights = torch.softmax(logits, dim=-1) * mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        calibrated = F.softplus(self.scale) * z + self.bias
        fused = (weights * calibrated * mask.float()).sum(dim=-1)
        return fused, weights


class CAGateHybrid(BaseRecommender):
    """Cold-aware gated fusion of arbitrary frozen branches (CoG-News, Content, BPR, Pop)."""

    def __init__(
        self,
        branch_checkpoints: dict[str, str] | None = None,
        include_popularity_prior: bool = True,
        exposure_table: str | Path | None = None,
        exposure_half_life_hours: float = 6.0,
        gate_impressions: str | Path | None = None,
        gate_sample_size: int | None = 50_000,
        gate_epochs: int = 5,
        gate_learning_rate: float = 2e-3,
        gate_batch_impressions: int = 256,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        seed: int = 42,
        device: str = "cpu",
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.branch_checkpoints = dict(branch_checkpoints or {})
        self.include_popularity_prior = include_popularity_prior
        self.exposure_table = str(exposure_table) if exposure_table else None
        self.exposure_half_life_hours = float(exposure_half_life_hours)
        self.gate_impressions = str(gate_impressions) if gate_impressions else None
        self.gate_sample_size = gate_sample_size
        self.gate_epochs = gate_epochs
        self.gate_learning_rate = gate_learning_rate
        self.gate_batch_impressions = gate_batch_impressions
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.seed = seed
        self.device = torch.device(device)
        self.branches: dict[str, BaseRecommender] = {}
        self.item_clicks = np.zeros(0, dtype=np.float64)
        self.user_clicks = np.zeros(0, dtype=np.float64)
        self.gate: ColdAwareGateNetwork | None = None
        self.gate_trained = False
        self.gate_training_summary: dict[str, Any] = {}

    # ------------------------------------------------------------------
    @property
    def branch_names(self) -> list[str]:
        return list(self.branches)

    def add_branch(self, name: str, model: BaseRecommender) -> None:
        self.branches[name] = model

    # Serving-bundle compatibility (src.indexing.branches.model_branches): expose the
    # branches that can back a FAISS retriever under the hybrid attribute names.
    @property
    def cf_model(self) -> BaseRecommender | None:
        return self.branches.get("cf")

    @property
    def seq_model(self) -> BaseRecommender | None:
        return self.branches.get("cog_news") or self.branches.get("seq")

    @property
    def content_model(self) -> BaseRecommender | None:
        return self.branches.get("content")

    @property
    def user_factors(self) -> np.ndarray | None:
        return getattr(self.cf_model, "user_factors", None)

    @property
    def popular_items_fallback(self) -> list[int]:
        clicks = self.item_clicks
        order = np.argsort(-clicks, kind="stable")[:1000]
        return [int(item) for item in order if clicks[item] > 0]

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> CAGateHybrid:
        set_seed(self.seed)
        for name, path in self.branch_checkpoints.items():
            if name not in self.branches:
                self.branches[name] = BaseRecommender.load(path)
        positives = train_df
        if "label" in train_df.columns:
            positives = train_df.loc[train_df["label"] == 1]
        items = positives["item_idx"].to_numpy(dtype=np.int64)
        users = positives["user_idx"].to_numpy(dtype=np.int64)
        self.item_clicks = np.bincount(items[items >= 0]).astype(np.float64)
        self.user_clicks = np.bincount(users[users >= 0]).astype(np.float64)
        if self.include_popularity_prior and "popularity" not in self.branches:
            self.branches["popularity"] = PopularityPrior(self.item_clicks)
        if self.exposure_table and "exposure" not in self.branches:
            table = ExposureTable.load(self.exposure_table).select(self.exposure_half_life_hours)
            self.branches["exposure"] = ExposurePrior(table)
        if not self.branches:
            raise ValueError("CA-Gate needs at least one branch")
        self.gate = ColdAwareGateNetwork(len(self.branches), self.hidden_dim, self.dropout).to(
            self.device
        )
        self.is_fitted = True
        if self.gate_impressions:
            self.fit_gate(self.gate_impressions)
        return self

    # ------------------------------------------------------------------
    def _features(
        self, user_idx: int | None, candidates: np.ndarray, history: Any, **branch_kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (context [N, F], z [N, K], mask [N, K]) for one impression.

        ``branch_kwargs`` (e.g. ``impression_time``) are forwarded to every branch.
        """
        outputs = self.branch_scores(user_idx, candidates, history, **branch_kwargs)
        history_len = 0 if history is None else len(history)
        return self.assemble_features(user_idx, candidates, history_len, outputs)

    def branch_scores(
        self, user_idx: int | None, candidates: np.ndarray, history: Any, **branch_kwargs: Any
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """(raw score, signal mask) of every branch for one impression — the costly part,
        cached by ``src.experiments.gate_cache`` to train gate variants without re-scoring."""
        users = np.array([user_idx if user_idx is not None else -1], dtype=np.int64)
        outputs = []
        for model in self.branches.values():
            raw = np.asarray(
                model.predict(users, candidates, history_item_idxs=history, **branch_kwargs),
                dtype=np.float64,
            ).reshape(-1)
            signal = branch_signal_mask(model, user_idx, candidates, history)
            signal &= np.isfinite(raw)
            outputs.append((raw, signal))
        return outputs

    def assemble_features(
        self,
        user_idx: int | None,
        candidates: np.ndarray,
        history_len: int,
        branch_outputs: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gate inputs from per-branch ``(raw, signal)`` given in ``self.branches`` order."""
        n = candidates.size
        k = len(branch_outputs)
        z = np.zeros((n, k), dtype=np.float32)
        mask = np.zeros((n, k), dtype=bool)
        per_branch = np.zeros((n, k, PER_BRANCH_FEATURES), dtype=np.float32)
        for column, (raw, signal) in enumerate(branch_outputs):
            z_k = masked_standardize(raw, signal)
            mask[:, column] = signal
            z[:, column] = z_k
            rate = float(signal.mean()) if n else 0.0
            dispersion = 0.0
            percentile = np.zeros(n)
            if signal.sum() > 1:
                values = raw[signal]
                dispersion = float(np.log1p(values.std()))
                order = np.argsort(np.argsort(-values, kind="stable"), kind="stable")
                percentile[signal] = 1.0 - order / max(1, values.size - 1)
            per_branch[:, column] = np.stack(
                [
                    signal.astype(np.float32),
                    z_k.astype(np.float32),
                    percentile.astype(np.float32),
                    np.full(n, rate, dtype=np.float32),
                    np.full(n, dispersion, dtype=np.float32),
                ],
                axis=1,
            )
        valid_items = (candidates >= 0) & (candidates < self.item_clicks.size)
        item_clicks = np.zeros(n)
        item_clicks[valid_items] = self.item_clicks[candidates[valid_items]]
        known_user = user_idx is not None and 0 <= user_idx < self.user_clicks.size
        user_clicks = self.user_clicks[user_idx] if known_user else 0.0
        max_item = math.log1p(max(1.0, float(self.item_clicks.max(initial=1.0))))
        global_features = np.stack(
            [
                np.full(n, float(known_user and user_clicks > 0)),
                np.full(n, float(history_len > 0)),
                np.full(n, math.log1p(history_len) / math.log(1000.0)),
                np.log1p(item_clicks) / max_item,
                (item_clicks == 0).astype(np.float64),
                np.full(n, math.log1p(user_clicks) / math.log(1000.0)),
                np.full(n, math.log1p(n) / math.log(300.0)),
            ],
            axis=1,
        ).astype(np.float32)
        context = np.concatenate([per_branch.reshape(n, -1), global_features], axis=1)
        return context, z, mask

    def _fuse(
        self, context: np.ndarray, z: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.gate is not None
        if not self.gate_trained:
            # Untrained: equal weights over available branches (never random weights).
            weights = mask / np.maximum(mask.sum(axis=1, keepdims=True), 1)
            return (weights * z).sum(axis=1), weights
        if self.gate.training:
            self.gate.eval()
        with torch.no_grad():
            fused, weights = self.gate(
                torch.from_numpy(context).to(self.device),
                torch.from_numpy(z).to(self.device),
                torch.from_numpy(mask).to(self.device),
            )
        return fused.cpu().numpy().astype(np.float64), weights.cpu().numpy()

    def predict(
        self,
        user_ids: np.ndarray | None,
        item_ids: np.ndarray,
        history_item_idxs: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("CAGateHybrid must be fitted before predict().")
        candidates = np.asarray(item_ids, dtype=np.int64).reshape(-1)
        if candidates.size == 0:
            return np.empty(0, dtype=np.float64)
        user_idx = None
        if user_ids is not None and np.asarray(user_ids).size:
            user_idx = int(np.asarray(user_ids).reshape(-1)[0])
        context, z, mask = self._features(
            user_idx, candidates, history_item_idxs, **_branch_kwargs(kwargs)
        )
        fused, _ = self._fuse(context, z, mask)
        return fused

    def explain(
        self,
        user_idx: int | None,
        item_ids: np.ndarray,
        history_item_idxs: Any = None,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        """Per-candidate branch weights, for the UI and the interpretability figure."""
        candidates = np.asarray(item_ids, dtype=np.int64).reshape(-1)
        context, z, mask = self._features(
            user_idx, candidates, history_item_idxs, **_branch_kwargs(kwargs)
        )
        fused, weights = self._fuse(context, z, mask)
        return {
            "score": fused,
            **{f"w_{name}": weights[:, k] for k, name in enumerate(self.branches)},
        }

    def recommend(self, user_ids: np.ndarray, top_k: int = 10, filter_seen: bool = True):
        catalog = np.arange(self.item_clicks.size, dtype=np.int64)
        result = {}
        for user in np.asarray(user_ids).reshape(-1):
            scores = self.predict(np.array([user]), catalog)
            result[int(user)] = catalog[np.argsort(-scores, kind="stable")[:top_k]].tolist()
        return result

    # ------------------------------------------------------------------
    def fit_gate(self, impressions_path: str | Path, sample_size: int | None = None) -> dict:
        assert self.gate is not None
        set_seed(self.seed)
        sample_size = sample_size if sample_size is not None else self.gate_sample_size
        contexts, zs, masks, labels_list = [], [], [], []
        for row in iter_gate_impressions(impressions_path, sample_size):
            context, z, mask = self._features(
                row["user_idx"],
                row["candidates"],
                row["history"],
                impression_time=row["impression_time"],
            )
            contexts.append(context)
            zs.append(z)
            masks.append(mask)
            labels_list.append(row["labels"])
        return self.train_gate(contexts, zs, masks, labels_list, impressions_path, reseed=False)

    def train_gate(
        self,
        contexts: list[np.ndarray],
        zs: list[np.ndarray],
        masks: list[np.ndarray],
        labels_list: list[np.ndarray],
        impressions_path: str | Path | None = None,
        reseed: bool = True,
    ) -> dict:
        """Train the gate on precomputed per-impression features (``fit_gate`` or a cache).

        ``reseed`` restarts the RNGs like ``fit_gate`` does before collecting features, so a
        gate trained from cached features matches one trained end-to-end.
        """
        assert self.gate is not None
        if not labels_list:
            raise ValueError("No usable impressions to train CA-Gate.")
        if reseed:
            set_seed(self.seed)
        optimizer = torch.optim.AdamW(self.gate.parameters(), lr=self.gate_learning_rate)
        rng = np.random.default_rng(self.seed)
        losses: list[float] = []
        num = len(labels_list)
        for _epoch in range(self.gate_epochs):
            self.gate.train()
            order = rng.permutation(num)
            total, steps = 0.0, 0
            for start in range(0, num, self.gate_batch_impressions):
                index = order[start : start + self.gate_batch_impressions]
                loss = self._batch_loss(
                    [contexts[i] for i in index],
                    [zs[i] for i in index],
                    [masks[i] for i in index],
                    [labels_list[i] for i in index],
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.item())
                steps += 1
            losses.append(total / max(1, steps))
        self.gate.eval()
        self.gate_trained = True
        all_masks = np.concatenate(masks)
        self.gate_training_summary = {
            "impressions_path": str(impressions_path) if impressions_path else None,
            "train_impressions": num,
            "epochs": self.gate_epochs,
            "loss_per_epoch": [round(value, 6) for value in losses],
            "branch_signal_rate": {
                name: round(float(all_masks[:, k].mean()), 4)
                for k, name in enumerate(self.branches)
            },
            "calibration_scale": {
                name: round(float(F.softplus(self.gate.scale[k]).item()), 4)
                for k, name in enumerate(self.branches)
            },
        }
        return self.gate_training_summary

    def _batch_loss(
        self,
        contexts: list[np.ndarray],
        zs: list[np.ndarray],
        masks: list[np.ndarray],
        labels: list[np.ndarray],
    ) -> torch.Tensor:
        assert self.gate is not None
        sizes = [len(label) for label in labels]
        segment = torch.from_numpy(np.repeat(np.arange(len(sizes)), sizes)).to(self.device)
        positions = torch.from_numpy(np.concatenate([np.arange(s) for s in sizes])).to(self.device)
        fused, _ = self.gate(
            torch.from_numpy(np.concatenate(contexts)).to(self.device),
            torch.from_numpy(np.concatenate(zs)).to(self.device),
            torch.from_numpy(np.concatenate(masks)).to(self.device),
        )
        padded = torch.full((len(sizes), max(sizes)), float("-inf"), device=self.device)
        padded[segment, positions] = fused
        target = torch.zeros_like(padded)
        target[segment, positions] = torch.from_numpy(np.concatenate(labels)).to(self.device)
        log_probs = torch.log_softmax(padded, dim=1).masked_fill(target == 0, 0.0)
        return -(log_probs.sum(dim=1) / target.sum(dim=1)).mean()


def iter_gate_impressions(impressions_path: str | Path, sample_size: int | None = None):
    """Usable gate-training impressions in file order: >= 2 candidates, >= 1 click and >= 1
    non-click. Stops after ``sample_size`` of them (the gate's training set on Val)."""
    import pyarrow.dataset as ds

    dataset = ds.dataset(str(impressions_path), format="parquet")
    columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels"]
    if "timestamp" in dataset.schema.names:
        columns.append("timestamp")
    used = 0
    for batch in dataset.to_batches(columns=columns, batch_size=2048):
        rows = batch.to_pydict()
        for i in range(len(rows["user_idx"])):
            labels = np.asarray(rows["labels"][i] or [], dtype=np.float32)
            if labels.size < 2 or labels.sum() == 0 or labels.sum() == labels.size:
                continue
            stamp = rows["timestamp"][i] if "timestamp" in rows else None
            yield {
                "user_idx": int(rows["user_idx"][i]),
                "candidates": np.asarray(rows["candidate_item_idxs"][i], dtype=np.int64),
                "history": rows["history_item_idxs"][i] or [],
                "impression_time": _unix_seconds(stamp),
                "labels": labels,
            }
            used += 1
            if sample_size is not None and used >= sample_size:
                return


def _branch_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Per-impression inputs the branches understand (all predict() accept **kwargs)."""
    return {key: kwargs[key] for key in ("impression_time", "context") if key in kwargs}


def _impression_seconds(kwargs: dict[str, Any]) -> int | None:
    """Impression time (unix s) from ``impression_time=`` or a serving ``context``."""
    value = kwargs.get("impression_time")
    if value is None and isinstance(kwargs.get("context"), dict):
        value = kwargs["context"].get("impression_time", kwargs["context"].get("timestamp"))
    return _unix_seconds(value)


def _unix_seconds(value: Any) -> int | None:
    if value is None:
        return None
    if hasattr(value, "utctimetuple"):
        import calendar

        return int(calendar.timegm(value.utctimetuple()))
    return int(value)
