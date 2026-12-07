"""SASRec Recommender wrapper compatible with BaseRecommender and PyTorchRecommenderBase."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.common.seed import set_seed
from src.models.pytorch_base import PyTorchRecommenderBase
from src.models.sequential.model import SASRec


class SASRecRecommender(PyTorchRecommenderBase):
    """Self-Attentive Sequential Recommender (SASRec).

    Uses multi-head self-attention over user click sequences to generate contextual
    recommendations for next-item prediction.
    """

    def __init__(
        self,
        user_col: str = "user_idx",
        item_col: str = "item_idx",
        label_col: str = "label",
        history_col: str = "history_item_idxs",
        embedding_dim: int = 64,
        max_seq_len: int = 50,
        num_blocks: int = 2,
        num_heads: int = 2,
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        epochs: int = 3,
        batch_size: int = 512,
        seed: int = 42,
        device: str | None = None,
        max_train_samples: int | None = None,
        num_items: int | None = None,
        shuffle_buffer_size: int = 262_144,
        read_batch_size: int = 20_000,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            user_col=user_col,
            item_col=item_col,
            embedding_dim=embedding_dim,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            device=device,
            max_train_samples=max_train_samples,
            **kwargs,
        )
        self.label_col = label_col
        self.history_col = history_col
        self.max_seq_len = max_seq_len
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.num_items = num_items or 0
        self.shuffle_buffer_size = shuffle_buffer_size
        self.read_batch_size = read_batch_size
        self.torch_model: SASRec | None = None
        # Item chưa từng xuất hiện khi train giữ embedding khởi tạo ngẫu nhiên → không chấm.
        self.observed_item_mask: np.ndarray | None = None

    def _pad_sequence(self, seq: list[int] | tuple[int, ...]) -> list[int]:
        """Right-pad or truncate sequence to max_seq_len using padding_idx (self.num_items)."""
        valid_items = [int(x) for x in seq if 0 <= x < self.num_items]
        if len(valid_items) > self.max_seq_len:
            valid_items = valid_items[-self.max_seq_len :]
        pad_len = self.max_seq_len - len(valid_items)
        return valid_items + [self.num_items] * pad_len

    def fit(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None
    ) -> "SASRecRecommender":
        """Fit SASRec model on interaction logs or sequence data."""
        set_seed(self.seed)

        df = train_df
        if self.max_train_samples and len(df) > self.max_train_samples:
            df = df.sample(n=self.max_train_samples, random_state=self.seed)

        # Track catalog size
        max_i = 0
        if len(df) > 0 and self.item_col in df.columns:
            first_val = df[self.item_col].iloc[0]
            if isinstance(first_val, (list, np.ndarray)):
                for items in df[self.item_col].dropna():
                    if len(items) > 0:
                        max_i = max(max_i, max(items) + 1)
            else:
                max_i = int(df[self.item_col].max()) + 1

        if self.history_col in df.columns:
            for hist in df[self.history_col].dropna():
                if hist is not None and len(hist):
                    max_i = max(max_i, max(hist) + 1)
        self.num_items = max(self.num_items, max_i)

        if self.user_col in df.columns:
            max_u = int(df[self.user_col].max()) + 1 if len(df) > 0 else 0
            self.num_users = max(self.num_users, max_u)

        # Track popular items for fallback
        if self.item_col in df.columns and len(df) > 0:
            first_val = df[self.item_col].iloc[0]
            if isinstance(first_val, (list, np.ndarray)):
                from collections import Counter

                counts: Counter[int] = Counter()
                for items in df[self.item_col].dropna():
                    counts.update(int(x) for x in items if x >= 0)
                self.popular_items_fallback = [int(x) for x, _ in counts.most_common(1000)]
            else:
                item_counts = df[self.item_col].value_counts()
                self.popular_items_fallback = [int(x) for x in item_counts.index.tolist()]

        # Track user seen items
        if self.user_col in df.columns and self.item_col in df.columns and len(df) > 0:
            first_val = df[self.item_col].iloc[0]
            if isinstance(first_val, (list, np.ndarray)):
                user_seen: dict[int, set[int]] = {}
                for _, row in df.iterrows():
                    u = int(row[self.user_col])
                    items = row[self.item_col]
                    if items is not None:
                        user_seen.setdefault(u, set()).update(int(x) for x in items if x >= 0)
                self.user_seen_items = user_seen
            else:
                self.user_seen_items = (
                    df.groupby(self.user_col)[self.item_col]
                    .apply(lambda s: {int(x) for x in s if x >= 0})
                    .to_dict()
                )

        # Construct training sequence triplets: (padded_history, pos_item, neg_item)
        sequences: list[list[int]] = []
        pos_items: list[int] = []
        neg_items: list[int] = []

        if self.history_col in df.columns:
            # Data already contains user click history (e.g. from impressions or behavior logs)
            for _, row in df.iterrows():
                hist = row.get(self.history_col)
                if hist is None or not len(hist):
                    continue
                padded = self._pad_sequence(hist)

                raw_cands = row.get(self.item_col)
                raw_labels = row.get(self.label_col)

                if isinstance(raw_cands, (list, np.ndarray)):
                    cands = list(raw_cands)
                    lbls = (
                        list(raw_labels)
                        if isinstance(raw_labels, (list, np.ndarray))
                        else [1] * len(cands)
                    )
                    pos_cands = [
                        int(c)
                        for c, lbl in zip(cands, lbls, strict=False)
                        if lbl == 1 and 0 <= c < self.num_items
                    ]
                    neg_cands = [
                        int(c)
                        for c, lbl in zip(cands, lbls, strict=False)
                        if lbl == 0 and 0 <= c < self.num_items
                    ]
                    for pos_i in pos_cands:
                        if neg_cands:
                            neg_i = int(np.random.choice(neg_cands))
                        else:
                            neg_i = int(np.random.randint(0, self.num_items))
                            while neg_i == pos_i and self.num_items > 1:
                                neg_i = int(np.random.randint(0, self.num_items))
                        sequences.append(padded)
                        pos_items.append(pos_i)
                        neg_items.append(neg_i)
                elif raw_cands is not None:
                    if raw_labels is not None and int(raw_labels) != 1:
                        continue
                    pos_i = int(raw_cands)
                    if 0 <= pos_i < self.num_items:
                        neg_i = int(np.random.randint(0, self.num_items))
                        while neg_i == pos_i and self.num_items > 1:
                            neg_i = int(np.random.randint(0, self.num_items))
                        sequences.append(padded)
                        pos_items.append(pos_i)
                        neg_items.append(neg_i)
        elif self.user_col in df.columns and self.item_col in df.columns:
            # Construct sequences by grouping interactions per user
            for _u, group in df.groupby(self.user_col):
                items = [int(x) for x in group[self.item_col].tolist() if 0 <= x < self.num_items]
                if len(items) < 2:
                    continue
                seen_u = set(items)
                for t in range(1, len(items)):
                    hist = items[:t]
                    pos_i = items[t]
                    padded = self._pad_sequence(hist)

                    neg_i = np.random.randint(0, self.num_items)
                    for _ in range(5):
                        if neg_i not in seen_u:
                            break
                        neg_i = np.random.randint(0, self.num_items)

                    sequences.append(padded)
                    pos_items.append(pos_i)
                    neg_items.append(neg_i)

        if not sequences:
            # Fallback if no sequences could be built
            sequences = [[self.num_items] * self.max_seq_len]
            pos_items = [0]
            neg_items = [min(1, self.num_items - 1)]

        seq_tensor = torch.tensor(sequences, dtype=torch.long)
        pos_tensor = torch.tensor(pos_items, dtype=torch.long)
        neg_tensor = torch.tensor(neg_items, dtype=torch.long)

        self.torch_model = SASRec(
            num_items=self.num_items,
            embedding_dim=self.embedding_dim,
            max_seq_len=self.max_seq_len,
            num_blocks=self.num_blocks,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.torch_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        n_samples = len(seq_tensor)
        indices = np.arange(n_samples)

        self.torch_model.train()
        for _epoch in range(1, self.epochs + 1):
            np.random.shuffle(indices)
            for start_idx in range(0, n_samples, self.batch_size):
                batch_idx = indices[start_idx : start_idx + self.batch_size]

                seq_b = seq_tensor[batch_idx].to(self.device)
                pos_b = pos_tensor[batch_idx].to(self.device)
                neg_b = neg_tensor[batch_idx].to(self.device)

                optimizer.zero_grad()
                pos_logits, neg_logits = self.torch_model(seq_b, pos_b, neg_b)

                # Pairwise ranking loss: -log(sigmoid(pos_logits - neg_logits))
                loss = -F.logsigmoid(pos_logits - neg_logits).mean()

                loss.backward()
                optimizer.step()

        # Cache item factors in NumPy for fast evaluation & serving
        self.item_factors = (
            self.torch_model.item_embedding.weight[: self.num_items]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        self.is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Streaming training directly from impression Parquet (no df.iterrows()).
    # ------------------------------------------------------------------
    def _padded_histories(self, histories: Any) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized right-padding of the last ``max_seq_len`` valid history items."""
        import pyarrow.compute as pc

        offsets = histories.offsets.to_numpy().astype(np.int64)
        flat = pc.list_flatten(histories).to_numpy(zero_copy_only=False).astype(np.int64)
        flat = np.where((flat >= 0) & (flat < self.num_items), flat, self.num_items)
        flat = np.append(flat, self.num_items)  # sentinel for safe gathers
        starts, ends = offsets[:-1], offsets[1:]
        lengths = np.minimum(ends - starts, self.max_seq_len)
        positions = np.arange(self.max_seq_len, dtype=np.int64)
        gather = (ends - lengths)[:, None] + positions[None, :]
        valid = positions[None, :] < lengths[:, None]
        padded = np.where(valid, flat[np.minimum(gather, flat.size - 1)], self.num_items)
        return padded, lengths

    def _triplets_from_batch(
        self, batch: Any, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(history, clicked item, same-impression negative) for every click in a batch."""
        import pyarrow.compute as pc

        padded, lengths = self._padded_histories(batch.column(self.history_col))
        candidates = batch.column(self.item_col)
        cand_offsets = candidates.offsets.to_numpy().astype(np.int64)
        cand_flat = pc.list_flatten(candidates).to_numpy(zero_copy_only=False).astype(np.int64)
        label_flat = (
            pc.list_flatten(batch.column(self.label_col)).to_numpy(zero_copy_only=False) == 1
        )
        rows = np.repeat(np.arange(len(lengths)), np.diff(cand_offsets))
        in_catalog = (cand_flat >= 0) & (cand_flat < self.num_items)

        positive = label_flat & in_catalog & (lengths[rows] > 0)
        negative = ~label_flat & in_catalog
        pos_rows = rows[positive]
        pos_items = cand_flat[positive]
        if pos_items.size == 0:
            empty = np.empty(0, dtype=np.int64)
            return np.empty((0, self.max_seq_len), dtype=np.int64), empty, empty

        neg_items_flat = cand_flat[negative]
        neg_counts = np.bincount(rows[negative], minlength=len(lengths))
        neg_starts = np.concatenate([[0], np.cumsum(neg_counts)[:-1]])
        counts_for_pos = neg_counts[pos_rows]
        draw = np.floor(rng.random(pos_rows.size) * np.maximum(counts_for_pos, 1)).astype(np.int64)
        neg_items = np.empty(pos_rows.size, dtype=np.int64)
        has_neg = counts_for_pos > 0
        if neg_items_flat.size:
            neg_items[has_neg] = neg_items_flat[neg_starts[pos_rows[has_neg]] + draw[has_neg]]
        if np.any(~has_neg):
            neg_items[~has_neg] = rng.integers(0, self.num_items, size=int((~has_neg).sum()))
        return padded[pos_rows], pos_items, neg_items

    def _scan_catalog(self, dataset: Any) -> None:
        """Pass 1: catalog size, observed items and popularity fallback."""
        import pyarrow.compute as pc

        columns = [self.history_col, self.item_col, self.label_col]
        if not self.num_items:
            maximum = -1
            for batch in dataset.to_batches(columns=columns[:2], batch_size=self.read_batch_size):
                for name in columns[:2]:
                    value = pc.max(pc.list_flatten(batch.column(name))).as_py()
                    if value is not None:
                        maximum = max(maximum, int(value))
            self.num_items = maximum + 1
        observed = np.zeros(self.num_items, dtype=bool)
        clicks = np.zeros(self.num_items, dtype=np.int64)
        for batch in dataset.to_batches(columns=columns, batch_size=self.read_batch_size):
            hist = pc.list_flatten(batch.column(self.history_col)).to_numpy(zero_copy_only=False)
            cand = pc.list_flatten(batch.column(self.item_col)).to_numpy(zero_copy_only=False)
            labels = pc.list_flatten(batch.column(self.label_col)).to_numpy(zero_copy_only=False)
            for values in (hist, cand):
                values = values[(values >= 0) & (values < self.num_items)]
                observed[values] = True
            clicked = cand[(labels == 1) & (cand >= 0) & (cand < self.num_items)]
            clicks += np.bincount(clicked, minlength=self.num_items)
        self.observed_item_mask = observed
        order = np.argsort(-clicks, kind="stable")
        self.popular_items_fallback = [int(x) for x in order[:1000] if clicks[x] > 0]

    def fit_from_path(self, data_path: str | Path) -> "SASRecRecommender":
        """Train on every click of an impressions Parquet dataset with bounded memory.

        Each click becomes (history, clicked item, negative sampled from the same
        impression) — the MIND display distribution — and triplets are shuffled through a
        bounded buffer, so the full 3.38M-click train set fits on a laptop.
        """
        import pyarrow.dataset as ds

        set_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dataset = ds.dataset(str(data_path), format="parquet")
        missing = {self.history_col, self.item_col, self.label_col} - set(dataset.schema.names)
        if missing:
            raise ValueError(f"Impressions thiếu cột cho SASRec: {sorted(missing)}")
        self._scan_catalog(dataset)

        self.torch_model = SASRec(
            num_items=self.num_items,
            embedding_dim=self.embedding_dim,
            max_seq_len=self.max_seq_len,
            num_blocks=self.num_blocks,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            self.torch_model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        columns = [self.history_col, self.item_col, self.label_col]
        self.train_losses: list[float] = []

        for _epoch in range(1, self.epochs + 1):
            self.torch_model.train()
            files = list(dataset.files)
            rng.shuffle(files)
            buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            buffered = 0
            produced = 0
            epoch_loss = 0.0
            epoch_steps = 0
            limit = self.max_train_samples
            for file in files:
                part = ds.dataset(file, format="parquet")
                for batch in part.to_batches(columns=columns, batch_size=self.read_batch_size):
                    triplet = self._triplets_from_batch(batch, rng)
                    if limit is not None:
                        triplet = tuple(arr[: max(0, limit - produced)] for arr in triplet)
                    produced += len(triplet[1])
                    buffer.append(triplet)
                    buffered += len(triplet[1])
                    if buffered >= self.shuffle_buffer_size:
                        loss, steps = self._train_buffer(buffer, optimizer, rng)
                        epoch_loss, epoch_steps = epoch_loss + loss, epoch_steps + steps
                        buffer, buffered = [], 0
                    if limit is not None and produced >= limit:
                        break
                if limit is not None and produced >= limit:
                    break
            if buffer:
                loss, steps = self._train_buffer(buffer, optimizer, rng)
                epoch_loss, epoch_steps = epoch_loss + loss, epoch_steps + steps
            self.train_losses.append(epoch_loss / max(1, epoch_steps))

        self.item_factors = (
            self.torch_model.item_embedding.weight[: self.num_items]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        self.is_fitted = True
        return self

    def _train_buffer(
        self,
        buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        optimizer: torch.optim.Optimizer,
        rng: np.random.Generator,
    ) -> tuple[float, int]:
        assert self.torch_model is not None
        seqs = np.concatenate([part[0] for part in buffer])
        pos = np.concatenate([part[1] for part in buffer])
        neg = np.concatenate([part[2] for part in buffer])
        order = rng.permutation(len(pos))
        total = 0.0
        steps = 0
        for start in range(0, len(order), self.batch_size):
            index = order[start : start + self.batch_size]
            seq_b = torch.from_numpy(seqs[index]).to(self.device)
            pos_b = torch.from_numpy(pos[index]).to(self.device)
            neg_b = torch.from_numpy(neg[index]).to(self.device)
            optimizer.zero_grad()
            pos_logits, neg_logits = self.torch_model(seq_b, pos_b, neg_b)
            loss = -F.logsigmoid(pos_logits - neg_logits).mean()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            steps += 1
        return total, steps

    def encode_history(self, history_item_idxs: list[int] | tuple[int, ...]) -> np.ndarray:
        """Encode a sequence of historical item indices into a user vector."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before encoding history.")

        if self.torch_model is None:
            if self.item_factors is not None and history_item_idxs:
                valid_h = [i for i in history_item_idxs if 0 <= i < len(self.item_factors)]
                if valid_h:
                    return np.mean(self.item_factors[valid_h], axis=0).astype(np.float32)
            return np.zeros(self.embedding_dim, dtype=np.float32)

        padded = self._pad_sequence(history_item_idxs)
        seq_t = torch.tensor([padded], dtype=torch.long, device=self.device)

        self.torch_model.eval()
        with torch.no_grad():
            user_repr = self.torch_model.encode_sequence(seq_t)
            return user_repr.cpu().numpy()[0].astype(np.float32)

    def predict(
        self,
        user_ids: np.ndarray | None,
        item_ids: np.ndarray,
        history_item_idxs: list[int] | tuple[int, ...] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Score candidate items for a user, using click history when available."""
        if not self.is_fitted or self.item_factors is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        candidates = np.asarray(item_ids, dtype=int)
        n_candidates = len(candidates)
        if n_candidates == 0:
            return np.array([], dtype=float)

        scores = np.zeros(n_candidates, dtype=float)
        valid_mask = (candidates >= 0) & (candidates < self.num_items)
        if not np.any(valid_mask):
            return scores

        # Encode user history if provided
        if history_item_idxs:
            u_vec = self.encode_history(history_item_idxs)
        else:
            # Cold sequence fallback: uniform or mean item factor
            u_vec = np.zeros(self.embedding_dim, dtype=np.float32)

        observed = getattr(self, "observed_item_mask", None)
        if observed is not None and len(observed) == self.num_items:
            # Embedding của item chưa train là nhiễu khởi tạo → điểm 0 (không có tín hiệu).
            valid_mask &= observed[np.clip(candidates, 0, self.num_items - 1)]
        valid_items = candidates[valid_mask]
        valid_scores = np.dot(self.item_factors[valid_items], u_vec)
        scores[valid_mask] = valid_scores
        return scores

    def recommend(
        self,
        user_ids: np.ndarray,
        top_k: int = 10,
        filter_seen: bool = True,
        user_histories: dict[int, list[int]] | None = None,
        **kwargs: Any,
    ) -> dict[int, list[int]]:
        """Generate top-k recommendations based on user history."""
        if not self.is_fitted or self.item_factors is None:
            raise RuntimeError("Model must be fitted before calling recommend().")

        recs: dict[int, list[int]] = {}
        for u in user_ids:
            u_int = int(u)
            seen = self.user_seen_items.get(u_int, set()) if filter_seen else set()
            hist = user_histories.get(u_int, []) if user_histories else []

            if not hist:
                # Cold user: recommend popular items
                user_recs = [i for i in self.popular_items_fallback if i not in seen][:top_k]
                recs[u_int] = user_recs
                continue

            u_vec = self.encode_history(hist)
            all_scores = np.dot(self.item_factors, u_vec)

            if filter_seen and seen:
                seen_idx = np.array([i for i in seen if 0 <= i < self.num_items], dtype=int)
                if len(seen_idx) > 0:
                    all_scores[seen_idx] = -np.inf

            top_idx = np.argpartition(-all_scores, min(top_k, self.num_items - 1))[:top_k]
            sorted_top = top_idx[np.argsort(-all_scores[top_idx])]
            recs[u_int] = [int(x) for x in sorted_top.tolist()]

        return recs
