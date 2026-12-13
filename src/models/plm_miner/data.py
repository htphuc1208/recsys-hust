"""Impression dataset utilities for PLM-MINER (compact numpy arrays, MIND npratio sampling)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch
from torch.utils.data import Dataset, get_worker_info


@dataclass
class ImpressionArrays:
    user_idx: np.ndarray  # [I]
    hist_flat: np.ndarray  # int32
    hist_offsets: np.ndarray  # [I + 1]
    cand_flat: np.ndarray  # int32
    label_flat: np.ndarray  # int8
    cand_offsets: np.ndarray  # [I + 1]
    cand_seen_flat: np.ndarray | None = None  # bool, optional (for catalog_cold_item val metric)

    @property
    def num_impressions(self) -> int:
        return int(self.user_idx.size)

    def history(self, row: int) -> np.ndarray:
        return self.hist_flat[self.hist_offsets[row] : self.hist_offsets[row + 1]]

    def candidates(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        start, end = self.cand_offsets[row], self.cand_offsets[row + 1]
        return self.cand_flat[start:end], self.label_flat[start:end]

    def candidate_seen(self, row: int) -> np.ndarray | None:
        if self.cand_seen_flat is None:
            return None
        start, end = self.cand_offsets[row], self.cand_offsets[row + 1]
        return self.cand_seen_flat[start:end]

    def observed_item_mask(self, num_items: int) -> np.ndarray:
        """Boolean mask of items observed in history or candidates of these impressions."""
        mask = np.zeros(num_items, dtype=bool)
        for flat in (self.hist_flat, self.cand_flat):
            valid = flat[(flat >= 0) & (flat < num_items)]
            mask[valid] = True
        return mask


def load_impressions(
    path: str | Path, max_impressions: int | None = None, batch_size: int = 20_000
) -> ImpressionArrays:
    """Read impressions Parquet into compact flat numpy arrays."""
    dataset = ds.dataset(str(path), format="parquet")
    has_seen_mask = "candidate_seen_in_train_mask" in dataset.schema.names
    columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels"]
    if has_seen_mask:
        columns.append("candidate_seen_in_train_mask")
    users, hists, hist_lens, cands, labels, cand_lens, cand_seen = [], [], [], [], [], [], []
    total = 0
    for batch in dataset.to_batches(columns=columns, batch_size=batch_size):
        if max_impressions is not None and total >= max_impressions:
            break
        if max_impressions is not None and total + batch.num_rows > max_impressions:
            batch = batch.slice(0, max_impressions - total)
        total += batch.num_rows
        users.append(batch.column("user_idx").to_numpy(zero_copy_only=False))
        for name, flat_out, len_out in (
            ("history_item_idxs", hists, hist_lens),
            ("candidate_item_idxs", cands, cand_lens),
        ):
            column = batch.column(name)
            flat_out.append(pc.list_flatten(column).to_numpy(zero_copy_only=False).astype(np.int32))
            len_out.append(pc.list_value_length(column).fill_null(0).to_numpy(zero_copy_only=False))
        labels.append(
            pc.list_flatten(batch.column("labels")).to_numpy(zero_copy_only=False).astype(np.int8)
        )
        if has_seen_mask:
            cand_seen.append(
                pc.list_flatten(batch.column("candidate_seen_in_train_mask"))
                .to_numpy(zero_copy_only=False)
                .astype(bool)
            )

    def offsets(lengths: list[np.ndarray]) -> np.ndarray:
        merged = np.concatenate(lengths) if lengths else np.zeros(0, dtype=np.int64)
        return np.concatenate([[0], np.cumsum(merged)]).astype(np.int64)

    return ImpressionArrays(
        user_idx=np.concatenate(users).astype(np.int64) if users else np.zeros(0, np.int64),
        hist_flat=np.concatenate(hists) if hists else np.zeros(0, np.int32),
        hist_offsets=offsets(hist_lens),
        cand_flat=np.concatenate(cands) if cands else np.zeros(0, np.int32),
        label_flat=np.concatenate(labels) if labels else np.zeros(0, np.int8),
        cand_offsets=offsets(cand_lens),
        cand_seen_flat=(
            np.concatenate(cand_seen) if (has_seen_mask and cand_seen) else None
        ),
    )


def pad_history(history: np.ndarray, max_len: int, num_items: int) -> np.ndarray:
    """Keep the last ``max_len`` valid item ids (oldest -> newest), right-padded with -1."""
    valid = history[(history >= 0) & (history < num_items)][-max_len:]
    out = np.full(max_len, -1, dtype=np.int64)
    out[: valid.size] = valid
    return out


class ClickSampleDataset(Dataset):
    """One training sample per positive click: (history, [pos, neg_1..neg_K], row)."""

    def __init__(
        self,
        arrays: ImpressionArrays,
        num_items: int,
        max_history: int = 50,
        num_negatives: int = 4,
        seed: int = 42,
    ):
        self.arrays = arrays
        self.num_items = num_items
        self.max_history = max_history
        self.num_negatives = num_negatives
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._rng_owner: int | None = None
        rows = np.repeat(np.arange(arrays.num_impressions), np.diff(arrays.cand_offsets))
        clicked = arrays.label_flat == 1
        in_catalog = (arrays.cand_flat >= 0) & (arrays.cand_flat < num_items)
        self.click_rows = rows[clicked & in_catalog]
        self.click_items = arrays.cand_flat[clicked & in_catalog].astype(np.int64)

    def __len__(self) -> int:
        return int(self.click_rows.size)

    def _generator(self) -> np.random.Generator:
        info = get_worker_info()
        if info is not None and self._rng_owner != info.seed:
            self.rng = np.random.default_rng([self.seed, info.seed % (2**63)])
            self._rng_owner = info.seed
        return self.rng

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = self._generator()
        row = int(self.click_rows[index])
        candidates, labels = self.arrays.candidates(row)
        negatives = candidates[(labels == 0) & (candidates >= 0) & (candidates < self.num_items)]
        if negatives.size == 0:
            sampled = rng.integers(0, self.num_items, size=self.num_negatives)
        else:
            replace = negatives.size < self.num_negatives
            sampled = rng.choice(negatives, size=self.num_negatives, replace=replace)
        items = np.concatenate([[self.click_items[index]], sampled]).astype(np.int64)
        history = pad_history(self.arrays.history(row), self.max_history, self.num_items)
        return {
            "history": torch.from_numpy(history),
            "candidates": torch.from_numpy(items),
            "row": torch.tensor(row, dtype=torch.long),
        }

    def click_counts(self) -> np.ndarray:
        """Click frequency per item on the training split (for cold-user popularity fallback)."""
        return np.bincount(self.click_items, minlength=self.num_items).astype(np.float64)
