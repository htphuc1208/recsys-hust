"""Impression data for CoG-News training (compact numpy arrays, MIND npratio sampling)."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch
from torch.utils.data import Dataset, get_worker_info

from src.models.cog_news.popularity import NEVER_SEEN


@dataclass
class ImpressionArrays:
    user_idx: np.ndarray  # [I]
    hist_flat: np.ndarray  # int32
    hist_offsets: np.ndarray  # [I + 1]
    cand_flat: np.ndarray  # int32
    label_flat: np.ndarray  # int8
    cand_offsets: np.ndarray  # [I + 1]
    timestamp: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # [I], unix s

    @property
    def num_impressions(self) -> int:
        return int(self.user_idx.size)

    def history(self, row: int) -> np.ndarray:
        return self.hist_flat[self.hist_offsets[row] : self.hist_offsets[row + 1]]

    def candidates(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        start, end = self.cand_offsets[row], self.cand_offsets[row + 1]
        return self.cand_flat[start:end], self.label_flat[start:end]

    def time(self, row: int) -> int:
        """Impression time in unix seconds (-1 when the source has no timestamp)."""
        return int(self.timestamp[row]) if self.timestamp.size else -1


def unix_seconds(column: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Timestamp column -> int64 unix seconds (naive timestamps are read as UTC)."""
    if pa.types.is_timestamp(column.type):
        column = pc.cast(column, pa.timestamp("s")).cast(pa.int64())
    return column.to_numpy(zero_copy_only=False).astype(np.int64)


def load_impressions(
    path: str | Path, max_impressions: int | None = None, batch_size: int = 20_000
) -> ImpressionArrays:
    """Read impressions parquet into flat arrays (~4 bytes per history/candidate id)."""
    dataset = ds.dataset(str(path), format="parquet")
    columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels"]
    has_time = "timestamp" in dataset.schema.names
    if has_time:
        columns.append("timestamp")
    users, hists, hist_lens, cands, labels, cand_lens, times = [], [], [], [], [], [], []
    total = 0
    for batch in dataset.to_batches(columns=columns, batch_size=batch_size):
        if max_impressions is not None and total >= max_impressions:
            break
        if max_impressions is not None and total + batch.num_rows > max_impressions:
            batch = batch.slice(0, max_impressions - total)
        total += batch.num_rows
        users.append(batch.column("user_idx").to_numpy(zero_copy_only=False))
        if has_time:
            times.append(unix_seconds(batch.column("timestamp")))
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
        timestamp=np.concatenate(times) if times else np.zeros(0, np.int64),
    )


def pad_history(history: np.ndarray, max_len: int, num_items: int) -> np.ndarray:
    """Keep the last ``max_len`` valid ids, left-aligned (oldest → newest), pad with -1."""
    valid = history[(history >= 0) & (history < num_items)][-max_len:]
    out = np.full(max_len, -1, dtype=np.int64)
    out[: valid.size] = valid
    return out


class ClickSampleDataset(Dataset):
    """One sample per click: (history, [pos, neg_1..neg_k], user) with same-impression negs."""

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
        self._rng_owner: int | None = None  # DataLoader worker seed the RNG belongs to
        rows = np.repeat(np.arange(arrays.num_impressions), np.diff(arrays.cand_offsets))
        clicked = arrays.label_flat == 1
        in_catalog = (arrays.cand_flat >= 0) & (arrays.cand_flat < num_items)
        self.click_rows = rows[clicked & in_catalog]
        self.click_items = arrays.cand_flat[clicked & in_catalog].astype(np.int64)

    def __len__(self) -> int:
        return int(self.click_rows.size)

    def _generator(self) -> np.random.Generator:
        # A dataset copied into DataLoader workers would otherwise share one numpy RNG
        # state, so every worker drew the same negative-sampling random stream. Reseed per
        # worker from torch's per-worker seed (distinct per worker, reproducible).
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
            "user": torch.tensor(int(self.arrays.user_idx[row]), dtype=torch.long),
            "row": torch.tensor(row, dtype=torch.long),  # same-impression in-batch masking
            "time": torch.tensor(self.arrays.time(row), dtype=torch.long),
        }

    def click_counts(self) -> np.ndarray:
        """Clicks per item = how often each item is drawn as an in-batch negative."""
        return np.bincount(self.click_items, minlength=self.num_items).astype(np.float64)


def user_click_sequences(arrays: ImpressionArrays, num_items: int) -> list[np.ndarray]:
    """One sequence per user: last-seen history + that user's clicks (for co-click mining)."""
    last_row: dict[int, int] = {}
    clicks: dict[int, list[int]] = {}
    for row in range(arrays.num_impressions):
        user = int(arrays.user_idx[row])
        last_row[user] = row
        candidates, labels = arrays.candidates(row)
        clicked = candidates[labels == 1]
        if clicked.size:
            clicks.setdefault(user, []).extend(int(x) for x in clicked)
    sequences = []
    for user, row in last_row.items():
        sequence = np.concatenate([arrays.history(row), np.asarray(clicks.get(user, []), np.int32)])
        sequence = sequence[(sequence >= 0) & (sequence < num_items)]
        if sequence.size >= 2:
            sequences.append(sequence)
    return sequences


def compute_item_first_seen(
    impression_paths: Iterable[str | Path], num_items: int, batch_size: int = 50_000
) -> np.ndarray:
    """Earliest impression time (unix s) at which each news was shown as a candidate.

    Label-free (only impression logs). For any impression at time t, an item's first
    appearance is <= t, so ages computed from it never look into the future.
    Never-shown news get ``NEVER_SEEN``.
    """
    first_seen = np.full(num_items, NEVER_SEEN, dtype=np.int64)
    for path in impression_paths:
        if not Path(path).exists():
            continue
        dataset = ds.dataset(str(path), format="parquet")
        for batch in dataset.to_batches(
            columns=["timestamp", "candidate_item_idxs"], batch_size=batch_size
        ):
            times = unix_seconds(batch.column("timestamp"))
            column = batch.column("candidate_item_idxs")
            lengths = pc.list_value_length(column).fill_null(0).to_numpy(zero_copy_only=False)
            items = pc.list_flatten(column).to_numpy(zero_copy_only=False).astype(np.int64)
            repeated = np.repeat(times, lengths)
            valid = (items >= 0) & (items < num_items)
            items, repeated = items[valid], repeated[valid]
            order = np.lexsort((repeated, items))  # by item, earliest first
            items, repeated = items[order], repeated[order]
            starts = np.r_[0, np.flatnonzero(np.diff(items)) + 1] if items.size else items
            if items.size:
                np.minimum.at(first_seen, items[starts], repeated[starts])
    return first_seen


def main() -> None:
    parser = argparse.ArgumentParser(description="Item first-seen times for PP-Rec recency")
    parser.add_argument("--root", default="data/processed/mind_large")
    parser.add_argument(
        "--output", default="data/processed/mind_large/features/item_first_seen.npy"
    )
    args = parser.parse_args()
    root = Path(args.root)
    from src.models.cog_news.inputs import _num_items

    num_items, _ = _num_items(root / "mappings" / "items")
    paths = [root / split / "impressions" for split in ("train", "dev", "test")]
    first_seen = compute_item_first_seen(paths, num_items)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, first_seen)
    seen = first_seen < NEVER_SEEN
    print(f"{int(seen.sum()):,}/{num_items:,} items shown in impression logs -> {args.output}")


if __name__ == "__main__":
    main()
