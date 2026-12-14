from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset

from src.models.neural_content.utils import digest, ordered_history


class ImpressionDataset(IterableDataset):
    """Bounded-memory iteration; sampling uses only negatives in the current row."""

    def __init__(
        self,
        path=None,
        rows=None,
        training=False,
        negative_samples="all",
        seed=0,
        max_history_length=50,
        shuffle_buffer=256,
        deduplicate_history=True,
        seen_item_indices=None,
    ):
        self.path = Path(path) if path is not None else None
        self.rows, self.training, self.seed = rows, training, seed
        self.negative_samples = negative_samples
        if not training and negative_samples != "all":
            raise ValueError("Evaluation must use all candidates")
        if negative_samples != "all" and int(negative_samples) < 0:
            raise ValueError("negative_samples must be nonnegative or all")
        self.max_history_length, self.shuffle_buffer = max_history_length, shuffle_buffer
        self.epoch = 0
        self.deduplicate_history = deduplicate_history
        self._count = None
        self.seen_items = None
        self.seen_items_digest = None
        if seen_item_indices is not None:
            seen = np.asarray(seen_item_indices, dtype=np.int64)
            if np.any(seen < 0):
                raise ValueError("Seen-item indices must be nonnegative")
            self.seen_items = np.zeros(int(seen.max(initial=-1)) + 1, dtype=bool)
            self.seen_items[seen] = True
            self.seen_items_digest = digest(seen.tolist())

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        if self._count is None:
            if self.rows is not None:
                self._count = len(self.rows)
            else:
                files = sorted(self.path.glob("*.parquet")) if self.path.is_dir() else [self.path]
                self._count = sum(pq.ParquetFile(p).metadata.num_rows for p in files)
        return self._count

    def identity(self):
        source = (
            self.rows
            if self.rows is not None
            else [
                (str(p), p.stat().st_size)
                for p in (
                    sorted(self.path.glob("*.parquet")) if self.path.is_dir() else [self.path]
                )
            ]
        )
        identity = {
            "source": source,
            "training": self.training,
            "negative_samples": self.negative_samples,
            "seed": self.seed,
            "max_history": self.max_history_length,
            "shuffle_buffer": self.shuffle_buffer,
            "deduplicate": self.deduplicate_history,
        }
        if self.seen_items_digest is not None:
            identity["evaluation_seen_items"] = self.seen_items_digest
        return digest(identity)

    def raw_rows(self, start=0):
        if self.rows is not None:
            yield from self.rows[start:]
            return
        files = sorted(self.path.glob("*.parquet")) if self.path.is_dir() else [self.path]
        if not files:
            raise FileNotFoundError(self.path)
        for path in files:
            parquet = pq.ParquetFile(path)
            if start >= parquet.metadata.num_rows:
                start -= parquet.metadata.num_rows
                continue
            groups = []
            for index in range(parquet.num_row_groups):
                size = parquet.metadata.row_group(index).num_rows
                if start >= size and not groups:
                    start -= size
                else:
                    groups.append(index)
            for batch in parquet.iter_batches(batch_size=1024, row_groups=groups):
                if start >= batch.num_rows:
                    start -= batch.num_rows
                    continue
                values = batch.to_pylist()
                yield from values[start:]
                start = 0

    def __iter__(self):
        from torch.utils.data import get_worker_info

        if get_worker_info() is not None:
            raise RuntimeError("Use num_workers=0 for deterministic epoch-boundary resume")
        return ImpressionIterator(self)

    def prepare_row(self, raw, rng):
        candidates = list(raw.get("candidate_item_idxs", raw.get("candidate_ids", [])))
        labels = raw.get("labels")
        if labels is not None and len(labels) != len(candidates):
            raise ValueError("Candidate/label alignment mismatch")
        if self.training and labels is None:
            raise ValueError("Training requires impression labels")
        if labels is not None and any(x not in (0, 1) for x in labels):
            raise ValueError("Only binary click labels are supported")
        selected = np.arange(len(candidates))
        if self.training and self.negative_samples != "all":
            positive = [i for i, y in enumerate(labels) if y == 1]
            negative = [i for i, y in enumerate(labels) if y == 0]
            negative = rng.choice(
                negative, size=min(len(negative), int(self.negative_samples)), replace=False
            )
            selected = np.array(sorted(positive + list(negative)), dtype=int)
        result = dict(
            raw,
            history_length=len(raw.get("history_item_idxs", raw.get("history_ids", []))),
            candidate_ids=[int(candidates[i]) for i in selected],
            labels=[int(labels[i]) for i in selected] if labels is not None else None,
            history_ids=ordered_history(
                raw.get("history_item_idxs", raw.get("history_ids", [])),
                self.max_history_length,
                deduplicate=self.deduplicate_history,
            ),
            candidate_positions=selected.tolist(),
            _dataset_key=str(self.path.resolve()) if self.path is not None else None,
        )
        if self.seen_items is not None:
            result["candidate_seen_in_train_mask"] = [
                bool(self.seen_items[item]) if 0 <= item < len(self.seen_items) else False
                for item in result["candidate_ids"]
            ]
        return result


class ImpressionIterator:
    """Serializable raw cursor, negative RNG and bounded shuffle buffer."""

    def __init__(self, dataset, state=None):
        self.dataset = dataset
        self.rng = np.random.default_rng(np.random.SeedSequence([dataset.seed, dataset.epoch]))
        self.cursor, self.yielded, self.exhausted = 0, 0, False
        self.buffer = []
        if state is not None:
            if state["identity"] != dataset.identity() or state["epoch"] != dataset.epoch:
                raise ValueError("Iterator dataset/config identity mismatch")
            self.cursor, self.yielded, self.exhausted = (
                state["raw_cursor"],
                state["yielded"],
                state["exhausted"],
            )
            self.buffer = deepcopy(state["shuffle_buffer"])
            self.rng.bit_generator.state = deepcopy(state["negative_sampling_rng"])
        self.raw = iter(dataset.raw_rows(self.cursor))

    def __iter__(self):
        return self

    def __next__(self):
        size = self.dataset.shuffle_buffer if self.dataset.training else 1
        size = max(1, size)
        while not self.exhausted and len(self.buffer) < size:
            try:
                raw = next(self.raw)
                self.cursor += 1
                self.buffer.append(self.dataset.prepare_row(raw, self.rng))
            except StopIteration:
                self.exhausted = True
        if not self.buffer:
            raise StopIteration
        index = (
            int(self.rng.integers(len(self.buffer))) if self.dataset.training and size > 1 else 0
        )
        self.yielded += 1
        return self.buffer.pop(index)

    def state_dict(self):
        return {
            "identity": self.dataset.identity(),
            "epoch": self.dataset.epoch,
            "raw_cursor": self.cursor,
            "yielded": self.yielded,
            "exhausted": self.exhausted,
            "shuffle_buffer": deepcopy(self.buffer),
            "negative_sampling_rng": deepcopy(self.rng.bit_generator.state),
        }


class DynamicBatchSampler:
    """Batch streaming impressions by size and padded candidate/history work."""

    def __init__(self, dataset, batch_size=16, max_tokens=50000):
        if batch_size < 1 or max_tokens < 1:
            raise ValueError("Invalid batch limits")
        self.dataset, self.batch_size, self.max_tokens = dataset, batch_size, max_tokens

    def __iter__(self):
        return self.iterator()

    def iterator(self, state=None):
        return BatchIterator(self, state)


class BatchIterator:
    def __init__(self, sampler, state=None):
        self.sampler = sampler
        self.source = ImpressionIterator(sampler.dataset, state["iterator"] if state else None)
        self.pending = deepcopy(state["pending"]) if state else None
        if state and (
            state["batch_size"] != sampler.batch_size or state["max_tokens"] != sampler.max_tokens
        ):
            raise ValueError("Batch sampler config mismatch")

    def __iter__(self):
        return self

    def __next__(self):
        batch, max_h, max_c = [], 1, 1
        while len(batch) < self.sampler.batch_size:
            try:
                row = self.pending if self.pending is not None else next(self.source)
                self.pending = None
            except StopIteration:
                break
            h, c = max(1, len(row["history_ids"])), max(1, len(row["candidate_ids"]))
            cost = (len(batch) + 1) * max(max_h, h) * max(max_c, c)
            if batch and cost > self.sampler.max_tokens:
                self.pending = row
                break
            batch.append(row)
            max_h, max_c = max(max_h, h), max(max_c, c)
        if not batch:
            raise StopIteration
        return batch

    def state_dict(self):
        return {
            "iterator": self.source.state_dict(),
            "pending": deepcopy(self.pending),
            "batch_size": self.sampler.batch_size,
            "max_tokens": self.sampler.max_tokens,
        }
