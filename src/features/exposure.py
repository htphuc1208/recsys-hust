"""Causal, label-free exposure popularity from MIND impression logs.

Click popularity of a fixed training window goes stale. Sub-Train clicks stop on 13/11: on
Temporal Val (14/11) 37.9% of the candidates of empty-history impressions have no Sub-Train
click, on Dev (15/11) 82.6% do, and the prior drops to chance there (AUC 0.497), while a gate
trained on Val has learned to trust it (``reports/cog_news_progress.md`` §4c, Full Dev).

Exposure popularity counts *exposures* instead of clicks: how often a news was shown as a
candidate in impressions strictly before the current one, with exponential time decay::

    E_h(i, t) = sum over exposures of i in buckets b < bucket(t) of 2^(-(t - end(b)) / h)

Only impression logs are read (never labels), so the signal is computed the same way and is
equally fresh on Train, Dev and Test. Exposures are counted per time bucket and stamped at
the *end* of their bucket: an exposure never counts before it happened, and the bucket that
contains the impression (hence the impression itself) is always excluded.

Build once for all splits::

    python -m src.features.exposure --root data/processed/mind_large
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

DEFAULT_OUTPUT = "data/processed/mind_large/features/exposure_popularity.npz"
DEFAULT_BUCKET_SECONDS = 600
DEFAULT_HALF_LIVES_HOURS = (1.0, 3.0, 6.0, 24.0, float("inf"))


def _unix_seconds(column: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Timestamp column -> int64 unix seconds (naive timestamps are read as UTC, like
    ``impression_time`` in the evaluation / submission loops)."""
    if pa.types.is_timestamp(column.type):
        column = pc.cast(column, pa.timestamp("s")).cast(pa.int64())
    return column.to_numpy(zero_copy_only=False).astype(np.int64)


def count_exposures(
    impression_paths: Iterable[str | Path],
    num_items: int,
    bucket_seconds: int = DEFAULT_BUCKET_SECONDS,
    batch_size: int = 50_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exposure counts of every non-empty (absolute time bucket, item) pair.

    Returns ``(bucket, item, count)`` sorted by bucket, then item. Absolute bucket =
    ``unix_seconds // bucket_seconds``. Candidates outside ``[0, num_items)`` are ignored.
    """
    keys = np.empty(0, dtype=np.int64)
    counts = np.empty(0, dtype=np.int64)
    for path in impression_paths:
        dataset = ds.dataset(str(path), format="parquet")
        part_keys, part_counts = [keys], [counts]
        for batch in dataset.to_batches(
            columns=["timestamp", "candidate_item_idxs"], batch_size=batch_size
        ):
            column = batch.column("candidate_item_idxs")
            lengths = pc.list_value_length(column).fill_null(0).to_numpy(zero_copy_only=False)
            items = pc.list_flatten(column).to_numpy(zero_copy_only=False).astype(np.int64)
            buckets = np.repeat(_unix_seconds(batch.column("timestamp")) // bucket_seconds, lengths)
            valid = (items >= 0) & (items < num_items)
            batch_keys, batch_counts = np.unique(
                buckets[valid] * num_items + items[valid], return_counts=True
            )
            part_keys.append(batch_keys)
            part_counts.append(batch_counts.astype(np.int64))
        # Reduce once per split: memory stays ~ the number of distinct pairs.
        keys, inverse = np.unique(np.concatenate(part_keys), return_inverse=True)
        counts = np.bincount(inverse, weights=np.concatenate(part_counts)).astype(np.int64)
    return keys // num_items, keys % num_items, counts


def decayed_states(
    buckets: np.ndarray,
    items: np.ndarray,
    counts: np.ndarray,
    num_items: int,
    bucket_seconds: int,
    half_lives_hours: Sequence[float],
) -> np.ndarray:
    """Decayed exposure count of each (bucket, item) pair at the *end* of its bucket.

    Input must be sorted by bucket (as returned by :func:`count_exposures`). Decay is applied
    lazily per item, so the cost is linear in the number of pairs and nothing overflows.
    """
    half_lives = np.asarray(half_lives_hours, dtype=np.float64) * 3600.0
    if half_lives.size == 0 or np.any(half_lives <= 0):
        raise ValueError("half-lives must be positive (use inf for a plain cumulative count)")
    per_bucket = np.log(2.0) * bucket_seconds / half_lives  # 0 for an infinite half-life
    state = np.zeros((num_items, half_lives.size), dtype=np.float64)
    last = np.zeros(num_items, dtype=np.int64)
    seen = np.zeros(num_items, dtype=bool)
    out = np.empty((buckets.size, half_lives.size), dtype=np.float32)
    if buckets.size == 0:
        return out
    if np.any(np.diff(buckets) < 0):
        raise ValueError("pairs must be sorted by bucket")
    bounds = np.flatnonzero(np.diff(buckets)) + 1
    for start, end in zip(np.r_[0, bounds], np.r_[bounds, buckets.size], strict=True):
        current = items[start:end]
        gap = np.where(seen[current], buckets[start] - last[current], 0).astype(np.float64)
        state[current] *= np.exp(-gap[:, None] * per_bucket[None, :])
        state[current] += counts[start:end, None]
        last[current] = buckets[start]
        seen[current] = True
        out[start:end] = state[current]
    return out


@dataclass
class ExposureTable:
    """Per-item step function of decayed exposure counts, queried by (item, time)."""

    bucket_seconds: int
    origin_bucket: int  # absolute index of the first bucket
    num_buckets: int
    num_items: int
    half_lives_hours: tuple[float, ...]
    keys: np.ndarray  # int64, item * num_buckets + (bucket - origin_bucket), sorted
    states: np.ndarray  # float32 [pairs, half-lives], state at the end of the key's bucket

    def column(self, half_life_hours: float) -> int:
        for index, value in enumerate(self.half_lives_hours):
            if np.isclose(value, half_life_hours):  # inf matches inf
                return index
        raise KeyError(f"half-life {half_life_hours} h not in {self.half_lives_hours}")

    def select(self, half_life_hours: float) -> ExposureTable:
        """Copy keeping a single half-life (what a branch stores in its checkpoint)."""
        index = self.column(half_life_hours)
        return ExposureTable(
            self.bucket_seconds,
            self.origin_bucket,
            self.num_buckets,
            self.num_items,
            (self.half_lives_hours[index],),
            self.keys,
            np.ascontiguousarray(self.states[:, index : index + 1]),
        )

    def query(
        self,
        items: np.ndarray,
        impression_time: int | np.ndarray,
        half_life_hours: float | None = None,
    ) -> np.ndarray:
        """Decayed exposures of ``items`` strictly before the bucket containing the time.

        ``impression_time`` (unix s) is one time for all items or one time per item.
        """
        items = np.asarray(items, dtype=np.int64).reshape(-1)
        times = np.broadcast_to(np.asarray(impression_time, dtype=np.int64), items.shape)
        column = 0 if half_life_hours is None else self.column(half_life_hours)
        out = np.zeros(items.size, dtype=np.float64)
        if self.keys.size == 0:
            return out
        current = times // self.bucket_seconds - self.origin_bucket
        # After the last bucket everything counts; at or before the first, nothing does.
        current = np.minimum(current, self.num_buckets)
        valid = (items >= 0) & (items < self.num_items) & (current > 0)
        query = np.where(valid, items * self.num_buckets + current, 0)
        index = np.searchsorted(self.keys, query, side="left") - 1
        found = valid & (index >= 0)
        index = np.maximum(index, 0)
        key = self.keys[index]
        found &= key // self.num_buckets == items
        if not found.any():
            return out
        end = (self.origin_bucket + key[found] % self.num_buckets + 1) * self.bucket_seconds
        age = np.maximum(times[found] - end, 0).astype(np.float64)
        half_life = self.half_lives_hours[column] * 3600.0
        out[found] = self.states[index[found], column] * np.exp2(-age / half_life)
        return out

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        meta = {
            "bucket_seconds": self.bucket_seconds,
            "origin_bucket": self.origin_bucket,
            "num_buckets": self.num_buckets,
            "num_items": self.num_items,
            "half_lives_hours": [str(value) for value in self.half_lives_hours],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, keys=self.keys, states=self.states, meta=np.array(json.dumps(meta)))

    @classmethod
    def load(cls, path: str | Path) -> ExposureTable:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return cls(
                int(meta["bucket_seconds"]),
                int(meta["origin_bucket"]),
                int(meta["num_buckets"]),
                int(meta["num_items"]),
                tuple(float(value) for value in meta["half_lives_hours"]),
                data["keys"].astype(np.int64),
                data["states"].astype(np.float32),
            )


def build_exposure_table(
    impression_paths: Iterable[str | Path],
    num_items: int,
    bucket_seconds: int = DEFAULT_BUCKET_SECONDS,
    half_lives_hours: Sequence[float] = DEFAULT_HALF_LIVES_HOURS,
) -> ExposureTable:
    buckets, items, counts = count_exposures(impression_paths, num_items, bucket_seconds)
    states = decayed_states(buckets, items, counts, num_items, bucket_seconds, half_lives_hours)
    origin = int(buckets.min()) if buckets.size else 0
    num_buckets = int(buckets.max() - origin + 1) if buckets.size else 1
    keys = items * num_buckets + (buckets - origin)
    order = np.argsort(keys, kind="stable")
    return ExposureTable(
        bucket_seconds=int(bucket_seconds),
        origin_bucket=origin,
        num_buckets=num_buckets,
        num_items=int(num_items),
        half_lives_hours=tuple(float(value) for value in half_lives_hours),
        keys=keys[order],
        states=states[order],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal exposure popularity (label-free)")
    parser.add_argument("--root", default="data/processed/mind_large")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--bucket-seconds", type=int, default=DEFAULT_BUCKET_SECONDS)
    parser.add_argument(
        "--half-lives",
        type=float,
        nargs="+",
        default=list(DEFAULT_HALF_LIVES_HOURS),
        help="half-lives in hours; inf = plain cumulative count",
    )
    args = parser.parse_args()
    root = Path(args.root)
    mapping = ds.dataset(str(root / "mappings" / "items"), format="parquet")
    num_items = int(pc.max(mapping.to_table(columns=["item_idx"])["item_idx"]).as_py()) + 1
    paths = [root / split / "impressions" for split in ("train", "dev", "test")]
    table = build_exposure_table(paths, num_items, args.bucket_seconds, args.half_lives)
    table.save(args.output)
    print(
        f"{table.keys.size:,} (item, bucket) pairs, {table.num_buckets:,} buckets of "
        f"{table.bucket_seconds}s, half-lives {table.half_lives_hours} h -> {args.output}"
    )


if __name__ == "__main__":
    main()
