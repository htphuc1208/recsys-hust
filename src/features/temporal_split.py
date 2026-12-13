"""Temporal validation split: Sub-Train (Day 1-5) / Temporal Val (Day 6) from MIND train.

Dev (15/11) stays an untouched offline test set. Every hyperparameter and training budget
is selected on Temporal Val (14/11) before the final Full Train refit (Option B protocol).

Leakage rules enforced here:
* Sub-Train rows are strictly ``timestamp < cutoff``; Val rows are ``timestamp >= cutoff``.
* ``*_seen_in_train_mask`` of Val impressions is recomputed against the Sub-Train item set,
  so ``catalog_cold_item`` slices on Val mean "never shown during Sub-Train"; the original
  full-train masks are kept under ``*_seen_in_full_train_mask`` for reference.
* ``is_known_user`` of Val impressions is recomputed against the Sub-Train user set so
  ``cold_user`` slices on Val accurately identify users first appearing on Day 6 (while
  keeping ``user_idx`` intact for user-clustered bootstrap and saving the full-train flag
  under ``is_known_in_full_train_user``).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

DEFAULT_CUTOFF = "2019-11-14"
ROWS_PER_FILE = 50_000


def _timestamp_scalar(cutoff: str) -> pa.Scalar:
    return pa.scalar(datetime.fromisoformat(cutoff), type=pa.timestamp("ms"))


def _num_items(processed_root: Path) -> int:
    mapping = ds.dataset(str(processed_root / "mappings" / "items"), format="parquet")
    return int(pc.max(mapping.to_table(columns=["item_idx"])["item_idx"]).as_py()) + 1


def _num_users(processed_root: Path, impressions_path: Path) -> int:
    users_mapping = processed_root / "mappings" / "users"
    if users_mapping.exists():
        mapping = ds.dataset(str(users_mapping), format="parquet")
        max_uid = pc.max(mapping.to_table(columns=["user_idx"])["user_idx"]).as_py()
        return int(max_uid) + 1 if max_uid is not None and max_uid >= 0 else 0
    dataset = ds.dataset(str(impressions_path), format="parquet")
    max_uid = pc.max(dataset.to_table(columns=["user_idx"])["user_idx"]).as_py()
    return int(max_uid) + 1 if max_uid is not None and max_uid >= 0 else 0


def collect_subtrain_items(
    impressions_path: Path, cutoff: str, num_items: int, batch_size: int = 20_000
) -> np.ndarray:
    """Boolean mask of items present (history or candidate) in Sub-Train impressions."""
    dataset = ds.dataset(str(impressions_path), format="parquet")
    seen = np.zeros(num_items, dtype=bool)
    flt = ds.field("timestamp") < _timestamp_scalar(cutoff)
    for batch in dataset.to_batches(
        columns=["history_item_idxs", "candidate_item_idxs"], filter=flt, batch_size=batch_size
    ):
        for column in ("history_item_idxs", "candidate_item_idxs"):
            flat = pc.list_flatten(batch.column(column)).to_numpy(zero_copy_only=False)
            flat = flat[(flat >= 0) & (flat < num_items)]
            seen[flat] = True
    return seen


def collect_subtrain_users(
    impressions_path: Path, cutoff: str, num_users: int, batch_size: int = 20_000
) -> np.ndarray:
    """Boolean mask of users present in Sub-Train impressions."""
    dataset = ds.dataset(str(impressions_path), format="parquet")
    seen = np.zeros(num_users, dtype=bool)
    if num_users == 0:
        return seen
    flt = ds.field("timestamp") < _timestamp_scalar(cutoff)
    for batch in dataset.to_batches(columns=["user_idx"], filter=flt, batch_size=batch_size):
        users = batch.column("user_idx").to_numpy(zero_copy_only=False)
        users = users[(users >= 0) & (users < num_users)]
        seen[users] = True
    return seen


def _remask(list_array: pa.ListArray, seen: np.ndarray) -> pa.ListArray:
    """Map a list<int64> of item ids to list<bool> of Sub-Train membership."""
    flat = pc.list_flatten(list_array).to_numpy(zero_copy_only=False)
    valid = (flat >= 0) & (flat < seen.size)
    mask = np.zeros(flat.size, dtype=bool)
    mask[valid] = seen[flat[valid]]
    offsets = list_array.offsets
    return pa.ListArray.from_arrays(offsets, pa.array(mask, type=pa.bool_()))


def _remask_users(user_array: pa.Array, seen_users: np.ndarray) -> pa.Array:
    """Map int64 user_idx to bool of Sub-Train membership."""
    users = user_array.to_numpy(zero_copy_only=False)
    valid = (users >= 0) & (users < seen_users.size)
    mask = np.zeros(users.size, dtype=bool)
    mask[valid] = seen_users[users[valid]]
    return pa.array(mask, type=pa.bool_())


class _ChunkedWriter:
    """Write a stream of record batches as ``part-XXXXX.parquet`` files of bounded size."""

    def __init__(self, directory: Path, schema: pa.Schema, rows_per_file: int = ROWS_PER_FILE):
        self.directory = directory
        self.schema = schema
        self.rows_per_file = rows_per_file
        self.part = 0
        self.rows_in_part = 0
        self.total_rows = 0
        self._writer: pq.ParquetWriter | None = None
        directory.mkdir(parents=True, exist_ok=True)
        for stale in directory.glob("part-*.parquet"):
            stale.unlink()

    def write(self, batch: pa.RecordBatch) -> None:
        if batch.num_rows == 0:
            return
        if self._writer is None or self.rows_in_part >= self.rows_per_file:
            self._roll()
        assert self._writer is not None
        self._writer.write_batch(batch)
        self.rows_in_part += batch.num_rows
        self.total_rows += batch.num_rows

    def _roll(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self.part += 1
        path = self.directory / f"part-{self.part:05d}.parquet"
        self._writer = pq.ParquetWriter(path, self.schema, compression="zstd")
        self.rows_in_part = 0

    def close(self) -> int:
        if self._writer is not None:
            self._writer.close()
        return self.total_rows


def _split_flat(
    source: Path, output_root: Path, name: str, cutoff: str, batch_size: int = 200_000
) -> dict[str, int]:
    """Split a flat interaction table (positive_interactions / pointwise) by timestamp."""
    dataset = ds.dataset(str(source), format="parquet")
    threshold = _timestamp_scalar(cutoff)
    counts: dict[str, int] = {}
    for split, flt in (
        ("subtrain", ds.field("timestamp") < threshold),
        ("val", ds.field("timestamp") >= threshold),
    ):
        writer = _ChunkedWriter(output_root / split / name, dataset.schema, rows_per_file=500_000)
        for batch in dataset.to_batches(filter=flt, batch_size=batch_size):
            writer.write(batch)
        counts[split] = writer.close()
    return counts


def _split_impressions(
    source: Path,
    output_root: Path,
    cutoff: str,
    seen: np.ndarray,
    seen_users: np.ndarray,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    dataset = ds.dataset(str(source), format="parquet")
    threshold = _timestamp_scalar(cutoff)

    sub_writer = _ChunkedWriter(output_root / "subtrain" / "impressions", dataset.schema)
    for batch in dataset.to_batches(
        filter=ds.field("timestamp") < threshold, batch_size=batch_size
    ):
        sub_writer.write(batch)
    subtrain_rows = sub_writer.close()

    val_schema = dataset.schema
    for column in ("history_seen_in_full_train_mask", "candidate_seen_in_full_train_mask"):
        val_schema = val_schema.append(pa.field(column, pa.list_(pa.bool_())))
    has_is_known_user = "is_known_user" in val_schema.names
    if has_is_known_user:
        val_schema = val_schema.append(pa.field("is_known_in_full_train_user", pa.bool_()))
    else:
        val_schema = val_schema.append(pa.field("is_known_user", pa.bool_()))

    val_writer = _ChunkedWriter(output_root / "val" / "impressions", val_schema)
    candidate_total = 0
    candidate_cold = 0
    impressions_with_cold = 0
    val_unknown_users = 0
    for batch in dataset.to_batches(
        filter=ds.field("timestamp") >= threshold, batch_size=batch_size
    ):
        columns = {name: batch.column(name) for name in batch.schema.names}
        columns["history_seen_in_full_train_mask"] = columns["history_seen_in_train_mask"]
        columns["candidate_seen_in_full_train_mask"] = columns["candidate_seen_in_train_mask"]
        columns["history_seen_in_train_mask"] = _remask(columns["history_item_idxs"], seen)
        candidate_mask = _remask(columns["candidate_item_idxs"], seen)
        columns["candidate_seen_in_train_mask"] = candidate_mask

        if has_is_known_user:
            columns["is_known_in_full_train_user"] = columns["is_known_user"]
        user_known_mask = _remask_users(columns["user_idx"], seen_users)
        columns["is_known_user"] = user_known_mask
        val_unknown_users += int((~user_known_mask.to_numpy(zero_copy_only=False)).sum())

        flat_mask = pc.list_flatten(candidate_mask).to_numpy(zero_copy_only=False)
        candidate_total += int(flat_mask.size)
        candidate_cold += int((~flat_mask).sum())
        all_warm = pc.list_value_length(candidate_mask).to_numpy(zero_copy_only=False) == (
            _list_sum_bool(candidate_mask)
        )
        impressions_with_cold += int((~all_warm).sum())
        val_writer.write(
            pa.RecordBatch.from_arrays(
                [columns[field.name] for field in val_schema], schema=val_schema
            )
        )
    val_rows = val_writer.close()
    return {
        "subtrain_impressions": subtrain_rows,
        "val_impressions": val_rows,
        "val_candidates": candidate_total,
        "val_candidates_unseen_in_subtrain": candidate_cold,
        "val_candidates_unseen_in_subtrain_pct": round(
            100.0 * candidate_cold / max(1, candidate_total), 4
        ),
        "val_impressions_with_cold_candidate_pct": round(
            100.0 * impressions_with_cold / max(1, val_rows), 4
        ),
        "val_impressions_unknown_in_subtrain_user": val_unknown_users,
        "val_impressions_unknown_in_subtrain_user_pct": round(
            100.0 * val_unknown_users / max(1, val_rows), 4
        ),
    }


def _list_sum_bool(list_array: pa.ListArray) -> np.ndarray:
    flat = pc.list_flatten(list_array).to_numpy(zero_copy_only=False).astype(np.int64)
    offsets = list_array.offsets.to_numpy()
    cumulative = np.concatenate([[0], np.cumsum(flat)])
    return cumulative[offsets[1:]] - cumulative[offsets[:-1]]


def build_temporal_split(
    processed_root: str | Path = "data/processed/mind_large",
    output_root: str | Path | None = None,
    cutoff: str = DEFAULT_CUTOFF,
    include_pointwise: bool = True,
) -> dict[str, Any]:
    """Materialize Sub-Train / Temporal Val parquet datasets and a manifest."""
    root = Path(processed_root)
    out = Path(output_root) if output_root is not None else root / "temporal"
    train_dir = root / "train"
    num_items = _num_items(root)
    num_users = _num_users(root, train_dir / "impressions")

    seen = collect_subtrain_items(train_dir / "impressions", cutoff, num_items)
    seen_users = collect_subtrain_users(train_dir / "impressions", cutoff, num_users)
    summary: dict[str, Any] = {
        "cutoff": cutoff,
        "subtrain_range": f"[start, {cutoff})",
        "val_range": f"[{cutoff}, end of train]",
        "num_items": num_items,
        "subtrain_catalog_items": int(seen.sum()),
        "num_train_users": num_users,
        "subtrain_users": int(seen_users.sum()),
    }
    summary.update(_split_impressions(train_dir / "impressions", out, cutoff, seen, seen_users))
    flat_sources = ["positive_interactions"] + (["pointwise"] if include_pointwise else [])
    for name in flat_sources:
        if (train_dir / name).exists():
            summary[name] = _split_flat(train_dir / name, out, name, cutoff)

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "subtrain_item_mask.npy", seen)
    np.save(out / "subtrain_user_mask.npy", seen_users)
    (out / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Sub-Train / Temporal Val split")
    parser.add_argument("--processed-root", default="data/processed/mind_large")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    parser.add_argument("--skip-pointwise", action="store_true")
    args = parser.parse_args()
    summary = build_temporal_split(
        args.processed_root, args.output_root, args.cutoff, not args.skip_pointwise
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
