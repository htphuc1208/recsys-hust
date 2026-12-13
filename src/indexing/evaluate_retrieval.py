"""Offline catalog-retrieval evaluation on labeled MIND impressions.

Supports strict temporal catalog filtering so evaluating Dev (15/11) retrieval never
returns future Test-only articles (16–22/11) or articles that only first appeared later
in the day than the impression timestamp.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.evaluation.ranking_metrics import ndcg_at_k, recall_at_k
from src.indexing.types import RetrievalQuery, RetrievalSource
from src.serving.config import load_serving_config
from src.serving.resources import ServingResources

CatalogFilterMode = Literal["timestamp", "split", "none"]
_INF_TS = np.iinfo(np.int64).max


def _load_split_availability(
    items_mapping: str | Path,
    allowed_splits: tuple[str, ...] = ("train", "dev"),
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(allowed_split_mask, train_split_mask)`` indexed by ``item_idx``."""
    table = ds.dataset(str(items_mapping), format="parquet").to_table(
        columns=["item_idx", "first_seen_split"]
    )
    item_idx = table["item_idx"].to_numpy(zero_copy_only=False).astype(np.int64)
    num_items = int(item_idx.max()) + 1 if item_idx.size else 0
    splits = table["first_seen_split"].to_pylist()
    allowed_set = set(allowed_splits)
    allowed = np.zeros(num_items, dtype=bool)
    in_train = np.zeros(num_items, dtype=bool)
    for idx, split in zip(item_idx.tolist(), splits, strict=True):
        if split in allowed_set:
            allowed[idx] = True
        if split == "train":
            in_train[idx] = True
    return allowed, in_train


def build_first_seen_timestamps_ms(
    impressions_path: str | Path,
    items_mapping: str | Path,
    *,
    allowed_splits: tuple[str, ...] = ("train", "dev"),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute earliest observable timestamp (ms) per item for real-time retrieval filtering.

    - Items with ``first_seen_split == "train"`` are available from t = 0 (prior to Dev).
    - Items newly appearing in ``impressions_path`` (e.g. Dev-only) become available at
      their earliest impression timestamp in ``impressions_path``.
    - Future items outside ``allowed_splits`` (e.g. Test-only 16–22/11) stay at ``+inf``
      and are never retrievable when evaluating Dev.
    """
    allowed_split_mask, in_train = _load_split_availability(
        items_mapping, allowed_splits=allowed_splits
    )
    num_items = allowed_split_mask.size
    first_seen = np.full(num_items, _INF_TS, dtype=np.int64)
    first_seen[in_train] = 0

    dataset = ds.dataset(str(impressions_path), format="parquet")
    if "timestamp" not in dataset.schema.names:
        first_seen[allowed_split_mask & ~in_train] = 0
        return first_seen, allowed_split_mask

    for batch in dataset.to_batches(
        columns=["timestamp", "history_item_idxs", "candidate_item_idxs"]
    ):
        ts_ms = pc.cast(batch.column("timestamp"), "int64").to_numpy(zero_copy_only=False)
        for col_name in ("history_item_idxs", "candidate_item_idxs"):
            col = batch.column(col_name)
            lengths = pc.list_value_length(col).fill_null(0).to_numpy(zero_copy_only=False)
            flat_items = pc.list_flatten(col).to_numpy(zero_copy_only=False).astype(np.int64)
            if flat_items.size == 0:
                continue
            flat_ts = np.repeat(ts_ms, lengths)
            valid = (flat_items >= 0) & (flat_items < num_items)
            valid_items = flat_items[valid]
            valid_items_allowed = allowed_split_mask[valid_items]
            if valid_items_allowed.any():
                np.minimum.at(
                    first_seen,
                    valid_items[valid_items_allowed],
                    flat_ts[valid][valid_items_allowed],
                )
    return first_seen, allowed_split_mask


def evaluate_retrieval(
    resources: ServingResources,
    impressions_path: str | Path,
    *,
    k_values: list[int],
    sample_size: int | None = None,
    items_mapping: str | Path | None = None,
    catalog_filter: CatalogFilterMode = "timestamp",
    allowed_splits: tuple[str, ...] = ("train", "dev"),
    eval_end_to_end: bool = False,
    rerank_limits: list[int] | None = None,
) -> dict[str, object]:
    dataset = ds.dataset(str(impressions_path), format="parquet")
    has_timestamp = "timestamp" in dataset.schema.names
    columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels"]
    if has_timestamp and catalog_filter == "timestamp":
        columns.append("timestamp")

    static_allowed_mask: np.ndarray | None = None
    first_seen_ts: np.ndarray | None = None
    excluded_future_split_items = 0
    if catalog_filter != "none" and items_mapping is not None and Path(items_mapping).exists():
        if catalog_filter == "timestamp" and has_timestamp:
            first_seen_ts, allowed_split_mask = build_first_seen_timestamps_ms(
                impressions_path, items_mapping, allowed_splits=allowed_splits
            )
            excluded_future_split_items = int((~allowed_split_mask).sum())
        else:
            static_allowed_mask, _ = _load_split_availability(
                items_mapping, allowed_splits=allowed_splits
            )
            excluded_future_split_items = int((~static_allowed_mask).sum())

    recalls: dict[int, list[float]] = {k: [] for k in k_values}
    hit_rates: dict[int, list[float]] = {k: [] for k in k_values}
    source_hits: dict[RetrievalSource, int] = defaultdict(int)
    latencies_ms: list[float] = []
    allowed_catalog_sizes: list[int] = []
    future_items_retrieved = 0
    fallback_queries = 0
    evaluated = 0
    pool_limits = sorted(set(rerank_limits or [50, 100, 200, 500, 800]))
    run_e2e = bool(eval_end_to_end and resources.ranker is not None)
    e2e_ndcg: dict[int, list[float]] = {pool: [] for pool in pool_limits}
    e2e_rec10: dict[int, list[float]] = {pool: [] for pool in pool_limits}
    e2e_cand_rec: dict[int, list[float]] = {pool: [] for pool in pool_limits}
    e2e_lat_ms: dict[int, list[float]] = {pool: [] for pool in pool_limits}

    for batch in dataset.to_batches(columns=columns):
        rows = batch.to_pydict()
        ts_ms_batch = (
            pc.cast(batch.column("timestamp"), "int64").to_numpy(zero_copy_only=False)
            if (first_seen_ts is not None and has_timestamp)
            else None
        )
        for row_idx in range(batch.num_rows):
            labels = rows["labels"][row_idx]
            if labels is None:
                continue
            positives = {
                int(item_idx)
                for item_idx, label in zip(
                    rows["candidate_item_idxs"][row_idx], labels, strict=True
                )
                if label == 1 and item_idx >= 0
            }
            if not positives:
                continue
            user_idx = int(rows["user_idx"][row_idx])
            history = tuple(
                int(item_idx)
                for item_idx in (rows["history_item_idxs"][row_idx] or [])
                if item_idx >= 0
            )
            allowed_mask: np.ndarray | None
            if first_seen_ts is not None and ts_ms_batch is not None:
                imp_ts = int(ts_ms_batch[row_idx])
                allowed_mask = first_seen_ts <= imp_ts
                allowed_catalog_sizes.append(int(allowed_mask.sum()))
            else:
                allowed_mask = static_allowed_mask
                if allowed_mask is not None:
                    allowed_catalog_sizes.append(int(allowed_mask.sum()))

            query = RetrievalQuery(
                user_idx=user_idx if user_idx >= 0 else None,
                history_item_idxs=history,
                filter_item_idxs=frozenset(history),
                allowed_item_mask=allowed_mask,
            )
            start = time.perf_counter()
            result = resources.retriever.retrieve(query)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
            fallback_queries += int(result.used_popularity_fill)

            candidates = list(result.candidates)
            if allowed_mask is not None:
                future_items_retrieved += sum(
                    1
                    for candidate in candidates
                    if candidate.item_idx >= allowed_mask.size
                    or not allowed_mask[candidate.item_idx]
                )
            for k in k_values:
                retrieved = {candidate.item_idx for candidate in candidates[:k]}
                hits = positives & retrieved
                recalls[k].append(len(hits) / len(positives))
                hit_rates[k].append(float(bool(hits)))
            for candidate in candidates:
                if candidate.item_idx in positives:
                    for source in candidate.sources:
                        source_hits[source] += 1

            if run_e2e and candidates and resources.ranker is not None:
                all_ids = np.asarray([c.item_idx for c in candidates], dtype=np.int64)
                u_arr = np.asarray([user_idx if user_idx >= 0 else -1], dtype=np.int64)
                hist_list = list(history)
                for pool in pool_limits:
                    pool_ids = all_ids[:pool]
                    e2e_cand_rec[pool].append(
                        len(positives.intersection(pool_ids.tolist())) / len(positives)
                    )
                    t0 = time.perf_counter()
                    r_scores = np.asarray(
                        resources.ranker.predict(u_arr, pool_ids, history_item_idxs=hist_list),
                        dtype=np.float64,
                    ).reshape(-1)
                    e2e_lat_ms[pool].append((time.perf_counter() - t0) * 1000.0)
                    order = np.lexsort((pool_ids, -r_scores))
                    ranked_items = pool_ids[order].tolist()
                    e2e_ndcg[pool].append(ndcg_at_k(ranked_items, positives, 10))
                    e2e_rec10[pool].append(recall_at_k(ranked_items, positives, 10))

            evaluated += 1
            if sample_size is not None and evaluated >= sample_size:
                break
        if sample_size is not None and evaluated >= sample_size:
            break

    latency_array = np.asarray(latencies_ms, dtype=float)
    report: dict[str, object] = {
        "evaluated_impressions": evaluated,
        "catalog_filter": {
            "mode": catalog_filter if (first_seen_ts is not None or static_allowed_mask is not None) else "none",
            "allowed_splits": list(allowed_splits),
            "excluded_future_split_items": excluded_future_split_items,
            "mean_allowed_catalog_size": (
                round(float(np.mean(allowed_catalog_sizes)), 1)
                if allowed_catalog_sizes
                else None
            ),
            "future_items_retrieved": future_items_retrieved,
        },
        "metrics": {
            f"recall@{k}": round(float(np.mean(recalls[k])), 6) if recalls[k] else 0.0
            for k in k_values
        }
        | {
            f"hit_rate@{k}": round(float(np.mean(hit_rates[k])), 6) if hit_rates[k] else 0.0
            for k in k_values
        },
        "retrieval_latency_ms": {
            "p50": round(float(np.percentile(latency_array, 50)), 3) if evaluated else 0.0,
            "p95": round(float(np.percentile(latency_array, 95)), 3) if evaluated else 0.0,
            "p99": round(float(np.percentile(latency_array, 99)), 3) if evaluated else 0.0,
        },
        "source_positive_hits": {source.value: count for source, count in source_hits.items()},
        "popularity_fill_rate": round(fallback_queries / evaluated, 6) if evaluated else 0.0,
    }
    if run_e2e:
        report["end_to_end_by_rerank_limit"] = {
            str(pool): {
                "candidate_recall": round(float(np.mean(e2e_cand_rec[pool])), 6)
                if e2e_cand_rec[pool]
                else 0.0,
                "end_to_end_ndcg@10": round(float(np.mean(e2e_ndcg[pool])), 6)
                if e2e_ndcg[pool]
                else 0.0,
                "end_to_end_recall@10": round(float(np.mean(e2e_rec10[pool])), 6)
                if e2e_rec10[pool]
                else 0.0,
                "rank_latency_ms_p50": round(float(np.percentile(e2e_lat_ms[pool], 50)), 3)
                if e2e_lat_ms[pool]
                else 0.0,
                "rank_latency_ms_p95": round(float(np.percentile(e2e_lat_ms[pool], 95)), 3)
                if e2e_lat_ms[pool]
                else 0.0,
            }
            for pool in pool_limits
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate full-catalog candidate retrieval")
    parser.add_argument("--config", default="configs/serving/mind_production.yaml")
    parser.add_argument("--impressions", default="data/processed/mind_large/dev/impressions")
    parser.add_argument("--items-mapping", default="data/processed/mind_large/mappings/items")
    parser.add_argument(
        "--catalog-filter",
        choices=("timestamp", "split", "none"),
        default="timestamp",
        help="Temporal catalog filtering mode: per-impression timestamp (strictest), split, or none",
    )
    parser.add_argument(
        "--allowed-splits",
        nargs="+",
        default=["train", "dev"],
        help="Splits considered non-future when filtering the retrieval catalog",
    )
    parser.add_argument("--k", nargs="+", type=int, default=[50, 100, 200, 500, 800])
    parser.add_argument(
        "--eval-end-to-end",
        action="store_true",
        help="Also benchmark Stage 1 Retrieval + Stage 2 Ranker across --rerank-limits",
    )
    parser.add_argument(
        "--rerank-limits",
        nargs="+",
        type=int,
        default=[50, 100, 200, 500, 800],
        help="Candidate pool sizes to benchmark when --eval-end-to-end is set",
    )
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--output", default="reports/metrics/retrieval_dev.json")
    args = parser.parse_args()

    config = load_serving_config(args.config)
    resources = ServingResources.load(config)
    try:
        results = evaluate_retrieval(
            resources,
            args.impressions,
            k_values=sorted(set(args.k)),
            sample_size=args.sample_size,
            items_mapping=args.items_mapping,
            catalog_filter=args.catalog_filter,
            allowed_splits=tuple(args.allowed_splits),
            eval_end_to_end=args.eval_end_to_end,
            rerank_limits=args.rerank_limits,
        )
    finally:
        resources.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
