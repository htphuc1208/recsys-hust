"""Benchmarks on the production 256d PLM-MINER v2 Refit bundle & checkpoint.

Subcommands:
  - retrieval-sources: Compare popularity_only, faiss_only, single_interest_rrf,
    and multi_interest_rrf on artifacts/serving/current (256d, strict timestamp filter).
  - retrieval-freshness: Ablate article freshness windows (no limit, 72h, 48h, 24h)
    using strictly non-label, non-Test train+dev earliest appearance timestamps.
  - uap3-entropy: Evaluate UA-P3 (0.80/0.15/0.05, cal=0.05, shrinkage=5.0) across
    low/medium/high raw normalized entropy slices on 20,000 Dev impressions with
    user-clustered paired bootstrap 95% CIs and p-values.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.bootstrap import BootstrapSettings  # noqa: E402
from src.evaluation.compare_models import paired_model_comparison  # noqa: E402
from src.evaluation.item_slices import HEAD, build_item_popularity_groups  # noqa: E402
from src.evaluation.ranking_metrics import mrr_at_k, ndcg_at_k, recall_at_k  # noqa: E402
from src.indexing.evaluate_retrieval import (  # noqa: E402
    _load_split_availability,
    evaluate_retrieval,
)
from src.indexing.types import RetrievalQuery, RetrievalSource  # noqa: E402
from src.models.base import BaseRecommender  # noqa: E402
from src.reranking.evaluate_uap3 import _diversity  # noqa: E402
from src.reranking.pipeline import load_item_catalog, load_train_click_counts  # noqa: E402
from src.reranking.popularity_diversity import RerankingWeights  # noqa: E402
from src.reranking.user_adaptive import (  # noqa: E402
    UserAdaptiveReranker,
    category_distribution,
    kl_divergence,
    normalized_entropy,
)
from src.serving.config import ServingConfig, load_serving_config  # noqa: E402
from src.serving.resources import ServingResources  # noqa: E402

_INF_TS = np.iinfo(np.int64).max


def _build_train_dev_first_seen_ms(
    train_impressions: Path,
    dev_impressions: Path,
    items_mapping: Path,
    allowed_splits: tuple[str, ...] = ("train", "dev"),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free earliest observable timestamp (ms) across train + dev.

    Uses only non-label timestamps from history and candidate lists in train and dev;
    excludes all future Test-only items (kept at +inf).
    """
    allowed_mask, _ = _load_split_availability(items_mapping, allowed_splits=allowed_splits)
    num_items = allowed_mask.size
    first_seen = np.full(num_items, _INF_TS, dtype=np.int64)

    for path in (train_impressions, dev_impressions):
        dataset = ds.dataset(str(path), format="parquet")
        for batch in dataset.to_batches(
            columns=["timestamp", "history_item_idxs", "candidate_item_idxs"],
            batch_size=65536,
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
                ok = allowed_mask[valid_items]
                if ok.any():
                    np.minimum.at(first_seen, valid_items[ok], flat_ts[valid][ok])

    return first_seen, allowed_mask


def run_retrieval_sources(args: argparse.Namespace) -> None:
    base_cfg = load_serving_config(args.config)
    variants: dict[str, dict[str, Any]] = {
        "popularity_only": {"seq_enabled": False, "pop_enabled": True, "multi_k": 4},
        "faiss_only": {"seq_enabled": True, "pop_enabled": False, "multi_k": 4},
        "single_interest_rrf": {"seq_enabled": True, "pop_enabled": True, "multi_k": 1},
        "multi_interest_rrf": {"seq_enabled": True, "pop_enabled": True, "multi_k": 4},
    }
    results: dict[str, Any] = {}
    for name, spec in variants.items():
        raw = copy.deepcopy(base_cfg.model_dump())
        raw["retrieval"]["sources"][RetrievalSource.SEQUENTIAL]["enabled"] = spec["seq_enabled"]
        raw["retrieval"]["sources"][RetrievalSource.SEQUENTIAL]["multi_interest_k"] = spec[
            "multi_k"
        ]
        raw["retrieval"]["sources"][RetrievalSource.POPULAR]["enabled"] = spec["pop_enabled"]
        cfg = ServingConfig.model_validate(raw)
        resources = ServingResources.load(cfg)
        try:
            results[name] = evaluate_retrieval(
                resources,
                args.impressions,
                k_values=[50, 100, 200, 500, 800],
                sample_size=args.sample_size,
                items_mapping=args.items_mapping,
                catalog_filter="timestamp",
                allowed_splits=("train", "dev"),
            )
        finally:
            resources.close()
        m = results[name]["metrics"]
        lat = results[name]["retrieval_latency_ms"]
        print(
            f"[sources] {name:20s} R@50={m['recall@50']:.6f} R@100={m['recall@100']:.6f} "
            f"R@200={m['recall@200']:.6f} R@800={m['recall@800']:.6f} P50={lat['p50']:.2f}ms"
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out}")


def _eval_freshness_window(
    resources: ServingResources,
    impressions_path: Path,
    first_seen_ms: np.ndarray,
    allowed_split_mask: np.ndarray,
    *,
    max_age_hours: float | None,
    k_values: list[int],
    rerank_limit: int,
    sample_size: int,
) -> dict[str, Any]:
    dataset = ds.dataset(str(impressions_path), format="parquet")
    columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels", "timestamp"]
    max_age_ms = None if max_age_hours is None else int(round(max_age_hours * 3600.0 * 1000.0))

    recalls: dict[int, list[float]] = {k: [] for k in k_values}
    hit_rates: dict[int, list[float]] = {k: [] for k in k_values}
    source_hits: dict[RetrievalSource, int] = defaultdict(int)
    latencies_ms: list[float] = []
    rank_latencies_ms: list[float] = []
    e2e_ndcg10: list[float] = []
    e2e_rec10: list[float] = []
    allowed_sizes: list[int] = []
    total_positives = 0
    positives_in_window = 0
    future_items_retrieved = 0
    fallback_queries = 0
    evaluated = 0

    for batch in dataset.to_batches(columns=columns):
        rows = batch.to_pydict()
        ts_ms_batch = pc.cast(batch.column("timestamp"), "int64").to_numpy(zero_copy_only=False)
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
            imp_ts = int(ts_ms_batch[row_idx])
            allowed_mask = first_seen_ms <= imp_ts
            if max_age_ms is not None:
                allowed_mask = allowed_mask & ((imp_ts - first_seen_ms) <= max_age_ms)
            allowed_sizes.append(int(allowed_mask.sum()))

            total_positives += len(positives)
            positives_in_window += sum(
                1 for item_idx in positives if item_idx < allowed_mask.size and allowed_mask[item_idx]
            )

            query = RetrievalQuery(
                user_idx=user_idx if user_idx >= 0 else None,
                history_item_idxs=history,
                filter_item_idxs=frozenset(history),
                allowed_item_mask=allowed_mask,
            )
            t0 = time.perf_counter()
            result = resources.retriever.retrieve(query)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            fallback_queries += int(result.used_popularity_fill)

            candidates = list(result.candidates)
            future_items_retrieved += sum(
                1
                for candidate in candidates
                if candidate.item_idx >= allowed_mask.size or not allowed_mask[candidate.item_idx]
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

            if candidates and resources.ranker is not None:
                pool_ids = np.asarray(
                    [c.item_idx for c in candidates[:rerank_limit]], dtype=np.int64
                )
                u_arr = np.asarray([user_idx if user_idx >= 0 else -1], dtype=np.int64)
                t_r = time.perf_counter()
                r_scores = np.asarray(
                    resources.ranker.predict(u_arr, pool_ids, history_item_idxs=list(history)),
                    dtype=np.float64,
                ).reshape(-1)
                rank_latencies_ms.append((time.perf_counter() - t_r) * 1000.0)
                order = np.lexsort((pool_ids, -r_scores))
                ranked_items = pool_ids[order].tolist()
                e2e_ndcg10.append(ndcg_at_k(ranked_items, positives, 10))
                e2e_rec10.append(recall_at_k(ranked_items, positives, 10))

            evaluated += 1
            if evaluated >= sample_size:
                break
        if evaluated >= sample_size:
            break

    lat_arr = np.asarray(latencies_ms, dtype=float)
    rlat_arr = np.asarray(rank_latencies_ms, dtype=float)
    return {
        "max_age_hours": max_age_hours,
        "evaluated_impressions": evaluated,
        "excluded_future_split_items": int((~allowed_split_mask).sum()),
        "mean_allowed_catalog_size": round(float(np.mean(allowed_sizes)), 1),
        "positive_coverage_in_window_pct": round(
            100.0 * positives_in_window / max(1, total_positives), 2
        ),
        "future_items_retrieved": future_items_retrieved,
        "metrics": {f"recall@{k}": round(float(np.mean(recalls[k])), 6) for k in k_values}
        | {f"hit_rate@{k}": round(float(np.mean(hit_rates[k])), 6) for k in k_values},
        "end_to_end_at_200": {
            "rerank_limit": rerank_limit,
            "end_to_end_ndcg@10": round(float(np.mean(e2e_ndcg10)), 6),
            "end_to_end_recall@10": round(float(np.mean(e2e_rec10)), 6),
            "rank_latency_ms_p50": round(float(np.percentile(rlat_arr, 50)), 3),
            "rank_latency_ms_p95": round(float(np.percentile(rlat_arr, 95)), 3),
        },
        "retrieval_latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "p99": round(float(np.percentile(lat_arr, 99)), 3),
        },
        "source_positive_hits": {source.value: count for source, count in source_hits.items()},
        "popularity_fill_rate": round(fallback_queries / max(1, evaluated), 6),
    }


def run_retrieval_sources_24h(args: argparse.Namespace) -> None:
    """Compare all four retrieval sources under a strict 24-hour freshness window."""
    first_seen_ms, allowed_split_mask = _build_train_dev_first_seen_ms(
        Path(args.train_impressions),
        Path(args.impressions),
        Path(args.items_mapping),
    )
    base_cfg = load_serving_config(args.config)
    variants: dict[str, dict[str, Any]] = {
        "popularity_only": {"seq_enabled": False, "pop_enabled": True, "multi_k": 4},
        "faiss_only": {"seq_enabled": True, "pop_enabled": False, "multi_k": 4},
        "single_interest_rrf": {"seq_enabled": True, "pop_enabled": True, "multi_k": 1},
        "multi_interest_rrf": {"seq_enabled": True, "pop_enabled": True, "multi_k": 4},
    }
    results: dict[str, Any] = {
        "bundle_dir": str(base_cfg.bundle_dir),
        "sample_size": args.sample_size,
        "max_age_hours": args.max_age_hours,
        "sources": {},
    }
    for name, spec in variants.items():
        raw = copy.deepcopy(base_cfg.model_dump())
        raw["retrieval"]["sources"][RetrievalSource.SEQUENTIAL]["enabled"] = spec["seq_enabled"]
        raw["retrieval"]["sources"][RetrievalSource.SEQUENTIAL]["multi_interest_k"] = spec[
            "multi_k"
        ]
        raw["retrieval"]["sources"][RetrievalSource.POPULAR]["enabled"] = spec["pop_enabled"]
        cfg = ServingConfig.model_validate(raw)
        resources = ServingResources.load(cfg)
        try:
            entry = _eval_freshness_window(
                resources,
                Path(args.impressions),
                first_seen_ms,
                allowed_split_mask,
                max_age_hours=args.max_age_hours,
                k_values=[50, 100, 200, 500, 800],
                rerank_limit=200,
                sample_size=args.sample_size,
            )
            results["sources"][name] = entry
        finally:
            resources.close()
        m = entry["metrics"]
        e2e = entry["end_to_end_at_200"]
        lat = entry["retrieval_latency_ms"]
        print(
            f"[sources-{int(args.max_age_hours)}h] {name:20s} "
            f"R@50={m['recall@50']:.6f} R@100={m['recall@100']:.6f} "
            f"R@200={m['recall@200']:.6f} R@800={m['recall@800']:.6f} "
            f"E2E_NDCG@10={e2e['end_to_end_ndcg@10']:.6f} P50={lat['p50']:.2f}ms"
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out}")


def run_retrieval_freshness(args: argparse.Namespace) -> None:
    first_seen_ms, allowed_split_mask = _build_train_dev_first_seen_ms(
        Path(args.train_impressions),
        Path(args.impressions),
        Path(args.items_mapping),
    )
    cfg = load_serving_config(args.config)
    resources = ServingResources.load(cfg)
    windows: list[tuple[str, float | None]] = [
        ("no_age_limit", None),
        ("72h", 72.0),
        ("48h", 48.0),
        ("24h", 24.0),
    ]
    results: dict[str, Any] = {
        "bundle_dir": str(cfg.bundle_dir),
        "sample_size": args.sample_size,
        "first_seen_source": "train_and_dev_impressions_history_and_candidates_no_labels",
        "windows": {},
    }
    try:
        for label, hours in windows:
            entry = _eval_freshness_window(
                resources,
                Path(args.impressions),
                first_seen_ms,
                allowed_split_mask,
                max_age_hours=hours,
                k_values=[50, 100, 200, 500, 800],
                rerank_limit=200,
                sample_size=args.sample_size,
            )
            results["windows"][label] = entry
            m = entry["metrics"]
            e2e = entry["end_to_end_at_200"]
            lat = entry["retrieval_latency_ms"]
            print(
                f"[freshness] {label:12s} cat={entry['mean_allowed_catalog_size']:8.1f} "
                f"pos_cov={entry['positive_coverage_in_window_pct']:5.2f}% "
                f"R@200={m['recall@200']:.6f} R@800={m['recall@800']:.6f} "
                f"E2E_NDCG@10={e2e['end_to_end_ndcg@10']:.6f} P50={lat['p50']:.2f}ms"
            )
    finally:
        resources.close()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out}")


def run_uap3_entropy(args: argparse.Namespace) -> None:
    categories = load_item_catalog(args.items_mapping, args.news_paths)
    click_counts = load_train_click_counts(args.train_interactions, len(categories))
    head_codes = build_item_popularity_groups(click_counts, head_fraction=0.20).group_codes
    vocabulary = {name: i for i, name in enumerate(sorted({c for c in categories if c}))}
    model = BaseRecommender.load(args.checkpoint)
    reranker = UserAdaptiveReranker(
        categories=categories,
        train_click_counts=click_counts,
        base_weights=RerankingWeights(0.80, 0.15, 0.05),
        calibration_weight=0.05,
        entropy_shrinkage=5.0,
        top_k=10,
    )

    metric_names = ("NDCG@10", "MRR@10", "diversity@10", "long_tail@10", "C_KL@10")
    t_low, t_high = 1.0 / 3.0, 2.0 / 3.0
    tier_names = ("low", "medium", "high", "all_with_history")
    tier_users: dict[str, array] = {name: array("q") for name in tier_names}
    tier_base: dict[str, array] = {name: array("f") for name in tier_names}
    tier_ua: dict[str, array] = {name: array("f") for name in tier_names}
    tier_raw_ent: dict[str, list[float]] = {name: [] for name in tier_names}
    tier_shrunk_ent: dict[str, list[float]] = {name: [] for name in tier_names}
    tier_hist_len: dict[str, list[int]] = {name: [] for name in tier_names}

    dataset = ds.dataset(str(args.impressions), format="parquet")
    columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels"]
    evaluated = 0
    started = time.perf_counter()

    for batch in dataset.to_batches(columns=columns, batch_size=4096):
        data = batch.to_pydict()
        for i in range(len(data["user_idx"])):
            labels = data["labels"][i] or []
            if sum(labels) == 0:
                continue
            candidates = [int(item) for item in data["candidate_item_idxs"][i]]
            history = data["history_item_idxs"][i] or []
            user_idx = int(data["user_idx"][i])
            scores = np.asarray(
                model.predict(
                    np.array([user_idx]), np.asarray(candidates), history_item_idxs=history
                ),
                dtype=np.float64,
            ).reshape(-1)
            truth = {candidates[j] for j, label in enumerate(labels) if int(label) == 1}
            profile = category_distribution(categories, history, vocabulary)
            evaluated += 1

            if profile.sum() > 0:
                raw_ent = normalized_entropy(profile)
                valid_h = sum(
                    1
                    for item in history
                    if 0 <= int(item) < len(categories) and reranker.item_category_index[int(item)] >= 0
                )
                w = reranker.user_weights(profile, history_length=valid_h)
                if raw_ent < t_low:
                    tier = "low"
                elif raw_ent < t_high:
                    tier = "medium"
                else:
                    tier = "high"

                base_ranked = [candidates[j] for j in np.argsort(-scores, kind="stable")]
                ua_ranked = reranker.rerank(
                    candidates, scores, top_k=10, history_item_idxs=history
                )

                def _row(
                    ranked: list[int],
                    prof: np.ndarray,
                    rel_truth: set[int],
                ) -> list[float]:
                    top = ranked[:10]
                    top_cats = [categories[item] for item in top]
                    lt = float(np.mean(head_codes[np.asarray(top)] != HEAD))
                    rec = category_distribution(categories, top, vocabulary)
                    kl = kl_divergence(prof, 0.99 * rec + 0.01 * prof)
                    return [
                        ndcg_at_k(ranked, rel_truth, 10),
                        mrr_at_k(ranked, rel_truth, 10),
                        _diversity(top_cats),
                        lt,
                        kl,
                    ]

                b_vals = _row(base_ranked, profile, truth)
                u_vals = _row(ua_ranked, profile, truth)
                cluster = user_idx if user_idx >= 0 else -evaluated
                for target_tier in (tier, "all_with_history"):
                    tier_users[target_tier].append(cluster)
                    tier_base[target_tier].extend(b_vals)
                    tier_ua[target_tier].extend(u_vals)
                    tier_raw_ent[target_tier].append(raw_ent)
                    tier_shrunk_ent[target_tier].append(w.entropy)
                    tier_hist_len[target_tier].append(valid_h)

            if evaluated >= args.sample_size:
                break
        if evaluated >= args.sample_size:
            break

    settings = BootstrapSettings(num_resamples=args.num_resamples, seed=42)
    groups: dict[str, Any] = {}
    for tier in tier_names:
        users = np.frombuffer(tier_users[tier], dtype=np.int64)
        base_mat = np.frombuffer(tier_base[tier], dtype=np.float32).reshape(-1, len(metric_names))
        ua_mat = np.frombuffer(tier_ua[tier], dtype=np.float32).reshape(-1, len(metric_names))
        comp = paired_model_comparison(users, base_mat, ua_mat, metric_names, settings)
        groups[tier] = {
            "count": int(users.size),
            "mean_raw_entropy": round(float(np.mean(tier_raw_ent[tier])), 5),
            "mean_shrunk_entropy": round(float(np.mean(tier_shrunk_ent[tier])), 5),
            "mean_history_len": round(float(np.mean(tier_hist_len[tier])), 2),
            "baseline_means": {
                m: round(float(base_mat[:, j].mean()), 6) for j, m in enumerate(metric_names)
            },
            "ua_p3_means": {
                m: round(float(ua_mat[:, j].mean()), 6) for j, m in enumerate(metric_names)
            },
            "vs_baseline": comp,
        }
        nd = comp["NDCG@10"]
        dv = comp["diversity@10"]
        kl = comp["C_KL@10"]
        print(
            f"[entropy] {tier:16s} n={users.size:5d} "
            f"dNDCG={nd['delta']:+.5f} (p={nd['p_value']:.4f}) "
            f"dDiv={dv['delta']:+.5f} dKL={kl['delta']:+.5f}"
        )

    report = {
        "checkpoint": args.checkpoint,
        "impressions_path": args.impressions,
        "evaluated_impressions": evaluated,
        "impressions_with_history": int(len(tier_users["all_with_history"])),
        "eval_time_seconds": round(time.perf_counter() - started, 2),
        "ua_p3_config": {
            "weights": [0.80, 0.15, 0.05],
            "calibration_weight": 0.05,
            "entropy_shrinkage": 5.0,
        },
        "entropy_thresholds": [t_low, t_high],
        "bootstrap": {
            "unit": settings.unit,
            "num_resamples": settings.num_resamples,
            "confidence_level": settings.confidence_level,
            "seed": settings.seed,
        },
        "groups": groups,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Refit 256d retrieval and UA-P3 benchmarks")
    sub = parser.add_subparsers(dest="command", required=True)

    p_src = sub.add_parser("retrieval-sources")
    p_src.add_argument("--config", default="configs/serving/mind_production.yaml")
    p_src.add_argument("--impressions", default="data/processed/mind_large/dev/impressions")
    p_src.add_argument("--items-mapping", default="data/processed/mind_large/mappings/items")
    p_src.add_argument("--sample-size", type=int, default=2000)
    p_src.add_argument("--output", default="reports/benchmarks/refit_retrieval_sources.json")

    p_fr = sub.add_parser("retrieval-freshness")
    p_fr.add_argument("--config", default="configs/serving/mind_production.yaml")
    p_fr.add_argument("--train-impressions", default="data/processed/mind_large/train/impressions")
    p_fr.add_argument("--impressions", default="data/processed/mind_large/dev/impressions")
    p_fr.add_argument("--items-mapping", default="data/processed/mind_large/mappings/items")
    p_fr.add_argument("--sample-size", type=int, default=2000)
    p_fr.add_argument("--output", default="reports/benchmarks/refit_retrieval_freshness.json")

    p_s24 = sub.add_parser("retrieval-sources-24h")
    p_s24.add_argument("--config", default="configs/serving/mind_production.yaml")
    p_s24.add_argument("--train-impressions", default="data/processed/mind_large/train/impressions")
    p_s24.add_argument("--impressions", default="data/processed/mind_large/dev/impressions")
    p_s24.add_argument("--items-mapping", default="data/processed/mind_large/mappings/items")
    p_s24.add_argument("--sample-size", type=int, default=2000)
    p_s24.add_argument("--max-age-hours", type=float, default=24.0)
    p_s24.add_argument("--output", default="reports/benchmarks/refit_retrieval_sources_24h.json")

    p_ent = sub.add_parser("uap3-entropy")
    p_ent.add_argument(
        "--checkpoint", default="artifacts/checkpoints/exp06_mind_plm_miner_refit_plm_miner.pkl"
    )
    p_ent.add_argument("--impressions", default="data/processed/mind_large/dev/impressions")
    p_ent.add_argument(
        "--train-interactions", default="data/processed/mind_large/train/positive_interactions"
    )
    p_ent.add_argument("--items-mapping", default="data/processed/mind_large/mappings/items")
    p_ent.add_argument(
        "--news-paths",
        nargs="*",
        default=[
            "data/processed/mind_large/train/news",
            "data/processed/mind_large/dev/news",
            "data/processed/mind_large/test/news",
        ],
    )
    p_ent.add_argument("--sample-size", type=int, default=20000)
    p_ent.add_argument("--num-resamples", type=int, default=1000)
    p_ent.add_argument("--output", default="reports/reranking/uap3_plm_miner_entropy_dev.json")

    args = parser.parse_args()
    if args.command == "retrieval-sources":
        run_retrieval_sources(args)
    elif args.command == "retrieval-freshness":
        run_retrieval_freshness(args)
    elif args.command == "retrieval-sources-24h":
        run_retrieval_sources_24h(args)
    elif args.command == "uap3-entropy":
        run_uap3_entropy(args)


if __name__ == "__main__":
    main()
