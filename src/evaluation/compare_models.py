"""Paired significance testing between any two (or more) recommenders on identical impressions.

Every model scores exactly the same impressions; per-impression metrics are kept in arrays
and compared with a user-clustered paired bootstrap (unknown users are singleton
clusters). For each slice we report the delta, its percentile CI, a two-sided bootstrap
p-value and whether the CI excludes 0.

Example::

    python -m src.evaluation.compare_models \\
        --model content=artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl \\
        --model plm_miner=artifacts/checkpoints/exp06_mind_plm_miner_plm_miner.pkl \\
        --reference content --sample-size 50000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds

from src.evaluation.bootstrap import BootstrapSettings, _aggregate_clusters, _percentile_interval
from src.evaluation.ranking_metrics import auc_score, mind_mrr, mrr_at_k, ndcg_at_k, recall_at_k
from src.models.base import BaseRecommender

# AUC and MRR follow the official MIND definitions (leaderboard-comparable).
METRICS = ("NDCG@10", "Recall@10", "MRR@10", "AUC", "MRR")
SLICES = (
    "overall",
    "cold_user",
    "warm_user",
    "empty_history",
    "impression_with_cold_item",
    "catalog_cold_item",
    "catalog_warm_item",
)


@dataclass
class SliceMetrics:
    """Per-impression metric rows of one slice, aligned across models."""

    user_ids: array = field(default_factory=lambda: array("q"))
    values: dict[str, array] = field(default_factory=dict)

    def add(self, user_id: int, per_model: dict[str, tuple[float, ...]]) -> None:
        self.user_ids.append(user_id)
        for name, row in per_model.items():
            self.values.setdefault(name, array("f")).extend(row)

    def matrix(self, name: str) -> np.ndarray:
        return np.frombuffer(self.values[name], dtype=np.float32).reshape(-1, len(METRICS))


def _metrics(
    ranked: list[int], truth: set[int], candidates: list[int], scores: np.ndarray
) -> tuple[float, ...]:
    labels = np.fromiter((item in truth for item in candidates), dtype=bool, count=len(candidates))
    return (
        ndcg_at_k(ranked, truth, 10),
        recall_at_k(ranked, truth, 10),
        mrr_at_k(ranked, truth, 10),
        auc_score(scores, labels),
        mind_mrr(scores, labels),
    )


def _unix_seconds(value: Any) -> int | None:
    if value is None:
        return None
    if hasattr(value, "utctimetuple"):
        import calendar

        return int(calendar.timegm(value.utctimetuple()))
    return int(value)


def collect_paired_metrics(
    models: dict[str, BaseRecommender],
    impressions_path: str | Path,
    sample_size: int | None = None,
    use_impression_history: bool = True,
    progress_every: int = 20_000,
) -> tuple[dict[str, SliceMetrics], dict[str, Any]]:
    """Score every impression with every model and store aligned per-slice metrics."""
    dataset = ds.dataset(str(impressions_path), format="parquet")
    columns = [
        "user_idx",
        "history_item_idxs",
        "candidate_item_idxs",
        "labels",
        "candidate_seen_in_train_mask",
    ]
    if "timestamp" in dataset.schema.names:
        columns.append("timestamp")  # PP-Rec recency of CoG-News candidates
    slices = {name: SliceMetrics() for name in SLICES}
    evaluated = 0
    started = time.perf_counter()
    for batch in dataset.to_batches(columns=columns, batch_size=4096):
        rows = batch.to_pydict()
        for i in range(len(rows["user_idx"])):
            labels = rows["labels"][i] or []
            if sum(labels) == 0:
                continue
            candidates = [int(item) for item in rows["candidate_item_idxs"][i]]
            history = rows["history_item_idxs"][i] or []
            user_idx = int(rows["user_idx"][i])
            seen_mask = rows["candidate_seen_in_train_mask"][i]
            truth = {candidates[j] for j, label in enumerate(labels) if int(label) == 1}
            cold_truth = {
                candidates[j] for j, label in enumerate(labels) if label and not seen_mask[j]
            }
            warm_truth = truth - cold_truth
            impression_time = _unix_seconds(rows.get("timestamp", [None] * (i + 1))[i])

            per_model: dict[str, tuple[float, ...]] = {}
            per_model_cold: dict[str, tuple[float, ...]] = {}
            per_model_warm: dict[str, tuple[float, ...]] = {}
            for name, model in models.items():
                scores = np.asarray(
                    model.predict(
                        np.array([user_idx]),
                        np.asarray(candidates),
                        history_item_idxs=history if use_impression_history else None,
                        **({} if impression_time is None else {"impression_time": impression_time}),
                    ),
                    dtype=np.float64,
                ).reshape(-1)
                if scores.size != len(candidates) or not np.isfinite(scores).all():
                    raise ValueError(f"Model '{name}' returned invalid scores.")
                ranked = [candidates[j] for j in np.argsort(-scores, kind="stable")]
                per_model[name] = _metrics(ranked, truth, candidates, scores)
                if cold_truth:
                    per_model_cold[name] = _metrics(ranked, cold_truth, candidates, scores)
                if warm_truth:
                    per_model_warm[name] = _metrics(ranked, warm_truth, candidates, scores)

            cluster = user_idx if user_idx >= 0 else -(evaluated + 1)
            slices["overall"].add(cluster, per_model)
            is_cold_user = len(history) <= 5 or user_idx == -1
            slices["cold_user" if is_cold_user else "warm_user"].add(cluster, per_model)
            if not history:
                slices["empty_history"].add(cluster, per_model)
            if False in seen_mask:
                slices["impression_with_cold_item"].add(cluster, per_model)
            if per_model_cold:
                slices["catalog_cold_item"].add(cluster, per_model_cold)
            if per_model_warm:
                slices["catalog_warm_item"].add(cluster, per_model_warm)
            evaluated += 1
            if evaluated % progress_every == 0:  # full Dev runs take hours: show progress
                rate = evaluated / max(1e-9, time.perf_counter() - started)
                print(
                    f"[compare_models] {evaluated:,} impressions ({rate:.1f}/s)",
                    file=sys.stderr,
                    flush=True,
                )
            if sample_size is not None and evaluated >= sample_size:
                break
        if sample_size is not None and evaluated >= sample_size:
            break
    elapsed = time.perf_counter() - started
    info = {
        "impressions_path": str(impressions_path),
        "evaluated_impressions": evaluated,
        "eval_time_seconds": round(elapsed, 2),
    }
    return slices, info


def paired_model_comparison(
    user_ids: np.ndarray,
    reference_values: np.ndarray,
    candidate_values: np.ndarray,
    metric_names: list[str] | tuple[str, ...],
    settings: BootstrapSettings,
) -> dict[str, dict[str, Any]]:
    """Clustered paired bootstrap of ``candidate - reference`` with a two-sided p-value."""
    users = np.asarray(user_ids, dtype=np.int64).reshape(-1)
    reference = np.asarray(reference_values, dtype=np.float64)
    candidate = np.asarray(candidate_values, dtype=np.float64)
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("reference/candidate metric matrices must share a 2-D shape")
    if reference.shape[0] != users.size or reference.shape[1] != len(metric_names):
        raise ValueError("user_ids / metric_names do not match the metric matrices")
    if users.size == 0:
        return {}

    delta = candidate - reference
    delta_sums, counts = _aggregate_clusters(users, delta, settings.unit)
    clusters = counts.size
    rng = np.random.default_rng(settings.seed)
    samples = np.empty((settings.num_resamples, delta.shape[1]), dtype=np.float64)
    bytes_per = 4 + 8 * delta.shape[1]
    batch = max(1, min(settings.batch_size, int(64_000_000 // max(1, clusters * bytes_per))))
    written = 0
    while written < settings.num_resamples:
        current = min(batch, settings.num_resamples - written)
        drawn = rng.integers(0, clusters, size=(current, clusters), dtype=np.int32)
        samples[written : written + current] = (
            delta_sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)[:, None]
        )
        written += current

    results: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(metric_names):
        observed = float(delta[:, index].mean())
        low, high = _percentile_interval(samples[:, index], settings.confidence_level)
        below = float(np.mean(samples[:, index] <= 0.0))
        above = float(np.mean(samples[:, index] >= 0.0))
        p_value = min(1.0, 2.0 * min(below, above))
        results[name] = {
            "reference_mean": round(float(reference[:, index].mean()), 6),
            "candidate_mean": round(float(candidate[:, index].mean()), 6),
            "delta": round(observed, 6),
            "delta_ci": [round(low, 6), round(high, 6)],
            "relative_delta_pct": round(
                100.0 * observed / max(1e-12, float(reference[:, index].mean())), 3
            ),
            "p_value": round(p_value, 6),
            "significant": bool(low > 0.0 or high < 0.0),
        }
    return results


def compare_models(
    models: dict[str, BaseRecommender],
    impressions_path: str | Path,
    reference: str,
    sample_size: int | None = None,
    settings: BootstrapSettings | None = None,
) -> dict[str, Any]:
    if reference not in models:
        raise ValueError(f"reference '{reference}' is not among the models")
    settings = settings or BootstrapSettings()
    slices, info = collect_paired_metrics(models, impressions_path, sample_size)
    return report_from_slices(slices, info, list(models), reference, settings)


def report_from_slices(
    slices: dict[str, SliceMetrics],
    info: dict[str, Any],
    model_names: list[str],
    reference: str,
    settings: BootstrapSettings,
) -> dict[str, Any]:
    """Paired-bootstrap report of every model against ``reference`` (metrics already scored,
    so several references can share one scoring pass)."""
    report: dict[str, Any] = {
        **info,
        "reference": reference,
        "bootstrap": {
            "unit": settings.unit,
            "num_resamples": settings.num_resamples,
            "confidence_level": settings.confidence_level,
            "seed": settings.seed,
        },
        "slices": {},
    }
    for slice_name, data in slices.items():
        count = len(data.user_ids)
        entry: dict[str, Any] = {"count": count, "means": {}, "vs_reference": {}}
        if count == 0:
            report["slices"][slice_name] = entry
            continue
        users = np.frombuffer(data.user_ids, dtype=np.int64)
        reference_matrix = data.matrix(reference)
        for name in model_names:
            matrix = data.matrix(name)
            entry["means"][name] = {
                metric: round(float(matrix[:, j].mean()), 6) for j, metric in enumerate(METRICS)
            }
            if name != reference:
                entry["vs_reference"][name] = paired_model_comparison(
                    users, reference_matrix, matrix, METRICS, settings
                )
        report["slices"][slice_name] = entry
    return report


def format_comparison_markdown(report: dict[str, Any], metric: str = "NDCG@10") -> str:
    reference = report["reference"]
    lines = [
        f"Reference: `{reference}` — {report['evaluated_impressions']:,} impressions, "
        f"{report['bootstrap']['unit']}-clustered paired bootstrap "
        f"({report['bootstrap']['num_resamples']} resamples).",
        "",
        f"| Slice | Count | Model | {metric} | Δ vs ref | 95% CI | p | Sig. |",
        "| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |",
    ]
    for slice_name, entry in report["slices"].items():
        if not entry.get("count"):
            continue
        for name, means in entry["means"].items():
            comparison = entry["vs_reference"].get(name, {}).get(metric)
            if comparison is None:
                lines.append(
                    f"| {slice_name} | {entry['count']:,} | {name} (ref) | {means[metric]:.5f} "
                    "| — | — | — | — |"
                )
                continue
            ci = comparison["delta_ci"]
            lines.append(
                f"| {slice_name} | {entry['count']:,} | {name} | {means[metric]:.5f} | "
                f"{comparison['delta']:+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] | "
                f"{comparison['p_value']:.4f} | {'✓' if comparison['significant'] else '✗'} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap comparison between models")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="name=checkpoint.pkl (repeat for each model)",
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--impressions", default="data/processed/mind_large/dev/impressions")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--num-resamples", type=int, default=1000)
    parser.add_argument("--unit", choices=["user", "impression"], default="user")
    parser.add_argument("--output", default="reports/metrics/paired_comparison.json")
    args = parser.parse_args()

    models: dict[str, BaseRecommender] = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise ValueError(f"--model expects name=path, got '{spec}'")
        models[name] = BaseRecommender.load(path)
    report = compare_models(
        models,
        args.impressions,
        args.reference,
        sample_size=args.sample_size,
        settings=BootstrapSettings(num_resamples=args.num_resamples, unit=args.unit),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output.with_suffix(".md").write_text(format_comparison_markdown(report), encoding="utf-8")
    print(format_comparison_markdown(report))


if __name__ == "__main__":
    main()
