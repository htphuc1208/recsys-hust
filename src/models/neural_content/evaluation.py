"""Project metrics remain unchanged; official row-based MIND metrics are separate."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from src.models.neural_content.collator import move_batch
from src.models.neural_content.dataset import DynamicBatchSampler
from src.models.neural_content.project_metrics import ProjectAccumulator, ranking_metrics


def fast_auc(labels, scores, order=None):
    labels, scores = np.asarray(labels), np.asarray(scores)
    positive = int(labels.sum())
    negative = len(labels) - positive
    if not positive or not negative:
        return None
    order = np.argsort(-scores, kind="stable") if order is None else order
    values = scores[order]
    relevance = labels[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks = len(values) - (starts + ends - 1) / 2
    positive_counts = np.add.reduceat(relevance, starts)
    return float((positive_counts @ ranks - positive * (positive + 1) / 2) / (positive * negative))


def official_metrics(labels, scores, order=None):
    labels, scores = np.asarray(labels), np.asarray(scores)
    order = np.argsort(-scores, kind="stable") if order is None else order
    relevance = labels[order]
    positives = int(labels.sum())
    result = {
        "MRR": float((relevance / (np.arange(len(labels)) + 1)).sum() / positives)
        if positives
        else 0.0
    }
    for k in [5, 10, 20]:
        discount = 1 / np.log2(np.arange(min(k, len(labels))) + 2)
        idcg = float(discount[: min(positives, k)].sum())
        result[f"NDCG@{k}"] = float(relevance[:k] @ discount / idcg) if idcg else 0.0
    result["AUC"] = fast_auc(labels, scores, order)
    return result


@torch.inference_mode()
def evaluate_model(
    model,
    dataset,
    collator,
    device="cpu",
    batch_size=32,
    bootstrap=False,
    export_path=None,
    progress_every=1000,
    n_catalog=None,
    train_click_counts=None,
    scope=None,
    precision="fp32",
    seed=0,
    export_matching_features=True,
    prediction_format="jsonl",
    contribution_path=None,
    item_categories=None,
):
    import json
    import time
    from pathlib import Path

    model.eval()
    started = time.perf_counter()
    sums, official_sums = defaultdict(float), defaultdict(float)
    slice_sums = defaultdict(lambda: [0.0, 0])
    totals = defaultdict(int)
    writer = None
    project = ProjectAccumulator(
        n_catalog, train_click_counts, bootstrap, seed, contribution_path, item_categories
    )
    seen = 0
    next_log = progress_every
    if export_path:
        path = Path(export_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        if prediction_format == "columnar":
            from src.evaluation.neural_content_predictions import ColumnarPredictionWriter

            writer = ColumnarPredictionWriter(path)
        else:
            writer = path.open("w", encoding="utf-8")
    try:
        for rows in DynamicBatchSampler(dataset, batch_size):
            batch = collator(rows)
            with torch.autocast(
                device_type=torch.device(device).type,
                dtype=torch.float16,
                enabled=torch.device(device).type == "cuda" and precision == "fp16",
            ):
                prediction = model(
                    move_batch(batch, device, non_blocking=True),
                    return_features=writer is not None and export_matching_features,
                )
            output = prediction["scores"].float().cpu().numpy()
            features = (
                prediction["matching_features"].float().cpu().numpy()
                if writer and prediction.get("matching_features") is not None
                else None
            )
            for i, row in enumerate(rows):
                labels = row.get("labels")
                if labels is None:
                    totals["unlabeled"] += 1
                    continue
                scores = output[i, : len(row["candidate_ids"])]
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite evaluation scores")
                totals["all_labeled"] += 1
                order = np.argsort(-scores, kind="stable")
                official = official_metrics(labels, scores, order)
                for name, value in official.items():
                    if value is not None:
                        official_sums[name] += value
                        totals["official_" + name] += 1
                candidates = row["candidate_ids"]
                ranked = [candidates[j] for j in order]
                truth = {candidates[j] for j, y in enumerate(labels) if y == 1}
                if writer:
                    uid = row.get("user_id")
                    if uid is None:
                        uid = row.get("user_idx", -1)
                    if uid == -1 or uid == "-1":
                        uid = f"unknown-impression-{row['impression_id']}"
                    exported = {
                        "impression_id": row["impression_id"],
                        "user_id": str(uid),
                        "candidate_ids": candidates,
                        "labels": labels,
                        "scores": scores.tolist(),
                        "matching_features": features[i, : len(candidates)].tolist()
                        if features is not None
                        else None,
                    }
                    if hasattr(writer, "write_prediction"):
                        writer.write_prediction(exported)
                    else:
                        writer.write(json.dumps(exported, ensure_ascii=False) + "\n")
                if not truth:
                    totals["no_positive"] += 1
                    continue
                totals["project_evaluated"] += 1
                metrics = ranking_metrics(ranked, truth)
                project.add(row, ranked, truth, metrics)
                for name, value in metrics.items():
                    sums[name] += value
                length = row.get("history_length", len(row["history_ids"]))
                group = (
                    "empty_history"
                    if length == 0
                    else "short_history"
                    if length <= 5
                    else "medium_history"
                    if length <= 50
                    else "long_history"
                )
                slice_sums[group][0] += metrics["NDCG@10"]
                slice_sums[group][1] += 1
            seen += len(rows)
            if progress_every and seen >= next_log:
                print(
                    f"Validation: {seen:,}/{len(dataset):,} impressions ({100 * seen / max(len(dataset), 1):.1f}%), {seen / max(time.perf_counter() - started, 1e-9):.1f} impressions/s",
                    flush=True,
                )
                next_log = seen + progress_every
    finally:
        if writer:
            writer.close()
    result = {
        "project_metrics": {k: v / max(1, totals["project_evaluated"]) for k, v in sums.items()},
        "official_mind": {k: v / totals["official_" + k] for k, v in official_sums.items()},
        "counts": dict(totals),
        "project_existing_evaluator": project.finish(),
        "scope": scope
        or getattr(dataset, "evaluation_scope", "provided dataset; all its candidates"),
        "history_slices": {
            k: {"ndcg_at_10": v[0] / v[1], "impressions": v[1]} for k, v in slice_sums.items()
        },
        "protocol": "All candidates; project excludes no-positive rows, official reports them as zero; AUC requires both classes.",
        "computational": {
            "inference_seconds": time.perf_counter() - started,
            "impressions_per_second": totals["all_labeled"]
            / max(time.perf_counter() - started, 1e-9),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "frozen_ranker_parameters": sum(
                p.numel() for p in model.parameters() if not p.requires_grad
            ),
        },
    }
    if bootstrap and totals["project_evaluated"]:
        result["bootstrap"] = result["project_existing_evaluator"].get("bootstrap", {})
    return result
