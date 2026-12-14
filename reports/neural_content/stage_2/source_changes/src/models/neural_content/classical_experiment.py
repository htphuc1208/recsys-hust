from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import torch

from src.features.neural_content_budgets import resolve_budget
from src.models.neural_content.classical_ranker import ClassicalLambdaRank
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.evaluation import evaluate_model
from src.models.neural_content.utils import digest, read_json, write_json


def run_classical(config, variant, output=None, seed=0):
    paths = config["paths"]
    with Path(paths["lexical"]).open("rb") as stream:
        bundle = pickle.load(stream)
        matcher = bundle["matcher"]
    splits = Path(paths["splits"])
    expected = digest(np.load(splits / "train_item_indices.npy").tolist())
    if bundle["train_indices_hash"] != expected:
        raise ValueError("Classical artifact is not fitted on the fixed internal-train scope")
    mapping = read_json(Path(paths["metadata"]) / "manifest.json")["item_mapping_hash"]
    if bundle.get("mapping_hash") != mapping:
        raise ValueError("Classical artifact mapping mismatch")
    if variant != "C00":
        requested = config.get("lexical", {})
        if tuple(bundle.get("config", {}).get("ngram_range", [1, 2])) != tuple(
            requested.get("ngram_range", [1, 2])
        ):
            raise ValueError("Classical lexical vocabulary/ngram mismatch")
        matcher.max_history = config["model"].get("max_history_length", 50)
        matcher.recency = requested.get("recency", "exponential")
        matcher.decay = requested.get("decay", 0.1)
    train_manifest = resolve_budget(config, "train")
    val_manifest = resolve_budget(config, "validation")
    train_path, val_path = train_manifest["path"], val_manifest["path"]
    destination = Path(
        output
        or f"reports/neural_content/classical/{variant}_{val_manifest.get('budget', 'full')}_validation.json"
    )
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ranker = None
    ranker_training_seconds = 0.0
    feature_preparation_seconds = 0.0
    if variant == "C07":
        import psutil

        candidate_counts = {}
        for name, path in [("train", train_path), ("validation", val_path)]:
            candidate_counts[name] = sum(
                len(row["candidate_item_idxs"]) for row in ImpressionDataset(path).raw_rows()
            )
        feature_bytes = sum(candidate_counts.values()) * len(matcher.names) * 4
        memory_plan = {
            "candidate_rows": candidate_counts,
            "feature_count": len(matcher.names),
            "memmapped_feature_bytes": feature_bytes,
            "estimated_additional_peak_bytes": feature_bytes * 5 + 1024**3,
            "available_ram_bytes": psutil.virtual_memory().available,
            "dataset_reduced": False,
        }
        write_json(destination.with_name(destination.stem + "_memory_plan.json"), memory_plan)
        if memory_plan["estimated_additional_peak_bytes"] > memory_plan["available_ram_bytes"]:
            raise MemoryError("C07 candidate features/LightGBM exceed available RAM estimate")

        def collect(path, name):
            rows = ImpressionDataset(path)
            n = candidate_counts[name]
            feature_root = Path(
                config.get("classical", {}).get("feature_output", destination.parent)
            )
            feature_root.mkdir(parents=True, exist_ok=True)
            prefix = feature_root / (destination.stem + "_" + name)
            features = np.lib.format.open_memmap(
                str(prefix) + ".features.npy",
                mode="w+",
                dtype="float32",
                shape=(n, len(matcher.names)),
            )
            labels = np.lib.format.open_memmap(
                str(prefix) + ".labels.npy", mode="w+", dtype="int32", shape=(n,)
            )
            groups = np.zeros(len(rows), dtype=np.int32)
            offset = 0
            for index, row in enumerate(rows):
                values = matcher.features(row["history_ids"], row["candidate_ids"])
                features[offset : offset + len(values)] = values
                labels[offset : offset + len(values)] = row["labels"]
                groups[index] = len(values)
                offset += len(values)
                if (index + 1) % 1000 == 0:
                    print(
                        f"C07 {name} features: {index + 1:,}/{len(rows):,} impressions", flush=True
                    )
            features.flush()
            labels.flush()
            return features, labels, groups

        started = time.perf_counter()
        train, validation = collect(train_path, "train"), collect(val_path, "validation")
        feature_preparation_seconds = time.perf_counter() - started
        ranker = ClassicalLambdaRank(
            random_state=seed, **config.get("classical", {}).get("ranker", {})
        )
        started = time.perf_counter()
        ranker.fit(*train, validation=validation)
        ranker_training_seconds = time.perf_counter() - started

    class Predictor(torch.nn.Module):
        def forward(self, batch, return_features=False):
            rows = batch["rows"]
            scores = np.zeros(
                (len(rows), max(len(r["candidate_ids"]) for r in rows)), dtype=np.float32
            )
            for i, row in enumerate(rows):
                values = (
                    ranker.predict(matcher.features(row["history_ids"], row["candidate_ids"]))
                    if ranker
                    else matcher.score(row["history_ids"], row["candidate_ids"], variant)
                )
                scores[i, : len(values)] = values
            return {"scores": torch.from_numpy(scores), "matching_features": None}

    dataset = ImpressionDataset(
        val_path,
        max_history_length=None
        if variant == "C00"
        else config["model"].get("max_history_length", 50),
        deduplicate_history=variant != "C00",
    )
    dataset.evaluation_scope = f"{val_manifest.get('budget', 'full internal validation')}: fixed impressions/all candidates"
    result = evaluate_model(
        Predictor(),
        dataset,
        lambda rows: {"rows": rows},
        batch_size=32,
        bootstrap=True,
        export_path=destination.with_suffix(".predictions.jsonl"),
        n_catalog=len(matcher.catalog),
        train_click_counts=np.load(splits / "train_click_counts.npy"),
        seed=seed,
    )
    result.update(
        variant=variant,
        split="validation",
        seed=seed,
        training_budget=train_manifest.get("budget", "full"),
        original_official_dev_reference=0.39147,
        reproduced_internal_result_only=True,
        fit_identity=getattr(matcher, "fit_identity", {"train_indices_hash": expected}),
        ranker_training_seconds=ranker_training_seconds,
        candidate_feature_preparation_seconds=feature_preparation_seconds,
        ranker_best_iteration=ranker.model.best_iteration_ if ranker else None,
    )
    write_json(destination, result)
    if ranker:
        with destination.with_suffix(".pkl").open("wb") as stream:
            pickle.dump(ranker, stream)
    return result
