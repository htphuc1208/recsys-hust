"""Full-data C00/exp05 reproduction and bounded-memory native LightGBM."""

from __future__ import annotations

import pickle
import time
from array import array
from pathlib import Path

import numpy as np
import torch

from scripts.neural_content.full_training.common import (
    ART,
    COUNTS,
    DRIVE,
    REPORT,
    ROOT,
    SCOPE_ROOT,
    SPLITS,
    copy_verified,
    locked,
    status,
)
from src.features.neural_content_lexical_cache import LexicalFeatureCache
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.evaluation import evaluate_model
from src.models.neural_content.utils import file_hash, read_json, write_json


def preserve_partial_exports(output):
    """Never treat an interrupted prediction stream as a completed evaluation."""
    output = Path(output)
    if output.exists():
        return
    stamp = str(time.time_ns())
    for file in output.parent.glob(output.stem + ".*"):
        file.replace(file.with_name(file.name + ".interrupted-" + stamp))


def evaluate_predictor(predictor, scope, split, name, *, original_history=False):
    if split == "dev":
        locked()
    directory = SCOPE_ROOT / scope
    splits = SPLITS if scope == "internal" else directory / "splits"
    manifest = read_json(splits / (split + "_manifest.json"))
    output = REPORT / "metrics" / f"{name}_{scope}_{split}.json"
    if output.exists():
        result = read_json(output)
        assert result["counts"]["all_labeled"] == COUNTS[split]
        return result
    output.parent.mkdir(parents=True, exist_ok=True)
    preserve_partial_exports(output)
    dataset = ImpressionDataset(
        manifest["path"],
        max_history_length=None if original_history else 50,
        deduplicate_history=not original_history,
        seen_item_indices=np.load(splits / "train_item_indices.npy"),
    )
    assert len(dataset) == COUNTS[split]
    counts = np.load(splits / "train_click_counts.npy")
    result = evaluate_model(
        predictor,
        dataset,
        lambda rows: {"rows": rows},
        batch_size=32,
        bootstrap=False,
        export_path=output.with_suffix(".predictions.json"),
        prediction_format="columnar",
        export_matching_features=False,
        contribution_path=output.with_suffix(".contributions.npz"),
        n_catalog=len(counts),
        train_click_counts=counts,
        progress_every=10000,
        item_categories=np.load(directory / "metadata/category.npy"),
        scope=f"full {scope} {split}; {COUNTS[split]} impressions; all original candidates",
    )
    result.update(model=name, scope_fit=scope, all_candidate_evaluation=True)
    assert result["counts"]["all_labeled"] == COUNTS[split]
    write_json(output, result)
    return result


class ContentPredictor(torch.nn.Module):
    def __init__(self, matcher, original=None):
        super().__init__()
        self.matcher, self.original = matcher, original

    def forward(self, batch, return_features=False):
        rows = batch["rows"]
        scores = np.zeros((len(rows), max(len(row["candidate_ids"]) for row in rows)), np.float32)
        for index, row in enumerate(rows):
            value = (
                self.original.predict(
                    [row.get("user_idx", -1)],
                    row["candidate_ids"],
                    history_item_idxs=row["history_ids"],
                )
                if self.original
                else self.matcher.score(row["history_ids"], row["candidate_ids"], "C00")
            )
            scores[index, : len(value)] = value
        return {"scores": torch.from_numpy(scores)}


def original_exp05(matcher):
    """Call the original repository class, independently rebuilding its features."""
    import pandas as pd

    from src.features.news_content import NewsRecord, build_category_feature, build_text_feature
    from src.models.content_based.recommender import ContentBasedRecommender

    catalog = matcher.catalog
    records = [
        NewsRecord(
            i,
            (r["title"] or "").strip(),
            (r["abstract"] or "").strip(),
            (r["category"] or "").strip(),
            (r["subcategory"] or "").strip(),
            (),
        )
        for i, r in enumerate(catalog)
    ]
    train = [records[i] for i in matcher.train_indices]
    matrices = {"title": build_text_feature(records, train, "title", 20000, 2, 4096)[0]}
    for field in ["category", "subcategory"]:
        matrices[field] = build_category_feature(records, train, field)[0]
    parity = {}
    for name, matrix in matrices.items():
        delta = matrix - matcher.matrices[name]
        maximum = float(np.abs(delta.data).max(initial=0))
        parity[name] = {"shape": list(matrix.shape), "max_abs_difference": maximum}
        assert maximum < 1e-6
    model = ContentBasedRecommender(
        feature_weights={"title": 0.70, "category": 0.15, "subcategory": 0.15},
        cold_user_strategy="zero",
    )
    # Preload original source-generated features; original fit/predict remain unmodified.
    model._features = matrices
    model.num_items = len(catalog)
    users, items = array("q"), array("q")
    rows = ImpressionDataset(ROOT / "data/processed/mind_large/train/impressions")
    assert len(rows) == COUNTS["official_train"]
    for ordinal, row in enumerate(rows.raw_rows()):
        user = int(row["user_idx"])
        for item, label in zip(row["candidate_item_idxs"], row["labels"], strict=True):
            if label:
                users.append(user)
                items.append(int(item))
        if (ordinal + 1) % 200000 == 0:
            status("original_exp05_fit", progress={"processed": ordinal + 1, "total": len(rows)})
    model.fit(
        pd.DataFrame(
            {
                "user_idx": np.frombuffer(users, dtype=np.int64),
                "item_idx": np.frombuffer(items, dtype=np.int64),
            }
        )
    )
    write_json(
        REPORT / "original_feature_parity.json",
        {
            "source": "src/features/news_content.py + src/models/content_based/recommender.py",
            "parity": parity,
            "fit_impressions": len(rows),
            "positive_interactions": len(items),
            "explicit_history": True,
            "popularity_fallback": False,
        },
    )
    return model


def evaluate_c00(scope, split, original=False):
    with (SCOPE_ROOT / scope / "C00.pkl").open("rb") as stream:
        matcher = pickle.load(stream)["matcher"]
    name = "Original-exp05" if original else "C00"
    return evaluate_predictor(
        ContentPredictor(matcher, original_exp05(matcher) if original else None),
        scope,
        split,
        name,
        original_history=True,
    )


class TreePredictor(torch.nn.Module):
    def __init__(self, booster, cache):
        super().__init__()
        self.booster, self.cache = booster, cache

    def forward(self, batch, return_features=False):
        rows = batch["rows"]
        sizes = [len(row["candidate_ids"]) for row in rows]
        # One native prediction per batch, avoiding LightGBM thread setup per impression.
        values = np.concatenate(
            [
                self.cache.impression(row["impression_id"], row["candidate_positions"])
                for row in rows
            ]
        )
        prediction = self.booster.predict(values, num_threads=2)
        output = np.zeros((len(rows), max(sizes)), np.float32)
        cursor = 0
        for index, size in enumerate(sizes):
            output[index, :size] = prediction[cursor : cursor + size]
            cursor += size
        return {"scores": torch.from_numpy(output)}


def train_c07(scope):
    import lightgbm as lgb
    import psutil

    directory = ART / "classical" / scope
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "C07.txt"
    persisted = DRIVE / "classical" / scope
    if not model_path.exists() and (persisted / "C07.txt").exists():
        copy_verified(persisted / "C07.txt", model_path)
        copy_verified(persisted / "C07_training.json", directory / "C07_training.json")
    if model_path.exists():
        return read_json(directory / "C07_training.json")
    if scope == "official":
        rounds = int(locked()["C07"]["num_boost_round"])
    else:
        rounds = 1000
    train = LexicalFeatureCache(SCOPE_ROOT / scope / "cache/train")
    labels, groups = train.labels_and_groups()
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10],
        "label_gain": [0, 1],
        "learning_rate": 0.05,
        "num_leaves": 63,
        "verbosity": -1,
        "num_threads": 2,
        "seed": 0,
        "deterministic": True,
        "force_col_wise": True,
        "feature_pre_filter": False,
    }
    write_json(
        REPORT / f"C07_memory_plan_{scope}.json",
        {
            "candidate_rows": train.row_count,
            "impressions": train.impression_count,
            "raw_feature_bytes": train.row_count * train.feature_count * 4,
            "available_ram_bytes": psutil.virtual_memory().available,
            "input": "native LightGBM Sequence: bounded 16384-row batches, binned native dataset; no dense full feature copy",
            "training_reduced": False,
            "feature_count": train.feature_count,
        },
    )
    started = time.time()
    status(
        f"C07/{scope}/construct_binned_dataset",
        progress={"candidate_rows": train.row_count, "impressions": train.impression_count},
    )
    data = lgb.Dataset(
        train.lightgbm_sequence(),
        label=labels,
        group=groups,
        feature_name=train.manifest["feature_names"],
        params=params,
        free_raw_data=True,
    )
    valid_sets, callbacks = [], [lgb.log_evaluation(10)]
    if scope == "internal":
        validation = LexicalFeatureCache(SCOPE_ROOT / scope / "cache/validation")
        vl, vg = validation.labels_and_groups()
        valid_sets = [
            lgb.Dataset(
                validation.lightgbm_sequence(),
                label=vl,
                group=vg,
                reference=data,
                params=params,
                free_raw_data=True,
            )
        ]
        callbacks.append(lgb.early_stopping(50, verbose=True))
    checkpoint = directory / "C07.partial.txt"
    # CPU LightGBM continuation preserves trees; it is reported separately from exact neural resume.
    if not checkpoint.exists() and (persisted / checkpoint.name).exists():
        copy_verified(persisted / checkpoint.name, checkpoint)
    init = lgb.Booster(model_file=str(checkpoint)) if checkpoint.exists() else None
    completed_rounds = init.current_iteration() if init else 0

    def persist(env):
        if (env.iteration + 1) % 25 == 0:
            temporary = checkpoint.with_suffix(".tmp")
            env.model.save_model(str(temporary), num_iteration=-1)
            temporary.replace(checkpoint)
            copy_verified(checkpoint, persisted / checkpoint.name)
            status(
                f"C07/{scope}/fit",
                progress={
                    "boosting_iteration": env.iteration + 1,
                    "maximum": rounds,
                    "elapsed_seconds": time.time() - started,
                },
            )

    persist.order = 20
    callbacks.append(persist)
    if completed_rounds >= rounds:
        booster = init
    else:
        booster = lgb.train(
            params,
            data,
            num_boost_round=rounds - completed_rounds,
            valid_sets=valid_sets,
            init_model=init,
            callbacks=callbacks,
            keep_training_booster=True,
        )
    temporary = model_path.with_suffix(".tmp")
    booster.save_model(str(temporary), num_iteration=booster.best_iteration or rounds)
    temporary.replace(model_path)
    result = {
        "scope": scope,
        "train_impressions": train.impression_count,
        "candidate_rows": train.row_count,
        "training_seconds": time.time() - started,
        "best_iteration": booster.best_iteration or booster.current_iteration(),
        "training_resumed_from_iteration": completed_rounds,
        "resume_semantics": "native tree continuation; early-stop patience restarts after process interruption",
        "parameters": params,
        "model_sha256": file_hash(model_path),
        "dataset_reduced": False,
    }
    write_json(directory / "C07_training.json", result)
    copy_verified(directory / "C07_training.json", persisted / "C07_training.json")
    copy_verified(model_path, persisted / "C07.txt")
    copy_verified(directory / "C07_training.json", REPORT / f"C07_training_{scope}.json")
    return result


def evaluate_c07(scope, split):
    import lightgbm as lgb

    path = ART / "classical" / scope / "C07.txt"
    if not path.exists():
        copy_verified(DRIVE / "classical" / scope / "C07.txt", path)

    booster = lgb.Booster(model_file=str(ART / "classical" / scope / "C07.txt"))
    cache = LexicalFeatureCache(SCOPE_ROOT / scope / "cache" / split)
    return evaluate_predictor(TreePredictor(booster, cache), scope, split, "C07")
