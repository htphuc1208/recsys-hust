from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.neural_content.collator import ImpressionCollator
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.model import NeuralContentModel
from src.models.neural_content.smoke import synthetic_fixture
from src.models.neural_content.trainer import Trainer
from src.models.neural_content.utils import seed_everything


def test_checkpoint_resume_exact_epoch_boundary(tmp_path):
    torch.set_num_threads(1)
    store, _, rows = synthetic_fixture(tmp_path / "fixture")
    kwargs = {
        "semantic_dim": 32,
        "hidden_dim": 16,
        "category_count": store.manifest["category_count"],
        "subcategory_count": store.manifest["subcategory_count"],
        "type_count": store.manifest["type_count"],
        "attention_heads": 4,
        "feedforward_dim": 32,
        "transformer_layers": 1,
        "dropout": 0.1,
        "num_interests": 2,
    }
    config = {
        "model": kwargs,
        "training": {
            "epochs": 2,
            "batch_size": 8,
            "gradient_accumulation_steps": 3,
            "learning_rate": 0.001,
            "early_stopping_patience": 3,
        },
        "device": {"precision": "fp32"},
    }
    train = ImpressionDataset(rows=rows[:32], training=True, negative_samples=4, seed=0)
    validation = ImpressionDataset(rows=rows[32:])
    collator = ImpressionCollator(store)
    seed_everything(0)
    initial = NeuralContentModel(**kwargs).state_dict()

    def trainer(path):
        model = NeuralContentModel(**kwargs)
        model.load_state_dict(initial)
        return Trainer(model, config, path, "cpu", 0, "datahash", store.manifest_hash)

    continuous = trainer(tmp_path / "continuous")
    continuous.fit(train, validation, collator)
    interrupted = trainer(tmp_path / "resumed")
    interrupted.fit(train, validation, collator, stop_after_epochs=1)
    resumed = trainer(tmp_path / "resumed")
    resumed.fit(train, validation, collator, resume=tmp_path / "resumed/last.pt")
    assert resumed.step == continuous.step and resumed.epoch == 2
    for key, value in continuous.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[key], atol=0, rtol=0)
    assert continuous.scheduler.state_dict() == resumed.scheduler.state_dict()
    a, b = continuous.optimizer.state_dict(), resumed.optimizer.state_dict()
    for key in a["state"]:
        for name, value in a["state"][key].items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, b["state"][key][name], atol=0, rtol=0)
    incompatible = trainer(tmp_path / "bad")
    incompatible.feature_hash = "changed"
    with pytest.raises(ValueError, match="manifest"):
        incompatible.resume(tmp_path / "resumed/last.pt")


def test_temporal_split_and_data_leakage(tmp_path):
    from datetime import datetime

    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.features.neural_content_splits import prepare_splits

    root = tmp_path / "processed"
    for split in ["train", "dev"]:
        (root / split / "impressions").mkdir(parents=True)
    (root / "mappings/items").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([{"news_id": f"N{i}", "item_idx": i} for i in range(3)]),
        root / "mappings/items/part.parquet",
    )
    rows = [
        {
            "impression_id": i,
            "user_idx": 0,
            "timestamp": datetime(2019, 11, 9 + i),
            "history_item_idxs": [0],
            "candidate_item_idxs": [1, 2],
            "labels": [1, 0],
        }
        for i in range(6)
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "train/impressions/part.parquet")
    pq.write_table(
        pa.Table.from_pylist([dict(rows[-1], impression_id=99)]),
        root / "dev/impressions/part.parquet",
    )
    result = prepare_splits(root, tmp_path / "splits")
    assert result["disjoint"] and result["chronological"]
    assert len(list((tmp_path / "splits/train").glob("*.parquet"))) == 1
    assert np.load(tmp_path / "splits/train_click_counts.npy").tolist() == [0, 5, 0]
    assert prepare_splits(root, tmp_path / "splits", resume=True) == result


def test_existing_evaluator_and_adapter_serialization(tmp_path):
    from src.evaluate import evaluate_impressions
    from src.models.base import BaseRecommender
    from src.models.neural_content.recommender import NeuralContentRecommender

    store, _, rows = synthetic_fixture(tmp_path / "fixture")
    model = NeuralContentModel(
        semantic_dim=32,
        hidden_dim=16,
        category_count=store.manifest["category_count"],
        subcategory_count=store.manifest["subcategory_count"],
        type_count=store.manifest["type_count"],
        attention_heads=4,
        feedforward_dim=32,
        transformer_layers=1,
        dropout=0.0,
    )
    adapter = NeuralContentRecommender(model, store)
    result = evaluate_impressions(adapter, tmp_path / "fixture/validation", sample_size=8)
    assert result
    before = adapter.predict([0], [0, 1, -1], history_item_idxs=[3, 2])
    adapter.save(tmp_path / "inference.pkl")
    restored = BaseRecommender.load(tmp_path / "inference.pkl")
    np.testing.assert_allclose(
        before, restored.predict([0], [0, 1, -1], history_item_idxs=[3, 2]), rtol=1e-6
    )
    assert (tmp_path / "inference.pkl").stat().st_size < 2_000_000


def test_cli_train_evaluate_export(tmp_path):
    import yaml

    from src.models.neural_content.cli import main
    from src.models.neural_content.utils import write_json

    store, _, _ = synthetic_fixture(tmp_path / "fixture")
    splits = tmp_path / "splits"
    for split in ["train", "validation"]:
        write_json(
            splits / f"{split}_manifest.json",
            {"path": str(tmp_path / "fixture" / split), "rows": 32 if split == "train" else 16},
        )
    np.save(splits / "train_click_counts.npy", np.zeros(100, dtype=np.int64))
    config = {
        "experiment_name": "cli_test",
        "device": {"precision": "fp32"},
        "paths": {
            "metadata": str(tmp_path / "fixture/metadata"),
            "semantic": str(tmp_path / "fixture/semantic"),
            "splits": str(splits),
            "output": str(tmp_path / "out"),
            "lexical": str(tmp_path / "not_used.pkl"),
        },
        "semantic_encoder": {
            "text_mode": "title_abstract_separate",
            "model_id": "synthetic",
            "model_revision": "fixture-v1",
            "embedding_dim": 32,
            "pooling_method": "synthetic_frozen",
            "max_length": 32,
            "normalize_embeddings": True,
        },
        "model": {
            "hidden_dim": 16,
            "max_history_length": 10,
            "num_interests": 2,
            "transformer_layers": 1,
            "attention_heads": 4,
            "feedforward_dim": 32,
            "dropout": 0.0,
        },
        "training": {
            "epochs": 1,
            "batch_size": 8,
            "gradient_accumulation_steps": 2,
            "negative_samples": 4,
        },
        "evaluation": {"batch_size": 8, "use_all_candidates": True},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    main(["train", "--config", str(path), "--device", "cpu", "--seed", "0"])
    main(["train", "--config", str(path), "--device", "cpu", "--seed", "0", "--resume"])
    result = main(
        [
            "evaluate",
            "--config",
            str(path),
            "--device",
            "cpu",
            "--output",
            str(tmp_path / "metrics.json"),
        ]
    )
    assert "project_existing_evaluator" in result and result["counts"]["all_labeled"] == 16
    import json

    exported = json.loads((tmp_path / "metrics.predictions.jsonl").read_text().splitlines()[0])
    assert len(exported["matching_features"]) == len(exported["candidate_ids"])
    main(["export", "--config", str(path), "--device", "cpu"])
    assert (tmp_path / "out/inference.pkl").is_file()
    # Fixed-epoch final refit must not invent validation scores or select on Dev.
    import shutil

    from src.models.neural_content.checkpoint import load_checkpoint
    from src.models.neural_content.utils import read_json

    official = tmp_path / "official/train/impressions"
    official.mkdir(parents=True)
    for index, split in enumerate(["train", "validation"]):
        shutil.copyfile(
            tmp_path / f"fixture/{split}/part-00000.parquet", official / f"part-{index}.parquet"
        )
    config["paths"]["processed"] = str(tmp_path / "official")
    config["paths"]["output"] = str(tmp_path / "refit")
    config["evaluation"]["configuration_locked"] = True
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    main(["refit", "--config", str(path), "--device", "cpu"])
    state = load_checkpoint(tmp_path / "refit/last.pt")
    assert state["best_validation_metric"] is None
    assert (
        read_json(tmp_path / "refit/training_summary.json")["history"][0]["validation_ndcg_at_10"]
        is None
    )
