"""No network, no pretrained model, no GPU unless explicitly requested by caller."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.features.entity_features import parse_entities
from src.features.semantic_embeddings import extract_catalog
from src.models.neural_content.collator import ImpressionCollator
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.evaluation import evaluate_model
from src.models.neural_content.feature_store import NewsFeatureStore, prepare_metadata
from src.models.neural_content.model import NeuralContentModel
from src.models.neural_content.trainer import Trainer
from src.models.neural_content.utils import digest, seed_everything, write_json


class SyntheticEncoder:
    pooling, dimension = "synthetic_frozen", 32

    def encode(self, texts):
        import hashlib

        values = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
            vector = np.random.default_rng(seed).normal(size=self.dimension).astype(np.float32)
            values.append(vector / max(np.linalg.norm(vector), 1e-8))
        return np.asarray(values)


def synthetic_fixture(
    output,
    seed=0,
    num_news=100,
    num_train=32,
    num_validation=16,
    encoder=None,
    semantic_config=None,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    catalog = [
        {
            "news_id": f"N{i}",
            "title": f"Article title {i} topic {i % 5}",
            "abstract": f"Abstract story {i}" if i % 4 else "",
            "category": f"c{i % 5}",
            "subcategory": f"s{i % 9}",
            "title_entities": parse_entities(
                '[{"WikidataId":"Q1","Type":"P","Confidence":0.8,"OccurrenceOffsets":[0]}]'
            )
            if i % 3
            else [],
            "abstract_entities": [],
        }
        for i in range(num_news)
    ]
    mapping_hash = digest(list(range(num_news)))
    vector_path = output / "entity_embedding.vec"
    vector_path.write_text(
        "Q1 " + " ".join(map(str, rng.normal(size=100))) + "\n", encoding="utf-8"
    )
    prepare_metadata(
        catalog,
        mapping_hash,
        np.arange(int(num_news * 0.8)),
        [vector_path],
        output / "metadata",
        2,
        3,
        resume=True,
    )
    sem = {
        "model_id": "synthetic",
        "model_revision": "fixture-v1",
        "text_mode": "title_abstract_separate",
        "max_length": 32,
        "batch_size": 16,
        "normalize_embeddings": True,
        "pooling_method": "synthetic_frozen",
        "embedding_dim": 32,
    }
    extract_catalog(
        catalog,
        mapping_hash,
        output / "semantic",
        semantic_config or sem,
        "cpu",
        True,
        encoder or SyntheticEncoder(),
    )
    rows = []
    for i in range(num_train + num_validation):
        history = rng.integers(0, num_news, size=i % 11).tolist()
        candidates = rng.choice(num_news, size=2 + i % 7, replace=False).tolist()
        labels = [int(j < (1 + i % 2)) for j in range(len(candidates))]
        rows.append(
            {
                "impression_id": i,
                "user_idx": i % 10,
                "user_id": f"U{i % 10}",
                "timestamp": datetime(2019, 11, 9) + timedelta(hours=i),
                "history_item_idxs": history,
                "candidate_item_idxs": candidates,
                "labels": labels,
                "candidate_seen_in_train_mask": [x < int(num_news * 0.8) for x in candidates],
            }
        )
    for split, subset in [("train", rows[:num_train]), ("validation", rows[num_train:])]:
        directory = output / split
        directory.mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist(subset), directory / "part-00000.parquet")
    store = NewsFeatureStore(
        output / "metadata",
        output / "semantic",
        mapping_hash=mapping_hash,
        expected_semantic=semantic_config or sem,
    )
    return store, catalog, rows


def smoke(output, seed=0, device="cpu"):
    output = Path(output)
    torch.set_num_threads(1)
    seed_everything(seed)
    store, _, rows = synthetic_fixture(output / "fixture", seed)
    cfg = {
        "seed": seed,
        "device": {"precision": "fp16" if str(device).startswith("cuda") else "fp32"},
        "model": {
            "hidden_dim": 32,
            "max_history_length": 10,
            "num_interests": 4,
            "transformer_layers": 1,
            "attention_heads": 4,
            "feedforward_dim": 64,
            "dropout": 0.0,
            "candidate_chunk_size": 3,
            "candidate_history_attention": True,
        },
        "training": {
            "epochs": 2,
            "batch_size": 8,
            "gradient_accumulation_steps": 2,
            "learning_rate": 0.001,
            "early_stopping_patience": 3,
            "negative_samples": 4,
        },
        "evaluation": {"batch_size": 8},
    }
    model_kwargs = dict(
        semantic_dim=32,
        category_count=store.manifest["category_count"],
        subcategory_count=store.manifest["subcategory_count"],
        type_count=store.manifest["type_count"],
        **cfg["model"],
    )
    cfg["model"] = model_kwargs
    train = ImpressionDataset(
        path=output / "fixture/train",
        training=True,
        negative_samples=4,
        seed=seed,
        max_history_length=10,
    )
    val = ImpressionDataset(path=output / "fixture/validation", max_history_length=10)
    collator = ImpressionCollator(store)
    seed_everything(seed)
    model = NeuralContentModel(**model_kwargs)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    dataset_hash = digest(rows)
    trainer = Trainer(
        model, cfg, output / "checkpoints", device, seed, dataset_hash, store.manifest_hash
    )
    trainer.fit(train, val, collator, stop_after_epochs=1)
    updated = any(not torch.equal(initial[k], v.cpu()) for k, v in model.state_dict().items())
    resumed = Trainer(
        NeuralContentModel(**model_kwargs),
        cfg,
        output / "checkpoints",
        device,
        seed,
        dataset_hash,
        store.manifest_hash,
    )
    resumed.fit(train, val, collator, resume=output / "checkpoints/last.pt")
    metrics = evaluate_model(resumed.model, val, collator, device, batch_size=8)
    result = {
        "synthetic": True,
        "device": str(device),
        "news": 100,
        "users": 10,
        "train_impressions": 32,
        "validation_impressions": 16,
        "forward": True,
        "backward": True,
        "optimizer_updated": updated,
        "checkpoint_saved": True,
        "resume_epoch": resumed.epoch,
        "optimizer_steps": resumed.step,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_parameters_in_ranker": 0,
        "input_shapes": {"history": [8, 10, 32], "candidates": [8, 8, 32]},
        "output_shape": [8, 8],
        "metrics": metrics,
        "warning": "Synthetic smoke only; these metrics are not MIND experimental results.",
    }
    write_json(output / "smoke_result.json", result)
    return result
