from __future__ import annotations

import os
from copy import deepcopy

import numpy as np
import pytest
import torch

from src.features.semantic_embeddings import SemanticCache
from src.models.neural_content.user_encoder import UserEncoder
from src.models.neural_content.utils import configure_device_protocol, file_hash, read_json


def test_extraction_boundary_checksums_and_resume(tmp_path):
    class Encoder:
        def encode(self, texts):
            return np.array([[float(t), 1.0] for t in texts], dtype=np.float32)

    metadata = {"catalog_size": 6, "embedding_dim": 2}
    cache = SemanticCache(tmp_path / "cache", metadata)
    events = []

    def boundary(current):
        manifest = read_json(current.path / "manifest.json")
        for name, expected in manifest["checksums"].items():
            assert file_hash(current.path / name) == expected
        events.append(manifest["completed_count"])

    first = cache.extract(
        [str(i) for i in range(6)],
        Encoder(),
        2,
        True,
        [0, 2],
        boundary_callback=boundary,
        sync_every_batches=1,
    )
    original = cache.embeddings[[0, 2]].copy()
    assert first["newly_completed_items"] == 2
    second = cache.extract(
        [str(i) for i in range(6)],
        Encoder(),
        2,
        True,
        boundary_callback=boundary,
        sync_every_batches=1,
    )
    assert second["previously_completed_items"] == 2
    assert second["newly_completed_items"] == 4 and second["complete"]
    assert np.array_equal(cache.embeddings[[0, 2]], original)
    assert events == [2, 2, 4, 6, 6]


def test_deterministic_protocol_opt_in(monkeypatch):
    previous = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "before-test")
    try:
        configure_device_protocol({"device": {"deterministic": True}})
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cuda.matmul.allow_tf32
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    finally:
        torch.use_deterministic_algorithms(previous[0])
        torch.backends.cuda.matmul.allow_tf32 = previous[1]
        torch.backends.cudnn.allow_tf32 = previous[2]
        torch.backends.cudnn.deterministic = previous[3]
        torch.backends.cudnn.benchmark = previous[4]


def test_deterministic_protocol_rejects_late_setup(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="before CUDA"):
        configure_device_protocol({"device": {"deterministic": True}})


def test_unbounded_mean_history_uses_all_values():
    encoder = UserEncoder(
        hidden_dim=8,
        max_history_length=None,
        user_encoder="mean_pooling",
        recency="none",
        transformer_layers=0,
        dropout=0,
    )
    values = torch.randn(2, 80, 8)
    mask = torch.ones(2, 80, dtype=torch.bool)
    interests, _, _ = encoder(values, mask)
    torch.testing.assert_close(interests[:, 0], values.mean(1))
    with pytest.raises(ValueError, match="Unbounded history"):
        UserEncoder(max_history_length=None)


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    from src.models.neural_content.smoke import synthetic_fixture

    torch.set_num_threads(1)
    return synthetic_fixture(tmp_path_factory.mktemp("stage2"))


@pytest.mark.parametrize("ranking", ["cosine_similarity", "dot_product"])
@pytest.mark.parametrize("groups", [["title"], ["title", "abstract"]])
def test_score_only_fast_path_preserves_scores_gradients_and_rng(fixture, ranking, groups):
    from src.models.neural_content.collator import ImpressionCollator
    from src.models.neural_content.dataset import ImpressionDataset
    from src.models.neural_content.model import NeuralContentModel

    store, _, rows = fixture
    model = NeuralContentModel(
        semantic_dim=32,
        category_count=store.manifest["category_count"],
        subcategory_count=store.manifest["subcategory_count"],
        type_count=store.manifest["type_count"],
        hidden_dim=16,
        groups=groups,
        user_encoder="mean_pooling",
        transformer_layers=0,
        recency="none",
        ranking=ranking,
        dropout=0.2,
    )
    optimized = deepcopy(model)
    batch = ImpressionCollator(store)(list(ImpressionDataset(rows=rows[:8])))
    torch.manual_seed(17)
    reference = model(batch, return_features=True)["scores"]
    reference.sum().backward()
    reference_rng = torch.get_rng_state()
    torch.manual_seed(17)
    actual = optimized(batch)["scores"]
    actual.sum().backward()
    assert torch.equal(reference, actual)
    assert torch.equal(reference_rng, torch.get_rng_state())
    for a, b in zip(model.parameters(), optimized.parameters(), strict=True):
        assert (a.grad is None) == (b.grad is None)
        if a.grad is not None:
            assert torch.equal(a.grad, b.grad)


def test_epoch_curve_keeps_project_mrr_separate_from_official(fixture, tmp_path, monkeypatch):
    from src.models.neural_content.collator import ImpressionCollator
    from src.models.neural_content.dataset import ImpressionDataset
    from src.models.neural_content.model import NeuralContentModel
    from src.models.neural_content.trainer import Trainer

    store, _, rows = fixture
    model = NeuralContentModel(
        semantic_dim=32,
        category_count=store.manifest["category_count"],
        subcategory_count=store.manifest["subcategory_count"],
        type_count=store.manifest["type_count"],
        hidden_dim=16,
        transformer_layers=0,
        user_encoder="mean_pooling",
    )
    metrics = {
        "project_metrics": {
            "NDCG@10": 0.4,
            "NDCG@5": 0.3,
            "NDCG@20": 0.5,
            "Recall@10": 0.6,
            "MRR@10": 0.2,
        },
        "official_mind": {"MRR": 0.1, "AUC": 0.7},
    }
    calls = []

    def evaluate(*args, **kwargs):
        calls.append(kwargs)
        return metrics

    monkeypatch.setattr("src.models.neural_content.trainer.evaluate_model", evaluate)
    config = {"model": model.architecture, "training": {"epochs": 1, "batch_size": 8}}
    trainer = Trainer(model, config, tmp_path)
    trainer.fit(
        ImpressionDataset(rows=rows[:8], training=True),
        ImpressionDataset(rows=rows[8:10]),
        ImpressionCollator(store),
    )
    record = trainer.history[0]
    assert record["validation_mrr_at_10"] == 0.2
    assert record["validation_mrr"] == 0.1
    assert record["validation_ndcg_at_20"] == 0.5
    assert record["validation_recall_at_10"] == 0.6
    assert record["validation_seconds"] >= 0 and record["training_seconds"] > 0
    assert read_json(tmp_path / "epoch_001_validation.json") == metrics
    assert calls[0]["precision"] == "fp32"
