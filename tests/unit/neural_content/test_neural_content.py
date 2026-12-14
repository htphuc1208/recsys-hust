from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from src.features.entity_features import parse_entities
from src.features.lexical_matching import LexicalMatcher, recency_weights
from src.features.semantic_embeddings import SemanticCache
from src.models.neural_content.collator import ImpressionCollator
from src.models.neural_content.dataset import DynamicBatchSampler, ImpressionDataset
from src.models.neural_content.evaluation import official_metrics
from src.models.neural_content.fusion import AdaptiveFusion
from src.models.neural_content.losses import lambdarank_loss, listwise_loss
from src.models.neural_content.model import NeuralContentModel
from src.models.neural_content.smoke import synthetic_fixture
from src.models.neural_content.user_encoder import UserEncoder, recency_positions
from src.models.neural_content.utils import ordered_history, seed_everything


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    torch.set_num_threads(1)
    path = tmp_path_factory.mktemp("ncb")
    store, catalog, rows = synthetic_fixture(path)
    return path, store, catalog, rows


@pytest.fixture
def model_batch(fixture):
    _, store, _, rows = fixture
    seed_everything(0)
    model = NeuralContentModel(
        semantic_dim=32,
        category_count=store.manifest["category_count"],
        subcategory_count=store.manifest["subcategory_count"],
        type_count=store.manifest["type_count"],
        hidden_dim=32,
        dropout=0.0,
        transformer_layers=1,
        attention_heads=4,
        feedforward_dim=64,
        num_interests=4,
        candidate_history_attention=True,
        candidate_chunk_size=100,
        max_history_length=10,
    )
    data = list(ImpressionDataset(rows=rows[:8], max_history_length=10))
    return model.eval(), ImpressionCollator(store)(data)


def test_mind_schema(fixture):
    _, _, _, rows = fixture
    with pytest.raises(ValueError, match="alignment"):
        list(ImpressionDataset(rows=[dict(rows[0], labels=[])]))
    with pytest.raises(ValueError, match="all candidates"):
        ImpressionDataset(rows=rows, negative_samples=4)


def test_entity_parser():
    with pytest.raises(ValueError):
        parse_entities("{}")
    assert parse_entities("broken", strict=False) == []
    assert parse_entities('[{"WikidataId":"Q1"}]')[0]["confidence_mask"] is False
    assert parse_entities('[{"Label":"missing id"}]') == []


def test_feature_alignment(fixture):
    _, store, _, _ = fixture
    result = store.gather(np.array([[3, 0, -1, 999999]]))
    assert result["valid"].tolist() == [[True, True, False, False]]
    assert torch.equal(result["title"][0, 0], store.gather([3])["title"][0])
    assert result["title"][0, 2:].count_nonzero() == 0


def test_semantic_feature_store(fixture):
    path, _, _, _ = fixture
    cache = SemanticCache(path / "semantic/title")
    assert cache.embeddings.dtype == np.float16
    assert cache.verify(checksums=True)
    with pytest.raises(ValueError, match="identity"):
        SemanticCache(path / "semantic/title", {"wrong": True})


def test_history_order():
    assert ordered_history([3, 1, 3, 2, 1]) == [3, 2, 1]
    assert ordered_history([3, 1, 3, 2, 1], 2) == [2, 1]
    assert recency_weights(3, "exponential")[2] > recency_weights(3, "exponential")[0]


def test_recency_encoding():
    assert recency_positions(torch.tensor([[True, False, True, True, False]])).tolist() == [
        [2, 0, 1, 0, 0]
    ]


@pytest.mark.parametrize(
    "mode", ["weighted_sum", "concatenation", "gated_fusion", "attention_fusion"]
)
def test_adaptive_fusion(mode):
    fusion = AdaptiveFusion(8, 3, mode)
    output, weights = fusion(
        torch.randn(2, 3, 8), torch.tensor([[True, False, True], [False, False, False]])
    )
    assert torch.isfinite(output).all()
    assert output[1].count_nonzero() == 0
    assert weights[0, 1] == 0


@pytest.mark.parametrize(
    "mode",
    [
        "mean_pooling",
        "recency_weighted_pooling",
        "additive_attention",
        "self_attention",
        "multi_interest_attention",
    ],
)
def test_user_encoder(mode):
    model = UserEncoder(
        hidden_dim=16,
        max_history_length=10,
        num_interests=8,
        transformer_layers=1,
        attention_heads=4,
        feedforward_dim=32,
        dropout=0.0,
        user_encoder=mode,
    ).eval()
    x = torch.randn(2, 3, 16)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    output, _, diversity = model(x, mask)
    padded, _, _ = model(
        torch.cat([x, torch.randn(2, 4, 16)], 1),
        torch.cat([mask, torch.zeros(2, 4, dtype=torch.bool)], 1),
    )
    torch.testing.assert_close(output, padded, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(output).all() and torch.isfinite(diversity)


def test_candidate_permutation(model_batch):
    model, batch = model_batch
    expected = model(batch)["scores"]
    permutation = torch.randperm(expected.shape[1])
    copied = deepcopy(batch)

    def permute(value):
        if isinstance(value, torch.Tensor):
            return value[:, permutation]
        return {k: permute(v) for k, v in value.items()}

    copied["candidates"] = permute(copied["candidates"])
    for key in ["candidate_mask", "labels", "positive_mask", "lexical"]:
        copied[key] = copied[key][:, permutation]
    actual = model(copied)["scores"]
    torch.testing.assert_close(actual, expected[:, permutation], atol=1e-6, rtol=1e-5)


def test_candidate_chunking(model_batch):
    model, batch = model_batch
    expected = model(batch)["scores"]
    model.chunk_size = 2
    actual = model(batch)["scores"]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_entity_masks(model_batch):
    model, batch = model_batch
    for inputs in ["history", "candidates"]:
        for field in ["title_entities", "abstract_entities"]:
            batch[inputs][field]["mask"].zero_()
            batch[inputs][field]["vector_mask"].zero_()
    scores = model(batch)["scores"]
    assert torch.isfinite(scores).all()


def test_news_encoder_unknown_category(model_batch):
    model, batch = model_batch
    batch["candidates"]["category"][:] = 999999
    assert torch.isfinite(model(batch)["scores"]).all()


def test_empty_history_and_unknown_news(model_batch):
    model, batch = model_batch
    batch["history_mask"].zero_()
    batch["candidates"]["valid"][0] = False
    output = model(batch)
    assert torch.isfinite(output["scores"]).all()
    assert output["scores"][0].count_nonzero() == 0
    assert output["diversity_loss"] == 0


@pytest.mark.parametrize("loss", [listwise_loss, lambdarank_loss])
def test_loss_masks_permutation_and_monotonicity(loss):
    score = torch.tensor([[0.0, 1.0, -1.0, 4.0]], requires_grad=True)
    labels = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    mask = torch.tensor([[True, True, True, False]])
    base = loss(score, labels, mask)
    permutation = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(
        base, loss(score[:, permutation], labels[:, permutation], mask[:, permutation])
    )
    torch.testing.assert_close(base, loss(score[:, :3], labels[:, :3], mask[:, :3]))
    good = score.detach().clone()
    good[:, [0, 2]] += 2
    assert loss(good, labels, mask) < base
    base.backward()
    assert torch.isfinite(score.grad).all()


@pytest.mark.parametrize("label", [0.0, 1.0])
@pytest.mark.parametrize("loss", [listwise_loss, lambdarank_loss])
def test_loss_degenerate(label, loss):
    score = torch.randn(2, 4, requires_grad=True)
    labels = torch.full((2, 4), label)
    for mask in [torch.ones(2, 4, dtype=torch.bool), torch.zeros(2, 4, dtype=torch.bool)]:
        result = loss(score, labels, mask)
        assert torch.isfinite(result)
        result.backward()


def test_lambdarank_cutoff():
    labels = torch.zeros(1, 12)
    labels[0, 0] = 1
    scores = torch.arange(12, dtype=torch.float32)[None, :]
    assert lambdarank_loss(scores, labels, torch.ones_like(labels, dtype=torch.bool), k=1) > 0
    assert lambdarank_loss(scores, labels, torch.ones_like(labels, dtype=torch.bool), k=0) == 0


def test_metric_compatibility():
    from src.evaluation.ranking_metrics import ndcg_at_k

    expected = (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    result = official_metrics([1, 0, 1], [3, 2, 1])
    assert result["NDCG@10"] == pytest.approx(expected)
    assert result["MRR"] == pytest.approx((1 + 1 / 3) / 2)
    assert ndcg_at_k([0, 1, 2], {0, 2}, 10) == pytest.approx(expected)


def test_negative_sampling_and_dynamic_batch(fixture):
    _, _, _, rows = fixture
    dataset = ImpressionDataset(rows=rows, training=True, negative_samples=4, seed=9)
    first = list(dataset)
    assert [r["candidate_ids"] for r in first] == [r["candidate_ids"] for r in dataset]
    original = {r["impression_id"]: r for r in rows}
    for row in first:
        raw = original[row["impression_id"]]
        assert sum(row["labels"]) == sum(raw["labels"])
        assert all(c in raw["candidate_item_idxs"] for c in row["candidate_ids"])
    assert sum(len(b) for b in DynamicBatchSampler(dataset, 4)) == len(rows)


def test_lexical_train_scope(fixture):
    _, _, catalog, _ = fixture
    catalog = deepcopy(catalog)
    catalog[99]["title"] = "heldoutuniqueterm"
    matcher = LexicalMatcher(catalog, range(80), max_features=1000)
    assert matcher.tfidf["title"][99].nnz == 0
    features = matcher.features([0, 1, 2], [1, 2, -1])
    assert features.shape == (3, len(matcher.names)) and np.isfinite(features).all()
    assert np.all(features[-1, :-1] == 0)


def test_ranking_head_backward_and_no_id_embeddings(model_batch):
    model, batch = model_batch
    output = model(batch)
    listwise_loss(output["scores"], batch["labels"], batch["candidate_mask"]).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(
        "user_embedding" not in name and "item_embedding" not in name
        for name, _ in model.named_parameters()
    )
    assert not batch["candidates"]["title"].requires_grad


def test_classical_ranker_groups():
    from src.models.neural_content.classical_ranker import ClassicalLambdaRank

    with pytest.raises(ValueError, match="groups"):
        ClassicalLambdaRank.validate(np.ones((3, 2)), [1, 0, 0], [2])


def test_full_model_padding_invariance(fixture, model_batch):
    _, store, _, rows = fixture
    model, batch = model_batch
    scores = model(batch)["scores"]
    collator = ImpressionCollator(store)
    for i in [0, 3, 6]:
        row = list(ImpressionDataset(rows=[rows[i]], max_history_length=10))[0]
        alone = model(collator([row]))["scores"][0]
        torch.testing.assert_close(
            alone, scores[i, : len(row["candidate_ids"])], atol=1e-6, rtol=1e-5
        )


def test_semantic_cache_resume_and_corruption(tmp_path):
    from src.models.neural_content.smoke import SyntheticEncoder
    from src.models.neural_content.utils import digest

    meta = {
        "catalog_size": 3,
        "embedding_dim": 32,
        "model_id": "synthetic",
        "model_revision": "v1",
        "item_mapping_hash": "original",
        "text_hash": digest(["a", "b", ""]),
    }
    cache = SemanticCache(tmp_path, meta)

    class Interrupting(SyntheticEncoder):
        calls = 0

        def encode(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated runtime interruption")
            return super().encode(texts)

    with pytest.raises(RuntimeError, match="interruption"):
        cache.extract(["a", "b", ""], Interrupting(), batch_size=1)
    assert cache.completed.tolist() == [True, False, False]

    class Counting(SyntheticEncoder):
        seen = []

        def encode(self, texts):
            self.seen.extend(texts)
            return super().encode(texts)

    encoder = Counting()
    SemanticCache(tmp_path, meta).extract(["a", "b", ""], encoder, batch_size=1, resume=True)
    assert encoder.seen == ["b"]
    assert cache.mask.tolist() == [True, True, False]
    cache.embeddings[0, 0] = np.nan
    cache.embeddings.flush()
    with pytest.raises(ValueError, match="Nonfinite"):
        cache.verify()


def test_model_registry():
    from src.models.neural_content.recommender import NeuralContentRecommender
    from src.models.registry import get_model

    assert isinstance(get_model("ncb_v2"), NeuralContentRecommender)
    assert isinstance(get_model("neural_content"), NeuralContentRecommender)
    for name in [
        "random",
        "popularity",
        "itemknn",
        "mf",
        "bpr",
        "content_based",
        "sasrec",
        "hybrid",
    ]:
        assert get_model(name) is not None


def test_lightgbm_tiny():
    pytest.importorskip("lightgbm")
    from src.models.neural_content.classical_ranker import ClassicalLambdaRank

    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 4))
    labels = np.tile([1, 0, 0, 0], 8)
    ranker = ClassicalLambdaRank(n_estimators=4, num_leaves=3, min_child_samples=1)
    ranker.fit(x, labels, [4] * 8, validation=(x, labels, [4] * 8), early_stopping_rounds=2)
    assert np.isfinite(ranker.predict(x)).all()
