from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from src.models.neural_content.collator import ImpressionCollator, move_batch
from src.models.neural_content.dataset import DynamicBatchSampler, ImpressionDataset
from src.models.neural_content.feature_store import NewsFeatureStore
from src.models.neural_content.model import NeuralContentModel
from src.models.neural_content.numerics import (
    fp32_matmul,
    masked_similarity_summary,
    safe_normalize,
)
from src.models.neural_content.smoke import synthetic_fixture
from src.models.neural_content.trainer import Trainer, clip_gradients
from src.models.neural_content.utils import digest, read_json, seed_everything, write_json


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    torch.set_num_threads(1)
    path = tmp_path_factory.mktemp("pre_gpu")
    store, catalog, rows = synthetic_fixture(path)
    return path, store, catalog, rows


def small_model(store, **overrides):
    kwargs = {
        "semantic_dim": 32,
        "hidden_dim": 16,
        "category_count": store.manifest["category_count"],
        "subcategory_count": store.manifest["subcategory_count"],
        "type_count": store.manifest["type_count"],
        "attention_heads": 4,
        "feedforward_dim": 32,
        "transformer_layers": 1,
        "dropout": 0.0,
        "max_history_length": 10,
    }
    kwargs.update(overrides)
    return NeuralContentModel(**kwargs)


def test_fp16_masking_reproducer():
    values = torch.zeros(2, 3, 4, dtype=torch.float16)
    valid = torch.tensor([[True, False, True, False], [False] * 4])
    with pytest.raises(RuntimeError, match="overflow"):
        values.masked_fill(~valid[:, None, :], -1e9)
    mean, maximum = masked_similarity_summary(values, valid)
    assert mean.dtype == torch.float32 and maximum.dtype == torch.float32
    assert torch.isfinite(maximum).all() and maximum[1].count_nonzero() == 0


def test_fp16_autocast_sensitive_matmul():
    with torch.autocast("cpu", dtype=torch.float16):
        x = torch.randn(2, 3, 8)
        assert (x @ x.transpose(-1, -2)).dtype == torch.float16
        result = fp32_matmul(x, x.transpose(-1, -2))
        assert result.dtype == torch.float32
        assert torch.isfinite(safe_normalize(torch.zeros(2, 8, dtype=torch.float16))).all()


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("ranking", ["cosine_similarity", "learned_mlp"])
def test_fp16_cpu_model_backward(data, empty, ranking):
    _, store, _, rows = data
    model = small_model(store, ranking=ranking)
    batch = ImpressionCollator(store)(list(ImpressionDataset(rows=rows[:4], max_history_length=10)))
    if empty:
        batch["history_mask"].zero_()
        for group in ["history", "candidates"]:
            for field in ["title_entities", "abstract_entities"]:
                batch[group][field]["mask"].zero_()
    with torch.autocast("cpu", dtype=torch.float16):
        output = model(batch)
    from src.models.neural_content.losses import combined_loss

    loss, _ = combined_loss(output, batch, lambda_rank=0.1)
    loss.backward()
    assert torch.isfinite(output["scores"]).all() and torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.user.prior.norm().item() == pytest.approx(1.0)


def test_gradient_clipping_keeps_amp_skip_possible():
    parameter = torch.nn.Parameter(torch.ones(2))
    parameter.grad = torch.tensor([float("inf"), 1.0])
    finite, _ = clip_gradients([parameter], 1.0, amp=True)
    assert not finite and torch.isinf(parameter.grad[0])
    with pytest.raises(FloatingPointError):
        clip_gradients([parameter], 1.0, amp=False)
    parameter.grad = torch.full((2,), 1e30)
    finite, _ = clip_gradients([parameter], 1.0, amp=False)
    assert finite and torch.isfinite(parameter.grad).all() and parameter.grad.norm() <= 1.00001


def test_cpu_gradscaler_skipped_updates_are_counted(tmp_path, data):
    _, store, _, rows = data
    model = small_model(store)
    config = {
        "training": {"epochs": 1, "batch_size": 4, "gradient_accumulation_steps": 1},
        "device": {"precision": "fp32"},
    }
    trainer = Trainer(model, config, tmp_path)
    trainer.amp = True
    trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=100)
    calls = [0]

    def inject(gradient):
        calls[0] += 1
        return torch.full_like(gradient, float("inf")) if calls[0] == 1 else gradient

    model.news.title.layers.weight.register_hook(inject)
    train = ImpressionDataset(rows=rows[:8], training=True, negative_samples=4, shuffle_buffer=1)
    trainer.fit(train, None, ImpressionCollator(store))
    assert trainer.attempts == 2 and trainer.skipped == 1 and trainer.step == 1
    assert trainer.scaler.get_scale() == 4.0
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_c00_exact_original_method(data):
    from src.features.lexical_matching import LexicalMatcher, OriginalContentMatcher
    from src.models.content_based.recommender import ContentBasedRecommender

    _, _, catalog, _ = data
    matcher = OriginalContentMatcher(catalog, range(80))
    baseline = ContentBasedRecommender(feature_weights=matcher.weights, cold_user_strategy="zero")
    baseline.is_fitted = True
    baseline.num_items = len(catalog)
    baseline._features = matcher.matrices
    for history in [[], [3, 3, 2, -1, 9999], list(range(80)) + [3, 2, 1]]:
        candidates = np.array([0, 10, 79, 99, -1, 99999])
        np.testing.assert_allclose(
            matcher.score(history, candidates),
            baseline.predict([0], candidates, history_item_idxs=history),
            rtol=0,
            atol=0,
        )
    lexical = LexicalMatcher(catalog, range(80))
    np.testing.assert_allclose(
        lexical.score(list(range(80)), [3, 9], "C00"),
        matcher.score(list(range(80)), [3, 9]),
        rtol=0,
        atol=0,
    )
    changed = deepcopy(catalog)
    changed[99].update(
        title="exclusivelyheldoutvocabulary", category="newcat", subcategory="newsub"
    )
    fitted = OriginalContentMatcher(changed, range(80))
    assert all(matrix[99].nnz == 0 for matrix in fitted.matrices.values())


def test_active_gather_and_lookup_dedup_are_equivalent(data):
    path, store, _, rows = data
    active = NewsFeatureStore(
        path / "metadata",
        path / "semantic",
        fields=["title"],
        expected_semantic=store.expected_semantic,
        active_groups=["title"],
        semantic_dtype="float16",
        deduplicate_lookup=True,
    )
    gathered = active.gather([[2, 2, -1], [3, 0, 3]])
    assert set(gathered) == {"title", "title_mask", "lengths", "valid"}
    assert gathered["title"].dtype == torch.float16
    model = small_model(store, groups=["title"]).eval()
    dataset = list(ImpressionDataset(rows=rows[:4], max_history_length=10))
    full = ImpressionCollator(store)(dataset)
    narrow = move_batch(ImpressionCollator(active)(dataset), "cpu")
    torch.testing.assert_close(model(full)["scores"], model(narrow)["scores"], atol=0, rtol=0)

    def nbytes(value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, dict):
            return sum(nbytes(v) for v in value.values())
        return 0

    assert nbytes(narrow) < nbytes(full) / 2


@pytest.mark.parametrize(
    "key,value",
    [
        ("model_id", "different/same-dimension"),
        ("model_revision", "wrong"),
        ("max_length", 64),
        ("normalize_embeddings", False),
        ("pooling_method", "cls"),
    ],
)
def test_cache_expected_identity_mismatch(data, key, value, tmp_path):
    path, store, _, _ = data
    expected = dict(store.expected_semantic)
    expected[key] = value
    with pytest.raises(ValueError, match="identity|Unknown encoder"):
        NewsFeatureStore(path / "metadata", path / "semantic", expected_semantic=expected)
    import yaml

    from src.models.neural_content.cli import main

    config = {
        "paths": {"metadata": str(path / "metadata"), "semantic": str(path / "semantic")},
        "semantic_encoder": expected,
    }
    config_path = tmp_path / "wrong_cache.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="identity|Unknown encoder"):
        main(["verify", "--config", str(config_path), "--device", "cpu"])


def test_auc_and_metric_sorting_match_sklearn():
    from sklearn.metrics import roc_auc_score

    from src.evaluation.ranking_metrics import mrr_at_k, ndcg_at_k, recall_at_k
    from src.models.neural_content.evaluation import fast_auc
    from src.models.neural_content.project_metrics import ranking_metrics

    rng = np.random.default_rng(4)
    for n in [1, 2, 8, 31, 120, 300]:
        for _ in range(5):
            labels = rng.integers(0, 2, n)
            scores = rng.integers(-3, 4, n).astype(float)
            result = fast_auc(labels, scores)
            assert (
                result is None
                if labels.min() == labels.max()
                else result == pytest.approx(roc_auc_score(labels, scores), abs=1e-12)
            )
            ranked = np.argsort(-scores, kind="stable").tolist()
            truth = set(np.flatnonzero(labels).tolist())
            project = ranking_metrics(ranked, truth)
            for k in [5, 10, 20]:
                assert project[f"NDCG@{k}"] == pytest.approx(ndcg_at_k(ranked, truth, k))
                assert project[f"Recall@{k}"] == pytest.approx(recall_at_k(ranked, truth, k))
                assert project[f"MRR@{k}"] == pytest.approx(mrr_at_k(ranked, truth, k))


def test_iterator_checkpoint_preserves_pending_row_and_rng(data):
    path, _, _, _ = data
    import pyarrow.parquet as pq

    file = path / "train/part-00000.parquet"
    # Explicit row groups exercise cursor skipping beyond a row-group boundary.
    table = pq.read_table(file)
    pq.write_table(table, file, row_group_size=5)
    dataset = ImpressionDataset(path / "train", training=True, negative_samples=4, shuffle_buffer=7)
    sampler = DynamicBatchSampler(dataset, batch_size=5, max_tokens=40)
    iterator = sampler.iterator()
    prefix = [next(iterator), next(iterator)]
    state = iterator.state_dict()
    suffix = list(iterator)
    restored = list(sampler.iterator(state))

    def signatures(batches):
        return [
            [(r["impression_id"], r["candidate_ids"], r["labels"]) for r in batch]
            for batch in batches
        ]

    assert signatures(suffix) == signatures(restored)
    assert sorted(r["impression_id"] for batch in prefix + restored for r in batch) == list(
        range(32)
    )


def test_mid_epoch_resume_matches_continuous(tmp_path, data):
    _, store, _, rows = data
    seed_everything(9)
    model = small_model(store, dropout=0.2)
    initial = deepcopy(model.state_dict())
    config = {
        "model": model.architecture,
        "training": {
            "epochs": 2,
            "batch_size": 4,
            "gradient_accumulation_steps": 2,
            "max_batch_tokens": 60,
        },
        "device": {"precision": "fp32"},
        "checkpoint": {"save_every_optimizer_steps": 1, "keep_last_step_checkpoints": 2},
    }

    def create(name):
        current = small_model(store, dropout=0.2)
        current.load_state_dict(initial)
        return Trainer(
            current, config, tmp_path / name, "cpu", 9, "fixed-data", store.manifest_hash
        )

    train = ImpressionDataset(
        rows=rows[:32], training=True, negative_samples=4, seed=9, shuffle_buffer=7
    )
    validation = ImpressionDataset(rows=rows[32:])
    collator = ImpressionCollator(store)
    continuous = create("continuous")
    continuous.fit(train, validation, collator)
    stopped = create("resumed")
    stopped.fit(train, validation, collator, stop_after_optimizer_steps=2)
    saved = read_json(tmp_path / "resumed/training_state.json")
    assert 0 < saved["processed_impressions"] < 32
    resumed = create("resumed")
    resumed.fit(train, validation, collator, resume=tmp_path / "resumed/last.pt")
    assert resumed.processed_impressions == continuous.processed_impressions == 64
    assert resumed.step == continuous.step and resumed.attempts == continuous.attempts
    for key, value in continuous.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[key], atol=0, rtol=0)
    assert resumed.scheduler.state_dict() == continuous.scheduler.state_dict()
    for key, state in continuous.optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                value, resumed.optimizer.state_dict()["state"][key][name], atol=0, rtol=0
            )
    assert len(list((tmp_path / "resumed").glob("step_*.pt"))) <= 2
    for a, b in zip(continuous.history, resumed.history, strict=True):
        assert (
            a["train_loss"] == b["train_loss"]
            and a["validation_ndcg_at_10"] == b["validation_ndcg_at_10"]
        )
    incompatible = create("incompatible")
    incompatible.protocol["precision"] = "fp16"
    with pytest.raises(ValueError, match="precision"):
        incompatible.resume(tmp_path / "resumed/last.pt")


def test_single_inference_pass_matches_existing_slices(data):
    from src.evaluate import evaluate_impressions
    from src.models.neural_content.evaluation import evaluate_model
    from src.models.neural_content.recommender import NeuralContentRecommender

    path, store, _, _ = data
    model = small_model(store).eval()
    clicks = np.arange(store.n_items, dtype=np.int64) % 7
    old = evaluate_impressions(
        NeuralContentRecommender(model, store),
        path / "validation",
        all_catalog_items=set(range(store.n_items)),
        train_click_counts=clicks,
    )
    calls = []
    hook = model.register_forward_hook(lambda *_: calls.append(1))
    result = evaluate_model(
        model,
        ImpressionDataset(path / "validation", max_history_length=10),
        ImpressionCollator(store),
        batch_size=4,
        n_catalog=store.n_items,
        train_click_counts=clicks,
    )
    hook.remove()
    assert len(calls) == 4
    assert result["project_existing_evaluator"]["slices"] == old["slices"]
    assert result["project_existing_evaluator"]["beyond_accuracy"] == old["beyond_accuracy"]


def test_semantic_benchmark_consistency_on_mock(data):
    from src.models.neural_content.readiness import benchmark_encoder
    from src.models.neural_content.smoke import SyntheticEncoder

    _, _, catalog, _ = data
    result = benchmark_encoder(
        SyntheticEncoder(),
        catalog[:5],
        {
            "batch_sizes": [1, 3],
            "max_lengths": [64],
            "text_modes": ["title_only", "title_abstract_separate"],
            "catalog_size": 100,
        },
        device="cpu",
    )
    assert result["synthetic"] and len(result["measurements"]) == 4
    assert all(row["finite_outputs"] and row["batch_consistent"] for row in result["measurements"])
    assert all(row["peak_vram_mb"] == 0 for row in result["measurements"])


@pytest.mark.parametrize("command", ["semantic-benchmark", "real-data-smoke", "stress-test"])
def test_gpu_readiness_commands_refuse_cpu(command):
    from src.models.neural_content.readiness import run_readiness

    with pytest.raises(ValueError, match="explicit CUDA"):
        run_readiness(command, {}, "unused", "cpu", 0)


def test_periodic_checkpoint_retention_on_sync(tmp_path):
    from scripts.neural_content.verify_artifacts import verify
    from src.models.neural_content.checkpoint import sync_artifacts

    source = tmp_path / "local"
    drive = tmp_path / "drive"
    source.mkdir()
    drive.mkdir()
    (drive / "step_000000001.pt").write_bytes(b"old")
    (source / "step_000000002.pt").write_bytes(b"current")
    sync_artifacts(source, drive, retain_step_checkpoints=1)
    assert not (drive / "step_000000001.pt").exists()
    verify(drive)


@pytest.mark.parametrize(
    "field,value",
    [
        ("text_hash", "wrong text"),
        ("preprocessing_hash", "wrong preprocessing"),
        ("text_mode", "joint"),
        ("pooling_method", "other pooling"),
        ("normalization", False),
        ("model_id", "another-encoder-same-dim"),
    ],
)
def test_cache_self_consistent_but_wrong_identity(tmp_path, data, field, value):
    import shutil

    _, store, _, _ = data
    shutil.copytree(store.semantic_dir, tmp_path / "semantic")
    path = tmp_path / "semantic/title/manifest.json"
    manifest = read_json(path)
    manifest[field] = value
    keys = [
        "model_id",
        "model_revision",
        "pooling_method",
        "normalization",
        "text_mode",
        "embedding_dim",
        "dtype",
        "max_length",
        "catalog_size",
        "item_mapping_hash",
        "text_hash",
        "preprocessing_hash",
    ]
    manifest["identity_hash"] = digest({k: manifest[k] for k in keys})
    write_json(path, manifest)
    with pytest.raises(ValueError, match="identity mismatch"):
        NewsFeatureStore(
            store.metadata_dir, tmp_path / "semantic", expected_semantic=store.expected_semantic
        )


def test_raw_cosine_empty_history_keeps_zero_fallback(data):
    _, store, _, rows = data
    model = small_model(
        store,
        ranking="cosine_similarity",
        groups=["title"],
        empty_history="baseline_zero_score",
        user_encoder="mean_pooling",
        transformer_layers=0,
        recency="none",
    )
    batch = ImpressionCollator(store)(list(ImpressionDataset(rows=rows[:4])))
    batch["history_mask"].zero_()
    result = model(batch)["scores"]
    assert result.count_nonzero() == 0 and torch.isfinite(result).all()


def test_lexical_runtime_protocol_and_ngram_guard(tmp_path, data):
    import pickle

    from src.features.lexical_matching import LexicalMatcher
    from src.models.neural_content.cli import build_components

    _, store, catalog, rows = data
    artifact = tmp_path / "lexical.pkl"
    with artifact.open("wb") as stream:
        pickle.dump(
            {
                "matcher": LexicalMatcher(catalog, range(80)),
                "mapping_hash": store.mapping_hash,
                "train_indices_hash": store.manifest["identity"]["train_indices_hash"],
                "config": {"ngram_range": [1, 2]},
            },
            stream,
        )
    config = {
        "paths": {
            "metadata": str(store.metadata_dir),
            "semantic": str(store.semantic_dir),
            "lexical": str(artifact),
            "splits": str(tmp_path / "splits"),
        },
        "semantic_encoder": store.expected_semantic,
        "model": {
            "groups": ["title"],
            "hidden_dim": 16,
            "attention_heads": 4,
            "transformer_layers": 0,
            "user_encoder": "mean_pooling",
            "max_history_length": 7,
            "dropout": 0.0,
        },
        "lexical": {"enabled": True, "ngram_range": [1, 2], "recency": "linear", "decay": 0.2},
    }
    _, _, model, collator = build_components(config)
    assert (
        collator.lexical.max_history == 7
        and collator.lexical.recency == "linear"
        and collator.lexical.decay == 0.2
    )
    batch = collator(list(ImpressionDataset(rows=rows[:4], max_history_length=7)))
    assert torch.isfinite(model(batch)["scores"]).all()
    config["lexical"]["ngram_range"] = [1, 1]
    with pytest.raises(ValueError, match="ngram"):
        build_components(config)
