import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.evaluation.neural_content_predictions import ColumnarPredictionWriter, iter_predictions
from src.features.neural_content_lexical_cache import build_lexical_cache
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.losses import (
    _lambdarank_loss_reference,
    combined_loss,
    lambdarank_loss,
)
from src.models.neural_content.model import NeuralContentModel


def full_batch():
    torch.manual_seed(11)

    def news(length):
        result = {
            "valid": torch.ones(3, length, dtype=torch.bool),
            "title": torch.randn(3, length, 8),
            "abstract": torch.randn(3, length, 8),
            "title_mask": torch.ones(3, length, dtype=torch.bool),
            "abstract_mask": torch.ones(3, length, dtype=torch.bool),
            "category": torch.randint(2, 5, (3, length)),
            "subcategory": torch.randint(2, 6, (3, length)),
            "lengths": torch.ones(3, length, 2) * 5,
        }
        for group, source in [("title_entities", 1), ("abstract_entities", 2)]:
            result[group] = {
                "vectors": torch.randn(3, length, 2, 4),
                "vector_mask": torch.ones(3, length, 2, dtype=torch.bool),
                "mask": torch.ones(3, length, 2, dtype=torch.bool),
                "types": torch.full((3, length, 2), 2),
                "sources": torch.full((3, length, 2), source),
                "metadata": torch.rand(3, length, 2, 6),
            }
        return result

    history_mask = torch.ones(3, 5, dtype=torch.bool)
    history_mask[0] = False
    candidate_mask = torch.ones(3, 6, dtype=torch.bool)
    candidate_mask[-1, -2:] = False
    return {
        "history": news(5),
        "candidates": news(6),
        "history_mask": history_mask,
        "candidate_mask": candidate_mask,
        "labels": torch.tensor(
            [[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0]], dtype=torch.float32
        ),
        "lexical": torch.randn(3, 6, 3),
    }


def full_model(chunk=2, freeze=True):
    return NeuralContentModel(
        semantic_dim=8,
        category_count=5,
        subcategory_count=6,
        type_count=4,
        entity_dim=4,
        hidden_dim=16,
        candidate_chunk_size=chunk,
        groups=[
            "title",
            "abstract",
            "category",
            "subcategory",
            "title_entities",
            "abstract_entities",
        ],
        transformer_layers=2,
        attention_heads=4,
        feedforward_dim=32,
        num_interests=4,
        user_encoder="multi_interest_attention",
        recency="learnable_position_embedding",
        candidate_history_attention=True,
        ranking="learned_mlp",
        lexical_dim=3,
        dropout=0,
        freeze_inactive_modules=freeze,
        normalize_metadata_groups=True,
    )


def test_full_architecture_gradients_and_actual_interests():
    model = full_model()
    batch = full_batch()
    output = model(batch, return_features=True)
    loss, _ = combined_loss(output, batch, lambda_rank=1, lambda_div=0.01)
    loss.backward()
    assert output["interests"].shape == (3, 4, 16)
    assert output["matching_features"].shape == (3, 6, 19)
    missing = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
    ]
    assert missing == []
    zero = [
        name for name, p in model.named_parameters() if p.requires_grad and not p.grad.abs().sum()
    ]
    assert zero == []
    assert model.frozen_inactive_parameters
    assert not model.ranker.mlp[-1].bias.requires_grad
    assert not model.news.fusion.concat.weight.requires_grad
    assert torch.isfinite(output["scores"]).all()


def test_full_chunk_parity_and_eval_parameter_immutability():
    model = full_model(2).eval()
    other = full_model(6).eval()
    other.load_state_dict(model.state_dict())
    batch = full_batch()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    a = model(batch)["scores"]
    b = other(batch)["scores"]
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
    for name, p in model.named_parameters():
        assert torch.equal(before[name], p)
    a.sum().backward()
    b.sum().backward()
    for (_name, p), (_, q) in zip(model.named_parameters(), other.named_parameters(), strict=True):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=3e-6)


def test_freezing_unused_modules_preserves_forward_scores():
    model = full_model(freeze=False).eval()
    frozen = full_model(freeze=True).eval()
    frozen.load_state_dict(model.state_dict())
    batch = full_batch()
    assert torch.equal(model(batch)["scores"], frozen(batch)["scores"])


@pytest.mark.parametrize("seed", range(4))
def test_vectorized_lambdarank_matches_reference_loss_and_gradients(seed):
    torch.manual_seed(seed)
    scores = torch.randn(4, 9, requires_grad=True)
    other = scores.detach().clone().requires_grad_()
    labels = torch.randint(0, 2, (4, 9))
    mask = torch.rand(4, 9) > 0.3
    labels[0] = 0
    labels[1] = 1
    mask[2] = False
    a = lambdarank_loss(scores, labels, mask, k=5)
    b = _lambdarank_loss_reference(other, labels, mask, k=5)
    torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)
    a.backward()
    b.backward()
    torch.testing.assert_close(scores.grad, other.grad, atol=1e-7, rtol=1e-6)


def test_unknown_categories_and_missing_groups_have_zero_attention():
    model = full_model().eval()
    features = full_batch()["candidates"]
    features["category"].fill_(1)
    features["subcategory"].fill_(0)
    features["abstract_mask"].fill_(False)
    for group in ["title_entities", "abstract_entities"]:
        features[group]["mask"].fill_(False)
    _, weights = model.news(features)
    assert not weights[..., 1:].any()
    assert torch.equal(weights[..., 0], torch.ones_like(weights[..., 0]))


def test_prediction_columnar_export_is_lossless(tmp_path):
    path = tmp_path / "predictions.json"
    writer = ColumnarPredictionWriter(path)
    rows = [
        {
            "impression_id": 1,
            "user_id": "u1",
            "candidate_ids": [3, 7, 8],
            "labels": [1, 0, 1],
            "scores": np.array([0.123456789, -0.5, 0], dtype=np.float32).tolist(),
        },
        {
            "impression_id": 2,
            "user_id": "unknown-2",
            "candidate_ids": [4],
            "labels": [1],
            "scores": [1.25],
        },
    ]
    for row in rows:
        writer.write_prediction(row)
    writer.close()
    assert list(iter_predictions(path)) == rows


def test_full_dataset_scope_and_negative_positions_are_separate():
    raw = {
        "impression_id": 1,
        "user_idx": 0,
        "history_item_idxs": [2, 2, 4],
        "candidate_item_idxs": list(range(30)),
        "labels": [1] + [0] * 29,
        "candidate_seen_in_train_mask": [True] * 30,
    }
    data = ImpressionDataset(rows=[raw], training=True, negative_samples=20, seed=2)
    row = next(iter(data))
    assert len(row["candidate_ids"]) == 21
    assert row["candidate_ids"] == [
        raw["candidate_item_idxs"][i] for i in row["candidate_positions"]
    ]
    validation = next(iter(ImpressionDataset(rows=[raw], seen_item_indices=np.array([0, 2, 4]))))
    assert len(validation["candidate_ids"]) == 30
    assert sum(validation["candidate_seen_in_train_mask"]) == 3


def test_chunk_cache_resume_lookup_and_lightgbm_sequence(tmp_path):
    rows = [
        {
            "impression_id": i,
            "user_idx": 0,
            "history_item_idxs": [1, 2],
            "candidate_item_idxs": [2, 3, 4],
            "labels": [1, 0, 0],
        }
        for i in [7, 3, 9, 2]
    ]
    source = tmp_path / "input.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    dataset = ImpressionDataset(source)

    class Matcher:
        names = ["content_a", "content_b"]
        max_history = 50

        def features(self, history, candidates):
            return np.asarray(
                [[sum(history), float(i) * 0.1] for i in candidates], dtype=np.float32
            )

    def interrupt(*args):
        raise RuntimeError("simulated interruption")

    root = tmp_path / "cache"
    identity = {"split": "train", "lexical_sha256": "test"}
    with pytest.raises(RuntimeError, match="simulated"):
        build_lexical_cache(
            dataset, Matcher(), root, identity, chunk_impressions=2, boundary=interrupt
        )
    cache = build_lexical_cache(dataset, Matcher(), root, identity, chunk_impressions=2)
    assert cache.impression_count == 4 and cache.row_count == 12
    np.testing.assert_array_equal(cache.impression(3, [0, 2]), Matcher().features([1, 2], [2, 4]))
    np.testing.assert_array_equal(
        cache.rows(slice(2, 5)),
        np.vstack([Matcher().features([1, 2], [4]), Matcher().features([1, 2], [2, 3])]),
    )
    labels, groups = cache.labels_and_groups()
    assert groups.sum() == len(labels) == 12
    pytest.importorskip("lightgbm")
    import lightgbm as lgb

    data = lgb.Dataset(
        cache.lightgbm_sequence(),
        label=labels,
        group=groups,
        params={"feature_pre_filter": False},
        free_raw_data=True,
    )
    booster = lgb.train(
        {
            "objective": "lambdarank",
            "verbosity": -1,
            "num_threads": 1,
            "min_data_in_leaf": 1,
            "feature_pre_filter": False,
        },
        data,
        num_boost_round=2,
    )
    assert np.isfinite(booster.predict(cache.rows(slice(0, 12)))).all()


def test_actual_evaluator_columnar_contributions_and_slices(tmp_path):
    from src.models.neural_content.evaluation import evaluate_model

    rows = [
        {
            "impression_id": 1,
            "user_idx": 8,
            "history_item_idxs": [],
            "candidate_item_idxs": [0, 1, 2],
            "labels": [1, 0, 0],
        },
        {
            "impression_id": 2,
            "user_idx": 8,
            "history_item_idxs": [0],
            "candidate_item_idxs": [2, 1, 0],
            "labels": [0, 1, 0],
        },
        {
            "impression_id": 3,
            "user_idx": 9,
            "history_item_idxs": [0],
            "candidate_item_idxs": [0, 1, 2],
            "labels": [0, 0, 0],
        },
    ]

    class Predictor(torch.nn.Module):
        def forward(self, batch, return_features=False):
            assert not return_features
            return {"scores": torch.tensor([[0.5, 0.3, 0.3] for _ in batch["rows"]])}

    prediction = tmp_path / "actual.predictions.json"
    contribution = tmp_path / "actual.contributions.npz"
    result = evaluate_model(
        Predictor(),
        ImpressionDataset(rows=rows, seen_item_indices=np.array([0, 1])),
        lambda values: {"rows": values},
        batch_size=2,
        export_path=prediction,
        prediction_format="columnar",
        export_matching_features=False,
        contribution_path=contribution,
        n_catalog=3,
        train_click_counts=np.array([10, 1, 0]),
        item_categories=np.array([2, 3, 2]),
    )
    assert result["counts"]["all_labeled"] == 3 and result["counts"]["project_evaluated"] == 2
    assert len(list(iter_predictions(prediction))) == 3
    with np.load(contribution) as data:
        assert data["overall__metrics"].dtype == np.float64
        np.testing.assert_array_equal(data["overall__users"], [8, 8])
        assert data["long_history__metrics"].shape == (0, 3)
        assert len(data["empty_history__metrics"]) == 1
        assert data["overall__metrics"][:, 0].mean() == result["project_metrics"]["NDCG@10"]
    assert (
        result["project_existing_evaluator"]["slices"]["long_history"]["metrics"]["NDCG@10"] is None
    )
    assert np.isfinite(result["project_existing_evaluator"]["beyond_accuracy"]["category_ILD@10"])


def test_three_seed_aggregation_does_not_multiply_samples(tmp_path):
    from scripts.neural_content.full_training.analysis import (
        average_contributions,
        classify,
        paired_rows,
    )

    paths = []
    for seed in range(3):
        path = tmp_path / f"seed{seed}.json"
        paths.append(path)
        np.savez_compressed(
            path.with_suffix(".contributions.npz"),
            overall__users=np.array([5, 5, 8]),
            overall__indices=np.arange(3),
            overall__metrics=np.full((3, 3), 0.2 + seed * 0.1),
            empty__users=np.array([], dtype=np.int64),
            empty__indices=np.array([], dtype=np.int64),
            empty__metrics=np.empty((0, 3)),
        )
    values = average_contributions(paths)
    assert values["overall__metrics"].shape == (3, 3)
    np.testing.assert_allclose(values["overall__metrics"], 0.3)
    baseline = {name: array.copy() for name, array in values.items()}
    baseline["overall__metrics"][:] = 0.1
    comparison = paired_rows(baseline, values, "test")
    assert comparison[0]["observations"] == 3 and comparison[0]["users"] == 2
    assert comparison[0]["delta"] == 0.2
    assert comparison[-1]["status"].startswith("N/A")
    assert classify(0.1, 0.01, [0.01, 0.02, 0.03]) == "SUCCESS"
    assert classify(0.1, -0.01, [0.01, 0.02, 0.03]) == "PROMISING"
    assert classify(-0.1, -0.2, [-0.01] * 3) == "NO IMPROVEMENT"
    assert classify(0.1, 0.01, [0.01] * 3, False) == "INCOMPLETE"
    bad = dict(values, overall__users=np.array([5, 8, 8]))
    with pytest.raises(ValueError, match="cohort"):
        paired_rows(baseline, bad, "bad")


def test_full_protocol_never_uses_budget_or_dev_stopping():
    from scripts.neural_content.full_training.common import GROUPS, model_config

    for name in ["NCB-Full", "H01", "S04", "S06"]:
        cfg = model_config(name)
        assert cfg["experiment_budget"]["mode"] == "full"
        assert cfg["experiment_budget"]["max_optimizer_steps"] is None
        assert cfg["training"]["epochs"] == 10 and cfg["training"]["early_stopping_patience"] == 3
        assert cfg["training"]["batch_size"] * cfg["training"]["gradient_accumulation_steps"] == 64
    full = model_config("NCB-Full")
    assert full["model"]["transformer_layers"] == 2 and full["model"]["num_interests"] == 4
    assert full["model"]["candidate_history_attention"]
    assert full["model"]["groups"] == full["lexical"]["groups"] == GROUPS
    hybrid = model_config("H01")
    assert (
        hybrid["model"]["groups"] == ["title", "abstract"] and hybrid["lexical"]["groups"] == GROUPS
    )
    official = model_config("H01", 2, "official", 3)
    assert official["evaluation"]["configuration_locked"] and official["training"]["epochs"] == 3
    assert all(
        not name.endswith("/dev") for name in official["feature_store"]["lexical_cache_paths"]
    )


def test_cache_replays_unpersisted_local_commits_on_resume(tmp_path):
    from src.features.neural_content_lexical_cache import build_lexical_cache

    rows = [
        {
            "impression_id": i,
            "user_idx": 0,
            "history_item_idxs": [1],
            "candidate_item_idxs": [0, 1],
            "labels": [1, 0],
        }
        for i in range(5)
    ]
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)

    class Matcher:
        names = ["content"]

        def features(self, history, candidates):
            return np.ones((len(candidates), 1), np.float32)

    def fail_before_sync(*args):
        raise RuntimeError("disk committed but Drive not committed")

    with pytest.raises(RuntimeError, match="Drive"):
        build_lexical_cache(
            ImpressionDataset(path),
            Matcher(),
            tmp_path / "cache",
            {"split": "train"},
            chunk_impressions=2,
            boundary=fail_before_sync,
        )
    persisted = set()

    def persist(local, relative, manifest):
        if relative:
            persisted.add(relative)
        assert all(row["directory"] in persisted for row in manifest["chunks"])

    result = build_lexical_cache(
        ImpressionDataset(path),
        Matcher(),
        tmp_path / "cache",
        {"split": "train"},
        chunk_impressions=2,
        boundary=persist,
    )
    assert result.impression_count == 5 and len(persisted) == 3


def test_normalized_hybrid_export_preserves_scores_and_candidate_chunking(tmp_path):
    import pickle

    from src.features.lexical_matching import LexicalMatcher
    from src.features.neural_content_lexical_cache import CachedLexicalFeatures
    from src.models.base import BaseRecommender
    from src.models.neural_content.recommender import NeuralContentRecommender
    from src.models.neural_content.smoke import synthetic_fixture

    torch.set_num_threads(1)
    store, catalog, _ = synthetic_fixture(tmp_path / "fixture")
    matcher = LexicalMatcher(catalog, np.arange(80))
    matcher.active_groups = [
        "title",
        "abstract",
        "category",
        "subcategory",
        "title_entities",
        "abstract_entities",
    ]
    path = tmp_path / "lexical.pkl"
    with path.open("wb") as stream:
        pickle.dump({"matcher": matcher}, stream)
    lexical = CachedLexicalFeatures(matcher, [])
    lexical.mean = np.arange(25, dtype=np.float32) * 0.1
    lexical.scale = np.ones(25, dtype=np.float32) * 2
    model = NeuralContentModel(
        semantic_dim=32,
        hidden_dim=16,
        category_count=store.manifest["category_count"],
        subcategory_count=store.manifest["subcategory_count"],
        type_count=store.manifest["type_count"],
        groups=["title", "abstract"],
        transformer_layers=0,
        user_encoder="mean_pooling",
        recency="none",
        dropout=0,
        ranking="learned_mlp",
        lexical_dim=25,
        freeze_inactive_modules=True,
    )
    adapter = NeuralContentRecommender(
        model, store, lexical, lexical_path=str(path), inference_candidate_chunk_size=2
    )
    expected = adapter.predict([0], [0, 1, 2, -1, 3], history_item_idxs=[4, 5, 4])
    adapter.save(tmp_path / "inference.pkl")
    restored = BaseRecommender.load(tmp_path / "inference.pkl")
    actual = restored.predict([0], [0, 1, 2, -1, 3], history_item_idxs=[4, 5, 4])
    np.testing.assert_allclose(expected, actual, atol=1e-6, rtol=1e-6)
    restored.config["inference_candidate_chunk_size"] = 512
    np.testing.assert_allclose(
        expected,
        restored.predict([0], [0, 1, 2, -1, 3], history_item_idxs=[4, 5, 4]),
        atol=1e-6,
        rtol=1e-6,
    )


def test_checkpoint_sync_reuses_verified_unchanged_files_and_detects_changes(tmp_path, monkeypatch):
    from src.models.neural_content import checkpoint

    source, destination = tmp_path / "source", tmp_path / "drive"
    source.mkdir()
    (source / "last.pt").write_bytes(b"weights-a")
    original = checkpoint.file_hash
    reads = []

    def observed(path):
        reads.append(str(path))
        return original(path)

    monkeypatch.setattr(checkpoint, "file_hash", observed)
    checkpoint.sync_artifacts(source, destination, cache_verified_files=True)
    reads.clear()
    checkpoint.sync_artifacts(source, destination, cache_verified_files=True)
    assert not reads
    (destination / "last.pt").write_bytes(b"weights-b")
    checkpoint.sync_artifacts(source, destination, cache_verified_files=True)
    assert reads and (destination / "last.pt").read_bytes() == b"weights-a"
    (source / "last.pt").write_bytes(b"weights-c")
    checkpoint.sync_artifacts(source, destination, cache_verified_files=True)
    assert (destination / "last.pt").read_bytes() == b"weights-c"


def test_continuous_monitor_downloads_verified_archive_without_kernel_execution(
    tmp_path, monkeypatch
):
    import hashlib
    import io
    import json
    import sys
    import types
    import zipfile

    from scripts.neural_content import watch_full_training

    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as archive:
        archive.writestr("evidence.txt", "measured test evidence")
    blob = memory.getvalue()
    part = {
        "path": "/content/result.part_00000",
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    receipt = {"download_parts": [part], "sha256": part["sha256"], "bytes": len(blob)}
    remote = "/content/recsys-hust/reports/neural_content/full_training"
    objects = {
        remote + "/background_status.json": json.dumps(
            {"status": "completed", "classification": "SUCCESS", "current_stage": "completed"}
        ).encode(),
        remote + "/execution_log.txt": b"ALL_PHASES_COMPLETED",
        remote + "/archive_receipt.json": json.dumps(receipt).encode(),
        part["path"]: blob,
    }

    class Client:
        def __init__(self, session):
            pass

        def download(self, remote_path, local):
            Path(local).write_bytes(objects[remote_path])

    from pathlib import Path

    common = types.ModuleType("colab_cli.common")
    common.state = types.SimpleNamespace(get_session=lambda *args, **kwargs: object())
    contents = types.ModuleType("colab_cli.contents")
    contents.ContentsClient = Client
    monkeypatch.setitem(sys.modules, "colab_cli.common", common)
    monkeypatch.setitem(sys.modules, "colab_cli.contents", contents)
    monkeypatch.setattr(watch_full_training, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["watch_full_training.py", "--once"])
    assert watch_full_training.main() == 0
    target = tmp_path / "artifacts/neural_content/handover/ncb_v2_full_training_results.zip"
    assert hashlib.sha256(target.read_bytes()).hexdigest() == receipt["sha256"]
