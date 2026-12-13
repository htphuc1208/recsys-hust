import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from src.indexing.build_bundle import build_serving_bundle
from src.models.baselines.popularity import PopularityRecommender
from src.models.plm_miner.recommender import PLMMINERRecommender
from src.models.plm_miner.user_encoder import MINERUserEncoder
from src.serving.app import create_app
from src.serving.config import RerankServingConfig, RetrievalConfig, ServingConfig
from src.serving.pipeline import RecommendationPipeline
from src.serving.resources import ServingResources
from src.serving.schemas import RecommendationRequest


def _write_mappings(tmp_path, num_users: int, num_items: int):
    users = tmp_path / "source" / "users"
    items = tmp_path / "source" / "items"
    users.mkdir(parents=True)
    items.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {"user_id": [f"U{i}" for i in range(num_users)], "user_idx": list(range(num_users))}
        ),
        users / "part.parquet",
    )
    pq.write_table(
        pa.table(
            {"news_id": [f"N{i}" for i in range(num_items)], "item_idx": list(range(num_items))}
        ),
        items / "part.parquet",
    )
    return users, items


def test_built_bundle_loads_and_serves_external_ids(tmp_path):
    model = PopularityRecommender()
    model.fit(pd.DataFrame({"user_idx": [0, 0, 1], "item_idx": [2, 2, 1]}))
    checkpoint = tmp_path / "model.pkl"
    model.save(checkpoint)

    users, items = _write_mappings(tmp_path, num_users=2, num_items=3)
    bundle = tmp_path / "bundle"
    build_serving_bundle(
        checkpoint=checkpoint,
        users_mapping=users,
        items_mapping=items,
        output_dir=bundle,
        model_version="integration-v1",
        git_commit="abc123",
    )
    config = ServingConfig(
        bundle_dir=bundle,
        retrieval=RetrievalConfig.model_validate(
            {
                "min_candidates": 1,
                "target_candidates": 3,
                "max_candidates": 3,
                "sources": {"popular": {"limit": 3}},
            }
        ),
    )
    resources = ServingResources.load(config)
    try:
        response = RecommendationPipeline(resources).recommend(
            RecommendationRequest(user_id="UNKNOWN", top_k=2)
        )
    finally:
        resources.close()

    assert [item.news_id for item in response.recommendations] == ["N2", "N1"]
    assert response.model_version == "integration-v1"


def test_plm_miner_single_index_bundle_serves_and_diversifies(tmp_path):
    rng = np.random.default_rng(42)
    num_items = 6
    news_table = rng.normal(0.0, 0.2, size=(num_items, 16)).astype(np.float32)
    user_encoder = MINERUserEncoder(
        dim=16, num_interests=4, num_categories=5, category_dim=8, content_prior=True
    )
    model = PLMMINERRecommender(
        news_table=news_table,
        user_encoder=user_encoder,
        max_history=8,
        item_category=np.array([1, 2, 3, 4, 5, 1], dtype=np.int64),
        # Only 2 items are in popular_items_fallback and 3 in observed_item_mask;
        # cold items 3, 4, 5 must STILL enter the FAISS index via indexable_item_mask!
        popular_items_fallback=[2, 0],
        item_scores={2: 3.0, 0: 2.0},
        observed_item_mask=np.array([True, True, True, False, False, False]),
    )
    assert model.observed_item_mask is not None
    assert model.observed_item_mask.tolist() == [True, True, True, False, False, False]
    assert model.indexable_item_mask is not None
    assert model.indexable_item_mask.tolist() == [True] * num_items
    checkpoint = tmp_path / "plm_miner.pkl"
    model.save(checkpoint)

    users, items = _write_mappings(tmp_path, num_users=3, num_items=num_items)
    news_dir = tmp_path / "source" / "news"
    news_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "item_idx": list(range(num_items)),
                "news_id": [f"N{i}" for i in range(num_items)],
                "category": ["sports", "news", "finance", "tech", "lifestyle", "sports"],
            }
        ),
        news_dir / "part.parquet",
    )
    interactions_dir = tmp_path / "source" / "interactions"
    interactions_dir.mkdir(parents=True)
    pq.write_table(
        pa.table({"user_idx": [0, 0, 1, 2], "item_idx": [0, 1, 2, 3]}),
        interactions_dir / "part.parquet",
    )

    bundle = tmp_path / "plm_miner_bundle"
    build_serving_bundle(
        checkpoint=checkpoint,
        users_mapping=users,
        items_mapping=items,
        output_dir=bundle,
        model_version="v2.0.0-plm-miner",
        news_paths=[news_dir],
        train_interactions=interactions_dir,
    )

    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_type"] == "PLMMINERRecommender"
    # Simplified serving: 1 FAISS index (sequential) + popular fallback only
    assert manifest["retrieval_sources"] == ["popular", "sequential"]
    assert manifest["embedding_dimension"] == 16
    assert "rerank_metadata" in manifest["artifacts"]
    assert b"WindowsPath" not in (bundle / "models" / "ranker.pkl").read_bytes()

    seq_meta = json.loads((bundle / "indexes" / "sequential.meta.json").read_text("utf-8"))
    assert seq_meta["num_items"] == num_items
    assert seq_meta["dimension"] == 16

    config = ServingConfig(
        bundle_dir=bundle,
        retrieval=RetrievalConfig.model_validate(
            {
                "min_candidates": 1,
                "target_candidates": num_items,
                "max_candidates": num_items,
                "sources": {
                    "sequential": {"enabled": True, "limit": num_items, "weight": 1.0, "timeout_ms": 5000},
                    "popular": {"enabled": True, "limit": num_items, "weight": 0.25, "timeout_ms": 5000},
                },
            }
        ),
        rank_timeout_ms=5_000,
        reranking=RerankServingConfig(
            enabled=True,
            default_on=False,
            method="ua_p3",
            relevance=0.80,
            diversity=0.15,
            long_tail=0.05,
            calibration=0.05,
            pool_size=num_items,
        ),
    )
    resources = ServingResources.load(config)
    try:
        client = TestClient(create_app(RecommendationPipeline(resources)))
        with client:
            assert client.get("/ready").json()["model_version"] == "v2.0.0-plm-miner"

            # 1. Warm user
            warm = client.post(
                "/recommend",
                json={"user_id": "U0", "history_news_ids": ["N0", "N1"], "top_k": 3},
            )
            assert warm.status_code == 200
            warm_body = warm.json()
            assert warm_body["degraded"] is False
            assert warm_body["cold_user"] is False
            assert {r["news_id"] for r in warm_body["recommendations"]}.isdisjoint({"N0", "N1"})

            # 2. Session cold user with UA-P3 diversification
            session_cold = client.post(
                "/recommend",
                json={
                    "user_id": "UNKNOWN_SESSION_USER",
                    "history_news_ids": ["N0"],
                    "top_k": 3,
                    "diversify": True,
                },
            )
            assert session_cold.status_code == 200
            sc_body = session_cold.json()
            assert sc_body["degraded"] is False
            assert sc_body["cold_user"] is True
            assert sc_body["diversified"] is True

            # 3. Pure cold user (empty history) -> graceful COLD_USER popularity fallback
            pure_cold = client.post(
                "/recommend",
                json={"user_id": "BRAND_NEW_USER", "history_news_ids": [], "top_k": 3},
            )
            assert pure_cold.status_code == 200
            pc_body = pure_cold.json()
            assert pc_body["cold_user"] is True
            assert pc_body["degraded"] is True
            assert pc_body["fallback_reason"] == "COLD_USER"
            assert pc_body["strategy"] == "popular"
    finally:
        resources.close()


def test_evaluate_retrieval_filters_future_split_and_timestamp(tmp_path):
    from datetime import datetime

    from src.indexing.evaluate_retrieval import evaluate_retrieval

    # Construct 6 items: 0,1 = train; 2 = dev@10:00; 3 = dev@18:00; 4,5 = test (future!)
    # Give future items 3,4,5 huge dot-product scores so an unfiltered index would retrieve them first.
    news_table = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # 0: train (user history)
            [0.9, 0.0, 0.0, 0.0],  # 1: train (positive at 10:00)
            [0.8, 0.0, 0.0, 0.0],  # 2: dev@10:00
            [5.0, 0.0, 0.0, 0.0],  # 3: dev@18:00 (future relative to 10:00!)
            [10.0, 0.0, 0.0, 0.0],  # 4: test (future!)
            [9.0, 0.0, 0.0, 0.0],  # 5: test (future!)
        ],
        dtype=np.float32,
    )
    user_encoder = MINERUserEncoder(dim=4, num_interests=2, content_prior=False, dropout=0.0).eval()
    model = PLMMINERRecommender(
        news_table=news_table,
        user_encoder=user_encoder,
        max_history=4,
        popular_items_fallback=[1, 0],
        item_scores={1: 2.0, 0: 1.0},
        observed_item_mask=np.array([True, True, False, False, False, False]),
    )
    checkpoint = tmp_path / "plm.pkl"
    model.save(checkpoint)

    users = tmp_path / "source" / "users"
    items = tmp_path / "source" / "items"
    users.mkdir(parents=True)
    items.mkdir(parents=True)
    pq.write_table(pa.table({"user_id": ["U0"], "user_idx": [0]}), users / "part.parquet")
    pq.write_table(
        pa.table(
            {
                "news_id": [f"N{i}" for i in range(6)],
                "item_idx": list(range(6)),
                "seen_in_train": [True, True, False, False, False, False],
                "first_seen_split": ["train", "train", "dev", "dev", "test", "test"],
            }
        ),
        items / "part.parquet",
    )

    bundle = tmp_path / "bundle"
    build_serving_bundle(
        checkpoint=checkpoint,
        users_mapping=users,
        items_mapping=items,
        output_dir=bundle,
        model_version="v-temporal",
    )
    seq_meta = json.loads((bundle / "indexes" / "sequential.meta.json").read_text("utf-8"))
    assert seq_meta["num_items"] == 6  # all items indexed, including cold dev/test

    dev_imp = tmp_path / "dev_imp"
    dev_imp.mkdir()
    pq.write_table(
        pa.table(
            {
                "user_idx": pa.array([0, 0], pa.int64()),
                "timestamp": pa.array(
                    [datetime(2019, 11, 15, 10, 0), datetime(2019, 11, 15, 18, 0)],
                    pa.timestamp("ms"),
                ),
                "history_item_idxs": pa.array([[0], [0]], pa.list_(pa.int64())),
                "candidate_item_idxs": pa.array([[1, 2], [2, 3]], pa.list_(pa.int64())),
                "labels": pa.array([[1, 0], [0, 1]], pa.list_(pa.int8())),
            }
        ),
        dev_imp / "part.parquet",
    )

    config = ServingConfig(
        bundle_dir=bundle,
        retrieval=RetrievalConfig.model_validate(
            {
                "min_candidates": 1,
                "target_candidates": 2,
                "max_candidates": 2,
                "sources": {
                    "sequential": {"enabled": True, "limit": 2, "weight": 1.0, "timeout_ms": 5000},
                    "popular": {"enabled": True, "limit": 2, "weight": 0.25, "timeout_ms": 5000},
                },
            }
        ),
    )
    resources = ServingResources.load(config)
    try:
        unfiltered = evaluate_retrieval(
            resources, dev_imp, k_values=[2], items_mapping=items, catalog_filter="none"
        )
        split_filtered = evaluate_retrieval(
            resources, dev_imp, k_values=[2], items_mapping=items, catalog_filter="split"
        )
        ts_filtered = evaluate_retrieval(
            resources, dev_imp, k_values=[2], items_mapping=items, catalog_filter="timestamp"
        )
    finally:
        resources.close()

    # Unfiltered retrieves future Test items 4 & 5 and misses positives -> lower Recall@2.
    assert unfiltered["metrics"]["recall@2"] < ts_filtered["metrics"]["recall@2"]
    assert split_filtered["catalog_filter"]["excluded_future_split_items"] == 2
    assert split_filtered["catalog_filter"]["future_items_retrieved"] == 0
    assert ts_filtered["catalog_filter"]["mode"] == "timestamp"
    assert ts_filtered["catalog_filter"]["future_items_retrieved"] == 0
    # At 10:00, allowed catalog = {0,1,2} (size 3); at 18:00, allowed catalog = {0,1,2,3} (size 4) -> mean 3.5.
    assert ts_filtered["catalog_filter"]["mean_allowed_catalog_size"] == 3.5
    assert ts_filtered["metrics"]["recall@2"] == 1.0
