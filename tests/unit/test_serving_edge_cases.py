"""Audit bug #5: cold-user ranking, online P3, admission control and request deadline."""

import threading
import time

import numpy as np

from src.indexing.multi_source import MultiSourceRetriever
from src.indexing.retrievers import CallableRetriever, PopularRetriever
from src.indexing.types import RetrievalSource
from src.reranking.popularity_diversity import PopularityDiversityReranker, RerankingWeights
from src.serving.artifacts import ServingManifest
from src.serving.config import RetrievalConfig, ServingConfig
from src.serving.pipeline import RecommendationPipeline
from src.serving.reranking import P3ServingReranker, load_rerank_metadata, save_rerank_metadata
from src.serving.resources import IdMappings, ServingResources
from src.serving.schemas import FallbackReason, RecommendationRequest

NEWS = [f"N{i}" for i in range(6)]


class RecordingRanker:
    def __init__(self, delay: float = 0.0):
        self.calls: list[int] = []
        self.delay = delay

    def predict(self, user_ids, item_ids, **kwargs):
        self.calls.append(int(np.asarray(user_ids).reshape(-1)[0]))
        time.sleep(self.delay)
        # Prefer lower item ids; items 0..2 are all "sports".
        return -np.asarray(item_ids, dtype=float)


def _pipeline(ranker=None, reranker=None, **config_overrides) -> RecommendationPipeline:
    retrieval = RetrievalConfig.model_validate(
        {
            "min_candidates": 2,
            "target_candidates": 6,
            "max_candidates": 6,
            "sources": {
                "content": {"limit": 6, "weight": 1.0, "timeout_ms": 50},
                "popular": {"limit": 6, "weight": 0.1, "timeout_ms": 50},
            },
        }
    )
    content = CallableRetriever(
        RetrievalSource.CONTENT,
        lambda query, _limit: (
            [(i, 1.0 - 0.1 * i) for i in range(6)] if query.history_item_idxs else []
        ),
    )
    config = ServingConfig(retrieval=retrieval, rerank_limit=6, **config_overrides)
    resources = ServingResources(
        manifest=ServingManifest(
            model_version="test",
            dataset="test",
            git_commit="abc",
            item_mapping_version="v1",
            num_users=1,
            num_items=6,
            artifacts={},
        ),
        mappings=IdMappings(
            user_to_idx={"U1": 0},
            news_to_idx={news: i for i, news in enumerate(NEWS)},
            idx_to_news=dict(enumerate(NEWS)),
        ),
        retriever=MultiSourceRetriever([content, PopularRetriever(list(range(6)))], retrieval),
        ranker=ranker,
        config=config,
        reranker=reranker,
    )
    return RecommendationPipeline(resources)


def _p3() -> P3ServingReranker:
    categories = ["sports", "sports", "sports", "finance", "tech", "travel"]
    return P3ServingReranker(
        PopularityDiversityReranker(
            categories=categories,
            train_click_counts=np.array([100, 90, 80, 5, 3, 1]),
            weights=RerankingWeights(relevance=0.5, diversity=0.4, long_tail=0.1),
        )
    )


def test_unknown_user_with_history_is_ranked_not_degraded():
    ranker = RecordingRanker()
    pipeline = _pipeline(ranker=ranker)
    try:
        response = pipeline.recommend(
            RecommendationRequest(user_id="NEW", history_news_ids=["N5"], top_k=3)
        )
    finally:
        pipeline.resources.close()
    assert ranker.calls == [-1]
    assert response.degraded is False and response.fallback_reason is None
    assert response.cold_user is True
    assert [item.news_id for item in response.recommendations] == ["N0", "N1", "N2"]


def test_unknown_user_without_history_falls_back_to_popularity():
    ranker = RecordingRanker()
    pipeline = _pipeline(ranker=ranker)
    try:
        response = pipeline.recommend(RecommendationRequest(user_id="NEW", top_k=2))
    finally:
        pipeline.resources.close()
    assert ranker.calls == []
    assert response.fallback_reason == FallbackReason.COLD_USER


def test_online_p3_diversifies_only_when_requested():
    pipeline = _pipeline(ranker=RecordingRanker(), reranker=_p3())
    request = {"user_id": "U1", "history_news_ids": ["N5"], "top_k": 3}
    try:
        plain = pipeline.recommend(RecommendationRequest(**request))
        diverse = pipeline.recommend(RecommendationRequest(**request, diversify=True))
    finally:
        pipeline.resources.close()
    assert plain.diversified is False
    assert [item.news_id for item in plain.recommendations] == ["N0", "N1", "N2"]
    assert diverse.diversified is True
    assert diverse.recommendations[0].news_id == "N0"
    assert len({item.news_id for item in diverse.recommendations}) == 3
    assert {"N1", "N2"} - {item.news_id for item in diverse.recommendations}


def test_admission_control_skips_ranker_when_slots_exhausted():
    pipeline = _pipeline(ranker=RecordingRanker(), rank_max_inflight=1)
    slots = pipeline.resources.rank_slots
    assert isinstance(slots, type(threading.BoundedSemaphore(1)))
    slots.acquire()  # simulate an orphaned task still running
    try:
        response = pipeline.recommend(
            RecommendationRequest(user_id="U1", history_news_ids=["N5"], top_k=2)
        )
    finally:
        slots.release()
        pipeline.resources.close()
    assert response.fallback_reason == FallbackReason.RANKER_OVERLOADED
    assert len(response.recommendations) == 2


def test_slot_released_after_slow_task_finishes():
    ranker = RecordingRanker(delay=0.2)
    pipeline = _pipeline(ranker=ranker, rank_max_inflight=1, rank_timeout_ms=10)
    try:
        first = pipeline.recommend(
            RecommendationRequest(user_id="U1", history_news_ids=["N5"], top_k=2)
        )
        assert first.fallback_reason == FallbackReason.RANKER_TIMEOUT
        time.sleep(0.4)
        assert pipeline.resources.rank_slots.acquire(blocking=False)
        pipeline.resources.rank_slots.release()
    finally:
        pipeline.resources.close()


def test_request_deadline_caps_ranker_wait():
    pipeline = _pipeline(ranker=RecordingRanker(delay=0.3), request_deadline_ms=20)
    try:
        started = time.perf_counter()
        response = pipeline.recommend(
            RecommendationRequest(user_id="U1", history_news_ids=["N5"], top_k=2)
        )
        elapsed = time.perf_counter() - started
    finally:
        pipeline.resources.close()
    assert response.fallback_reason == FallbackReason.RANKER_TIMEOUT
    assert elapsed < 0.2


def test_rerank_metadata_roundtrip(tmp_path):
    path = tmp_path / "rerank.npz"
    save_rerank_metadata(path, ["a", "", "b"], np.array([3, 0, 1]))
    categories, counts = load_rerank_metadata(path)
    assert categories == ["a", "", "b"]
    assert counts.tolist() == [3, 0, 1]


def test_explain_returns_mean_branch_weights_when_requested():
    class ExplainingRanker(RecordingRanker):
        def explain(self, user_idx, item_ids, history):
            n = len(item_ids)
            return {"score": np.zeros(n), "w_content": np.full(n, 0.75), "w_cf": np.full(n, 0.25)}

    pipeline = _pipeline(ranker=ExplainingRanker())
    request = {"user_id": "U1", "history_news_ids": ["N5"], "top_k": 3}
    try:
        plain = pipeline.recommend(RecommendationRequest(**request))
        explained = pipeline.recommend(RecommendationRequest(**request, explain=True))
    finally:
        pipeline.resources.close()
    assert plain.branch_weights is None
    assert explained.branch_weights == {"content": 0.75, "cf": 0.25}


def test_build_serving_reranker_supports_ua_p3():
    from src.serving.config import RerankServingConfig
    from src.serving.reranking import build_serving_reranker

    categories = ["sports", "sports", "sports", "finance", "tech", "travel"]
    clicks = np.array([100, 90, 80, 5, 3, 1])
    config = RerankServingConfig(method="ua_p3", calibration=0.05)
    reranker = build_serving_reranker(config, categories, clicks)
    assert reranker.method == "ua_p3"
    ranked = reranker.rerank(np.arange(6), np.linspace(1, 0, 6), 3, history_item_idxs=(0, 3, 4, 5))
    assert sorted(ranked) == list(range(6))
    pipeline = _pipeline(ranker=RecordingRanker(), reranker=reranker)
    try:
        response = pipeline.recommend(
            RecommendationRequest(
                user_id="U1", history_news_ids=["N3", "N4"], top_k=3, diversify=True
            )
        )
    finally:
        pipeline.resources.close()
    assert response.diversified is True


def test_submit_failure_falls_back_and_frees_the_slot():
    pipeline = _pipeline(ranker=RecordingRanker(), rank_max_inflight=1)
    pipeline.resources.ranker_executor.shutdown(wait=True)
    try:
        response = pipeline.recommend(
            RecommendationRequest(user_id="U1", history_news_ids=["N5"], top_k=2)
        )
        assert response.fallback_reason == FallbackReason.RANKER_ERROR
        assert pipeline.resources.rank_slots.acquire(blocking=False)
    finally:
        pipeline.resources.close()


def test_dirty_history_invalid_and_duplicate_ids_handled_gracefully():
    pipeline = _pipeline(ranker=RecordingRanker())
    try:
        invalid_only = pipeline.recommend(
            RecommendationRequest(user_id="UNKNOWN", history_news_ids=["INVALID_ID"], top_k=2)
        )
        deduped = pipeline.recommend(
            RecommendationRequest(user_id="U1", history_news_ids=["N5", "N4", "N5"], top_k=3)
        )
        clean = pipeline.recommend(
            RecommendationRequest(user_id="U1", history_news_ids=["N4", "N5"], top_k=3)
        )
    finally:
        pipeline.resources.close()
    assert invalid_only.fallback_reason == FallbackReason.COLD_USER
    assert len(invalid_only.recommendations) == 2
    assert [r.news_id for r in deduped.recommendations] == [r.news_id for r in clean.recommendations]


def test_promoted_rerank_item_receives_diversified_reason_code():
    from src.serving.schemas import ReasonCode

    pipeline = _pipeline(ranker=RecordingRanker(), reranker=_p3())
    try:
        diverse = pipeline.recommend(
            RecommendationRequest(
                user_id="U1", history_news_ids=["N5"], top_k=3, diversify=True
            )
        )
    finally:
        pipeline.resources.close()
    promoted = [r for r in diverse.recommendations if r.reason_code == ReasonCode.DIVERSIFIED_FOR_YOU]
    assert promoted, "Expected reranker-promoted items to carry DIVERSIFIED_FOR_YOU reason"
    assert all(r.reason_evidence.get("promoted_by_rerank") is True for r in promoted)


def test_top_k_bounds_allow_250_and_reject_non_positive():
    import pytest
    from pydantic import ValidationError

    req = RecommendationRequest(user_id="U1", top_k=250)
    assert req.top_k == 250
    for bad_k in (0, -1, 501):
        with pytest.raises(ValidationError):
            RecommendationRequest(user_id="U1", top_k=bad_k)
