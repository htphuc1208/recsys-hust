"""Two-stage online recommendation pipeline."""

import time
from concurrent.futures import TimeoutError

import numpy as np

from src.indexing.types import RetrievalQuery, RetrievalSource
from src.serving.reasons import reason_for
from src.serving.resources import ServingResources
from src.serving.schemas import (
    FallbackReason,
    ReasonCode,
    RecommendationRequest,
    RecommendationResponse,
    RecommendedItem,
)


class RecommendationPipeline:
    def __init__(self, resources: ServingResources):
        self.resources = resources

    def recommend(self, request: RecommendationRequest) -> RecommendationResponse:
        start = time.perf_counter()
        mappings = self.resources.mappings
        user_idx = mappings.user_to_idx.get(request.user_id) if request.user_id else None
        seen_history: set[int] = set()
        dedup_rev: list[int] = []
        for news_id in reversed(request.history_news_ids):
            idx = mappings.news_to_idx.get(news_id)
            if idx is not None and idx not in seen_history:
                seen_history.add(idx)
                dedup_rev.append(idx)
        history = tuple(reversed(dedup_rev))
        filter_items = frozenset(history) if request.filter_seen else frozenset()
        query = RetrievalQuery(
            user_idx=user_idx,
            history_item_idxs=history,
            filter_item_idxs=filter_items,
            context=request.context.model_dump(exclude_none=True),
        )
        retrieval = self.resources.retriever.retrieve(query)
        scores = retrieval.scores.copy()
        ranking_positions = np.arange(len(retrieval))
        ranker_failed = False
        ranker_timed_out = False
        ranker_overloaded = False

        config = self.resources.config
        rerank_limit = config.rerank_limit if config is not None else 200
        rank_timeout_s = config.rank_timeout_ms / 1000.0 if config is not None else 0.1
        if config is not None and config.request_deadline_ms is not None:
            # Whole-request budget: the ranker only gets what retrieval left over.
            remaining = config.request_deadline_ms / 1000.0 - (time.perf_counter() - start)
            rank_timeout_s = min(rank_timeout_s, remaining)

        # Unknown users are still ranked from the history they send (session cold start);
        # only a request with neither identity nor history skips the model.
        can_rank = user_idx is not None or bool(history)
        cached_explain: dict[str, np.ndarray] | None = None
        if self.resources.ranker is not None and can_rank and len(retrieval):
            # Retrieval output is already sorted by fused score; rerank only its head.
            item_ids = retrieval.item_ids[: max(rerank_limit, request.top_k)]
            slots = self.resources.rank_slots
            if rank_timeout_s <= 0:
                ranker_timed_out = True
            elif slots is not None and not slots.acquire(blocking=False):
                ranker_overloaded = True
            else:
                assert self.resources.ranker_executor is not None
                ranker_scores, cached_explain, ranker_timed_out, ranker_failed = self._run_ranker(
                    user_idx,
                    item_ids,
                    history,
                    query.context,
                    rank_timeout_s,
                    slots,
                    want_explain=request.explain,
                )
                if ranker_scores is not None:
                    scores[: len(item_ids)] = ranker_scores
                    # Model scores and RRF scores have unrelated scales. Once ranking
                    # succeeds, select only among candidates scored by the model.
                    ranking_positions = np.arange(len(item_ids))

        order = np.lexsort((retrieval.item_ids[ranking_positions], -scores[ranking_positions]))
        ranked_positions = ranking_positions[order]
        top_positions, diversified, active_rerank_mode = self._select_top(
            request, retrieval.item_ids, scores, ranked_positions, history
        )
        reader_profile = self._reader_profile(history, active_rerank_mode)
        ranked = [retrieval.candidate(int(position)) for position in top_positions]
        branch_weights = None
        ranker_succeeded = not (ranker_failed or ranker_timed_out or ranker_overloaded)
        if request.explain and ranker_succeeded and can_rank and len(top_positions):
            if cached_explain is not None:
                branch_weights = {
                    key[2:]: round(float(np.mean(value[top_positions])), 4)
                    for key, value in cached_explain.items()
                    if key.startswith("w_")
                }
            else:
                branch_weights = self._explain(user_idx, retrieval.item_ids[top_positions], history)
        matched_history: list[int] | None = None
        explain_history = getattr(self.resources.ranker, "explain_top_history", None)
        if ranker_succeeded and history and ranked and callable(explain_history):
            try:
                matched_history = explain_history(history, [c.item_idx for c in ranked])
            except Exception:  # noqa: BLE001 - best-effort grounding
                matched_history = None
        pre_rerank_rank: dict[int, int] = (
            {int(pos): rank for rank, pos in enumerate(ranked_positions, start=1)}
            if diversified
            else {}
        )
        recommendations: list[RecommendedItem] = []
        for idx_in_top, (position, candidate) in enumerate(
            zip(top_positions, ranked, strict=True)
        ):
            news_id = mappings.idx_to_news.get(candidate.item_idx)
            if news_id is None:
                continue
            reason_code, evidence = reason_for(candidate)
            if diversified:
                orig_rank = pre_rerank_rank.get(int(position))
                if orig_rank is not None and orig_rank > request.top_k:
                    reason_code = ReasonCode.DIVERSIFIED_FOR_YOU
                    evidence = dict(evidence)
                    evidence["promoted_by_rerank"] = True
                    evidence["pre_rerank_rank"] = orig_rank
                    evidence["rerank_mode"] = active_rerank_mode
            if matched_history is not None and idx_in_top < len(matched_history):
                matched_raw = matched_history[idx_in_top]
                if matched_raw is not None:
                    matched_item = int(matched_raw)
                    matched_news_id = mappings.idx_to_news.get(matched_item)
                    if matched_item >= 0 and matched_news_id is not None:
                        evidence = dict(evidence)
                        evidence["matched_history_news_id"] = matched_news_id
            recommendations.append(
                RecommendedItem(
                    news_id=news_id,
                    score=float(scores[position]),
                    rank=len(recommendations) + 1,
                    reason_code=reason_code,
                    reason_evidence=evidence,
                )
            )

        fallback_reason = None
        if ranker_timed_out:
            fallback_reason = FallbackReason.RANKER_TIMEOUT
        elif ranker_overloaded:
            fallback_reason = FallbackReason.RANKER_OVERLOADED
        elif ranker_failed:
            fallback_reason = FallbackReason.RANKER_ERROR
        elif any(reason == "timeout" for reason in retrieval.failed_sources.values()):
            fallback_reason = FallbackReason.RETRIEVER_TIMEOUT
        elif retrieval.failed_sources:
            fallback_reason = FallbackReason.RETRIEVER_ERROR
        elif user_idx is None and not history:
            fallback_reason = FallbackReason.COLD_USER

        has_personalized_source = any(
            any(source != RetrievalSource.POPULAR for source in candidate.sources)
            for candidate in ranked
        )
        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=recommendations,
            model_version=self.resources.manifest.model_version,
            strategy="hybrid" if has_personalized_source else "popular",
            degraded=fallback_reason is not None,
            fallback_reason=fallback_reason,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            cold_user=user_idx is None,
            diversified=diversified,
            rerank_mode=active_rerank_mode,
            reader_profile=reader_profile,
            branch_weights=branch_weights,
        )

    def _explain(
        self, user_idx: int | None, item_ids: np.ndarray, history: tuple[int, ...]
    ) -> dict[str, float] | None:
        explain = getattr(self.resources.ranker, "explain", None)
        if not callable(explain):
            return None
        try:
            output = explain(user_idx if user_idx is not None else -1, item_ids, list(history))
        except Exception:  # noqa: BLE001 - explanations are best-effort
            return None
        return {
            key[2:]: round(float(np.mean(value)), 4)
            for key, value in output.items()
            if key.startswith("w_")
        }

    def _run_ranker(
        self,
        user_idx: int | None,
        item_ids: np.ndarray,
        history: tuple[int, ...],
        context: dict,
        timeout_s: float,
        slots,
        *,
        want_explain: bool = False,
    ) -> tuple[np.ndarray | None, dict[str, np.ndarray] | None, bool, bool]:
        """Return (scores or None, explain or None, timed_out, failed); never leaks a slot."""
        assert self.resources.ranker is not None and self.resources.ranker_executor is not None
        ranker = self.resources.ranker
        use_combined_explain = want_explain and hasattr(ranker, "explain") and hasattr(ranker, "gate")

        def _score() -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
            if use_combined_explain:
                output = ranker.explain(
                    user_idx if user_idx is not None else -1,
                    item_ids,
                    list(history),
                    context=context,
                )
                return np.asarray(output["score"], dtype=np.float64), output
            raw = ranker.predict(
                np.array([user_idx if user_idx is not None else -1], dtype=np.int64),
                item_ids,
                history_item_idxs=list(history),
                context=context,
            )
            return np.asarray(raw, dtype=np.float64), None

        try:
            future = self.resources.ranker_executor.submit(_score)
        except Exception:  # noqa: BLE001 - e.g. executor shut down: fall back, free the slot
            if slots is not None:
                slots.release()
            return None, None, False, True
        if slots is not None:
            # Released when the task really ends (or is cancelled while queued), even if
            # this request already moved on to the fallback.
            future.add_done_callback(lambda _future: slots.release())
        try:
            ranker_scores, explain_output = future.result(timeout=timeout_s)
            if len(ranker_scores) != len(item_ids) or not np.isfinite(ranker_scores).all():
                raise ValueError("ranker returned invalid scores")
            return ranker_scores, explain_output, False, False
        except TimeoutError:
            # Drop it if still queued so an overloaded pool doesn't build a backlog.
            future.cancel()
            return None, None, True, False
        except Exception:  # noqa: BLE001 - fused retrieval score is the safe fallback
            return None, None, False, True

    def _select_top(
        self,
        request: RecommendationRequest,
        item_ids: np.ndarray,
        scores: np.ndarray,
        ranked_positions: np.ndarray,
        history: tuple[int, ...],
    ) -> tuple[np.ndarray, bool, str]:
        """Take the top-k positions, optionally re-ranked by calibrated or UA-P3 stage."""
        top_k = request.top_k
        config = self.resources.config
        default_on = config.reranking.default_on if config is not None else False
        if request.rerank_mode is not None:
            mode = request.rerank_mode
        else:
            wants = request.diversify if request.diversify is not None else default_on
            mode = "ua_p3" if wants else "off"
        if mode == "off" or len(ranked_positions) < 2:
            return ranked_positions[:top_k], False, "off"
        reranker = (
            self.resources.calibrated_reranker
            if mode == "calibrated"
            else self.resources.reranker
        )
        if reranker is None:
            return ranked_positions[:top_k], False, "off"
        pool_size = config.reranking.pool_size if config is not None else 50
        pool = ranked_positions[: max(pool_size, top_k)]
        try:
            ordered_items = reranker.rerank(
                item_ids[pool], scores[pool], min(top_k, len(pool)), history_item_idxs=history
            )
        except Exception:  # noqa: BLE001 - never fail a request because of re-ranking
            return ranked_positions[:top_k], False, "off"
        position_of = {int(item_ids[position]): int(position) for position in pool}
        chosen = np.asarray([position_of[int(item)] for item in ordered_items[:top_k]])
        return chosen.astype(np.int64), True, mode

    def _reader_profile(
        self, history: tuple[int, ...], active_mode: str
    ) -> dict[str, object] | None:
        if not history:
            return None
        inspector = (
            self.resources.calibrated_reranker
            if active_mode == "calibrated" and self.resources.calibrated_reranker is not None
            else self.resources.reranker
        )
        if inspector is None or not hasattr(inspector, "user_profile"):
            return None
        try:
            from src.reranking.user_adaptive import normalized_entropy

            profile = inspector.user_profile(history)
            if float(profile.sum()) <= 0.0:
                return None
            raw_h = float(normalized_entropy(profile))
            weights = inspector.user_weights(profile, history_length=len(history))
            segment = (
                "focused" if raw_h < (1.0 / 3.0) else ("medium" if raw_h < (2.0 / 3.0) else "broad")
            )
            return {
                "history_length": len(history),
                "raw_entropy": round(raw_h, 4),
                "smoothed_entropy": round(float(weights.entropy), 4),
                "segment": segment,
                "weights": {
                    "relevance": round(float(weights.relevance), 3),
                    "diversity": round(float(weights.diversity), 3),
                    "long_tail": round(float(weights.long_tail), 3),
                    "calibration": round(float(weights.calibration), 3),
                },
            }
        except Exception:  # noqa: BLE001 - diagnostic metadata only
            return None
