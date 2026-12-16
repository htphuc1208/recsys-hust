"""Dự đoán ứng viên MIND và giữ đầy đủ vị trí để nộp leaderboard."""

from __future__ import annotations

import inspect
from collections import Counter
from dataclasses import dataclass

import numpy as np

from src.models.base import BaseRecommender
from src.reranking.pipeline import RerankingPipeline
from src.submission.ranking import positions_to_ranks


@dataclass
class RankResult:
    ranks: list[int]
    unknown_candidates: int = 0
    p3_fallback_reason: str | None = None


def _scores_to_rank_result(
    *,
    item_ids: np.ndarray,
    known_positions: np.ndarray,
    unknown_positions: np.ndarray,
    scores: np.ndarray,
    history_item_idxs: list[int] | None,
    reranker: RerankingPipeline | None,
) -> RankResult:
    if known_positions.size:
        scores_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
        if scores_arr.size != known_positions.size or not np.all(np.isfinite(scores_arr)):
            raise ValueError("Model trả số score sai hoặc chứa NaN/Inf.")
        baseline_order = np.argsort(-scores_arr, kind="stable")
        ordered_known = known_positions[baseline_order].tolist()
    else:
        scores_arr = np.empty(0, dtype=np.float64)
        ordered_known = []

    reason = None
    if reranker is not None and known_positions.size:
        known_ids = item_ids[known_positions].tolist()
        if len(set(known_ids)) != len(known_ids):
            reason = "DUPLICATE_CANDIDATE_ITEM_IDS"
        else:
            params = inspect.signature(reranker.rerank).parameters
            if "history_item_idxs" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                reordered_ids = reranker.rerank(
                    known_ids, scores_arr, history_item_idxs=history_item_idxs
                )
            else:
                reordered_ids = reranker.rerank(known_ids, scores_arr)
            if Counter(reordered_ids) != Counter(known_ids):
                raise ValueError("P3 thay đổi tập ứng viên; không thể xuất submission hợp lệ.")
            index_by_id = {
                item_id: int(known_positions[pos]) for pos, item_id in enumerate(known_ids)
            }
            ordered_known = [index_by_id[item_id] for item_id in reordered_ids]

    order = ordered_known + unknown_positions.tolist()
    return RankResult(
        ranks=positions_to_ranks(order, int(item_ids.size)),
        unknown_candidates=int(unknown_positions.size),
        p3_fallback_reason=reason,
    )


def infer_ranks(
    model: BaseRecommender,
    *,
    user_idx: int,
    candidate_item_idxs: list[int],
    history_item_idxs: list[int] | None,
    reranker: RerankingPipeline | None = None,
    impression_time: int | None = None,
) -> RankResult:
    """Không bỏ candidate âm: đưa item chưa mapping xuống cuối, vẫn đủ rank.

    P3 không nhận candidate ID trùng. Trường hợp đó dùng stable baseline và
    ghi rõ fallback; không tự loại trùng vì Microsoft kiểm tra theo vị trí.
    """
    item_ids = np.asarray(candidate_item_idxs, dtype=np.int64).reshape(-1)
    if item_ids.size == 0:
        raise ValueError("Một impression không có candidate.")
    known_positions = np.flatnonzero(item_ids >= 0)
    unknown_positions = np.flatnonzero(item_ids < 0)

    if known_positions.size:
        scores = np.asarray(
            model.predict(
                np.array([int(user_idx)], dtype=np.int64),
                item_ids[known_positions],
                history_item_idxs=history_item_idxs or [],
                **({} if impression_time is None else {"impression_time": impression_time}),
            ),
            dtype=np.float64,
        ).reshape(-1)
    else:
        scores = np.empty(0, dtype=np.float64)

    return _scores_to_rank_result(
        item_ids=item_ids,
        known_positions=known_positions,
        unknown_positions=unknown_positions,
        scores=scores,
        history_item_idxs=history_item_idxs,
        reranker=reranker,
    )


def infer_ranks_batch(
    model: BaseRecommender,
    rows: list[tuple[int, list[int], list[int] | None, int | None]],
    *,
    reranker: RerankingPipeline | None = None,
    predict_batch_size: int = 64,
) -> list[RankResult]:
    """Chấm điểm theo lô nếu model hỗ trợ `predict_batch`, vẫn giữ nguyên kết quả từng hàng."""
    if not rows:
        return []
    predict_batch_fn = getattr(model, "predict_batch", None)
    if not callable(predict_batch_fn):
        return [
            infer_ranks(
                model,
                user_idx=user_idx,
                candidate_item_idxs=candidate_items,
                history_item_idxs=history_items,
                reranker=reranker,
                impression_time=impression_time,
            )
            for user_idx, candidate_items, history_items, impression_time in rows
        ]

    parsed: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[int] | None]] = []
    batch_indices: list[int] = []
    batch_histories: list[list[int]] = []
    batch_candidates: list[np.ndarray] = []

    for idx, (_user_idx, candidate_items, history_items, _impression_time) in enumerate(rows):
        item_ids = np.asarray(candidate_items, dtype=np.int64).reshape(-1)
        if item_ids.size == 0:
            raise ValueError("Một impression không có candidate.")
        known_positions = np.flatnonzero(item_ids >= 0)
        unknown_positions = np.flatnonzero(item_ids < 0)
        parsed.append((item_ids, known_positions, unknown_positions, history_items))
        if known_positions.size:
            batch_indices.append(idx)
            batch_histories.append(history_items or [])
            batch_candidates.append(item_ids[known_positions])

    scored_by_idx: dict[int, np.ndarray] = {}
    if batch_indices:
        batched_scores = predict_batch_fn(
            batch_histories,
            batch_candidates,
            batch_size=predict_batch_size,
        )
        if len(batched_scores) != len(batch_indices):
            raise ValueError("Model trả số lượng batch score sai.")
        for orig_idx, scores in zip(batch_indices, batched_scores, strict=True):
            scored_by_idx[orig_idx] = np.asarray(scores, dtype=np.float64)

    results: list[RankResult] = []
    for idx, (item_ids, known_positions, unknown_positions, history_items) in enumerate(parsed):
        scores = scored_by_idx.get(idx, np.empty(0, dtype=np.float64))
        results.append(
            _scores_to_rank_result(
                item_ids=item_ids,
                known_positions=known_positions,
                unknown_positions=unknown_positions,
                scores=scores,
                history_item_idxs=history_items,
                reranker=reranker,
            )
        )
    return results
