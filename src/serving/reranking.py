"""Online responsible re-ranking stage (closes the 5-stage serving architecture).

The bundle ships ``rerank_metadata.npz`` (item category per ``item_idx`` + train click
counts). At request time the ranked head is re-ordered by P3 (static weights) or UA-P3
(user-adaptive, see ``src.reranking.user_adaptive``) when the request asks for it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.reranking.popularity_diversity import PopularityDiversityReranker, RerankingWeights
from src.serving.config import RerankServingConfig


class ServingReranker(Protocol):
    method: str

    def rerank(
        self,
        item_ids: np.ndarray,
        scores: np.ndarray,
        top_k: int,
        history_item_idxs: tuple[int, ...] = (),
    ) -> list[int]: ...


class P3ServingReranker:
    """Static P3 (relevance + category diversity + long-tail) — history independent."""

    method = "p3"

    def __init__(self, reranker: PopularityDiversityReranker):
        self.reranker = reranker

    def rerank(
        self,
        item_ids: np.ndarray,
        scores: np.ndarray,
        top_k: int,
        history_item_idxs: tuple[int, ...] = (),
    ) -> list[int]:
        del history_item_idxs
        return self.reranker.rerank(item_ids, scores, top_k=top_k)


def save_rerank_metadata(path: str | Path, categories: list[str], click_counts: np.ndarray) -> None:
    np.savez_compressed(
        path,
        categories=np.asarray(categories, dtype=np.str_),
        click_counts=np.asarray(click_counts, dtype=np.int64),
    )


def load_rerank_metadata(path: str | Path) -> tuple[list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        categories = [str(value) for value in payload["categories"].tolist()]
        click_counts = payload["click_counts"].astype(np.int64)
    if len(categories) != click_counts.size:
        raise ValueError("rerank metadata categories/click_counts length mismatch")
    return categories, click_counts


def build_serving_reranker(
    config: RerankServingConfig, categories: list[str], click_counts: np.ndarray
) -> Any:
    weights = RerankingWeights(
        relevance=config.relevance, diversity=config.diversity, long_tail=config.long_tail
    )
    if config.method == "ua_p3":
        from src.reranking.user_adaptive import UserAdaptiveReranker

        return UserAdaptiveReranker(
            categories=categories,
            train_click_counts=click_counts,
            base_weights=weights,
            calibration_weight=config.calibration,
            entropy_shrinkage=config.entropy_shrinkage,
        )
    base = PopularityDiversityReranker(
        categories=categories, train_click_counts=click_counts, weights=weights, top_k=20
    )
    return P3ServingReranker(base)


def build_calibrated_reranker(
    categories: list[str],
    click_counts: np.ndarray,
    *,
    calibration_weight: float = 0.10,
    entropy_shrinkage: float = 5.0,
) -> Any:
    """Calibrated-Only post-ranker (relevance=1.0, cal=0.10 — highest NDCG@10=0.4443)."""
    from src.reranking.user_adaptive import UserAdaptiveReranker

    return UserAdaptiveReranker(
        categories=categories,
        train_click_counts=click_counts,
        base_weights=RerankingWeights(relevance=1.0, diversity=0.0, long_tail=0.0),
        calibration_weight=calibration_weight,
        entropy_shrinkage=entropy_shrinkage,
        adaptive=False,
    )
