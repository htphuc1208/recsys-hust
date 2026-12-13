"""Candidate-source adapters used by the multi-source retrieval pipeline."""

from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from src.indexing.faiss_index import FaissVectorIndex
from src.indexing.types import RetrievalQuery, RetrievalSource, SourceHits


class Retriever(Protocol):
    source: RetrievalSource

    def retrieve(self, query: RetrievalQuery, limit: int) -> SourceHits: ...


class PopularRetriever:
    source = RetrievalSource.POPULAR

    def __init__(self, ranked_items: Sequence[int], scores: Sequence[float] | None = None):
        if scores is not None and len(scores) != len(ranked_items):
            raise ValueError("popularity scores must align with ranked_items")
        self._ranked_items = np.asarray(ranked_items, dtype=np.int64)
        self._scores = (
            np.asarray(scores, dtype=np.float32)
            if scores is not None
            else 1.0 / np.arange(1, len(self._ranked_items) + 1, dtype=np.float32)
        )

    def retrieve(self, query: RetrievalQuery, limit: int) -> SourceHits:
        if query.allowed_item_mask is not None:
            return SourceHits.build(self._ranked_items, self._scores, query, limit)
        # Over-fetch so filtering seen items still leaves ``limit`` results.
        end = limit + len(query.filter_item_idxs)
        return SourceHits.build(self._ranked_items[:end], self._scores[:end], query, limit)


class VectorRetriever:
    """FAISS retriever whose query vector is supplied by a model adapter."""

    def __init__(
        self,
        source: RetrievalSource,
        index: FaissVectorIndex,
        query_encoder: Callable[[RetrievalQuery], np.ndarray | None],
    ):
        if source == RetrievalSource.POPULAR:
            raise ValueError("VectorRetriever does not support the popular source")
        self.source = source
        self._index = index
        self._query_encoder = query_encoder

    def retrieve(self, query: RetrievalQuery, limit: int) -> SourceHits:
        vector = self._query_encoder(query)
        if vector is None:
            return SourceHits()

        arr = np.asarray(vector, dtype=np.float32)
        if arr.size == 0:
            return SourceHits()

        # Ask for additional neighbors because seen-item filtering happens after ANN search.
        # Temporal/catalog availability is applied inside FAISS via IDSelectorBitmap.
        search_limit = min(
            self._index.metadata.num_items,
            limit + len(query.filter_item_idxs),
        )
        result = self._index.search(
            arr,
            search_limit,
            allowed_mask=query.allowed_item_mask,
        )
        if result.item_ids.shape[0] <= 1:
            return SourceHits.build(result.item_ids[0], result.scores[0], query, limit)

        # Multi-interest union: keep the highest inner-product / cosine score across all M queries.
        flat_ids = result.item_ids.reshape(-1)
        flat_scores = result.scores.reshape(-1)
        valid = flat_ids >= 0
        best_by_item: dict[int, float] = {}
        for item_id, score in zip(
            flat_ids[valid].tolist(), flat_scores[valid].tolist(), strict=True
        ):
            prev = best_by_item.get(item_id)
            if prev is None or score > prev:
                best_by_item[item_id] = score
        if not best_by_item:
            return SourceHits()
        merged_items = np.fromiter(best_by_item.keys(), dtype=np.int64, count=len(best_by_item))
        merged_scores = np.fromiter(best_by_item.values(), dtype=np.float32, count=len(best_by_item))
        order = np.lexsort((merged_items, -merged_scores))
        return SourceHits.build(merged_items[order], merged_scores[order], query, limit)


class CallableRetriever:
    """Adapter for sequential or future retrieval models returning item-score pairs."""

    def __init__(
        self,
        source: RetrievalSource,
        retrieve_fn: Callable[[RetrievalQuery, int], Sequence[tuple[int, float]]],
    ):
        self.source = source
        self._retrieve_fn = retrieve_fn

    def retrieve(self, query: RetrievalQuery, limit: int) -> SourceHits:
        pairs = list(self._retrieve_fn(query, limit))
        if not pairs:
            return SourceHits()
        item_ids, scores = zip(*pairs, strict=True)
        return SourceHits.build(item_ids, scores, query, limit)
