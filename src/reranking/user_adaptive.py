"""UA-P3: User-Adaptive, Calibrated responsible re-ranking.

Static P3 pushes every user towards diversity with the same strength, which hurts
focused readers (one dominant category) and under-serves explorers. UA-P3 adapts the
trade-off per user from the normalized entropy of the categories they have read and adds
a calibration term (Steck, RecSys 2018) that keeps the list's category mix close to the
user's own mix.

Greedy selection, at every step for each remaining candidate ``i``::

    score(i) = rel(u) * r_i + div(u) * d_i + tail(u) * t_i + cal(u) * c_i

* ``r_i``  relevance min-max normalized inside the pool,
* ``d_i``  1 if the category is not in the list yet (P3 diversity),
* ``t_i``  long-tail novelty ``1 - log1p(clicks) / log1p(max clicks)`` (train clicks only),
* ``c_i``  calibration gain: ``-KL(p_u || q~(S ∪ {i}))`` min-max normalized over the
           remaining candidates, with ``q~ = (1 - alpha) q + alpha p_u``.

Per-user weights, with ``H = H_norm(u)`` in [0, 1] (0.5 when the history is empty)::

    div(u)  = beta0  * 2H              (explorers get up to 2x, focused readers ~0)
    tail(u) = gamma0 * (0.5 + H)
    cal(u)  = lambda0                  (only when the user has a category profile)
    rel(u)  = 1 - div(u) - tail(u) - cal(u)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.reranking.popularity_diversity import RerankingWeights


@dataclass(frozen=True)
class UserAdaptiveWeights:
    relevance: float
    diversity: float
    long_tail: float
    calibration: float
    entropy: float


def category_distribution(
    categories: list[str], item_ids: list[int] | np.ndarray, vocabulary: dict[str, int]
) -> np.ndarray:
    """Normalized category histogram of ``item_ids`` (empty -> zeros)."""
    counts = np.zeros(len(vocabulary), dtype=np.float64)
    for item in item_ids:
        item = int(item)
        if 0 <= item < len(categories):
            index = vocabulary.get(categories[item])
            if index is not None:
                counts[index] += 1.0
    total = counts.sum()
    return counts / total if total > 0 else counts


def normalized_entropy(distribution: np.ndarray) -> float:
    support = distribution[distribution > 0]
    if support.size <= 1:
        return 0.0
    entropy = float(-(support * np.log(support)).sum())
    return entropy / float(np.log(distribution.size))


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / np.maximum(q[mask], eps))))


class UserAdaptiveReranker:
    """Greedy UA-P3 reranker; drop-in replacement for ``PopularityDiversityReranker``."""

    method = "ua_p3"

    def __init__(
        self,
        categories: list[str],
        train_click_counts: np.ndarray,
        base_weights: RerankingWeights | None = None,
        calibration_weight: float = 0.10,
        calibration_alpha: float = 0.01,
        default_entropy: float = 0.5,
        entropy_shrinkage: float = 0.0,
        top_k: int = 20,
        adaptive: bool = True,
    ) -> None:
        counts = np.asarray(train_click_counts, dtype=np.int64)
        if counts.ndim != 1 or counts.size != len(categories):
            raise ValueError("categories và train_click_counts phải cùng chiều dài.")
        if not 0.0 <= calibration_weight < 1.0:
            raise ValueError("calibration_weight phải thuộc [0, 1).")
        if not 0.0 < calibration_alpha < 1.0:
            raise ValueError("calibration_alpha phải thuộc (0, 1).")
        if float(entropy_shrinkage) < 0.0:
            raise ValueError("entropy_shrinkage phải >= 0.")
        self.categories = [str(category or "") for category in categories]
        self.train_click_counts = counts
        self.vocabulary = {
            name: index for index, name in enumerate(sorted({c for c in self.categories if c}))
        }
        self.item_category_index = np.asarray(
            [self.vocabulary.get(category, -1) for category in self.categories], dtype=np.int64
        )
        self.base_weights = base_weights or RerankingWeights(0.80, 0.15, 0.05)
        self.calibration_weight = float(calibration_weight)
        self.calibration_alpha = float(calibration_alpha)
        self.default_entropy = float(default_entropy)
        self.entropy_shrinkage = float(entropy_shrinkage)
        self.top_k = top_k
        self.adaptive = adaptive
        maximum = int(counts.max()) if counts.size else 0
        self.long_tail_scores = (
            np.ones(counts.size, dtype=np.float64)
            if maximum == 0
            else 1.0 - np.log1p(counts) / np.log1p(maximum)
        )

    # ------------------------------------------------------------------
    def user_profile(self, history_item_idxs: list[int] | tuple[int, ...] | None) -> np.ndarray:
        return category_distribution(self.categories, history_item_idxs or [], self.vocabulary)

    def user_weights(
        self, profile: np.ndarray, history_length: int | None = None
    ) -> UserAdaptiveWeights:
        has_profile = bool(profile.sum() > 0)
        if has_profile:
            raw_entropy = normalized_entropy(profile)
            if self.entropy_shrinkage > 0.0 and history_length is not None:
                n = max(0, int(history_length))
                m = self.entropy_shrinkage
                entropy = (n * raw_entropy + m * self.default_entropy) / (n + m)
            else:
                entropy = raw_entropy
        else:
            entropy = self.default_entropy
        beta0, gamma0 = self.base_weights.diversity, self.base_weights.long_tail
        if self.adaptive:
            diversity = beta0 * 2.0 * entropy
            long_tail = gamma0 * (0.5 + entropy)
        else:
            diversity, long_tail = beta0, gamma0
        calibration = self.calibration_weight if has_profile else 0.0
        relevance = 1.0 - diversity - long_tail - calibration
        if relevance < 0.0:
            scale = 1.0 / (diversity + long_tail + calibration)
            diversity, long_tail, calibration = (
                diversity * scale,
                long_tail * scale,
                calibration * scale,
            )
            relevance = 0.0
        return UserAdaptiveWeights(relevance, diversity, long_tail, calibration, entropy)

    # ------------------------------------------------------------------
    def rerank(
        self,
        candidate_item_idxs: list[int] | np.ndarray,
        relevance_scores: list[float] | np.ndarray,
        top_k: int | None = None,
        history_item_idxs: list[int] | tuple[int, ...] | None = None,
    ) -> list[int]:
        """Return every candidate; the first ``top_k`` are chosen greedily by UA-P3."""
        items = np.asarray(candidate_item_idxs, dtype=np.int64).reshape(-1)
        scores = np.asarray(relevance_scores, dtype=np.float64).reshape(-1)
        if items.size != scores.size:
            raise ValueError("Số ứng viên và điểm dự đoán không khớp.")
        if items.size == 0:
            return []
        if len(set(items.tolist())) != items.size:
            raise ValueError("Danh sách ứng viên chứa item_idx trùng lặp.")
        if np.any(items < 0) or np.any(items >= len(self.categories)):
            raise ValueError("Có item_idx nằm ngoài danh mục metadata.")
        if not np.all(np.isfinite(scores)):
            raise ValueError("Điểm relevance chứa NaN hoặc vô cực.")
        limit = min(int(top_k if top_k is not None else self.top_k), items.size)
        if limit <= 0:
            raise ValueError("top_k phải lớn hơn 0.")

        baseline = np.argsort(-scores, kind="stable")
        profile = self.user_profile(history_item_idxs)
        valid_history_count = sum(
            1
            for item in (history_item_idxs or ())
            if 0 <= int(item) < len(self.categories) and self.item_category_index[int(item)] >= 0
        )
        weights = self.user_weights(profile, history_length=valid_history_count)

        spread = scores.max() - scores.min()
        relevance = (scores - scores.min()) / spread if spread > 0 else np.ones(items.size)
        novelty = self.long_tail_scores[items]
        category_index = self.item_category_index[items]
        num_categories = len(self.vocabulary)

        selected: list[int] = []
        selected_counts = np.zeros(num_categories, dtype=np.float64)
        remaining = list(baseline)  # baseline order resolves exact ties
        use_calibration = weights.calibration > 0.0 and num_categories > 0
        for step in range(limit):
            rem = np.asarray(remaining, dtype=np.int64)
            rem_categories = category_index[rem]
            known = rem_categories >= 0
            diversity = np.zeros(rem.size)
            diversity[known] = (selected_counts[rem_categories[known]] == 0).astype(np.float64)
            combined = (
                weights.relevance * relevance[rem]
                + weights.diversity * diversity
                + weights.long_tail * novelty[rem]
            )
            if use_calibration:
                combined += weights.calibration * self._calibration_gain(
                    profile, selected_counts, rem_categories, step + 1
                )
            best = int(np.argmax(combined))  # first max -> stable w.r.t. baseline order
            chosen = remaining.pop(best)
            selected.append(chosen)
            if category_index[chosen] >= 0:
                selected_counts[category_index[chosen]] += 1.0

        chosen_items = [int(items[index]) for index in selected]
        chosen_set = set(chosen_items)
        trailing = [int(items[index]) for index in baseline if int(items[index]) not in chosen_set]
        return chosen_items + trailing

    def _calibration_gain(
        self,
        profile: np.ndarray,
        selected_counts: np.ndarray,
        candidate_categories: np.ndarray,
        list_size: int,
    ) -> np.ndarray:
        """Normalized ``-KL(p_u || q~)`` if each candidate were appended to the list."""
        alpha = self.calibration_alpha
        unique = np.unique(candidate_categories)
        kl_by_category: dict[int, float] = {}
        for category in unique.tolist():
            counts = selected_counts.copy()
            if category >= 0:
                counts[category] += 1.0
            q = counts / list_size
            q_tilde = (1.0 - alpha) * q + alpha * profile
            kl_by_category[category] = kl_divergence(profile, q_tilde)
        gains = -np.asarray([kl_by_category[c] for c in candidate_categories.tolist()])
        spread = gains.max() - gains.min()
        return (gains - gains.min()) / spread if spread > 0 else np.zeros_like(gains)


def category_miscalibration_kl(
    categories: list[str],
    history_item_idxs: list[int] | tuple[int, ...],
    recommended_item_idxs: list[int],
    vocabulary: dict[str, int],
    alpha: float = 0.01,
) -> float | None:
    """Steck's C_KL between history and top-K category mixes (None for empty history)."""
    profile = category_distribution(categories, history_item_idxs, vocabulary)
    if profile.sum() == 0:
        return None
    recommended = category_distribution(categories, recommended_item_idxs, vocabulary)
    return kl_divergence(profile, (1.0 - alpha) * recommended + alpha * profile)
