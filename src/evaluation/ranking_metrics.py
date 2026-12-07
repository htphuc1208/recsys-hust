import numpy as np


def hit_rate_at_k(recommendations: list[int], ground_truth: set[int], k: int) -> float:
    """Hit Rate @ K."""
    top_k_recs = recommendations[:k]
    return 1.0 if any(item in ground_truth for item in top_k_recs) else 0.0


def recall_at_k(recommendations: list[int], ground_truth: set[int], k: int) -> float:
    """Recall @ K."""
    if not ground_truth:
        return 0.0
    top_k_recs = recommendations[:k]
    hits = sum(1 for item in top_k_recs if item in ground_truth)
    return hits / len(ground_truth)


def mrr_at_k(recommendations: list[int], ground_truth: set[int], k: int) -> float:
    """Mean Reciprocal Rank @ K."""
    top_k_recs = recommendations[:k]
    for rank, item in enumerate(top_k_recs, start=1):
        if item in ground_truth:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(recommendations: list[int], ground_truth: set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ K with binary relevance."""
    if not ground_truth:
        return 0.0

    top_k_recs = recommendations[:k]
    dcg = 0.0
    for rank, item in enumerate(top_k_recs, start=1):
        if item in ground_truth:
            dcg += 1.0 / np.log2(rank + 1)

    # Ideal DCG
    ideal_hits = min(len(ground_truth), k)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return dcg / idcg if idcg > 0 else 0.0


def compute_ranking_metrics(
    recommendations: dict[int, list[int]],
    ground_truth: dict[int, set[int]],
    k_list: list[int] | None = None,
) -> dict[str, float]:
    """Compute mean ranking metrics across all users."""
    if k_list is None:
        k_list = [5, 10, 20]
    results: dict[str, list[float]] = {}
    for k in k_list:
        results[f"NDCG@{k}"] = []
        results[f"Recall@{k}"] = []
        results[f"HitRate@{k}"] = []
        results[f"MRR@{k}"] = []

    for user_id, true_items in ground_truth.items():
        if not true_items:
            continue
        user_recs = recommendations.get(user_id, [])
        for k in k_list:
            results[f"NDCG@{k}"].append(ndcg_at_k(user_recs, true_items, k))
            results[f"Recall@{k}"].append(recall_at_k(user_recs, true_items, k))
            results[f"HitRate@{k}"].append(hit_rate_at_k(user_recs, true_items, k))
            results[f"MRR@{k}"].append(mrr_at_k(user_recs, true_items, k))

    return {metric: float(np.mean(vals)) if vals else 0.0 for metric, vals in results.items()}


# --- Official MIND benchmark metrics (msnews/MIND evaluate.py) -----------------------
# The leaderboard averages, over impressions, AUC, MRR, nDCG@5 and nDCG@10 computed on the
# impression's own candidate list. MIND's MRR is *not* MRR@k of the first hit: it averages
# the reciprocal rank of *every* clicked candidate over the full list.


def auc_score(scores: np.ndarray | list[float], labels: np.ndarray | list[int]) -> float:
    """ROC AUC with average ranks for ties (= sklearn ``roc_auc_score``).

    Returns 0.5 when the impression has only one class (MIND impressions always have
    both a click and a non-click, so this only guards slice/edge cases).
    """
    from scipy.stats import rankdata

    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    positive = np.asarray(labels).reshape(-1) > 0
    num_pos = int(positive.sum())
    num_neg = positive.size - num_pos
    if num_pos == 0 or num_neg == 0:
        return 0.5
    ranks = rankdata(values)
    return float((ranks[positive].sum() - num_pos * (num_pos + 1) / 2.0) / (num_pos * num_neg))


def mind_mrr(scores: np.ndarray | list[float], labels: np.ndarray | list[int]) -> float:
    """MIND MRR: mean reciprocal rank over all clicked candidates (untruncated)."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    truth = (np.asarray(labels).reshape(-1) > 0).astype(np.float64)
    if truth.sum() == 0:
        return 0.0
    ordered = truth[np.argsort(-values, kind="stable")]
    return float((ordered / np.arange(1, ordered.size + 1)).sum() / ordered.sum())
