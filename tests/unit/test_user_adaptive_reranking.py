import numpy as np
import pytest

from src.evaluation.beyond_accuracy import category_miscalibration_kl_at_k
from src.reranking.popularity_diversity import RerankingWeights
from src.reranking.user_adaptive import UserAdaptiveReranker, normalized_entropy

# items 0-5 sports, 6-8 finance, 9-11 tech; history-only items 12-15
CATEGORIES = ["sports"] * 6 + ["finance"] * 3 + ["tech"] * 3 + ["sports", "finance", "tech", "x"]
CLICKS = np.array([50, 40, 30, 20, 10, 5, 8, 4, 2, 6, 3, 1, 0, 0, 0, 0])
CANDIDATES = list(range(12))
SCORES = np.linspace(1.0, 0.0, 12)  # baseline = all sports first


def _reranker(**kwargs):
    defaults = {
        "categories": CATEGORIES,
        "train_click_counts": CLICKS,
        "base_weights": RerankingWeights(0.80, 0.15, 0.05),
        "calibration_weight": 0.0,
    }
    return UserAdaptiveReranker(**{**defaults, **kwargs})


def _categories(items):
    return [CATEGORIES[i] for i in items]


def test_focused_reader_keeps_relevance_order():
    ranked = _reranker().rerank(CANDIDATES, SCORES, top_k=4, history_item_idxs=[12, 0, 1])
    weights = _reranker().user_weights(_reranker().user_profile([12, 0, 1]))
    assert weights.diversity == 0.0 and weights.entropy == 0.0
    assert _categories(ranked[:4]) == ["sports"] * 4


def test_explorer_gets_more_category_diversity_than_static_p3_weighting():
    explorer = [12, 13, 14]
    adaptive = _reranker().rerank(CANDIDATES, SCORES, top_k=4, history_item_idxs=explorer)
    static = _reranker(adaptive=False).rerank(
        CANDIDATES, SCORES, top_k=4, history_item_idxs=explorer
    )
    # H_norm is normalized by the catalog vocabulary (4 categories): log 3 / log 4 = 0.79,
    # so the explorer's diversity weight (0.24) exceeds the static P3 weight (0.15).
    assert len(set(_categories(adaptive[:4]))) > len(set(_categories(static[:4])))
    assert set(_categories(adaptive[:4])) == {"sports", "finance"}


def test_calibration_matches_user_category_mix():
    history = [0, 1, 6, 9]  # 50% sports, 25% finance, 25% tech
    ranked = _reranker(calibration_weight=0.6, base_weights=RerankingWeights(1.0, 0.0, 0.0)).rerank(
        CANDIDATES, SCORES, top_k=4, history_item_idxs=history
    )
    mix = _categories(ranked[:4])
    assert mix.count("sports") == 2 and mix.count("finance") == 1 and mix.count("tech") == 1
    kl = category_miscalibration_kl_at_k(CATEGORIES, history, ranked, k=4)
    baseline_kl = category_miscalibration_kl_at_k(CATEGORIES, history, CANDIDATES, k=4)
    assert kl < baseline_kl


def test_empty_history_uses_default_entropy_and_no_calibration():
    reranker = _reranker(calibration_weight=0.3)
    weights = reranker.user_weights(reranker.user_profile([]))
    assert weights.entropy == 0.5 and weights.calibration == 0.0
    assert weights.relevance + weights.diversity + weights.long_tail == pytest.approx(1.0)
    assert category_miscalibration_kl_at_k(CATEGORIES, [], CANDIDATES) is None


def test_returns_every_candidate_once_and_validates_input():
    ranked = _reranker(calibration_weight=0.2).rerank(
        CANDIDATES, SCORES, top_k=5, history_item_idxs=[0, 6]
    )
    assert sorted(ranked) == CANDIDATES
    with pytest.raises(ValueError):
        _reranker().rerank([0, 0], [1.0, 0.5])
    with pytest.raises(ValueError):
        _reranker().rerank([0, 99], [1.0, 0.5])
    with pytest.raises(ValueError):
        _reranker().rerank([0, 1], [1.0, np.nan])


def test_normalized_entropy_bounds():
    assert normalized_entropy(np.array([1.0, 0.0, 0.0])) == 0.0
    assert normalized_entropy(np.array([0.5, 0.5])) == pytest.approx(1.0)


def test_evaluate_rerankers_is_paired_and_finds_pareto_front(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.reranking.evaluate_uap3 import build_variants, evaluate_rerankers

    class Model:
        def predict(self, user_ids, item_ids, **kwargs):
            return -np.asarray(item_ids, dtype=float)

    (tmp_path / "imp").mkdir()
    n = 12
    pq.write_table(
        pa.table(
            {
                "user_idx": pa.array(list(range(n)), pa.int64()),
                "history_item_idxs": pa.array(
                    [[12, 13, 14] if i % 2 else [] for i in range(n)], pa.list_(pa.int64())
                ),
                "candidate_item_idxs": pa.array([CANDIDATES] * n, pa.list_(pa.int64())),
                "labels": pa.array([[0] * 6 + [1] + [0] * 5] * n, pa.list_(pa.int8())),
            }
        ),
        tmp_path / "imp" / "part-0.parquet",
    )
    variants = build_variants(CATEGORIES, CLICKS)
    report = evaluate_rerankers(
        Model(), tmp_path / "imp", CATEGORIES, CLICKS, variants, num_resamples=50
    )
    assert report["evaluated_impressions"] == n
    assert report["impressions_with_history"] == n // 2
    baseline = report["variants"]["baseline"]["means"]
    best_div = max(v["means"]["diversity@10"] for v in report["variants"].values())
    assert best_div > baseline["diversity@10"]
    assert "baseline" in report["pareto_front"] or len(report["pareto_front"]) >= 1
    assert any(name.startswith("mmr_") for name in report["variants"])
    assert any(name.startswith("calibrated_only_") for name in report["variants"])


def test_short_history_entropy_shrinkage_dampens_noisy_single_click():
    reranker = _reranker(entropy_shrinkage=5.0)
    one_click_profile = reranker.user_profile([0])
    w_one = reranker.user_weights(one_click_profile, history_length=1)
    # (1 * 0.0 + 5 * 0.5) / 6 = 0.4167 -> single-click user is NOT treated as pure H=0 specialist
    assert w_one.entropy == pytest.approx(2.5 / 6.0)
    assert w_one.diversity > 0.0

    # Long focused history (50 sports reads) still stays close to H=0
    w_fifty = reranker.user_weights(one_click_profile, history_length=50)
    assert w_fifty.entropy == pytest.approx(2.5 / 55.0)
    assert w_fifty.diversity < w_one.diversity


def test_mmr_reranker_supports_embeddings_and_category_fallback():
    from src.reranking.evaluate_uap3 import MMRReranker

    # Near-duplicate sports embeddings vs orthogonal finance embedding
    embeddings = np.zeros((len(CATEGORIES), 4), dtype=np.float32)
    embeddings[:6, 0] = 1.0  # identical sports items
    embeddings[6:9, 1] = 1.0  # finance items
    embeddings[9:12, 2] = 1.0  # tech items
    mmr_vec = MMRReranker(CATEGORIES, lambda_rel=0.5, top_k=4, item_embeddings=embeddings)
    ranked_vec = mmr_vec.rerank(CANDIDATES, SCORES, top_k=4)
    assert sorted(ranked_vec) == CANDIDATES
    assert len(set(_categories(ranked_vec[:3]))) == 3  # picks 1 sports, 1 finance, 1 tech

    mmr_cat = MMRReranker(CATEGORIES, lambda_rel=0.5, top_k=4, item_embeddings=None)
    ranked_cat = mmr_cat.rerank(CANDIDATES, SCORES, top_k=4)
    assert sorted(ranked_cat) == CANDIDATES
    assert len(set(_categories(ranked_cat[:3]))) == 3


def test_user_adaptive_reranker_exposes_train_click_counts_for_p3_eval():
    reranker = _reranker(calibration_weight=0.05, entropy_shrinkage=5.0)
    assert np.array_equal(reranker.train_click_counts, CLICKS)
