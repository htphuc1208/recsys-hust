"""Regression tests for the paper/repo review of CoG-News (SpeedyFeed cache, MINER, PP-Rec,
logQ, export/eval mode, worker RNG, PMI, official MIND metrics)."""

import calendar
from datetime import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.evaluation.ranking_metrics import auc_score, mind_mrr
from src.models.cog_news import data as cog_data
from src.models.cog_news.data import ClickSampleDataset, ImpressionArrays, compute_item_first_seen
from src.models.cog_news.graph_encoder import mine_coclick_edges
from src.models.cog_news.model import CoGNewsModel
from src.models.cog_news.news_encoder import FeatureNewsEncoder
from src.models.cog_news.popularity import NEVER_SEEN, candidate_recency, recency_bucket
from src.models.cog_news.train import _optimizer, export_table, lr_factor
from src.models.cog_news.user_encoder import MICASRecUserEncoder


class _CountingEncoder(torch.nn.Module):
    """Deterministic news encoder that records which ids were encoded with gradient."""

    def __init__(self, num_items: int = 20, dim: int = 8):
        super().__init__()
        self.table = torch.nn.Embedding(num_items, dim)
        self.calls: list[list[int]] = []

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        self.calls.append(ids.reshape(-1).tolist())
        return self.table(ids)

    def encode_all(self) -> torch.Tensor:
        return self.table.weight.detach().clone()


def _cache_model(**kwargs) -> CoGNewsModel:
    torch.manual_seed(0)
    encoder = _CountingEncoder()
    user = MICASRecUserEncoder(dim=8, max_len=4, layers=1, heads=2, num_interests=2)
    model = CoGNewsModel(user, news_encoder=encoder, **kwargs)
    model.history_cache = torch.zeros(20, 8)
    return model.train()


def test_speedyfeed_cache_encodes_stale_news_with_grad_and_reuses_fresh_ones():
    model = _cache_model(cache_beta=1e9, cache_expire_steps=5)  # p_t = 1 for t >= 1
    history = torch.tensor([[1, 2, -1, -1]])
    candidates = torch.tensor([[3, 4]])
    hist_emb, cand_emb = model._embed_with_cache(history, candidates)  # t = 0: p_0 = 0
    assert sorted(model.news_encoder.calls[-1]) == [1, 2, 3, 4]  # padding (-1 -> 0) skipped
    assert cand_emb.requires_grad and hist_emb.requires_grad
    assert torch.allclose(model.history_cache[3], model.news_encoder.table.weight[3])
    model._embed_with_cache(history, torch.tensor([[3, 5]]))  # t = 1: 1-4 are fresh
    assert model.news_encoder.calls[-1] == [5]
    model.cache_clock = 100  # everything expired (> gamma steps old)
    model._embed_with_cache(history, candidates)
    assert sorted(model.news_encoder.calls[-1]) == [1, 2, 3, 4]


def test_speedyfeed_cache_budget_prefers_candidates_and_falls_back_to_cache():
    model = _cache_model(cache_beta=0.0, cache_max_encode=2)  # cache never "fresh"
    model.history_cache = torch.full((20, 8), 7.0)
    history = torch.tensor([[1, 2, 6, 7]])
    hist_emb, cand_emb = model._embed_with_cache(history, torch.tensor([[3, 4]]))
    assert sorted(model.news_encoder.calls[-1]) == [3, 4]  # candidates first
    assert torch.all(hist_emb == 7.0)  # history served from the (refreshable) cache
    assert model.cache_stats["encoded"] == 2 and model.cache_stats["looked_up"] == 4


def test_cache_refresh_schedule_and_refresh_keeps_ages():
    model = _cache_model(cache_refresh_steps=10, cache_refresh_at=[3])
    model.cache_clock = 3
    assert model.cache_refresh_due()
    model.cache_clock = 4
    assert not model.cache_refresh_due()
    model.cache_clock = 20
    assert model.cache_refresh_due()
    model.refresh_history_cache()
    assert torch.allclose(model.history_cache, model.news_encoder.table.weight)
    assert model.news_encoder.training  # mode restored


def test_export_table_runs_in_eval_mode_and_restores_training():
    torch.manual_seed(0)
    encoder = FeatureNewsEncoder(
        np.random.default_rng(0).random((6, 5)).astype(np.float32),
        np.zeros(6, dtype=np.int64),
        np.zeros(6, dtype=np.int64),
        dim=8,
        dropout=0.9,
    )
    user = MICASRecUserEncoder(dim=8, max_len=4, layers=1, heads=2, num_interests=2)
    model = CoGNewsModel(user, news_encoder=encoder).train()
    first = export_table(model, 6, torch.device("cpu"))
    second = export_table(model, 6, torch.device("cpu"))
    assert torch.allclose(first, second)  # dropout off -> deterministic
    assert model.training


def test_recency_buckets_are_causal_and_unknown_safe():
    ages = torch.tensor([-1, 0, 3600, 7 * 24 * 3600])
    buckets = recency_bucket(ages, 32)
    assert buckets[0] == 0 and buckets[1] == 1 and buckets[2] == 3
    assert buckets[3] > buckets[2]
    first_seen = torch.tensor([0, 100, NEVER_SEEN])
    items = torch.tensor([[0, 1, 2, -1]])
    result = candidate_recency(first_seen, items, torch.tensor([50]), 32)
    assert result.tolist() == [[1, 0, 0, 0]]  # future / never-seen / padding -> unknown
    assert candidate_recency(first_seen, items, torch.tensor([-1]), 32).sum() == 0


def test_user_encoder_category_bias_popularity_and_legacy_aggregation():
    torch.manual_seed(0)
    encoder = MICASRecUserEncoder(
        dim=8, max_len=4, layers=1, heads=2, num_interests=3, num_categories=3, popularity=True
    ).eval()
    history = torch.randn(2, 4, 8)
    mask = torch.tensor([[True, True, True, False], [False, False, False, False]])
    candidates = torch.randn(2, 5, 8)
    hist_cat = torch.tensor([[1, 1, 2, 0], [0, 0, 0, 0]])
    cand_cat = torch.tensor([[1, 2, 3, 1, 0], [1, 1, 1, 1, 1]])
    recency = torch.randint(0, 32, (2, 5))
    plain, _ = encoder(history, mask, candidates)
    with torch.no_grad():
        encoder.category_lambda.fill_(3.0)
    biased, _ = encoder(history, mask, candidates, None, hist_cat, cand_cat, recency)
    assert torch.isfinite(biased).all() and not torch.allclose(plain[0], biased[0])
    # Empty history: only popularity remains, and it depends on recency.
    other, _ = encoder(history, mask, candidates, None, hist_cat, cand_cat, recency.flip(1))
    assert not torch.allclose(biased[1], other[1])
    del encoder.interest_query  # checkpoints from before the MINER-weighted aggregation
    legacy, _ = encoder(history, mask, candidates)
    assert torch.isfinite(legacy).all()


def test_in_batch_block_masks_same_impression_clicks_and_applies_logq():
    model = _cache_model(in_batch_logq=True)
    model.history_cache = None
    model.news_encoder = torch.nn.Embedding(20, 8)
    model.log_item_prior = torch.log(torch.full((20,), 1 / 20))
    batch = {
        "history": torch.tensor([[1, 2, -1, -1]] * 3),
        "candidates": torch.tensor([[5, 6], [7, 8], [9, 6]]),
        "user": torch.tensor([-1, -1, -1]),
        "row": torch.tensor([0, 0, 1]),  # rows 0 and 1 are clicks of the same impression
        "time": torch.tensor([-1, -1, -1]),
    }
    captured = {}
    original = torch.nn.functional.cross_entropy

    def spy(logits, target, *args, **kwargs):
        captured["logits"] = logits.detach()
        return original(logits, target, *args, **kwargs)

    torch.nn.functional.cross_entropy = spy
    try:
        loss, _ = model(batch)
    finally:
        torch.nn.functional.cross_entropy = original
    logits = captured["logits"]
    assert torch.isfinite(loss)
    assert torch.isinf(logits[0, 2]) and torch.isinf(logits[0, 3])  # own + same impression
    assert torch.isfinite(logits[0, 4]) and torch.isinf(logits[2, 4])


def test_click_dataset_reseeds_rng_per_worker(monkeypatch):
    arrays = ImpressionArrays(
        user_idx=np.array([0]),
        hist_flat=np.array([1], np.int32),
        hist_offsets=np.array([0, 1]),
        cand_flat=np.arange(10, dtype=np.int32),
        label_flat=np.array([1] + [0] * 9, np.int8),
        cand_offsets=np.array([0, 10]),
    )
    draws = []
    for worker_seed in (11, 12):
        dataset = ClickSampleDataset(arrays, 10, max_history=2, num_negatives=4, seed=0)
        info = type("Info", (), {"seed": worker_seed, "id": worker_seed})()
        monkeypatch.setattr(cog_data, "get_worker_info", lambda info=info: info)
        draws.append([dataset[0]["candidates"].tolist() for _ in range(5)])
    assert draws[0] != draws[1]
    assert dataset[0]["time"].item() == -1 and dataset[0]["row"].item() == 0


def test_coclick_pmi_is_sequence_level():
    sequences = [[0, 1], [0, 1], [2, 3], [2, 3]]
    edges, weights = mine_coclick_edges(sequences, 4, top_k=5, min_count=1)
    # c(0,1) = 2, c(0) = c(1) = 2, U = 4  ->  PMI = log(2 * 4 / 4) = log 2
    assert np.allclose(weights, np.log(2.0))
    assert edges.shape[1] == 4


def test_official_mind_auc_and_mrr():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    scores = np.array([0.9, 0.2, 0.2, 0.7, 0.1])
    labels = np.array([0, 1, 0, 1, 0])
    assert auc_score(scores, labels) == pytest.approx(sklearn_metrics.roc_auc_score(labels, scores))
    # ranks of clicks: 0.7 -> 2, 0.2 (first of tie, stable) -> 3  =>  (1/2 + 1/3) / 2
    assert mind_mrr(scores, labels) == pytest.approx((1 / 2 + 1 / 3) / 2)
    assert auc_score(scores, np.zeros(5)) == 0.5


def test_compute_item_first_seen(tmp_path):
    (tmp_path / "imps").mkdir()
    pq.write_table(
        pa.table(
            {
                "timestamp": pa.array(
                    [datetime(2019, 11, 10), datetime(2019, 11, 9)], pa.timestamp("us")
                ),
                "candidate_item_idxs": pa.array([[0, 1], [1, -1]], pa.list_(pa.int64())),
            }
        ),
        tmp_path / "imps" / "part-0.parquet",
    )
    first = compute_item_first_seen([tmp_path / "imps", tmp_path / "missing"], 3)
    assert first[0] == calendar.timegm(datetime(2019, 11, 10).utctimetuple())  # naive = UTC
    assert first[1] < first[0] and first[2] == NEVER_SEEN


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["text", "graph"])
def test_forward_backward_under_autocast_with_empty_history(dtype, mode):
    """GPU runs use AMP: float32-min masks overflowed half precision and the RGAT mixed
    half projections with float32 messages. CPU autocast reproduces both failure modes."""
    from src.models.cog_news.graph_encoder import NewsEntityGraphEncoder, build_graph

    torch.manual_seed(0)
    num_items = 12
    encoder = FeatureNewsEncoder(
        np.random.default_rng(0).random((num_items, 6)).astype(np.float32),
        np.zeros(num_items, dtype=np.int64),
        np.zeros(num_items, dtype=np.int64),
        dim=16,
    )
    user = MICASRecUserEncoder(
        dim=16,
        max_len=4,
        layers=1,
        heads=2,
        num_interests=3,
        num_users=3,
        num_categories=2,
        popularity=True,
    )
    model = CoGNewsModel(
        user,
        news_encoder=encoder,
        item_category=torch.ones(num_items, dtype=torch.long),
        item_first_seen=torch.zeros(num_items, dtype=torch.long),
    ).train()
    if mode == "graph":
        model.graph_encoder = NewsEntityGraphEncoder(
            16, 3, np.random.default_rng(1).random((3, 100)).astype(np.float32), heads=2
        )
        model.graph = build_graph(
            num_items,
            [[i % 3] for i in range(num_items)],
            3,
            np.array([[0, 1], [1, 0]]),
            np.array([1.0, 1.0]),
        )
        model.text_table = torch.randn(num_items, 16)
    batch = {
        "history": torch.tensor([[1, 2, -1, -1], [-1, -1, -1, -1], [3, -1, -1, -1]]),
        "candidates": torch.tensor([[4, 5], [6, 7], [8, 9]]),
        "user": torch.tensor([0, -1, 2]),
        "row": torch.tensor([0, 1, 2]),
        "time": torch.tensor([100, 200, 300]),
    }
    with torch.autocast("cpu", dtype=dtype):
        loss, _ = model(batch)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


# -- budgeted training: the LR schedule anneals within the time budget ---------------------
def test_lr_factor_matches_warmup_cosine_without_a_time_budget():
    total, warmup_ratio = 1000, 0.05
    assert lr_factor(0, total, warmup_ratio) == pytest.approx(1 / 50)  # (step + 1) / warmup
    assert lr_factor(49, total, warmup_ratio) == pytest.approx(1.0)
    assert lr_factor(524, total, warmup_ratio) == pytest.approx(0.5, abs=1e-6)  # cosine midpoint
    assert lr_factor(999, total, warmup_ratio) == pytest.approx(0.0, abs=1e-9)
    factors = [lr_factor(step, total, warmup_ratio) for step in range(50, total)]
    assert all(a >= b for a, b in zip(factors, factors[1:], strict=False))  # monotone decay


def test_lr_factor_follows_the_time_budget_when_it_is_the_binding_constraint():
    total, warmup_ratio = 24_000, 0.05
    # Step 100 of 24K planned, but 3% of the time budget used: still warming up, ahead of steps.
    assert lr_factor(100, total, warmup_ratio, 0.03) == pytest.approx(0.6)
    # Half of the time budget used after only 4.5K steps: LR is already halfway annealed.
    assert lr_factor(4_500, total, warmup_ratio, 0.525) == pytest.approx(0.5, abs=1e-6)
    # Budget exhausted (stop point): fully annealed even though most planned steps never ran.
    assert lr_factor(9_000, total, warmup_ratio, 1.0) == pytest.approx(0.0, abs=1e-9)
    # When steps are ahead of time, the step fraction still decides.
    assert lr_factor(23_999, total, warmup_ratio, 0.2) == pytest.approx(0.0, abs=1e-9)


def test_optimizer_schedule_reads_the_time_fraction_at_every_step():
    model = _cache_model()
    cfg = {"lr_head": 1e-3, "lr_plm": 1e-5, "weight_decay": 0.0, "warmup_ratio": 0.05}
    clock = {"fraction": 0.0}
    optimizer, scheduler = _optimizer(model, cfg, 10_000, lambda: clock["fraction"])
    clock["fraction"] = 1.0
    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(0.0, abs=1e-12)


def test_default_lr_schedule_is_step_based_like_the_selected_kaggle_run():
    from src.models.cog_news.train import DEFAULTS

    assert DEFAULTS["train"]["lr_schedule"] == "steps"


def test_factored_poly_score_matches_materialized_interests():
    torch.manual_seed(7)
    encoder = MICASRecUserEncoder(
        dim=16, max_len=6, layers=1, heads=2, num_interests=4, num_categories=5
    ).eval()
    encoder.category_lambda.data.fill_(0.5)
    history = torch.randn(2, 6, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    candidates = torch.randn(2, 5, 16)
    hist_cats = torch.tensor([[1, 2, 3, 0, 0, 0], [2, 1, 4, 3, 2, 0]])
    cand_cats = torch.tensor([[1, 2, 3, 4, 0], [4, 2, 1, 3, 5]])

    with torch.no_grad():
        states, _, _ = encoder.encode_history(history, mask)
        base = encoder.base_interests(states, mask)
        cat_bias = encoder._category_bias(hist_cats, cand_cats)
        factored = encoder._poly_score(states, mask, candidates, base, cat_bias)

        # Naive materialized 4D interests [B, N, K, D] reference
        logits = encoder._poly_logits(states).unsqueeze(1) + cat_bias.unsqueeze(2)
        hidden = ~mask[:, None, None, :]
        alpha = torch.softmax(logits.masked_fill(hidden, torch.finfo(logits.dtype).min), dim=-1)
        alpha = alpha.masked_fill(hidden, 0.0)
        interests = torch.einsum("bnkl,bld->bnkd", alpha, states)
        scores = torch.einsum("bnd,bnkd->bnk", candidates, interests)
        query = torch.nn.functional.gelu(encoder.interest_query(candidates))
        pick = torch.softmax(torch.einsum("bnd,bnkd->bnk", query, interests), dim=-1)
        naive = (pick * scores).sum(-1)

    assert torch.allclose(factored, naive, atol=1e-5, rtol=1e-5)
