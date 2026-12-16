"""Unit and end-to-end tests for the simplified PLM-MINER model package."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from scipy import sparse

from src.models.base import BaseRecommender
from src.models.plm_miner.model import PLMMINERModel
from src.models.plm_miner.news_encoder import PLMNewsEncoder
from src.models.plm_miner.recommender import PLMMINERRecommender
from src.models.plm_miner.train import train_plm_miner
from src.models.plm_miner.user_encoder import MINERUserEncoder
from src.models.registry import get_model


class _TinyTransformerBackbone(nn.Module):
    """Minimal HuggingFace-compatible encoder stub (4 layers) for offline PLM tests."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 32, num_layers: int = 4):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=4,
                    dim_feedforward=64,
                    dropout=0.0,
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        x = self.embeddings(input_ids)
        pad_mask = ~attention_mask.bool()
        for layer in self.encoder.layer:
            x = layer(x, src_key_padding_mask=pad_mask)
        return SimpleNamespace(last_hidden_state=x)


def test_plm_news_encoder_freeze_dedup_and_eval_export():
    torch.manual_seed(0)
    backbone = _TinyTransformerBackbone(vocab_size=64, hidden_size=32, num_layers=4)
    tokens = np.random.default_rng(0).integers(1, 63, size=(12, 10), dtype=np.int64)
    mask = np.ones((12, 10), dtype=np.int64)
    mask[:, 7:] = 0  # trailing padding columns should be trimmed dynamically

    enc = PLMNewsEncoder(
        token_ids=tokens,
        attention_mask=mask,
        dim=16,
        trainable_layers=2,
        dropout=0.3,
        backbone=backbone,
    )

    # Lower 2 layers frozen, upper 2 layers trainable
    assert all(not p.requires_grad for p in enc.backbone.encoder.layer[0].parameters())
    assert all(not p.requires_grad for p in enc.backbone.encoder.layer[1].parameters())
    assert all(p.requires_grad for p in enc.backbone.encoder.layer[2].parameters())
    assert all(p.requires_grad for p in enc.backbone.encoder.layer[3].parameters())

    # Duplicate ids in batch produce identical embeddings (in-batch dedup)
    enc.eval()
    ids = torch.tensor([[2, 5, 2], [5, 0, 2]], dtype=torch.long)
    out = enc(ids)
    assert out.shape == (2, 3, 16)
    assert torch.allclose(out[0, 0], out[0, 2])
    assert torch.allclose(out[0, 1], out[1, 0])

    # encode_all runs in eval mode (deterministic even when encoder was in train mode)
    enc.train()
    table_a = enc.encode_all(batch_size=5)
    table_b = enc.encode_all(batch_size=5)
    assert enc.training is True
    assert table_a.shape == (12, 16)
    assert torch.allclose(table_a, table_b, atol=1e-6)

    # Exact frozen-layer cache must match the full backbone output and preserve upper-layer grads
    enc.eval()
    ref_out = enc(ids).detach()
    info = enc.prepare_frozen_cache(batch_size=4, storage="cpu")
    assert info is not None and info["frozen_layers"] == 2
    cached_out = enc(ids)
    assert torch.allclose(cached_out, ref_out, atol=1e-5)

    enc.train()
    enc.zero_grad()
    loss = enc(ids).sum()
    loss.backward()
    assert all(p.grad is None for p in enc.backbone.encoder.layer[0].parameters())
    assert sum(p.grad.abs().sum().item() for p in enc.backbone.encoder.layer[2].parameters() if p.grad is not None) > 0.0


def test_miner_factored_poly_score_matches_materialized_interests():
    torch.manual_seed(7)
    enc = MINERUserEncoder(
        dim=16, num_interests=6, num_categories=5, category_dim=8, content_prior=False, dropout=0.0
    ).eval()
    enc.category_lambda.data.fill_(0.4)

    history = torch.randn(3, 7, 16)
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0],  # empty history
        ],
        dtype=torch.bool,
    )
    candidates = torch.randn(3, 5, 16)
    hist_cat = torch.tensor(
        [[1, 2, 3, 1, 0, 0, 0], [2, 2, 4, 1, 5, 3, 2], [0, 0, 0, 0, 0, 0, 0]], dtype=torch.long
    )
    cand_cat = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [1, 1, 2, 2, 3]], dtype=torch.long)

    fast_scores, dis = enc(history, mask, candidates, hist_cat, cand_cat)
    assert torch.isfinite(fast_scores).all()
    assert torch.isfinite(dis)
    assert torch.allclose(fast_scores[2], torch.zeros(5))

    # Materialize [B, N, K, D] explicitly and compare
    valid = mask.bool()
    hist_clean = history * valid.unsqueeze(-1).float()
    bias = enc._category_bias(hist_cat, cand_cat)
    logits = enc._poly_logits(hist_clean).unsqueeze(1) + bias.unsqueeze(2)
    hidden = ~valid[:, None, None, :]
    alpha = torch.softmax(logits.masked_fill(hidden, torch.finfo(logits.dtype).min), dim=-1)
    alpha = alpha.masked_fill(hidden, 0.0)
    interests = torch.einsum("bnkl,bld->bnkd", alpha, hist_clean)
    scale = 1.0 / (16**0.5)
    s_k = torch.einsum("bnd,bnkd->bnk", candidates, interests) * scale
    q = torch.nn.functional.gelu(enc.interest_query(candidates))
    w = torch.softmax(torch.einsum("bnd,bnkd->bnk", q, interests) * scale, dim=-1)
    naive = (w * s_k).sum(-1) * valid.any(dim=1).float().unsqueeze(1)

    assert torch.allclose(fast_scores, naive, atol=1e-5)


def test_miner_content_prior_handles_empty_history_without_ties():
    torch.manual_seed(11)
    enc = MINERUserEncoder(dim=16, num_interests=4, content_prior=True, dropout=0.0).eval()
    history = torch.zeros(1, 4, 16)
    mask = torch.zeros(1, 4, dtype=torch.bool)
    candidates = torch.randn(1, 5, 16)

    scores, dis = enc(history, mask, candidates)
    assert torch.isfinite(scores).all()
    assert float(dis.detach()) == 0.0
    assert scores.std().item() > 0.0  # content_prior differentiates candidates


def test_plm_miner_forward_backward_under_bfloat16_autocast():
    torch.manual_seed(42)
    backbone = _TinyTransformerBackbone(vocab_size=64, hidden_size=32, num_layers=4)
    rng = np.random.default_rng(42)
    tokens = rng.integers(1, 63, size=(20, 12), dtype=np.int64)
    mask = np.ones((20, 12), dtype=np.int64)

    news_enc = PLMNewsEncoder(
        token_ids=tokens,
        attention_mask=mask,
        dim=16,
        trainable_layers=2,
        dropout=0.1,
        backbone=backbone,
    )
    user_enc = MINERUserEncoder(dim=16, num_interests=4, num_categories=4, category_dim=8)
    item_cat = torch.as_tensor(rng.integers(1, 5, size=20), dtype=torch.long)
    model = PLMMINERModel(
        news_encoder=news_enc,
        user_encoder=user_enc,
        item_category=item_cat,
        disagreement_weight=0.05,
        in_batch_negatives=True,
    )

    batch = {
        "history": torch.tensor([[0, 1, 2, -1], [3, 4, -1, -1], [-1, -1, -1, -1]], dtype=torch.long),
        "candidates": torch.tensor([[5, 6, 7], [8, 9, 10], [11, 12, 13]], dtype=torch.long),
        "row": torch.tensor([100, 100, 101], dtype=torch.long),  # rows 0 & 1 share impression
    }
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = model(batch)
    assert torch.isfinite(loss)
    assert stats["ce"] > 0.0
    loss.backward()

    # Trainable PLM upper layers & MINER user encoder must receive non-zero gradients
    upper_grads = [
        p.grad.abs().sum().item()
        for p in news_enc.backbone.encoder.layer[2].parameters()
        if p.grad is not None
    ]
    assert sum(upper_grads) > 0.0
    assert user_enc.codes.grad is not None and user_enc.codes.grad.abs().sum().item() > 0.0
    assert user_enc.content_prior is not None and user_enc.content_prior.weight.grad is not None


def test_train_plm_miner_end_to_end_synthetic_and_registry(tmp_path):
    assert isinstance(get_model("plm_miner"), PLMMINERRecommender)

    num_items = 30
    rng = np.random.default_rng(123)

    # Mappings
    items_dir = tmp_path / "mappings" / "items"
    items_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "news_id": [f"N{i}" for i in range(num_items)],
                "item_idx": list(range(num_items)),
                "seen_in_train": [i < 24 for i in range(num_items)],
            }
        ),
        items_dir / "part.parquet",
    )

    # News metadata
    news_dir = tmp_path / "news"
    news_dir.mkdir(parents=True)
    cats = ["sports", "news", "finance", "tech"]
    pq.write_table(
        pa.table(
            {
                "item_idx": list(range(num_items)),
                "category": [cats[i % len(cats)] for i in range(num_items)],
                "subcategory": [f"sub_{i % 6}" for i in range(num_items)],
                "title": [f"Headline about topic {i % 4} number {i}" for i in range(num_items)],
                "abstract": [f"Summary for news article {i}" for i in range(num_items)],
            }
        ),
        news_dir / "part.parquet",
    )

    # Sparse TF-IDF features for FeatureNewsEncoder CPU smoke path
    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True)
    tfidf = sparse.csr_matrix(rng.random((num_items, 24)).astype(np.float32))
    sparse.save_npz(feat_dir / "title_tfidf.npz", tfidf)
    sparse.save_npz(feat_dir / "abstract_tfidf.npz", tfidf)

    # Impressions (train + val)
    def write_impressions(path, n_rows: int, *, include_cold_clicks: bool = False) -> None:
        path.mkdir(parents=True)
        histories, candidates, labels, seen_masks = [], [], [], []
        for r in range(n_rows):
            topic = r % 4
            hist = [topic + 4 * k for k in range(3) if topic + 4 * k < 24]
            # On Val, make half of clicked positives catalog-cold (>= 24) to verify val_catalog_cold_ndcg@10.
            if include_cold_clicks and r % 2 == 0:
                pos = 24 + (r % 6)
            else:
                pos = (topic + 12) % 24
            negs = [i for i in range(24) if i != pos][:5]
            cands = [pos, *negs]
            histories.append(hist if r % 7 != 0 else [])
            candidates.append(cands)
            labels.append([1] + [0] * len(negs))
            seen_masks.append([item < 24 for item in cands])
        pq.write_table(
            pa.table(
                {
                    "user_idx": list(range(n_rows)),
                    "history_item_idxs": histories,
                    "candidate_item_idxs": candidates,
                    "labels": labels,
                    "candidate_seen_in_train_mask": seen_masks,
                }
            ),
            path / "part.parquet",
        )

    train_imp = tmp_path / "train_imp"
    val_imp = tmp_path / "val_imp"
    write_impressions(train_imp, 40)
    write_impressions(val_imp, 12, include_cold_clicks=True)

    ckpt_path = tmp_path / "out" / "plm_miner.pkl"
    cfg = {
        "experiment_name": "test_plm_miner",
        "seed": 42,
        "data": {
            "train_impressions": str(train_imp),
            "val_impressions": str(val_imp),
            "items_mapping": str(items_dir),
            "news_paths": [str(news_dir)],
            "feature_dir": str(feat_dir),
            "cache_dir": str(tmp_path / "cache"),
        },
        "news_encoder": {"backbone": "features", "svd_dim": 12},
        "model": {
            "name": "plm_miner",
            "dim": 16,
            "max_history": 10,
            "num_interests": 4,
            "category_aware": True,
            "category_dim": 8,
            "content_prior": True,
            "in_batch_negatives": True,
            "num_negatives": 3,
        },
        "train": {
            "device": "cpu",
            "batch_size": 8,
            "epochs": 2,
            "lr_head": 0.01,
            "amp": False,
            "num_workers": 0,
            "eval_every_steps": 3,
            "log_every": 0,
        },
        "output": {
            "checkpoint": str(ckpt_path),
            "news_table": str(tmp_path / "out" / "news_table.npy"),
            "summary": str(tmp_path / "out" / "summary.json"),
        },
    }

    trained = train_plm_miner(cfg)
    assert trained.is_fitted
    assert ckpt_path.is_file()
    assert len(trained.popular_items_fallback) > 0
    assert trained.item_factors is not None and trained.item_factors.shape == (num_items, 16)
    # Observed vs indexable masks must remain cleanly separated: cold items 24..29 are indexable!
    assert trained.observed_item_mask is not None
    assert not trained.observed_item_mask[24:].any()
    assert trained.indexable_item_mask is not None and trained.indexable_item_mask.all()
    # Val evaluation must log strictly clicked catalog-cold metrics separately from overall NDCG@10.
    eval_hist = trained.training_summary["history"]
    assert eval_hist and "val_catalog_cold_ndcg@10" in eval_hist[0]
    assert eval_hist[0]["val_catalog_cold_count"] == 6
    assert eval_hist[0]["val_catalog_warm_count"] == 6
    assert "best_val_catalog_cold_ndcg@10" in trained.training_summary

    # Option B Stage 2 refit mode (val_impressions=None + locked max_total_steps)
    refit_ckpt = tmp_path / "out" / "plm_miner_refit.pkl"
    refit_cfg = {
        **cfg,
        "experiment_name": "test_plm_miner_refit",
        "data": {**cfg["data"], "val_impressions": None},
        "train": {**cfg["train"], "max_total_steps": 4, "eval_every_steps": None},
        "output": {
            "checkpoint": str(refit_ckpt),
            "news_table": str(tmp_path / "out" / "news_table_refit.npy"),
            "summary": str(tmp_path / "out" / "summary_refit.json"),
        },
    }
    refit = train_plm_miner(refit_cfg)
    assert refit.is_fitted and refit_ckpt.is_file()
    assert refit.training_summary["refit_mode"] is True
    assert refit.training_summary["final_opt_step"] == 4
    assert refit.training_summary["stopped_by_step_budget"] is True
    assert refit.indexable_item_mask is not None and refit.indexable_item_mask.all()

    loaded = BaseRecommender.load(ckpt_path)
    assert isinstance(loaded, PLMMINERRecommender)

    # Cold items (indices 24..29) and empty history are both scored cleanly
    cold_scores = loaded.predict(
        np.array([-1]), np.array([24, 25, 26, 27, 28, 29]), history_item_idxs=[0, 4, 8]
    )
    assert cold_scores.shape == (6,) and np.isfinite(cold_scores).all()

    empty_scores = loaded.predict(np.array([-1]), np.array([0, 1, 25]), history_item_idxs=[])
    assert empty_scores.shape == (3,) and np.isfinite(empty_scores).all()

    query_vec = loaded.encode_history([0, 4, 8])
    assert query_vec.shape == (16,) and np.isfinite(query_vec).all()

    recs = loaded.recommend(np.array([0]), top_k=5, user_histories={0: [0, 4, 8]})
    assert len(recs[0]) == 5 and set(recs[0]).isdisjoint({0, 4, 8})


def test_plm_news_encoder_trainable_checkpoint_roundtrip_and_text_formats(tmp_path):
    from src.models.plm_miner.news_encoder import build_news_text

    assert build_news_text("sports", "nba", "Big win", "Details here", text_format="title_only") == "Big win"
    assert "[TITLE] Big win" in build_news_text("sports", "nba", "Big win", "Details", text_format="title_abstract")
    assert "[CAT] sports / nba" in build_news_text("sports", "nba", "Big win", "Details", text_format="cat_title_abstract")

    torch.manual_seed(5)
    base_backbone = _TinyTransformerBackbone(vocab_size=64, hidden_size=32, num_layers=4)
    base_state = {k: v.clone() for k, v in base_backbone.state_dict().items()}
    rng = np.random.default_rng(5)
    tokens = rng.integers(1, 63, size=(10, 8), dtype=np.int64)
    mask = np.ones((10, 8), dtype=np.int64)

    enc = PLMNewsEncoder(
        token_ids=tokens,
        attention_mask=mask,
        dim=16,
        trainable_layers=2,
        dropout=0.0,
        backbone=base_backbone,
    )
    # Perturb upper layers to simulate fine-tuning
    with torch.no_grad():
        for param in enc.backbone.encoder.layer[2].parameters():
            param.add_(0.25)
    ref_table = enc.encode_all(batch_size=5)

    delta_path = tmp_path / "news_encoder_trainable.pt"
    enc.save_trainable_checkpoint(delta_path, metadata={"plm_name": "stub-bert", "dim": 16})
    assert delta_path.is_file()

    # Load delta weights into a fresh encoder initialized with the untouched base backbone
    fresh_backbone = _TinyTransformerBackbone(vocab_size=64, hidden_size=32, num_layers=4)
    fresh_backbone.load_state_dict(base_state)
    reloaded = PLMNewsEncoder(
        token_ids=tokens[:2],
        attention_mask=mask[:2],
        dim=16,
        trainable_layers=2,
        dropout=0.0,
        backbone=fresh_backbone,
    )
    meta = reloaded.load_trainable_weights(delta_path)
    assert meta["plm_name"] == "stub-bert" and meta["dim"] == 16
    new_vecs = reloaded.encode_new_articles(
        input_ids=tokens[6:], attention_mask=mask[6:], batch_size=2
    )
    assert new_vecs.shape == (4, 16)
    assert np.allclose(new_vecs, ref_table[6:].numpy(), atol=1e-2)


def test_miner_v2_recency_caum_and_sota_user_encoders():
    from src.models.plm_miner.user_encoder import MeanPoolUserEncoder, NRMSUserEncoder

    torch.manual_seed(9)
    enc = MINERUserEncoder(
        dim=16,
        num_interests=4,
        num_categories=4,
        category_dim=8,
        max_history=8,
        recency_embedding=True,
        candidate_cross_attn=True,
        content_prior=True,
        dropout=0.0,
    ).eval()
    enc.caum_gate.data.fill_(0.5)

    hist = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    cands = torch.randn(2, 4, 16)
    h_cat = torch.tensor([[1, 2, 3, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.long)
    c_cat = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.long)

    scores_fwd, dis = enc(hist, mask, cands, h_cat, c_cat)
    assert scores_fwd.shape == (2, 4) and torch.isfinite(scores_fwd).all() and torch.isfinite(dis)

    # Reversing valid history items changes scores because recency embedding depends on order
    hist_rev = hist.clone()
    hist_rev[0, :3] = hist[0, [2, 1, 0]]
    h_cat_rev = h_cat.clone()
    h_cat_rev[0, :3] = h_cat[0, [2, 1, 0]]
    scores_rev, _ = enc(hist_rev, mask, cands, h_cat_rev, c_cat)
    assert not torch.allclose(scores_fwd[0], scores_rev[0])

    # Candidate-to-history attention weights sum to 1 for non-empty history and 0 for empty
    weights = enc.candidate_history_weights(hist, mask, cands)
    assert weights.shape == (2, 4, 5)
    assert torch.allclose(weights[0].sum(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(weights[1], torch.zeros(4, 5))

    # Multi-interest retrieval and model-grounded explanation on PLMMINERRecommender
    # Sharpen interest codes (as happens after training) so distinct interests emerge.
    with torch.no_grad():
        enc.codes.mul_(50.0)
    table = torch.randn(10, 16).numpy().astype(np.float32)
    rec = PLMMINERRecommender(
        news_table=table,
        user_encoder=enc,
        max_history=8,
        item_category=np.arange(10, dtype=np.int64) % 4 + 1,
    )
    multi = rec.encode_history_multi_interest([0, 1, 2, 3], num_vectors=3)
    assert 2 <= multi.shape[0] <= 3 and multi.shape[1] == 16 and np.isfinite(multi).all()
    matched = rec.explain_top_history([0, 1, 2, 3], [4, 5, 6])
    assert len(matched) == 3 and all(item in {0, 1, 2, 3} for item in matched)
    assert rec.explain_top_history([], [4, 5]) == [None, None]

    # Exact equivalence between predict() and predict_batch() across mixed history/candidate lengths
    hists = [[0, 1, 2], [], [3, 4, 5, 6, 7]]
    cands_list = [[4, 5, 6], [1, 2, 99], [0, 8, 9, 2]]
    batched = rec.predict_batch(hists, cands_list, batch_size=2, device="cpu")
    for h, c, b_scores in zip(hists, cands_list, batched, strict=True):
        s_scores = rec.predict(np.array([0]), np.array(c), history_item_idxs=h)
        assert np.allclose(b_scores, s_scores, atol=1e-5)

    # SOTA baseline user encoders (MeanPool + NRMS) forward and backward
    for baseline_enc in (
        MeanPoolUserEncoder(dim=16, content_prior=True),
        NRMSUserEncoder(dim=16, num_heads=4, content_prior=True, dropout=0.0),
    ):
        baseline_enc.train()
        out, b_dis = baseline_enc(hist, mask, cands)
        assert out.shape == (2, 4) and torch.isfinite(out).all()
        assert float(b_dis.detach()) == 0.0
        out.sum().backward()


def test_cli_overrides_isolate_smoke_outputs_and_opt_step_eval_cadence(tmp_path):
    from src.models.plm_miner.train import _build_arg_parser, apply_cli_overrides

    base_cfg = {
        "experiment_name": "exp06_mind_plm_miner",
        "data": {"max_val_impressions": 20000},
        "news_encoder": {"backbone": "plm", "gradient_checkpointing": False},
        "train": {"epochs": 3, "batch_size": 128, "grad_accum": 1, "eval_every_steps": 5000},
        "output": {
            "checkpoint": "artifacts/checkpoints/exp06_mind_plm_miner_plm_miner.pkl",
            "news_table": "artifacts/plm_miner/exp06_news_table.npy",
            "news_encoder_trainable": "artifacts/plm_miner/exp06_news_encoder_trainable.pt",
            "summary": "reports/metrics/exp06_mind_plm_miner_training.json",
        },
    }
    smoke_dir = tmp_path / "smoke_out"
    parser = _build_arg_parser()
    args = parser.parse_args(
        [
            "--config",
            "dummy.yaml",
            "--epochs",
            "1",
            "--max-steps",
            "20",
            "--max-val-impressions",
            "2000",
            "--log-every",
            "5",
            "--batch-size",
            "32",
            "--grad-accum",
            "4",
            "--gradient-checkpointing",
            "--output-dir",
            str(smoke_dir),
        ]
    )
    overridden = apply_cli_overrides(base_cfg, args)

    # Original config is never mutated and Stage 1 output paths are untouched
    assert base_cfg["train"]["epochs"] == 3
    assert base_cfg["output"]["checkpoint"].startswith("artifacts/checkpoints/")
    assert overridden["train"]["epochs"] == 1
    assert overridden["train"]["max_steps_per_epoch"] == 20
    assert overridden["train"]["batch_size"] == 32
    assert overridden["train"]["grad_accum"] == 4
    assert overridden["train"]["log_every"] == 5
    assert overridden["data"]["max_val_impressions"] == 2000
    assert overridden["news_encoder"]["gradient_checkpointing"] is True
    for key in ("checkpoint", "news_table", "news_encoder_trainable", "summary"):
        assert str(overridden["output"][key]).startswith(str(smoke_dir))


def test_eval_every_steps_counts_optimizer_steps_with_grad_accum(tmp_path):
    num_items = 20
    rng = np.random.default_rng(7)
    items_dir = tmp_path / "mappings" / "items"
    items_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "news_id": [f"N{i}" for i in range(num_items)],
                "item_idx": list(range(num_items)),
                "seen_in_train": [True] * num_items,
            }
        ),
        items_dir / "part.parquet",
    )
    news_dir = tmp_path / "news"
    news_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "item_idx": list(range(num_items)),
                "category": ["news"] * num_items,
                "subcategory": ["sub"] * num_items,
                "title": [f"Title {i}" for i in range(num_items)],
                "abstract": [f"Abstract {i}" for i in range(num_items)],
            }
        ),
        news_dir / "part.parquet",
    )
    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True)
    tfidf = sparse.csr_matrix(rng.random((num_items, 16)).astype(np.float32))
    sparse.save_npz(feat_dir / "title_tfidf.npz", tfidf)
    sparse.save_npz(feat_dir / "abstract_tfidf.npz", tfidf)

    def _write_imp(path, n_rows: int) -> None:
        path.mkdir(parents=True)
        pq.write_table(
            pa.table(
                {
                    "user_idx": list(range(n_rows)),
                    "history_item_idxs": [[0, 1, 2] for _ in range(n_rows)],
                    "candidate_item_idxs": [[3, 4, 5, 6, 7] for _ in range(n_rows)],
                    "labels": [[1, 0, 0, 0, 0] for _ in range(n_rows)],
                }
            ),
            path / "part.parquet",
        )

    train_imp = tmp_path / "train_imp"
    val_imp = tmp_path / "val_imp"
    # 32 clicks, batch_size=4 => 8 microbatches/epoch, grad_accum=2 => 4 opt steps/epoch.
    _write_imp(train_imp, 32)
    _write_imp(val_imp, 6)

    cfg = {
        "experiment_name": "test_accum_eval",
        "seed": 42,
        "data": {
            "train_impressions": str(train_imp),
            "val_impressions": str(val_imp),
            "items_mapping": str(items_dir),
            "news_paths": [str(news_dir)],
            "feature_dir": str(feat_dir),
            "cache_dir": str(tmp_path / "cache"),
        },
        "news_encoder": {"backbone": "features", "svd_dim": 8},
        "model": {"name": "plm_miner", "dim": 16, "max_history": 5, "num_interests": 2},
        "train": {
            "device": "cpu",
            "batch_size": 4,
            "grad_accum": 2,
            "epochs": 1,
            "amp": False,
            "num_workers": 0,
            "eval_every_steps": 2,  # every 2 optimizer steps => opt_step=2 (mid) and opt_step=4 (end)
            "log_every": 0,
        },
        "output": {
            "checkpoint": str(tmp_path / "out" / "m.pkl"),
            "news_table": str(tmp_path / "out" / "t.npy"),
            "summary": str(tmp_path / "out" / "s.json"),
        },
    }
    trained = train_plm_miner(cfg)
    summary = trained.training_summary
    assert [row["opt_step"] for row in summary["history"]] == [2, 4]
    assert summary["effective_batch_size"] == 8
    assert summary["total_clicks"] == 32
    assert summary["throughput_clicks_per_sec"] > 0.0


def test_gpu_batch_probe_helpers_and_packaging_working_tree():
    from pathlib import Path

    from scripts.gpu.benchmark_gpu_batch import (
        ProbeResult,
        format_results_table,
        parse_candidates,
        select_recommended_candidate,
    )
    from scripts.package_source import select, working_tree_files

    cands = parse_candidates("32:ckpt,64:ckpt,128:nockpt", effective_batch=128)
    assert [(c.batch_size, c.grad_accum, c.gradient_checkpointing) for c in cands] == [
        (32, 4, True),
        (64, 2, True),
        (128, 1, False),
    ]

    results = [
        ProbeResult(32, 4, 128, True, "ok", clicks_per_sec=180.0, est_subtrain_epoch_hours=4.19, peak_allocated_gb=25.0, peak_reserved_gb=27.0, headroom_gb=53.0),
        ProbeResult(64, 2, 128, True, "ok", clicks_per_sec=260.0, est_subtrain_epoch_hours=2.90, peak_allocated_gb=33.0, peak_reserved_gb=36.0, headroom_gb=44.0),
        ProbeResult(128, 1, 128, False, "ok", clicks_per_sec=320.0, est_subtrain_epoch_hours=2.35, peak_allocated_gb=76.5, peak_reserved_gb=78.5, headroom_gb=1.5),
        ProbeResult(128, 1, 128, True, "OOM", error="CUDA out of memory"),
    ]
    # bs=128/nockpt is faster but below the 4 GB headroom safety threshold -> picks bs=64/ckpt
    best = select_recommended_candidate(results, min_headroom_gb=4.0)
    assert best is not None and best.batch_size == 64 and best.gradient_checkpointing is True
    table = format_results_table(results)
    assert "OOM" in table and "260.0" in table

    repo = Path(__file__).resolve().parents[2]
    wt_selected = set(select(working_tree_files(repo), repo))
    for required in (
        "configs/experiment/exp06_mind_plm_miner.yaml",
        "configs/experiment/exp06_mind_plm_miner_refit.yaml",
        "configs/experiment/exp06a_roberta_mean.yaml",
        "configs/experiment/exp06b_plm_nrms.yaml",
        "configs/experiment/exp06c_miner_vanilla.yaml",
        "configs/experiment/exp06d_roberta_miner_v2.yaml",
        "scripts/gpu/run_cloud_gpu.sh",
        "scripts/gpu/benchmark_gpu_batch.py",
        "scripts/gpu/sync_progress.sh",
        "scripts/gpu/handoff_to_gpu.sh",
    ):
        assert required in wt_selected


def test_mid_epoch_resume_across_different_microbatch_and_refit(tmp_path):
    """Simulate GPU interruption mid-epoch and verify seamless resume on a different GPU batch size."""
    import json

    from src.models.plm_miner.train import _build_arg_parser, apply_cli_overrides

    num_items = 20
    rng = np.random.default_rng(11)
    items_dir = tmp_path / "mappings" / "items"
    items_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "news_id": [f"N{i}" for i in range(num_items)],
                "item_idx": list(range(num_items)),
                "seen_in_train": [True] * num_items,
            }
        ),
        items_dir / "part.parquet",
    )
    news_dir = tmp_path / "news"
    news_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "item_idx": list(range(num_items)),
                "category": ["news"] * num_items,
                "subcategory": ["sub"] * num_items,
                "title": [f"Title {i}" for i in range(num_items)],
                "abstract": [f"Abstract {i}" for i in range(num_items)],
            }
        ),
        news_dir / "part.parquet",
    )
    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True)
    tfidf = sparse.csr_matrix(rng.random((num_items, 16)).astype(np.float32))
    sparse.save_npz(feat_dir / "title_tfidf.npz", tfidf)
    sparse.save_npz(feat_dir / "abstract_tfidf.npz", tfidf)

    def _write_imp(path, n_rows: int) -> None:
        path.mkdir(parents=True)
        pq.write_table(
            pa.table(
                {
                    "user_idx": list(range(n_rows)),
                    "history_item_idxs": [[0, 1, 2] for _ in range(n_rows)],
                    "candidate_item_idxs": [[3, 4, 5, 6, 7] for _ in range(n_rows)],
                    "labels": [[1, 0, 0, 0, 0] for _ in range(n_rows)],
                }
            ),
            path / "part.parquet",
        )

    train_imp = tmp_path / "train_imp"
    val_imp = tmp_path / "val_imp"
    # 32 clicks, effective_batch=8 => 4 opt steps/epoch => 8 opt steps over 2 epochs.
    _write_imp(train_imp, 32)
    _write_imp(val_imp, 6)

    resume_path = tmp_path / "out" / "stage1_resume.pt"
    base_cfg = {
        "experiment_name": "test_resume_stage1",
        "seed": 42,
        "data": {
            "train_impressions": str(train_imp),
            "val_impressions": str(val_imp),
            "items_mapping": str(items_dir),
            "news_paths": [str(news_dir)],
            "feature_dir": str(feat_dir),
            "cache_dir": str(tmp_path / "cache"),
        },
        "news_encoder": {"backbone": "features", "svd_dim": 8},
        "model": {"name": "plm_miner", "dim": 16, "max_history": 5, "num_interests": 2},
        "train": {
            "device": "cpu",
            "batch_size": 8,
            "grad_accum": 1,
            "epochs": 2,
            "amp": False,
            "num_workers": 0,
            "eval_every_steps": 2,
            "save_resume_every_steps": 2,
            "max_total_steps": 2,  # stop mid-epoch 1 (2/8 opt steps done)
            "log_every": 0,
        },
        "output": {
            "checkpoint": str(tmp_path / "out" / "m.pkl"),
            "news_table": str(tmp_path / "out" / "t.npy"),
            "resume_checkpoint": str(resume_path),
            "summary": str(tmp_path / "out" / "s.json"),
        },
    }

    part1 = train_plm_miner(base_cfg)
    assert resume_path.is_file()
    assert part1.training_summary["final_opt_step"] == 2
    assert part1.training_summary["total_clicks"] == 16

    # Resume on a "smaller GPU" with batch_size=4, grad_accum=2 (same effective_batch=8) to full 2 epochs
    parser = _build_arg_parser()
    args = parser.parse_args(
        [
            "--config",
            "dummy.yaml",
            "--batch-size",
            "4",
            "--grad-accum",
            "2",
            "--resume",
            str(resume_path),
            "--save-resume-every-steps",
            "2",
        ]
    )
    resumed_cfg = apply_cli_overrides(base_cfg, args)
    resumed_cfg["train"]["max_total_steps"] = None
    part2 = train_plm_miner(resumed_cfg)
    summary = part2.training_summary
    assert summary["completed"] is True
    assert summary["resumed_from"] == str(resume_path)
    assert summary["final_opt_step"] == 8
    assert summary["total_clicks"] == 64
    assert [row["opt_step"] for row in summary["history"]] == [2, 4, 6, 8]
    assert np.isfinite(part2.news_table).all()

    # Refit mode (val_impressions=None) also writes resumable checkpoints and resumes cleanly
    refit_resume = tmp_path / "refit" / "refit_resume.pt"
    refit_cfg = json.loads(json.dumps(base_cfg))
    refit_cfg["experiment_name"] = "test_resume_refit"
    refit_cfg["data"]["val_impressions"] = None
    refit_cfg["train"]["max_total_steps"] = 3
    refit_cfg["output"] = {
        "checkpoint": str(tmp_path / "refit" / "m.pkl"),
        "news_table": str(tmp_path / "refit" / "t.npy"),
        "resume_checkpoint": str(refit_resume),
        "summary": str(tmp_path / "refit" / "s.json"),
    }
    train_plm_miner(refit_cfg)
    assert refit_resume.is_file()

    refit_cfg["train"]["max_total_steps"] = 6
    refit_cfg["train"]["resume_from"] = str(refit_resume)
    refit_done = train_plm_miner(refit_cfg)
    assert refit_done.training_summary["completed"] is True
    assert refit_done.training_summary["final_opt_step"] == 6
    assert refit_done.training_summary["total_clicks"] == 48


def test_caum_user_encoder_shapes_empty_history_and_gradients():
    from src.models.plm_miner.user_encoder import CAUMUserEncoder

    torch.manual_seed(3)
    enc = CAUMUserEncoder(
        dim=16, num_categories=5, category_dim=8, content_prior=True, recency_embedding=True
    )
    history = torch.randn(3, 6, 16)
    mask = torch.tensor(
        [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]], dtype=torch.bool
    )
    candidates = torch.randn(3, 5, 16)
    h_cat = torch.tensor([[1, 2, 3, 0, 0, 0], [2, 2, 1, 4, 5, 1], [0, 0, 0, 0, 0, 0]])
    c_cat = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [1, 2, 3, 4, 5]])

    scores, dis = enc(history, mask, candidates, history_categories=h_cat, candidate_categories=c_cat)
    assert scores.shape == (3, 5)
    assert torch.isfinite(scores).all()
    assert float(dis.detach()) == 0.0
    # Empty history row must equal pure content prior
    expected_empty = enc.content_prior(candidates[2]).squeeze(-1)
    assert torch.allclose(scores[2], expected_empty, atol=1e-6)
    scores.sum().backward()
    assert enc.caum_query.weight.grad is not None
    assert enc.category_lambda.grad is not None



