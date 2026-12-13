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
    def write_impressions(path, n_rows: int) -> None:
        path.mkdir(parents=True)
        histories, candidates, labels = [], [], []
        for r in range(n_rows):
            topic = r % 4
            hist = [topic + 4 * k for k in range(3) if topic + 4 * k < 24]
            pos = (topic + 12) % 24
            negs = [i for i in range(24) if i != pos][:5]
            histories.append(hist if r % 7 != 0 else [])
            candidates.append([pos, *negs])
            labels.append([1] + [0] * len(negs))
        pq.write_table(
            pa.table(
                {
                    "user_idx": list(range(n_rows)),
                    "history_item_idxs": histories,
                    "candidate_item_idxs": candidates,
                    "labels": labels,
                }
            ),
            path / "part.parquet",
        )

    train_imp = tmp_path / "train_imp"
    val_imp = tmp_path / "val_imp"
    write_impressions(train_imp, 40)
    write_impressions(val_imp, 12)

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
