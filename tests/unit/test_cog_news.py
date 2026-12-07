"""CoG-News components on tiny synthetic data (CPU, no transformers / torch-geometric)."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from scipy import sparse

from src.common.logger import setup_logger
from src.models.cog_news.data import (
    ClickSampleDataset,
    compute_item_first_seen,
    load_impressions,
    pad_history,
)
from src.models.cog_news.graph_encoder import (
    NewsEntityGraphEncoder,
    _segment_softmax,
    build_graph,
    mine_coclick_edges,
)
from src.models.cog_news.model import CoGNewsModel
from src.models.cog_news.news_encoder import AdditiveAttentionPooling, FeatureNewsEncoder
from src.models.cog_news.user_encoder import MICASRecUserEncoder

NUM_ITEMS = 12


def test_pad_history_keeps_latest_left_aligned():
    out = pad_history(np.array([1, 2, -1, 3, 99, 4]), 3, NUM_ITEMS)
    assert out.tolist() == [2, 3, 4]
    assert pad_history(np.array([], dtype=np.int64), 3, NUM_ITEMS).tolist() == [-1, -1, -1]


def test_attention_pooling_handles_fully_masked_rows():
    pool = AdditiveAttentionPooling(8)
    states = torch.randn(2, 4, 8)
    mask = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]])
    out = pool(states, mask)
    assert torch.isfinite(out).all() and torch.allclose(out[1], torch.zeros(8))


def test_user_encoder_empty_history_is_finite_and_uses_residual_only():
    torch.manual_seed(0)
    encoder = MICASRecUserEncoder(
        dim=16, max_len=5, layers=1, heads=2, num_interests=4, num_users=3
    )
    encoder.eval()
    history = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    candidates = torch.randn(2, 6, 16)
    scores, disagreement = encoder(history, mask, candidates, torch.tensor([0, -1]))
    assert scores.shape == (2, 6) and torch.isfinite(scores).all()
    assert torch.allclose(scores[1], torch.zeros(6))  # unknown user, no history -> 0
    assert disagreement >= 0


def test_segment_softmax_sums_to_one_per_destination():
    scores = torch.tensor([[1.0], [2.0], [0.5], [3.0]])
    index = torch.tensor([0, 0, 1, 1])
    out = _segment_softmax(scores, index, 3)
    assert torch.allclose(out[:2].sum(), torch.tensor(1.0))
    assert torch.allclose(out[2:].sum(), torch.tensor(1.0))


def test_coclick_edges_are_pmi_ranked_and_symmetric():
    edges, weights = mine_coclick_edges([[0, 1, 2], [0, 1], [0, 1, 3], [2, 3]], 5, top_k=1)
    pairs = set(map(tuple, edges.T.tolist()))
    assert (1, 0) in pairs and (0, 1) in pairs
    assert weights.min() >= 0


def test_graph_propagates_signal_to_cold_item_through_entity():
    torch.manual_seed(0)
    # item 0 warm, item 1 cold; both mention entity 0; item 2 isolated.
    graph = build_graph(3, [[0], [0], []], 1, np.array([[0], [0]]), np.array([1.0]))
    encoder = NewsEntityGraphEncoder(8, 1, layers=2, heads=2, dropout=0.0)
    encoder.eval()
    text = torch.randn(3, 8)
    base = encoder(text, graph)
    changed = text.clone()
    changed[0] += 5.0
    after = encoder(changed, graph)
    assert not torch.allclose(base[1], after[1])  # cold item 1 hears warm item 0
    assert torch.allclose(base[2], after[2])  # isolated item 2 unaffected


def _write_fixture(root: Path) -> dict:
    rng = np.random.default_rng(0)
    (root / "items").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "news_id": [f"N{i}" for i in range(NUM_ITEMS)],
                "item_idx": pa.array(range(NUM_ITEMS), pa.int64()),
                "seen_in_train": [i < 9 for i in range(NUM_ITEMS)],
            }
        ),
        root / "items" / "part-0.parquet",
    )
    (root / "users").mkdir()
    pq.write_table(
        pa.table({"user_id": ["U0", "U1", "U2"], "user_idx": pa.array([0, 1, 2], pa.int64())}),
        root / "users" / "part-0.parquet",
    )
    (root / "news").mkdir()
    categories = ["sports" if i % 2 == 0 else "finance" for i in range(NUM_ITEMS)]
    pq.write_table(
        pa.table(
            {
                "item_idx": pa.array(range(NUM_ITEMS), pa.int64()),
                "category": categories,
                "subcategory": [c + "_x" for c in categories],
                "title": [f"title {i}" for i in range(NUM_ITEMS)],
                "abstract": ["" for _ in range(NUM_ITEMS)],
                "title_entity_ids": [[f"Q{i % 3}"] for i in range(NUM_ITEMS)],
                "abstract_entity_ids": [[] for _ in range(NUM_ITEMS)],
            }
        ),
        root / "news" / "part-0.parquet",
    )
    features = root / "b4"
    features.mkdir()
    for name, width in (("title_tfidf", 10), ("abstract_tfidf", 6)):
        matrix = rng.random((NUM_ITEMS, width)).astype(np.float32)
        matrix[:, 0] = [i % 2 for i in range(NUM_ITEMS)]  # category-correlated signal
        sparse.save_npz(features / f"{name}.npz", sparse.csr_matrix(matrix))
    np.save(
        features / "title_entity_embeddings.npy", rng.random((NUM_ITEMS, 100)).astype(np.float32)
    )
    (root / "entity.vec").write_text(
        "\n".join(f"Q{i}\t" + "\t".join(["0.1"] * 100) for i in range(3)), encoding="utf-8"
    )
    start = datetime(2019, 11, 9)
    for split, n in (("train", 80), ("val", 20)):
        rows = {"user_idx": [], "history_item_idxs": [], "candidate_item_idxs": [], "labels": []}
        stamps = [start + timedelta(hours=i + (100 if split == "val" else 0)) for i in range(n)]
        for i in range(n):
            likes_even = i % 2 == 0
            history = [j for j in range(9) if (j % 2 == 0) == likes_even][:4]
            cands = rng.permutation(NUM_ITEMS)[:5].tolist()
            labels = [int((c % 2 == 0) == likes_even) for c in cands]
            if sum(labels) == 0:
                labels[0] = 1
            rows["user_idx"].append(i % 3)
            rows["history_item_idxs"].append(history if i % 7 else [])
            rows["candidate_item_idxs"].append(cands)
            rows["labels"].append(labels)
        (root / split).mkdir()
        pq.write_table(
            pa.table(
                {
                    "user_idx": pa.array(rows["user_idx"], pa.int64()),
                    "history_item_idxs": pa.array(rows["history_item_idxs"], pa.list_(pa.int64())),
                    "candidate_item_idxs": pa.array(
                        rows["candidate_item_idxs"], pa.list_(pa.int64())
                    ),
                    "labels": pa.array(rows["labels"], pa.list_(pa.int8())),
                    "timestamp": pa.array(stamps, pa.timestamp("us")),
                }
            ),
            root / split / "part-0.parquet",
        )
    np.save(
        root / "first_seen.npy",
        compute_item_first_seen([root / "train", root / "val"], NUM_ITEMS),
    )
    return {
        "experiment_name": "test_cog",
        "data": {
            "train_impressions": str(root / "train"),
            "val_impressions": str(root / "val"),
            "items_mapping": str(root / "items"),
            "users_mapping": str(root / "users"),
            "news_paths": [str(root / "news")],
            "feature_dir": str(features),
            "cache_dir": str(root / "cache"),
            "entity_vec_paths": [str(root / "entity.vec")],
            "max_val_impressions": None,
            "item_first_seen": str(root / "first_seen.npy"),
        },
        "news_encoder": {"backbone": "features", "svd_dim": 4},
        "model": {"dim": 16, "max_history": 4, "layers": 1, "heads": 2, "num_interests": 3},
        "graph": {"enabled": True, "coclick_min_count": 1, "heads": 2},
        "train": {
            "device": "cpu",
            "batch_size": 8,
            "epochs_text": 2,
            "epochs_graph": 1,
            "num_workers": 0,
            "lr_head": 3e-3,
            "log_every": 0,
        },
        "output": {
            "checkpoint": str(root / "out" / "cog.pkl"),
            "news_table": str(root / "out" / "table.npy"),
            "summary": str(root / "out" / "summary.json"),
        },
    }


def test_click_dataset_samples_same_impression_negatives(tmp_path):
    config = _write_fixture(tmp_path)
    arrays = load_impressions(config["data"]["train_impressions"])
    dataset = ClickSampleDataset(arrays, NUM_ITEMS, max_history=4, num_negatives=4)
    sample = dataset[0]
    row = int(dataset.click_rows[0])
    candidates, labels = arrays.candidates(row)
    negatives = set(candidates[labels == 0].tolist())
    assert sample["candidates"][0].item() == dataset.click_items[0]
    assert set(sample["candidates"][1:].tolist()) <= negatives or not negatives
    assert sample["history"].shape == (4,)


def test_model_forward_backward_with_in_batch_negatives():
    torch.manual_seed(0)
    dense = np.random.default_rng(0).random((NUM_ITEMS, 8)).astype(np.float32)
    encoder = FeatureNewsEncoder(dense, np.zeros(NUM_ITEMS, int), np.zeros(NUM_ITEMS, int), dim=16)
    user = MICASRecUserEncoder(dim=16, max_len=4, layers=1, heads=2, num_interests=3)
    model = CoGNewsModel(user, news_encoder=encoder)
    batch = {
        "history": torch.tensor([[0, 1, -1, -1], [-1, -1, -1, -1]]),
        "candidates": torch.tensor([[2, 3, 4], [2, 5, 6]]),  # duplicate positive across rows
        "user": torch.tensor([0, 1]),
    }
    loss, stats = model(batch)
    loss.backward()
    assert torch.isfinite(loss) and stats["ce"] > 0
    assert any(p.grad is not None for p in model.parameters())


def test_train_cog_news_end_to_end_features_backbone(tmp_path):
    from src.models.cog_news.train import train_cog_news
    from src.models.hybrid.fusion import branch_signal_mask

    config = _write_fixture(tmp_path)
    recommender = train_cog_news(config)
    summary = json.loads(Path(config["output"]["summary"]).read_text())
    assert summary["stage_text"]["best_epoch"] in (1, 2)
    assert summary["graph"]["coclick_edges"] > 0
    assert summary["selected_stage"] in ("text", "graph")
    best = max(
        summary["stage_text"]["best_val_ndcg@10"], summary["stage_graph"]["best_val_ndcg@10"]
    )
    chosen = summary[f"stage_{summary['selected_stage']}"]["best_val_ndcg@10"]
    assert chosen == best
    assert np.load(config["output"]["news_table"]).shape == (NUM_ITEMS, 16)
    scores = recommender.predict(np.array([0]), np.array([0, 1, 11, 99]), history_item_idxs=[0, 2])
    assert np.isfinite(scores).all() and scores[3] < scores[:3].min()
    cold_scores = recommender.predict(np.array([-1]), np.array([0, 1]), history_item_idxs=[])
    assert np.isfinite(cold_scores).all()
    mask = branch_signal_mask(recommender, -1, np.array([0, 1]), [])
    assert not mask.any()
    assert recommender.encode_history([0, 2]).shape == (16,)
    loaded = type(recommender).load(config["output"]["checkpoint"])
    np.testing.assert_allclose(
        loaded.predict(np.array([0]), np.array([0, 1]), history_item_idxs=[0]),
        recommender.predict(np.array([0]), np.array([0, 1]), history_item_idxs=[0]),
        rtol=1e-5,
    )
    with pytest.raises(NotImplementedError):
        recommender.fit(None)


class _FakeBackbone(torch.nn.Module):
    """Stand-in for a HF encoder: per-token embedding, no positional mixing."""

    def __init__(self, vocab: int = 50, hidden: int = 8):
        super().__init__()
        self.config = type("Config", (), {"hidden_size": hidden})()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.encoder = torch.nn.Module()
        self.encoder.layer = torch.nn.ModuleList([torch.nn.Linear(hidden, hidden)])
        self.seen_widths: list[int] = []

    def forward(self, input_ids, attention_mask):
        self.seen_widths.append(int(input_ids.shape[1]))
        states = self.encoder.layer[0](self.embed(input_ids))
        return type("Output", (), {"last_hidden_state": states})()


def test_plm_encoder_trims_padding_and_encode_all_keeps_item_order(monkeypatch):
    import sys
    import types

    from src.models.cog_news.news_encoder import PLMNewsEncoder

    fake = types.ModuleType("transformers")
    fake.AutoModel = type(
        "AutoModel", (), {"from_pretrained": staticmethod(lambda name: _FakeBackbone().half())}
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    rng = np.random.default_rng(0)
    lengths = rng.integers(2, 9, size=37)
    ids = np.zeros((37, 12), dtype=np.int64)
    mask = np.zeros((37, 12), dtype=np.int64)
    for row, length in enumerate(lengths):
        ids[row, :length] = rng.integers(1, 50, size=length)
        mask[row, :length] = 1
    encoder = PLMNewsEncoder(ids, mask, "fake", dim=4, trainable_layers=1).eval()
    assert all(p.dtype == torch.float32 for p in encoder.parameters())  # half hub weights upcast
    with torch.no_grad():
        single = torch.cat([encoder(torch.tensor([i])) for i in range(37)])
        table = encoder.encode_all(batch_size=8)
    np.testing.assert_allclose(table.numpy(), single.numpy(), rtol=1e-5, atol=1e-6)
    assert max(encoder.backbone.seen_widths) <= int(lengths.max()) < 12


def test_save_outputs_does_not_touch_the_live_user_encoder(tmp_path):
    from src.models.cog_news.train import DEFAULTS, _save_outputs, merge_config

    cfg = merge_config(
        {
            "output": {
                "checkpoint": str(tmp_path / "ck.pkl"),
                "news_table": str(tmp_path / "table.npy"),
                "summary": str(tmp_path / "summary.json"),
            }
        }
    )
    assert DEFAULTS["train"]["time_budget_hours"] is None
    encoder = MICASRecUserEncoder(dim=8, max_len=5, layers=1, heads=2, num_interests=2)
    encoder.train()
    recommender = _save_outputs(
        cfg, torch.randn(6, 8), encoder, 5, 0, {"selected_stage": "text"}, setup_logger("t")
    )
    assert encoder.training  # live encoder untouched (the recommender owns a copy)
    assert recommender.user_encoder is not encoder
    assert (tmp_path / "ck.pkl").is_file()


def test_time_budget_stops_stages_but_still_writes_a_checkpoint(tmp_path):
    from src.models.cog_news.train import train_cog_news

    config = _write_fixture(tmp_path)
    config["train"]["time_budget_hours"] = 1e-9
    config["train"]["eval_reserve_minutes"] = 0.0
    recommender = train_cog_news(config)
    summary = json.loads(Path(config["output"]["summary"]).read_text())
    assert summary["stage_text"]["stopped_by_time_budget"] is True
    assert summary["stage_text"]["history"] == []
    assert summary["selected_stage"] == "text"
    assert Path(config["output"]["checkpoint"]).is_file()
    assert np.isfinite(
        recommender.predict(np.array([0]), np.array([0, 1]), history_item_idxs=[0])
    ).all()
