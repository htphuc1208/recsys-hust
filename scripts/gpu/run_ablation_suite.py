"""Controlled 10-model ablation & shared-BGE baseline study for PLM-MINER on MIND Large.

Designed for Kaggle GPU (T4 / P100) or Cloud GPU.
Encodes all 130,379 MIND articles ONCE with frozen vanilla ``BAAI/bge-base-en-v1.5``
(zero leakage, identical News Encoder across every variant), then trains all 10 models
on the exact same Full Train split (Days 09-14/11, 3,383,656 clicks), exact same seed,
optimizer, and 2-epoch budget, and evaluates every model on all 376,471 Dev impressions
(Day 15/11), reporting overall, cold-item (46,547), warm-item (337,719), and user slices.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.ranking_metrics import mrr_at_k, ndcg_at_k, recall_at_k  # noqa: E402
from src.models.plm_miner.data import ImpressionArrays, load_impressions  # noqa: E402
from src.models.plm_miner.inputs import (  # noqa: E402
    category_ids,
    load_news_metadata,
    num_items_from_mapping,
)
from src.models.plm_miner.model import PLMMINERModel  # noqa: E402
from src.models.plm_miner.news_encoder import amp_dtype, build_news_text  # noqa: E402
from src.models.plm_miner.train import auc_score  # noqa: E402
from src.models.plm_miner.user_encoder import (  # noqa: E402
    CAUMUserEncoder,
    MeanPoolUserEncoder,
    MINERUserEncoder,
    NRMSUserEncoder,
)


def concat_impressions(parts: list[ImpressionArrays]) -> ImpressionArrays:
    """Concatenate multiple ImpressionArrays (e.g. temporal subtrain + val == full train)."""
    if len(parts) == 1:
        return parts[0]
    hist_offsets = [np.zeros(1, dtype=np.int64)]
    cand_offsets = [np.zeros(1, dtype=np.int64)]
    h_shift = 0
    c_shift = 0
    for p in parts:
        hist_offsets.append(p.hist_offsets[1:] + h_shift)
        cand_offsets.append(p.cand_offsets[1:] + c_shift)
        h_shift += int(p.hist_flat.size)
        c_shift += int(p.cand_flat.size)
    has_seen = all(p.cand_seen_flat is not None for p in parts)
    return ImpressionArrays(
        user_idx=np.concatenate([p.user_idx for p in parts]),
        hist_flat=np.concatenate([p.hist_flat for p in parts]),
        hist_offsets=np.concatenate(hist_offsets),
        cand_flat=np.concatenate([p.cand_flat for p in parts]),
        label_flat=np.concatenate([p.label_flat for p in parts]),
        cand_offsets=np.concatenate(cand_offsets),
        cand_seen_flat=(
            np.concatenate([p.cand_seen_flat for p in parts if p.cand_seen_flat is not None])
            if has_seen
            else None
        ),
    )


def build_frozen_bge_embeddings(
    news_paths: list[Path],
    num_items: int,
    cache_path: Path,
    *,
    model_name: str = "BAAI/bge-base-en-v1.5",
    max_tokens: int = 96,
    batch_size: int = 512,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode all catalog news once using frozen vanilla BGE-base (CLS L2-normalized)."""
    meta = load_news_metadata(news_paths, num_items)
    raw_cats, _ = category_ids(meta["category"])
    item_cat_1idx = np.where(raw_cats >= 0, raw_cats + 1, 0).astype(np.int64)

    if cache_path.is_file():
        arr = np.load(cache_path)
        if arr.shape[0] == num_items:
            print(f"[bge] Loaded cached frozen BGE embeddings: {cache_path} {arr.shape}")
            return arr, item_cat_1idx

    from transformers import AutoModel, AutoTokenizer

    t0 = time.perf_counter()
    print(f"[bge] Encoding {num_items:,} articles with frozen {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "right"
    backbone = AutoModel.from_pretrained(model_name).to(device).eval()
    texts = [
        build_news_text(c, s, t, a, text_format="cat_title_abstract")
        for c, s, t, a in zip(
            meta["category"], meta["subcategory"], meta["title"], meta["abstract"], strict=True
        )
    ]

    hidden = int(backbone.config.hidden_size)
    out = np.zeros((num_items, hidden), dtype=np.float16)
    use_amp = device.type == "cuda"
    dtype = amp_dtype(device)

    with torch.no_grad():
        for start in range(0, num_items, batch_size):
            end = min(start + batch_size, num_items)
            enc = tokenizer(
                texts[start:end],
                max_length=max_tokens,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                hs = backbone(**enc).last_hidden_state[:, 0]
            cls_vec = F.normalize(hs.float(), dim=-1)
            out[start:end] = cls_vec.cpu().numpy().astype(np.float16)
            if (start // batch_size) % 50 == 0 or end == num_items:
                print(
                    f"[bge]   {end:,}/{num_items:,} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, out)
    del backbone
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[bge] Saved {cache_path} ({out.nbytes / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s")
    return out, item_cat_1idx


class FrozenBGENewsEncoder(nn.Module):
    """Shared trainable 768 -> 256 projection head over frozen vanilla BGE-base embeddings."""

    def __init__(self, base_embeddings: np.ndarray, dim: int = 256, dropout: float = 0.1):
        super().__init__()
        tensor = torch.as_tensor(base_embeddings, dtype=torch.float16)
        self.register_buffer("base_emb", tensor, persistent=False)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(int(tensor.shape[1]), dim)
        self.norm = nn.LayerNorm(dim)
        self.dim = dim
        self.num_items = int(tensor.shape[0])

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        x = self.base_emb[item_ids.clamp(0, self.num_items - 1)].to(self.proj.weight.dtype)
        return self.norm(self.proj(self.dropout(x)))

    @torch.no_grad()
    def encode_all(self, batch_size: int = 16384) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            outs = []
            dev = self.proj.weight.device
            for start in range(0, self.num_items, batch_size):
                end = min(start + batch_size, self.num_items)
                x = self.base_emb[start:end].to(device=dev, dtype=self.proj.weight.dtype)
                outs.append(self.norm(self.proj(x)))
            return torch.cat(outs, dim=0)
        finally:
            self.train(was_training)


class FastClickBuffer:
    """Pre-padded histories + vectorized negative sampling per epoch for near-100% GPU utilization."""

    def __init__(
        self,
        arrays: ImpressionArrays,
        num_items: int,
        max_history: int = 50,
        num_negatives: int = 4,
    ):
        t0 = time.perf_counter()
        self.num_items = num_items
        self.max_history = max_history
        self.num_negatives = num_negatives
        self.arrays = arrays

        n_imp = arrays.num_impressions
        self.hist_padded = np.full((n_imp, max_history), -1, dtype=np.int32)
        h_flat = arrays.hist_flat
        h_off = arrays.hist_offsets
        for r in range(n_imp):
            seg = h_flat[h_off[r] : h_off[r + 1]]
            if seg.size == 0:
                continue
            valid = seg[(seg >= 0) & (seg < num_items)]
            if valid.size > max_history:
                valid = valid[-max_history:]
            if valid.size:
                self.hist_padded[r, : valid.size] = valid

        rows = np.repeat(np.arange(n_imp, dtype=np.int32), np.diff(arrays.cand_offsets))
        clicked = arrays.label_flat == 1
        in_cat = (arrays.cand_flat >= 0) & (arrays.cand_flat < num_items)
        mask_pos = clicked & in_cat
        self.click_rows = rows[mask_pos]
        self.click_pos = arrays.cand_flat[mask_pos].astype(np.int32)

        # Compact CSR of valid negative candidates per impression
        neg_mask = (arrays.label_flat == 0) & in_cat
        self.neg_flat = arrays.cand_flat[neg_mask].astype(np.int32)
        neg_counts = np.bincount(rows[neg_mask], minlength=n_imp)
        self.neg_offsets = np.concatenate([[0], np.cumsum(neg_counts)]).astype(np.int64)
        self.neg_counts = neg_counts.astype(np.int32)

        print(
            f"[data] Prepared FastClickBuffer: {n_imp:,} imps, {self.click_rows.size:,} clicks "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    def sample_epoch(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Return shuffled (rows [N], candidates [N, 1+K]) for one epoch."""
        rng = np.random.default_rng(seed)
        n = self.click_rows.size
        perm = rng.permutation(n)
        rows = self.click_rows[perm]
        pos = self.click_pos[perm]

        counts = self.neg_counts[rows]  # [N]
        starts = self.neg_offsets[rows]  # [N]
        k = self.num_negatives
        cands = np.empty((n, 1 + k), dtype=np.int32)
        cands[:, 0] = pos

        has_neg = counts > 0
        if bool(has_neg.any()):
            # Vectorized uniform sampling with replacement within each row's negatives
            # (matches MIND npratio sampling closely; exact when negs <= K, near-exact when negs >> K)
            u = rng.random((int(has_neg.sum()), k))
            offsets = (u * counts[has_neg, None]).astype(np.int64)
            cands[has_neg, 1:] = self.neg_flat[starts[has_neg, None] + offsets]
        if bool((~has_neg).any()):
            cands[~has_neg, 1:] = rng.integers(
                0, self.num_items, size=(int((~has_neg).sum()), k), dtype=np.int32
            )
        return rows, cands


ABLATION_SPECS: list[dict[str, Any]] = [
    # --- Shared-BGE Baselines (Critique 10.22) ---
    {
        "name": "bge_mean_pooling",
        "label": "BGE (frozen) + Mean Pooling",
        "group": "shared_bge_baseline",
        "user_encoder": "mean_pooling",
        "content_prior": True,
        "disagreement_weight": 0.0,
    },
    {
        "name": "bge_nrms",
        "label": "BGE (frozen) + NRMS",
        "group": "shared_bge_baseline",
        "user_encoder": "nrms",
        "content_prior": True,
        "disagreement_weight": 0.0,
    },
    {
        "name": "bge_caum_only",
        "label": "BGE (frozen) + Candidate-aware (CAUM)",
        "group": "shared_bge_baseline",
        "user_encoder": "caum",
        "recency_embedding": True,
        "category_aware": True,
        "content_prior": True,
        "disagreement_weight": 0.0,
    },
    {
        "name": "bge_miner_base",
        "label": "BGE (frozen) + MINER gốc",
        "group": "shared_bge_baseline",
        "user_encoder": "miner",
        "recency_embedding": False,
        "category_aware": True,
        "candidate_cross_attn": False,
        "content_prior": False,
        "disagreement_weight": 0.4,
    },
    # --- PLM-MINER Full (Frozen BGE) & 5 Single-Component Ablations (Critique 10.21) ---
    {
        "name": "plm_miner_frozen_full",
        "label": "PLM-MINER (frozen BGE, đầy đủ)",
        "group": "ablation_anchor",
        "user_encoder": "miner",
        "recency_embedding": True,
        "category_aware": True,
        "candidate_cross_attn": True,
        "content_prior": True,
        "disagreement_weight": 0.4,
    },
    {
        "name": "ablation_no_recency",
        "label": "PLM-MINER bỏ Recency",
        "group": "ablation",
        "user_encoder": "miner",
        "recency_embedding": False,
        "category_aware": True,
        "candidate_cross_attn": True,
        "content_prior": True,
        "disagreement_weight": 0.4,
    },
    {
        "name": "ablation_no_category_bias",
        "label": "PLM-MINER bỏ Category Bias",
        "group": "ablation",
        "user_encoder": "miner",
        "recency_embedding": True,
        "category_aware": False,
        "candidate_cross_attn": True,
        "content_prior": True,
        "disagreement_weight": 0.4,
    },
    {
        "name": "ablation_no_caum",
        "label": "PLM-MINER bỏ Candidate-aware",
        "group": "ablation",
        "user_encoder": "miner",
        "recency_embedding": True,
        "category_aware": True,
        "candidate_cross_attn": False,
        "content_prior": True,
        "disagreement_weight": 0.4,
    },
    {
        "name": "ablation_no_content_prior",
        "label": "PLM-MINER bỏ Content Prior",
        "group": "ablation",
        "user_encoder": "miner",
        "recency_embedding": True,
        "category_aware": True,
        "candidate_cross_attn": True,
        "content_prior": False,
        "disagreement_weight": 0.4,
    },
    {
        "name": "ablation_no_diversity_loss",
        "label": "PLM-MINER bỏ Diversity Loss",
        "group": "ablation",
        "user_encoder": "miner",
        "recency_embedding": True,
        "category_aware": True,
        "candidate_cross_attn": True,
        "content_prior": True,
        "disagreement_weight": 0.0,
    },
]


def build_model_from_spec(
    spec: dict[str, Any],
    base_embeddings: np.ndarray,
    item_cat_1idx: np.ndarray,
    *,
    dim: int = 256,
    max_history: int = 50,
    dropout: float = 0.1,
) -> PLMMINERModel:
    news_encoder = FrozenBGENewsEncoder(base_embeddings, dim=dim, dropout=dropout)
    num_cats = int(item_cat_1idx.max())
    cat_aware = bool(spec.get("category_aware", False))
    enc_type = str(spec["user_encoder"])

    if enc_type == "mean_pooling":
        user_encoder: nn.Module = MeanPoolUserEncoder(
            dim=dim, content_prior=bool(spec.get("content_prior", True)), dropout=dropout
        )
    elif enc_type == "nrms":
        user_encoder = NRMSUserEncoder(
            dim=dim, num_heads=4, content_prior=bool(spec.get("content_prior", True)), dropout=dropout
        )
    elif enc_type == "caum":
        user_encoder = CAUMUserEncoder(
            dim=dim,
            num_categories=num_cats if cat_aware else 0,
            category_dim=64,
            content_prior=bool(spec.get("content_prior", True)),
            dropout=dropout,
            recency_embedding=bool(spec.get("recency_embedding", True)),
            max_history=max_history,
        )
    elif enc_type == "miner":
        user_encoder = MINERUserEncoder(
            dim=dim,
            num_interests=16,
            num_categories=num_cats if cat_aware else 0,
            category_dim=64,
            content_prior=bool(spec.get("content_prior", True)),
            dropout=dropout,
            recency_embedding=bool(spec.get("recency_embedding", False)),
            max_history=max_history,
            history_self_attn=False,
            candidate_cross_attn=bool(spec.get("candidate_cross_attn", False)),
        )
    else:
        raise ValueError(f"Unknown user_encoder: {enc_type}")

    cat_tensor = torch.as_tensor(item_cat_1idx, dtype=torch.long) if cat_aware else None
    return PLMMINERModel(
        news_encoder=news_encoder,
        user_encoder=user_encoder,
        item_category=cat_tensor,
        disagreement_weight=float(spec.get("disagreement_weight", 0.0)),
        in_batch_negatives=False,
    )


@torch.no_grad()
def evaluate_full_dev(
    model: PLMMINERModel,
    dev_arrays: ImpressionArrays,
    dev_hist_padded: np.ndarray,
    seen_in_train: np.ndarray,
    num_items: int,
    device: torch.device,
    *,
    batch_impressions: int = 256,
) -> dict[str, Any]:
    """Full 376,471-impression Dev evaluation with length bucketing on GPU."""
    t0 = time.perf_counter()
    model.eval()
    use_amp = device.type == "cuda"
    dtype = amp_dtype(device)

    table = model.news_encoder.encode_all().to(device=device, dtype=torch.float32)

    c_off = dev_arrays.cand_offsets
    c_flat = dev_arrays.cand_flat
    l_flat = dev_arrays.label_flat
    users = dev_arrays.user_idx

    # Bucket rows by candidate count for fast minimal-padding GPU inference
    cand_lens = np.diff(c_off)
    valid_rows = np.flatnonzero(
        np.add.reduceat(l_flat.astype(np.int32), c_off[:-1]) > 0
    )
    order = valid_rows[np.argsort(cand_lens[valid_rows], kind="stable")]

    ndcg5s, ndcg10s, rec10s, mrr10s, aucs = [], [], [], [], []
    cold_ndcg10s, cold_aucs = [], []
    warm_ndcg10s, warm_aucs = [], []
    cold_user_ndcg10s, warm_user_ndcg10s = [], []
    disagreement_vals = []

    for start in range(0, order.size, batch_impressions):
        chunk_rows = order[start : start + batch_impressions]
        bsz = chunk_rows.size
        max_c = int(cand_lens[chunk_rows[-1]])

        cand_ids = np.zeros((bsz, max_c), dtype=np.int64)
        c_sizes = np.empty(bsz, dtype=np.int32)
        for i, r in enumerate(chunk_rows):
            s, e = int(c_off[r]), int(c_off[r + 1])
            seg = c_flat[s:e]
            c_sizes[i] = seg.size
            cand_ids[i, : seg.size] = np.clip(seg, 0, num_items - 1)

        hist_t = torch.from_numpy(dev_hist_padded[chunk_rows].astype(np.int64)).to(
            device, non_blocking=True
        )
        cand_t = torch.from_numpy(cand_ids).to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            scores_t, dis_t = model.score(hist_t, cand_t, table=table)
        scores_np = scores_t.float().cpu().numpy()
        if isinstance(model.user_encoder, MINERUserEncoder):
            disagreement_vals.append(float(dis_t.float().item()))

        for i, r in enumerate(chunk_rows):
            s, e = int(c_off[r]), int(c_off[r + 1])
            c = c_flat[s:e]
            labels = l_flat[s:e]
            sc = scores_np[i, : c.size]
            rank_idx = np.argsort(-sc, kind="stable")
            ranked = [int(c[j]) for j in rank_idx]
            pos_idx = np.flatnonzero(labels == 1)
            truth = {int(c[j]) for j in pos_idx}

            n10 = ndcg_at_k(ranked, truth, 10)
            ndcg5s.append(ndcg_at_k(ranked, truth, 5))
            ndcg10s.append(n10)
            rec10s.append(recall_at_k(ranked, truth, 10))
            mrr10s.append(mrr_at_k(ranked, truth, 10))
            imp_auc = auc_score(sc, labels == 1)
            aucs.append(imp_auc)

            # User slice (matches src/evaluate.py: cold user if unknown or history <= 5)
            h_len = int(dev_arrays.hist_offsets[r + 1] - dev_arrays.hist_offsets[r])
            if int(users[r]) < 0 or h_len <= 5:
                cold_user_ndcg10s.append(n10)
            else:
                warm_user_ndcg10s.append(n10)

            # Catalog cold / warm item slices (strictly clicked items, matching Bảng 6.3)
            in_bounds = (c >= 0) & (c < seen_in_train.size)
            c_seen = np.zeros(c.size, dtype=bool)
            c_seen[in_bounds] = seen_in_train[c[in_bounds]]
            cold_truth = {int(c[j]) for j in pos_idx if not c_seen[j]}
            warm_truth = {int(c[j]) for j in pos_idx if c_seen[j]}
            if cold_truth:
                cold_ndcg10s.append(ndcg_at_k(ranked, cold_truth, 10))
                cold_aucs.append(auc_score(sc, (labels == 1) & (~c_seen)))
            if warm_truth:
                warm_ndcg10s.append(ndcg_at_k(ranked, warm_truth, 10))
                warm_aucs.append(auc_score(sc, (labels == 1) & c_seen))

    elapsed = time.perf_counter() - t0
    out: dict[str, Any] = {
        "overall": {
            "count": len(ndcg10s),
            "ndcg@5": round(float(np.mean(ndcg5s)), 6),
            "ndcg@10": round(float(np.mean(ndcg10s)), 6),
            "recall@10": round(float(np.mean(rec10s)), 6),
            "mrr@10": round(float(np.mean(mrr10s)), 6),
            "auc": round(float(np.mean(aucs)), 6),
        },
        "cold_item": {
            "count": len(cold_ndcg10s),
            "ndcg@10": round(float(np.mean(cold_ndcg10s)) if cold_ndcg10s else 0.0, 6),
            "auc": round(float(np.mean(cold_aucs)) if cold_aucs else 0.0, 6),
        },
        "warm_item": {
            "count": len(warm_ndcg10s),
            "ndcg@10": round(float(np.mean(warm_ndcg10s)) if warm_ndcg10s else 0.0, 6),
            "auc": round(float(np.mean(warm_aucs)) if warm_aucs else 0.0, 6),
        },
        "cold_user": {
            "count": len(cold_user_ndcg10s),
            "ndcg@10": round(float(np.mean(cold_user_ndcg10s)) if cold_user_ndcg10s else 0.0, 6),
        },
        "warm_user": {
            "count": len(warm_user_ndcg10s),
            "ndcg@10": round(float(np.mean(warm_user_ndcg10s)) if warm_user_ndcg10s else 0.0, 6),
        },
        "eval_seconds": round(elapsed, 2),
    }
    if disagreement_vals:
        out["mean_interest_disagreement"] = round(float(np.mean(disagreement_vals)), 6)
    return out


def train_and_evaluate_variant(
    spec: dict[str, Any],
    train_buf: FastClickBuffer,
    dev_arrays: ImpressionArrays,
    dev_hist_padded: np.ndarray,
    base_embeddings: np.ndarray,
    item_cat_1idx: np.ndarray,
    seen_in_train: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = build_model_from_spec(spec, base_embeddings, item_cat_1idx).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    n_clicks = train_buf.click_rows.size
    steps_per_epoch = math.ceil(n_clicks / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    t0 = time.perf_counter()
    global_step = 0
    last_loss = 0.0
    print(
        f"\n=== [{spec['name']}] {spec['label']} | params={trainable_params:,} | "
        f"epochs={epochs} ({total_steps:,} steps) ===",
        flush=True,
    )

    model.train()
    for ep in range(epochs):
        ep_t0 = time.perf_counter()
        rows_ep, cands_ep = train_buf.sample_epoch(seed + ep * 1009)
        loss_sum = 0.0
        n_batches = 0
        for start in range(0, rows_ep.size, batch_size):
            end = min(start + batch_size, rows_ep.size)
            b_rows = rows_ep[start:end]
            hist_t = torch.from_numpy(train_buf.hist_padded[b_rows].astype(np.int64)).to(
                device, non_blocking=True
            )
            cand_t = torch.from_numpy(cands_ep[start:end].astype(np.int64)).to(
                device, non_blocking=True
            )
            row_t = torch.from_numpy(b_rows.astype(np.int64)).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                loss, _stats = model({"history": hist_t, "candidates": cand_t, "row": row_t})
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_val = float(loss.detach())
            loss_sum += loss_val
            n_batches += 1
            global_step += 1
            if global_step % 3000 == 0:
                rate = (end) / max(1e-6, time.perf_counter() - ep_t0)
                print(
                    f"  ep {ep + 1}/{epochs} step {global_step:,}/{total_steps:,} "
                    f"loss={loss_sum / n_batches:.4f} ({rate:,.0f} clicks/s)",
                    flush=True,
                )
        last_loss = loss_sum / max(1, n_batches)
        print(
            f"  [ep {ep + 1}/{epochs} done] avg_loss={last_loss:.4f} "
            f"({time.perf_counter() - ep_t0:.1f}s)",
            flush=True,
        )

    train_seconds = time.perf_counter() - t0
    learned_params: dict[str, float] = {}
    if getattr(model.user_encoder, "category_lambda", None) is not None:
        learned_params["category_lambda"] = round(
            float(model.user_encoder.category_lambda.detach().cpu().item()), 6
        )
    if getattr(model.user_encoder, "caum_gate", None) is not None:
        learned_params["caum_gate"] = round(
            float(model.user_encoder.caum_gate.detach().cpu().item()), 6
        )

    metrics = evaluate_full_dev(
        model,
        dev_arrays,
        dev_hist_padded,
        seen_in_train,
        train_buf.num_items,
        device,
    )
    ov = metrics["overall"]
    ci = metrics["cold_item"]
    wi = metrics["warm_item"]
    print(
        f"  [DEV 376K] NDCG@10={ov['ndcg@10']:.4f} AUC={ov['auc']:.4f} "
        f"MRR@10={ov['mrr@10']:.4f} Cold={ci['ndcg@10']:.4f} Warm={wi['ndcg@10']:.4f} "
        f"params={learned_params} train={train_seconds:.1f}s eval={metrics['eval_seconds']:.1f}s",
        flush=True,
    )

    result = {
        "name": spec["name"],
        "label": spec["label"],
        "group": spec["group"],
        "spec": spec,
        "trainable_params": trainable_params,
        "epochs": epochs,
        "steps": global_step,
        "final_train_loss": round(last_loss, 6),
        "train_seconds": round(train_seconds, 2),
        "learned_params": learned_params,
        "metrics": metrics,
    }
    del model, optimizer, scheduler, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Controlled 10-model PLM-MINER ablation suite")
    p.add_argument("--data-root", default="data/processed/mind_large")
    p.add_argument(
        "--train-paths",
        default=None,
        help="Comma-separated train impression parquet dirs (defaults to temporal/subtrain + temporal/val or train/impressions)",
    )
    p.add_argument("--bge-cache", default="bge_frozen_768.npy")
    p.add_argument("--output", default="ablation_results.json")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-impressions", type=int, default=None)
    p.add_argument("--max-dev-impressions", type=int, default=None)
    p.add_argument("--only", default=None, help="Comma-separated subset of variant names to run")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"[env] GPU: {torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("[env] Running on CPU", flush=True)

    root = Path(args.data_root)
    num_items, seen_in_train = num_items_from_mapping(root / "mappings/items")
    news_paths = [root / "train/news", root / "dev/news", root / "test/news"]
    base_embeddings, item_cat_1idx = build_frozen_bge_embeddings(
        news_paths,
        num_items,
        Path(args.bge_cache),
        device=device,
    )

    if args.train_paths:
        train_dirs = [Path(x.strip()) for x in args.train_paths.split(",") if x.strip()]
    elif (root / "train/impressions").exists():
        train_dirs = [root / "train/impressions"]
    else:
        train_dirs = [root / "temporal/subtrain/impressions", root / "temporal/val/impressions"]

    print(f"[data] Loading train from {[str(d) for d in train_dirs]}...", flush=True)
    train_parts = [load_impressions(d, max_impressions=args.max_train_impressions) for d in train_dirs]
    train_arrays = concat_impressions(train_parts)
    del train_parts
    train_buf = FastClickBuffer(train_arrays, num_items=num_items, max_history=50, num_negatives=4)
    del train_arrays
    gc.collect()

    print("[data] Loading dev impressions...", flush=True)
    dev_arrays = load_impressions(
        root / "dev/impressions", max_impressions=args.max_dev_impressions
    )
    dev_hist_padded = np.full((dev_arrays.num_impressions, 50), -1, dtype=np.int32)
    for r in range(dev_arrays.num_impressions):
        seg = dev_arrays.hist_flat[dev_arrays.hist_offsets[r] : dev_arrays.hist_offsets[r + 1]]
        if seg.size:
            valid = seg[(seg >= 0) & (seg < num_items)]
            if valid.size > 50:
                valid = valid[-50:]
            if valid.size:
                dev_hist_padded[r, : valid.size] = valid

    out_path = Path(args.output)
    payload: dict[str, Any] = {
        "protocol": {
            "backbone": "BAAI/bge-base-en-v1.5 (frozen vanilla CLS 768d + trainable 768->256 projection)",
            "train_clicks": int(train_buf.click_rows.size),
            "dev_impressions": int(dev_arrays.num_impressions),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "num_negatives": 4,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
        "results": {},
    }
    if args.resume and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        payload["results"] = existing.get("results", {})
        print(f"[resume] Loaded {len(payload['results'])} existing results", flush=True)

    only_set = {x.strip() for x in args.only.split(",")} if args.only else None
    for spec in ABLATION_SPECS:
        name = spec["name"]
        if only_set is not None and name not in only_set:
            continue
        if name in payload["results"]:
            print(f"[skip] {name} already completed", flush=True)
            continue
        res = train_and_evaluate_variant(
            spec,
            train_buf,
            dev_arrays,
            dev_hist_padded,
            base_embeddings,
            item_cat_1idx,
            seen_in_train,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )
        payload["results"][name] = res
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary table
    print("\n" + "=" * 96)
    print(f"{'Model':32s} | {'NDCG@10':>8s} | {'AUC':>8s} | {'MRR@10':>8s} | {'Cold':>8s} | {'Warm':>8s}")
    print("-" * 96)
    for spec in ABLATION_SPECS:
        r = payload["results"].get(spec["name"])
        if not r:
            continue
        ov = r["metrics"]["overall"]
        ci = r["metrics"]["cold_item"]
        wi = r["metrics"]["warm_item"]
        print(
            f"{spec['name']:32s} | {ov['ndcg@10']:8.4f} | {ov['auc']:8.4f} | "
            f"{ov['mrr@10']:8.4f} | {ci['ndcg@10']:8.4f} | {wi['ndcg@10']:8.4f}"
        )
    print("=" * 96)


if __name__ == "__main__":
    main()
