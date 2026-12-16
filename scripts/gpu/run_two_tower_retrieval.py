"""Two-Tower Contrastive Retrieval study (InfoNCE + in-batch + uniform catalog + hard negatives).

Directly addresses the Ranking-vs-Retrieval loss mismatch on Microsoft MIND Large:
- Trains dedicated Item Tower + User Tower (1-vector and 4-interest) with Hybrid InfoNCE
  on Full Train (Days 09-14/11, 3,383,656 clicks) over frozen vanilla BGE-base 768d embeddings.
- Evaluates catalog retrieval on the exact same first 2,000 labeled Dev impressions (Day 15/11)
  with strict non-label temporal availability filtering (t_0 <= t, excluding 26,228 Test-only
  articles) across 4 freshness windows: Unlimited, 72h, 48h, and 24h.
- Exports top-200 retrieved candidate IDs for the 2,000 Dev impressions so the production
  PLM-MINER Refit ranker can measure exact end-to-end Two-Tower -> PLM-MINER NDCG@10.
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
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.gpu.run_ablation_suite import (  # noqa: E402
    FastClickBuffer,
    build_frozen_bge_embeddings,
    concat_impressions,
)
from src.evaluation.ranking_metrics import recall_at_k  # noqa: E402
from src.models.plm_miner.data import load_impressions  # noqa: E402
from src.models.plm_miner.inputs import num_items_from_mapping  # noqa: E402
from src.models.plm_miner.news_encoder import AdditiveAttentionPooling, amp_dtype  # noqa: E402

_INF_TS = np.iinfo(np.int64).max


class ItemTower(nn.Module):
    """Maps frozen vanilla BGE-base 768d + category embedding -> L2-normalized 256d item vector."""

    def __init__(
        self,
        base_embeddings: np.ndarray,
        item_cat_1idx: np.ndarray,
        *,
        dim: int = 256,
        category_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.register_buffer(
            "base_emb", torch.as_tensor(base_embeddings, dtype=torch.float16), persistent=False
        )
        self.register_buffer(
            "item_cat", torch.as_tensor(item_cat_1idx, dtype=torch.long), persistent=False
        )
        in_dim = int(base_embeddings.shape[1])
        num_cats = int(item_cat_1idx.max())
        self.cat_emb = nn.Embedding(num_cats + 1, category_dim, padding_idx=0)
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim + category_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, dim),
            nn.LayerNorm(dim),
        )
        self.dim = dim
        self.num_items = int(base_embeddings.shape[0])

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        ids = item_ids.clamp(0, self.num_items - 1)
        x_txt = self.base_emb[ids].to(self.cat_emb.weight.dtype)
        x_cat = self.cat_emb(self.item_cat[ids])
        out = self.net(torch.cat([x_txt, x_cat], dim=-1))
        return F.normalize(out.float(), dim=-1).to(out.dtype)

    @torch.no_grad()
    def encode_all(self, batch_size: int = 16384) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            dev = self.cat_emb.weight.device
            outs = []
            for start in range(0, self.num_items, batch_size):
                end = min(start + batch_size, self.num_items)
                ids = torch.arange(start, end, device=dev, dtype=torch.long)
                outs.append(self(ids).float())
            return torch.cat(outs, dim=0)
        finally:
            self.train(was_training)


class SingleVectorUserTower(nn.Module):
    """Recency-aware attention pooling -> single L2-normalized 256d user retrieval vector."""

    def __init__(self, dim: int = 256, max_history: int = 50, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_interests = 1
        self.max_history = max_history
        self.dropout = nn.Dropout(dropout)
        self.recency_emb = nn.Embedding(max_history + 1, dim, padding_idx=0)
        nn.init.normal_(self.recency_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.recency_emb.weight[0].zero_()
        self.pool = AdditiveAttentionPooling(dim, dim)
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, hist_emb: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mask.bool()
        has_hist = valid.any(dim=1)
        lengths = valid.long().sum(dim=1, keepdim=True)
        pos = torch.arange(hist_emb.shape[1], device=hist_emb.device).unsqueeze(0)
        rec_idx = torch.where(valid, (lengths - pos).clamp(1, self.max_history), torch.zeros_like(pos))
        h = (self.dropout(hist_emb) + self.recency_emb(rec_idx).to(hist_emb.dtype)) * valid.unsqueeze(
            -1
        ).to(hist_emb.dtype)
        pooled = self.pool(h, valid)
        vec = self.head(pooled)
        vec = F.normalize(vec.float(), dim=-1) * has_hist.float().unsqueeze(-1)
        return vec.unsqueeze(1), vec.sum() * 0.0  # [B, 1, D]


class MultiInterestUserTower(nn.Module):
    """Recency-aware poly-attention -> M L2-normalized user retrieval vectors (M=4 for FAISS)."""

    def __init__(
        self,
        dim: int = 256,
        num_interests: int = 4,
        max_history: int = 50,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.num_interests = num_interests
        self.max_history = max_history
        self.dropout = nn.Dropout(dropout)
        self.recency_emb = nn.Embedding(max_history + 1, dim, padding_idx=0)
        nn.init.normal_(self.recency_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.recency_emb.weight[0].zero_()
        self.codes = nn.Parameter(torch.randn(num_interests, dim) * 0.02)
        self.poly_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, hist_emb: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mask.bool()
        has_hist = valid.any(dim=1)
        lengths = valid.long().sum(dim=1, keepdim=True)
        pos = torch.arange(hist_emb.shape[1], device=hist_emb.device).unsqueeze(0)
        rec_idx = torch.where(valid, (lengths - pos).clamp(1, self.max_history), torch.zeros_like(pos))
        h = (self.dropout(hist_emb) + self.recency_emb(rec_idx).to(hist_emb.dtype)) * valid.unsqueeze(
            -1
        ).to(hist_emb.dtype)
        logits = torch.einsum("kd,bld->bkl", self.codes, torch.tanh(self.poly_proj(h)))
        logits = logits.masked_fill(~valid.unsqueeze(1), torch.finfo(logits.dtype).min)
        alpha = torch.softmax(logits, dim=-1) * valid.unsqueeze(1).to(logits.dtype)
        raw_u = self.out_proj(torch.einsum("bkl,bld->bkd", alpha, h))
        u = F.normalize(raw_u.float(), dim=-1) * has_hist.float()[:, None, None]

        if bool(has_hist.any()):
            act = u[has_hist]
            cos = torch.einsum("bkd,bjd->bkj", act, act)
            k = cos.shape[-1]
            off = cos.masked_select(~torch.eye(k, dtype=torch.bool, device=cos.device).unsqueeze(0))
            dis = F.relu(off).mean()
        else:
            dis = u.sum() * 0.0
        return u, dis  # [B, M, D]


class TwoTowerRetriever(nn.Module):
    """Hybrid InfoNCE Two-Tower model (in-batch + uniform catalog + hard in-impression negatives)."""

    def __init__(
        self,
        item_tower: ItemTower,
        user_tower: nn.Module,
        *,
        temperature: float = 0.05,
        disagreement_weight: float = 0.1,
    ):
        super().__init__()
        self.item_tower = item_tower
        self.user_tower = user_tower
        self.temperature = float(temperature)
        self.disagreement_weight = float(disagreement_weight)

    @staticmethod
    def score_candidates(user_vecs: torch.Tensor, cand_vecs: torch.Tensor) -> torch.Tensor:
        """Compute max_m (u_m · v_c) for ``user_vecs [B, M, D]`` and ``cand_vecs [B, N, D]``."""
        dots = torch.einsum("bmd,bnd->bmn", user_vecs.float(), cand_vecs.float())
        if user_vecs.shape[1] == 1:
            return dots.squeeze(1)
        return dots.max(dim=1).values

    def compute_loss(
        self,
        history: torch.Tensor,
        pos_and_hard: torch.Tensor,
        uniform_negs: torch.Tensor,
        rows: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = history.shape[0]
        mask = history >= 0
        # Deduplicate all unique item ids in one ItemTower pass for fast GPU execution
        flat_all = torch.cat(
            [history.clamp_min(0).reshape(-1), pos_and_hard.reshape(-1), uniform_negs.reshape(-1)]
        )
        uniq_ids, inv = torch.unique(flat_all, return_inverse=True)
        uniq_emb = self.item_tower(uniq_ids)

        n_h = history.numel()
        n_ph = pos_and_hard.numel()
        hist_emb = uniq_emb[inv[:n_h]].view(bsz, history.shape[1], -1) * mask.unsqueeze(-1).to(
            uniq_emb.dtype
        )
        ph_emb = uniq_emb[inv[n_h : n_h + n_ph]].view(bsz, pos_and_hard.shape[1], -1)
        unif_emb = uniq_emb[inv[n_h + n_ph :]]  # [U, D]

        user_vecs, dis = self.user_tower(hist_emb, mask)  # [B, M, D]

        # 1. Positive + 4 hard in-impression negatives: [B, 1+K]
        ph_logits = self.score_candidates(user_vecs, ph_emb) / self.temperature

        # 2. In-batch positives as negatives: [B, B]
        pos_ids = pos_and_hard[:, 0]  # [B]
        pos_emb = ph_emb[:, 0, :]  # [B, D]
        ib_dots = torch.einsum("bmd,cd->bmc", user_vecs.float(), pos_emb.float())
        ib_logits = (ib_dots.squeeze(1) if user_vecs.shape[1] == 1 else ib_dots.max(dim=1).values)
        ib_logits = ib_logits / self.temperature

        # Mask self, duplicate positive IDs, same impression row, or item in user history
        ib_invalid = pos_ids.unsqueeze(0) == pos_ids.unsqueeze(1)  # [B, B]
        ib_invalid = ib_invalid | (rows.unsqueeze(1) == rows.unsqueeze(0))
        ib_in_hist = (pos_ids[None, :, None] == history[:, None, :]).any(dim=2)
        ib_invalid = ib_invalid | ib_in_hist
        dup_col = (pos_ids.unsqueeze(0) == pos_ids.unsqueeze(1)).tril(diagonal=-1).any(dim=1)
        ib_invalid = ib_invalid | dup_col.unsqueeze(0)
        ib_logits = ib_logits.masked_fill(ib_invalid, float("-inf"))

        # 3. Uniform catalog negatives: [B, U]
        unif_dots = torch.einsum("bmd,ud->bmu", user_vecs.float(), unif_emb.float())
        unif_logits = (
            unif_dots.squeeze(1) if user_vecs.shape[1] == 1 else unif_dots.max(dim=1).values
        )
        unif_logits = unif_logits / self.temperature
        unif_invalid = (uniform_negs.unsqueeze(0) == pos_ids.unsqueeze(1)) | (
            uniform_negs[None, :, None] == history[:, None, :]
        ).any(dim=2)
        unif_logits = unif_logits.masked_fill(unif_invalid, float("-inf"))

        logits = torch.cat([ph_logits, ib_logits, unif_logits], dim=1)
        target = torch.zeros(bsz, dtype=torch.long, device=history.device)
        # Only compute contrastive loss on users with non-empty history (empty-history uses popularity)
        has_hist = mask.any(dim=1)
        if bool(has_hist.any()):
            ce = F.cross_entropy(logits[has_hist], target[has_hist])
        else:
            ce = logits.sum() * 0.0
        loss = ce + self.disagreement_weight * dis
        return loss, {"ce": float(ce.detach()), "dis": float(dis.detach())}


def build_train_dev_first_seen_ms(
    train_dirs: list[Path],
    dev_dir: Path,
    items_mapping: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact leak-free earliest observable timestamp (ms) across train + dev (excludes Test-only)."""
    table = ds.dataset(str(items_mapping), format="parquet").to_table(
        columns=["item_idx", "first_seen_split"]
    )
    item_idx = table["item_idx"].to_numpy(zero_copy_only=False).astype(np.int64)
    num_items = int(item_idx.max()) + 1
    splits = table["first_seen_split"].to_pylist()
    allowed = np.zeros(num_items, dtype=bool)
    for idx, sp in zip(item_idx.tolist(), splits, strict=True):
        if sp in ("train", "dev"):
            allowed[idx] = True

    first_seen = np.full(num_items, _INF_TS, dtype=np.int64)
    for path in [*train_dirs, dev_dir]:
        dataset = ds.dataset(str(path), format="parquet")
        for batch in dataset.to_batches(
            columns=["timestamp", "history_item_idxs", "candidate_item_idxs"],
            batch_size=65536,
        ):
            ts_ms = pc.cast(batch.column("timestamp"), "int64").to_numpy(zero_copy_only=False)
            for col_name in ("history_item_idxs", "candidate_item_idxs"):
                col = batch.column(col_name)
                lengths = pc.list_value_length(col).fill_null(0).to_numpy(zero_copy_only=False)
                flat = pc.list_flatten(col).to_numpy(zero_copy_only=False).astype(np.int64)
                if flat.size == 0:
                    continue
                flat_ts = np.repeat(ts_ms, lengths)
                valid = (flat >= 0) & (flat < num_items)
                vi = flat[valid]
                ok = allowed[vi]
                if ok.any():
                    np.minimum.at(first_seen, vi[ok], flat_ts[valid][ok])
    return first_seen, allowed


def load_dev_eval_sample(
    dev_dir: Path, sample_size: int = 2000
) -> list[dict[str, Any]]:
    """Exact first ``sample_size`` labeled Dev impressions matching scripts/run_refit_benchmarks.py."""
    dataset = ds.dataset(str(dev_dir), format="parquet")
    columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels", "timestamp"]
    out: list[dict[str, Any]] = []
    for batch in dataset.to_batches(columns=columns):
        rows = batch.to_pydict()
        ts_batch = pc.cast(batch.column("timestamp"), "int64").to_numpy(zero_copy_only=False)
        for i in range(batch.num_rows):
            labels = rows["labels"][i]
            if labels is None:
                continue
            positives = {
                int(it)
                for it, lb in zip(rows["candidate_item_idxs"][i], labels, strict=True)
                if lb == 1 and it >= 0
            }
            if not positives:
                continue
            history = [int(x) for x in (rows["history_item_idxs"][i] or []) if x >= 0]
            out.append(
                {
                    "user_idx": int(rows["user_idx"][i]),
                    "history": history,
                    "positives": positives,
                    "timestamp_ms": int(ts_batch[i]),
                }
            )
            if len(out) >= sample_size:
                return out
    return out


@torch.no_grad()
def evaluate_two_tower_windows(
    model: TwoTowerRetriever,
    dev_samples: list[dict[str, Any]],
    first_seen_ms: np.ndarray,
    allowed_split_mask: np.ndarray,
    pop_ranked_items: np.ndarray,
    *,
    num_items: int,
    max_history: int = 50,
    k_values: tuple[int, ...] = (50, 100, 200, 500, 800),
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Exact full-catalog IP retrieval evaluation across Unlimited, 72h, 48h, 24h windows."""
    model.eval()
    item_table = model.item_tower.encode_all().to(device)  # [V, D], L2-normalized float32

    # Encode all 2,000 Dev users in one GPU pass
    hist_arr = np.full((len(dev_samples), max_history), -1, dtype=np.int64)
    for i, s in enumerate(dev_samples):
        h = [x for x in s["history"] if 0 <= x < num_items][-max_history:]
        if h:
            hist_arr[i, : len(h)] = h

    user_vecs_list = []
    for start in range(0, len(dev_samples), 256):
        end = min(start + 256, len(dev_samples))
        h_t = torch.from_numpy(hist_arr[start:end]).to(device)
        mask_t = h_t >= 0
        h_emb = item_table[h_t.clamp_min(0)] * mask_t.unsqueeze(-1).float()
        u_t, _ = model.user_tower(h_emb, mask_t)
        user_vecs_list.append(u_t)
    user_vecs_all = torch.cat(user_vecs_list, dim=0)  # [N, M, D]

    windows: list[tuple[str, float | None]] = [
        ("unlimited", None),
        ("72h", 72.0),
        ("48h", 48.0),
        ("24h", 24.0),
    ]
    first_seen_t = torch.from_numpy(first_seen_ms).to(device)

    results: dict[str, Any] = {}
    exported_top200: dict[str, np.ndarray] = {}

    for w_label, max_age_h in windows:
        max_age_ms = None if max_age_h is None else int(round(max_age_h * 3600.0 * 1000.0))
        rec_pure = {k: [] for k in k_values}
        hit_pure = {k: [] for k in k_values}
        rec_rrf = {k: [] for k in k_values}
        hit_rrf = {k: [] for k in k_values}
        allowed_sizes = []
        top200_pure_mat = np.full((len(dev_samples), 200), -1, dtype=np.int32)
        top200_rrf_mat = np.full((len(dev_samples), 200), -1, dtype=np.int32)

        for i, sample in enumerate(dev_samples):
            imp_ts = sample["timestamp_ms"]
            positives = sample["positives"]
            hist_set = set(sample["history"])

            allowed_t = first_seen_t <= imp_ts
            if max_age_ms is not None:
                allowed_t = allowed_t & ((imp_ts - first_seen_t) <= max_age_ms)
            allowed_sizes.append(int(allowed_t.sum().item()))

            # Mask out user's own history
            if sample["history"]:
                h_idx = torch.tensor(
                    [x for x in sample["history"] if 0 <= x < num_items],
                    device=device,
                    dtype=torch.long,
                )
                allowed_t = allowed_t.clone()
                allowed_t[h_idx] = False

            allowed_np = allowed_t.cpu().numpy()

            # Pure Two-Tower retrieval (exact IP, equivalent to FAISS IndexFlatIP)
            has_hist = len(sample["history"]) > 0
            if has_hist:
                u = user_vecs_all[i]  # [M, D]
                # [M, V] -> max over M interests
                sims = torch.matmul(u, item_table.T).max(dim=0).values
                sims = sims.masked_fill(~allowed_t, float("-inf"))
                top_n = min(800, int(allowed_t.sum().item()))
                tt_ids = torch.topk(sims, k=top_n).indices.cpu().numpy().tolist()
            else:
                tt_ids = []

            # Popularity source (filtered to allowed_np & not in history, top 500)
            pop_ids: list[int] = []
            for it in pop_ranked_items:
                it_i = int(it)
                if allowed_np[it_i] and it_i not in hist_set:
                    pop_ids.append(it_i)
                    if len(pop_ids) >= 500:
                        break

            # Pure Two-Tower (fallback to popularity only when history is empty)
            pure_cands = tt_ids if tt_ids else pop_ids
            if pure_cands:
                n_copy = min(200, len(pure_cands))
                top200_pure_mat[i, :n_copy] = pure_cands[:n_copy]

            # Two-Tower (top 600, w=1.0) + Popularity (top 500, w=0.25) RRF (k=60, top 800)
            rrf_scores: dict[int, float] = {}
            for r_idx, it_i in enumerate(tt_ids[:600], start=1):
                rrf_scores[it_i] = rrf_scores.get(it_i, 0.0) + 1.0 / (60.0 + r_idx)
            for r_idx, it_i in enumerate(pop_ids, start=1):
                rrf_scores[it_i] = rrf_scores.get(it_i, 0.0) + 0.25 / (60.0 + r_idx)
            rrf_cands = [
                it_i
                for it_i, _ in sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:800]
            ]
            if rrf_cands:
                n_copy = min(200, len(rrf_cands))
                top200_rrf_mat[i, :n_copy] = rrf_cands[:n_copy]

            for k in k_values:
                rec_pure[k].append(recall_at_k(pure_cands, positives, k))
                hit_pure[k].append(1.0 if any(x in positives for x in pure_cands[:k]) else 0.0)
                rec_rrf[k].append(recall_at_k(rrf_cands, positives, k))
                hit_rrf[k].append(1.0 if any(x in positives for x in rrf_cands[:k]) else 0.0)

        results[w_label] = {
            "max_age_hours": max_age_h,
            "mean_allowed_catalog": round(float(np.mean(allowed_sizes)), 1),
            "pure": {
                **{f"recall@{k}": round(float(np.mean(rec_pure[k])), 6) for k in k_values},
                **{f"hit_rate@{k}": round(float(np.mean(hit_pure[k])), 6) for k in k_values},
            },
            "rrf": {
                **{f"recall@{k}": round(float(np.mean(rec_rrf[k])), 6) for k in k_values},
                **{f"hit_rate@{k}": round(float(np.mean(hit_rrf[k])), 6) for k in k_values},
            },
        }
        exported_top200[f"{w_label}_pure"] = top200_pure_mat
        exported_top200[f"{w_label}_rrf"] = top200_rrf_mat
        m_p = results[w_label]["pure"]
        m_r = results[w_label]["rrf"]
        print(
            f"  [window={w_label:9s} cat={results[w_label]['mean_allowed_catalog']:7.1f}] "
            f"Pure R@200={m_p['recall@200']:.4f} R@800={m_p['recall@800']:.4f} | "
            f"RRF R@200={m_r['recall@200']:.4f} R@800={m_r['recall@800']:.4f} Hit@800={m_r['hit_rate@800']:.4f}",
            flush=True,
        )

    return results, exported_top200


def train_two_tower(
    variant: str,
    train_buf: FastClickBuffer,
    base_embeddings: np.ndarray,
    item_cat_1idx: np.ndarray,
    train_catalog_ids: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    uniform_neg_count: int,
    lr: float,
    temperature: float,
    seed: int,
    device: torch.device,
) -> tuple[TwoTowerRetriever, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    item_tower = ItemTower(base_embeddings, item_cat_1idx, dim=256, category_dim=64, dropout=0.1)
    if variant == "two_tower_single":
        user_tower: nn.Module = SingleVectorUserTower(dim=256, max_history=50, dropout=0.1)
        dis_w = 0.0
    elif variant == "two_tower_multi4":
        user_tower = MultiInterestUserTower(dim=256, num_interests=4, max_history=50, dropout=0.1)
        dis_w = 0.1
    else:
        raise ValueError(f"Unknown variant: {variant}")

    model = TwoTowerRetriever(
        item_tower, user_tower, temperature=temperature, disagreement_weight=dis_w
    ).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    n_clicks = train_buf.click_rows.size
    steps_per_epoch = math.ceil(n_clicks / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    rng = np.random.default_rng(seed + 777)
    t0 = time.perf_counter()
    global_step = 0
    last_loss = 0.0
    print(
        f"\n=== [{variant}] params={trainable_params:,} | bs={batch_size} | "
        f"unif_neg={uniform_neg_count} | epochs={epochs} ({total_steps:,} steps) ===",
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
            ph_t = torch.from_numpy(cands_ep[start:end].astype(np.int64)).to(
                device, non_blocking=True
            )
            row_t = torch.from_numpy(b_rows.astype(np.int64)).to(device, non_blocking=True)
            unif_np = rng.choice(train_catalog_ids, size=uniform_neg_count, replace=False)
            unif_t = torch.from_numpy(unif_np.astype(np.int64)).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                loss, _ = model.compute_loss(hist_t, ph_t, unif_t, row_t)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += float(loss.detach())
            n_batches += 1
            global_step += 1
            if global_step % 1000 == 0:
                rate = end / max(1e-6, time.perf_counter() - ep_t0)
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

    return model, {
        "trainable_params": trainable_params,
        "epochs": epochs,
        "steps": global_step,
        "final_train_loss": round(last_loss, 6),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Two-Tower Contrastive Retrieval study on MIND Large")
    p.add_argument("--data-root", default="data/processed/mind_large")
    p.add_argument("--bge-cache", default="bge_frozen_768.npy")
    p.add_argument("--output", default="two_tower_retrieval_results.json")
    p.add_argument("--candidates-npz", default="two_tower_dev2000_candidates.npz")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--uniform-negatives", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--sample-size", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-impressions", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"[env] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    root = Path(args.data_root)
    num_items, seen_in_train = num_items_from_mapping(root / "mappings/items")
    train_catalog_ids = np.flatnonzero(seen_in_train).astype(np.int64)
    news_paths = [root / "train/news", root / "dev/news", root / "test/news"]
    base_embeddings, item_cat_1idx = build_frozen_bge_embeddings(
        news_paths,
        num_items,
        Path(args.bge_cache),
        device=device,
    )

    if (root / "train/impressions").exists():
        train_dirs = [root / "train/impressions"]
    else:
        train_dirs = [root / "temporal/subtrain/impressions", root / "temporal/val/impressions"]
    dev_dir = root / "dev/impressions"

    print("[data] Building leak-free train+dev first_seen timestamps...", flush=True)
    first_seen_ms, allowed_split_mask = build_train_dev_first_seen_ms(
        train_dirs, dev_dir, root / "mappings/items"
    )
    dev_samples = load_dev_eval_sample(dev_dir, sample_size=args.sample_size)
    print(f"[data] Loaded {len(dev_samples):,} labeled Dev impressions for retrieval eval", flush=True)

    print(f"[data] Loading train clicks from {[str(d) for d in train_dirs]}...", flush=True)
    train_parts = [load_impressions(d, max_impressions=args.max_train_impressions) for d in train_dirs]
    train_arrays = concat_impressions(train_parts)
    del train_parts
    train_buf = FastClickBuffer(train_arrays, num_items=num_items, max_history=50, num_negatives=4)
    # Train-only popularity ranking for RRF fusion (zero Dev leakage)
    train_clicks = np.bincount(train_buf.click_pos, minlength=num_items)
    pop_ranked_items = np.argsort(-train_clicks, kind="stable").astype(np.int64)
    del train_arrays
    gc.collect()

    payload: dict[str, Any] = {
        "protocol": {
            "backbone": "BAAI/bge-base-en-v1.5 (frozen vanilla 768d) + ItemTower MLP + UserTower",
            "loss": "Hybrid InfoNCE (in-batch + uniform train-catalog + 4 hard in-impression negatives)",
            "train_clicks": int(train_buf.click_rows.size),
            "eval_impressions": len(dev_samples),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "uniform_negatives": args.uniform_negatives,
            "temperature": args.temperature,
            "lr": args.lr,
            "seed": args.seed,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
        "variants": {},
    }
    all_npz: dict[str, np.ndarray] = {}

    for variant in ("two_tower_single", "two_tower_multi4"):
        model, train_info = train_two_tower(
            variant,
            train_buf,
            base_embeddings,
            item_cat_1idx,
            train_catalog_ids,
            epochs=args.epochs,
            batch_size=args.batch_size,
            uniform_neg_count=args.uniform_negatives,
            lr=args.lr,
            temperature=args.temperature,
            seed=args.seed,
            device=device,
        )
        win_results, top200 = evaluate_two_tower_windows(
            model,
            dev_samples,
            first_seen_ms,
            allowed_split_mask,
            pop_ranked_items,
            num_items=num_items,
            device=device,
        )
        payload["variants"][variant] = {
            "training": train_info,
            "windows": win_results,
        }
        for key, mat in top200.items():
            all_npz[f"{variant}_{key}"] = mat

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    npz_path = Path(args.candidates_npz)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **all_npz)
    print(f"\nSaved {args.output} and {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
