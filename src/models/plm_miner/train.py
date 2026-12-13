"""End-to-end training pipeline for PLM-MINER.

    python -m src.models.plm_miner.train --config configs/experiment/plm_miner_gpu.yaml

Temporal leakage-free protocol:
- Train on Sub-Train (09–13/11) impressions.
- Select the best checkpoint strictly by NDCG@10 on Temporal Val (14/11).
- Dev (15/11) is never touched during training or model selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Sampler

from src.common.logger import setup_logger
from src.common.seed import set_seed
from src.evaluation.ranking_metrics import auc_score, ndcg_at_k
from src.models.plm_miner.data import (
    ClickSampleDataset,
    ImpressionArrays,
    load_impressions,
    pad_history,
)
from src.models.plm_miner.inputs import (
    build_dense_features,
    build_plm_tokens,
    category_ids,
    load_entity_embeddings,
    load_news_metadata,
    num_items_from_mapping,
)
from src.models.plm_miner.model import PLMMINERModel
from src.models.plm_miner.news_encoder import FeatureNewsEncoder, PLMNewsEncoder, amp_dtype
from src.models.plm_miner.recommender import PLMMINERRecommender
from src.models.plm_miner.user_encoder import (
    MeanPoolUserEncoder,
    MINERUserEncoder,
    NRMSUserEncoder,
)

DEFAULTS: dict[str, Any] = {
    "experiment_name": "plm_miner",
    "seed": 42,
    "data": {
        "train_impressions": "data/processed/mind_large/temporal/subtrain/impressions",
        "val_impressions": "data/processed/mind_large/temporal/val/impressions",
        "items_mapping": "data/processed/mind_large/mappings/items",
        "news_paths": [
            "data/processed/mind_large/train/news",
            "data/processed/mind_large/dev/news",
            "data/processed/mind_large/test/news",
        ],
        "feature_dir": "data/processed/mind_large/features/b4",
        "entity_embeddings_path": None,
        "fit_item_mask": None,
        "cache_dir": "data/processed/mind_large/features/plm_miner",
        "max_train_impressions": None,
        "max_val_impressions": 20000,
    },
    "news_encoder": {
        "backbone": "plm",
        "plm_name": "roberta-base",
        "text_format": "cat_title_abstract",
        "max_tokens": 64,
        "trainable_layers": 4,
        "gradient_checkpointing": False,
        "cache_frozen_layers": True,
        "frozen_cache_device": "auto",
        "meta_fusion": False,
        "svd_dim": 128,
        "dropout": 0.1,
    },
    "model": {
        "name": "plm_miner",
        "user_encoder_type": "miner",
        "dim": 256,
        "max_history": 50,
        "num_interests": 16,
        "category_aware": True,
        "category_dim": 64,
        "content_prior": True,
        "recency_embedding": False,
        "history_self_attn": False,
        "self_attn_heads": 4,
        "candidate_cross_attn": False,
        "dropout": 0.1,
        "disagreement_weight": 0.05,
        "aux_subcat_weight": 0.0,
        "in_batch_negatives": False,
        "num_negatives": 4,
    },
    "train": {
        "device": "auto",
        "batch_size": 128,
        "grad_accum": 1,
        "epochs": 2,
        "lr_head": 1e-4,
        "lr_plm": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
        "amp": True,
        "num_workers": 4,
        "max_steps_per_epoch": None,
        "max_total_steps": None,
        "eval_every_steps": 5000,
        "save_resume_every_steps": 2500,
        "resume_from": None,
        "time_budget_hours": None,
        "log_every": 250,
        "popular_top_k": 5000,
    },
    "output": {
        "checkpoint": "artifacts/checkpoints/plm_miner_plm_miner.pkl",
        "news_table": "artifacts/plm_miner/news_table.npy",
        "news_encoder_trainable": None,
        "resume_checkpoint": None,
        "summary": "reports/metrics/plm_miner_training.json",
    },
}


def merge_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = json.loads(json.dumps(DEFAULTS))
    for key, value in (config or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def lr_factor(step: int, total_steps: int, warmup_ratio: float) -> float:
    """Linear warmup followed by cosine decay over ``[0, 1]``."""
    progress = min(1.0, (step + 1) / max(1, total_steps))
    if warmup_ratio > 0 and progress < warmup_ratio:
        return progress / warmup_ratio
    decay = (progress - warmup_ratio) / max(1e-12, 1.0 - warmup_ratio)
    return 0.5 * (1.0 + math.cos(math.pi * decay))


@torch.no_grad()
def export_table(model: PLMMINERModel, device: torch.device) -> torch.Tensor:
    """Encode the full catalog in eval mode (no dropout) and restore training state."""
    was_training = model.training
    model.eval()
    try:
        return model.news_encoder.encode_all().float().to(device)  # type: ignore[operator]
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_val(
    model: PLMMINERModel,
    arrays: ImpressionArrays,
    num_items: int,
    max_history: int,
    device: torch.device,
    table: torch.Tensor | None = None,
    batch_impressions: int = 128,
) -> tuple[dict[str, float], torch.Tensor]:
    """Compute NDCG@10, official MIND AUC, and Catalog-Cold NDCG@10 on Temporal Val."""
    was_training = model.training
    model.eval()
    try:
        if table is None:
            table = export_table(model, device)
        ndcgs: list[float] = []
        aucs: list[float] = []
        cold_ndcgs: list[float] = []
        warm_ndcgs: list[float] = []
        rows = [r for r in range(arrays.num_impressions) if arrays.candidates(r)[1].sum() > 0]
        for start in range(0, len(rows), batch_impressions):
            chunk = rows[start : start + batch_impressions]
            cands = [arrays.candidates(r) for r in chunk]
            width = max(len(c) for c, _ in cands)
            cand_ids = torch.full((len(chunk), width), -1, dtype=torch.long)
            for i, (c, _) in enumerate(cands):
                cand_ids[i, : len(c)] = torch.as_tensor(c.astype(np.int64))
            history = torch.stack(
                [
                    torch.from_numpy(pad_history(arrays.history(r), max_history, num_items))
                    for r in chunk
                ]
            )
            scores, _ = model.score(
                history.to(device),
                cand_ids.clamp(0, num_items - 1).to(device),
                table=table,
            )
            scores_np = scores.float().cpu().numpy()
            for i, (r, (c, labels)) in enumerate(zip(chunk, cands, strict=True)):
                s = scores_np[i, : len(c)]
                order = np.argsort(-s, kind="stable")
                ranked = [int(c[j]) for j in order]
                truth = {int(c[j]) for j in np.flatnonzero(labels == 1)}
                ndcgs.append(ndcg_at_k(ranked, truth, 10))
                aucs.append(auc_score(s, labels == 1))
                seen_mask = arrays.candidate_seen(r)
                if seen_mask is not None:
                    # Strictly clicked cold items (catalog_cold_item), NOT all impressions
                    # merely containing a cold negative candidate.
                    cold_truth = {int(c[j]) for j in np.flatnonzero((labels == 1) & (~seen_mask))}
                    warm_truth = {int(c[j]) for j in np.flatnonzero((labels == 1) & seen_mask)}
                    if cold_truth:
                        cold_ndcgs.append(ndcg_at_k(ranked, cold_truth, 10))
                    if warm_truth:
                        warm_ndcgs.append(ndcg_at_k(ranked, warm_truth, 10))
        metrics: dict[str, Any] = {
            "val_ndcg@10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 5),
            "val_auc": round(float(np.mean(aucs)) if aucs else 0.0, 5),
        }
        if arrays.cand_seen_flat is not None:
            metrics["val_catalog_cold_ndcg@10"] = round(
                float(np.mean(cold_ndcgs)) if cold_ndcgs else 0.0, 5
            )
            metrics["val_catalog_cold_count"] = len(cold_ndcgs)
            metrics["val_catalog_warm_ndcg@10"] = round(
                float(np.mean(warm_ndcgs)) if warm_ndcgs else 0.0, 5
            )
            metrics["val_catalog_warm_count"] = len(warm_ndcgs)
        return metrics, table
    finally:
        model.train(was_training)


def _build_optimizer(model: PLMMINERModel, train_cfg: dict[str, Any], total_steps: int):
    plm_params, head_params = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (plm_params if "backbone." in name else head_params).append(parameter)
    groups: list[dict[str, Any]] = [{"params": head_params, "lr": float(train_cfg["lr_head"])}]
    if plm_params:
        groups.append({"params": plm_params, "lr": float(train_cfg["lr_plm"])})
    optimizer = torch.optim.AdamW(groups, weight_decay=float(train_cfg["weight_decay"]))
    warmup = float(train_cfg["warmup_ratio"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total_steps, warmup)
    )
    return optimizer, scheduler


def _popularity_fallback(click_counts: np.ndarray, top_k: int) -> tuple[list[int], dict[int, float]]:
    positive = np.flatnonzero(click_counts > 0)
    if positive.size == 0:
        ids = list(range(min(top_k, len(click_counts))))
        return ids, {int(i): 0.0 for i in ids}
    order = positive[np.argsort(-click_counts[positive], kind="stable")][:top_k]
    popular_ids = [int(i) for i in order]
    scores = {int(i): float(np.log1p(click_counts[i])) for i in order}
    return popular_ids, scores


def _save_outputs(
    cfg: dict[str, Any],
    table_tensor: torch.Tensor,
    user_encoder: torch.nn.Module,
    max_history: int,
    item_category: np.ndarray | None,
    popular_items: list[int],
    item_scores: dict[int, float],
    summary: dict[str, Any],
    logger,
    observed_item_mask: np.ndarray | None = None,
    news_encoder: torch.nn.Module | None = None,
    category_vocab: dict[str, int] | None = None,
    subcategory_vocab: dict[str, int] | None = None,
) -> PLMMINERRecommender:
    table = table_tensor.float().cpu().numpy()
    recommender = PLMMINERRecommender(
        news_table=table,
        user_encoder=copy.deepcopy(user_encoder),
        max_history=max_history,
        training_config=cfg,
        item_category=item_category,
        popular_items_fallback=popular_items,
        item_scores=item_scores,
        observed_item_mask=observed_item_mask,
    )
    recommender.training_summary = summary
    out = cfg["output"]
    for key in ("news_table", "checkpoint", "summary"):
        Path(out[key]).parent.mkdir(parents=True, exist_ok=True)
    np.save(out["news_table"], table)
    recommender.save(out["checkpoint"])
    if isinstance(news_encoder, PLMNewsEncoder):
        enc_path = out.get("news_encoder_trainable")
        if not enc_path:
            nt_path = Path(out["news_table"])
            enc_path = str(nt_path.with_name(f"{nt_path.stem}_encoder_trainable.pt"))
        news_encoder.save_trainable_checkpoint(
            enc_path,
            metadata={
                "experiment_name": cfg.get("experiment_name"),
                "category_vocab": category_vocab or {},
                "subcategory_vocab": subcategory_vocab or {},
            },
        )
        summary["news_encoder_trainable"] = str(enc_path)
    summary_path = Path(out["summary"])
    tmp_summary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    tmp_summary.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    os.replace(tmp_summary, summary_path)
    logger.info(
        f"Saved PLM-MINER checkpoint (best_val_ndcg@10={summary.get('best_val_ndcg@10')}) "
        f"-> {out['checkpoint']}"
    )
    return recommender


class _EpochSliceSampler(Sampler[int]):
    """Deterministic per-epoch shuffled index sampler supporting mid-epoch resume."""

    def __init__(self, num_samples: int, seed: int, epoch: int, start_offset: int = 0) -> None:
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start_offset = max(0, min(int(start_offset), self.num_samples))

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * 1009)
        perm = torch.randperm(self.num_samples, generator=generator).tolist()
        return iter(perm[self.start_offset :])

    def __len__(self) -> int:
        return max(0, self.num_samples - self.start_offset)


def _resolve_resume_path(cfg: dict[str, Any]) -> Path:
    out = cfg["output"]
    explicit = out.get("resume_checkpoint")
    if explicit:
        return Path(explicit)
    nt_path = Path(out["news_table"])
    return nt_path.with_name(f"{nt_path.stem}_resume.pt")


def _save_resume_checkpoint(
    path: Path,
    *,
    cfg: dict[str, Any],
    model: PLMMINERModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    dataset_size: int,
    effective_batch_size: int,
    total_opt_steps: int,
    resume_epoch: int,
    resume_samples_in_epoch: int,
    global_step: int,
    opt_step: int,
    last_eval_opt_step: int,
    total_clicks: int,
    total_train_seconds: float,
    history: list[dict[str, Any]],
    best: dict[str, Any],
    logger,
) -> Path:
    """Atomically save compact resumable training state (trainable fp32 + optimizer + cursor)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model.news_encoder, PLMNewsEncoder):
        news_kind = "plm_trainable"
        news_state = model.news_encoder.trainable_state_dict(half=False)
    else:
        news_kind = "full"
        news_state = {k: v.detach().cpu() for k, v in model.news_encoder.state_dict().items()}
    aux_state = (
        {k: v.detach().cpu() for k, v in model.aux_subcat_head.state_dict().items()}
        if model.aux_subcat_head is not None
        else None
    )
    payload = {
        "format_version": 1,
        "experiment_name": cfg.get("experiment_name"),
        "seed": int(cfg["seed"]),
        "dataset_size": int(dataset_size),
        "effective_batch_size": int(effective_batch_size),
        "total_opt_steps": int(total_opt_steps),
        "resume_epoch": int(resume_epoch),
        "resume_samples_in_epoch": int(resume_samples_in_epoch),
        "global_step": int(global_step),
        "opt_step": int(opt_step),
        "last_eval_opt_step": int(last_eval_opt_step),
        "total_clicks": int(total_clicks),
        "total_train_seconds": float(total_train_seconds),
        "history": list(history),
        "best": {
            "val_ndcg@10": best["val_ndcg@10"],
            "val_auc": best["val_auc"],
            "val_catalog_cold_ndcg@10": best["val_catalog_cold_ndcg@10"],
            "epoch": best["epoch"],
            "global_step": best["global_step"],
            "opt_step": best["opt_step"],
            "user_state": best["user_state"],
        },
        "news_encoder_kind": news_kind,
        "news_encoder_state": news_state,
        "user_encoder_state": {
            k: v.detach().cpu() for k, v in model.user_encoder.state_dict().items()
        },
        "aux_subcat_head_state": aux_state,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    size_mb = path.stat().st_size / (1024 * 1024)
    logger.info(
        f"[resume-ckpt] Saved {path} ({size_mb:.1f} MB) at opt_step={opt_step}/{total_opt_steps} "
        f"(next epoch={resume_epoch}, sample_offset={resume_samples_in_epoch:,})"
    )
    return path


def train_plm_miner(config: dict[str, Any] | None = None) -> PLMMINERRecommender:
    cfg = merge_config(config)
    run_started = time.perf_counter()
    logger = setup_logger("plm_miner")
    set_seed(int(cfg["seed"]))
    device = _resolve_device(cfg["train"]["device"])
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(device)
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        logger.info(f"Using CUDA device: {gpu_name} ({vram_gb:.1f} GB VRAM, amp_dtype={amp_dtype(device)})")
    else:
        logger.info("Using CPU device")

    data_cfg, news_cfg, model_cfg, train_cfg = (
        cfg["data"],
        cfg["news_encoder"],
        cfg["model"],
        cfg["train"],
    )
    cache = Path(data_cfg["cache_dir"])

    num_items, _ = num_items_from_mapping(data_cfg["items_mapping"])
    meta = load_news_metadata(data_cfg["news_paths"], num_items)
    category, cat_vocab = category_ids(meta["category"])
    subcategory, subcat_vocab = category_ids(meta["subcategory"])
    num_categories = int(category.max()) + 1 if category.size and category.max() >= 0 else 0
    num_subcategories = (
        int(subcategory.max()) + 1 if subcategory.size and subcategory.max() >= 0 else 0
    )
    item_category_1idx = (category + 1).astype(np.int64)
    item_subcat_1idx = (subcategory + 1).astype(np.int64)

    dim = int(model_cfg["dim"])
    if news_cfg["backbone"] == "plm":
        safe_name = news_cfg["plm_name"].replace("/", "_")
        max_tokens = int(news_cfg["max_tokens"])
        text_format = str(news_cfg.get("text_format", "cat_title_abstract"))
        fmt_tag = "" if text_format == "cat_title_abstract" else f"_{text_format}"
        ids, mask = build_plm_tokens(
            meta,
            news_cfg["plm_name"],
            max_tokens,
            cache / f"tokens_{safe_name}_len{max_tokens}{fmt_tag}.npz",
            text_format=text_format,
        )
        meta_fusion = bool(news_cfg.get("meta_fusion", False))
        entity_emb = (
            load_entity_embeddings(data_cfg.get("entity_embeddings_path"), num_items)
            if meta_fusion
            else None
        )
        news_encoder: torch.nn.Module = PLMNewsEncoder(
            ids,
            mask,
            model_name=news_cfg["plm_name"],
            dim=dim,
            trainable_layers=int(news_cfg["trainable_layers"]),
            gradient_checkpointing=bool(news_cfg["gradient_checkpointing"]),
            dropout=float(news_cfg.get("dropout", model_cfg["dropout"])),
            meta_fusion=meta_fusion,
            category_ids=item_category_1idx if meta_fusion else None,
            subcategory_ids=item_subcat_1idx if meta_fusion else None,
            entity_embeddings=entity_emb,
            text_format=text_format,
        )
    else:
        fit_mask_path = data_cfg.get("fit_item_mask")
        fit_mask = np.load(fit_mask_path) if fit_mask_path and Path(fit_mask_path).is_file() else None
        cache_suffix = "_subtrain" if fit_mask is not None else ""
        dense = build_dense_features(
            data_cfg["feature_dir"],
            data_cfg["items_mapping"],
            cache / f"dense_svd{news_cfg['svd_dim']}{cache_suffix}.npy",
            svd_dim=int(news_cfg["svd_dim"]),
            fit_item_mask=fit_mask,
        )
        news_encoder = FeatureNewsEncoder(
            dense, category, subcategory, dim=dim, dropout=float(model_cfg["dropout"])
        )

    category_aware = bool(model_cfg["category_aware"]) and num_categories > 0
    item_category_np = item_category_1idx if category_aware else None
    max_history = int(model_cfg["max_history"])

    ue_type = str(model_cfg.get("user_encoder_type", "miner")).lower()
    if ue_type == "miner":
        user_encoder: torch.nn.Module = MINERUserEncoder(
            dim=dim,
            num_interests=int(model_cfg["num_interests"]),
            num_categories=num_categories if category_aware else 0,
            category_dim=int(model_cfg["category_dim"]),
            content_prior=bool(model_cfg.get("content_prior", True)),
            dropout=float(model_cfg["dropout"]),
            recency_embedding=bool(model_cfg.get("recency_embedding", False)),
            max_history=max_history,
            history_self_attn=bool(model_cfg.get("history_self_attn", False)),
            self_attn_heads=int(model_cfg.get("self_attn_heads", 4)),
            candidate_cross_attn=bool(model_cfg.get("candidate_cross_attn", False)),
        )
    elif ue_type == "nrms":
        user_encoder = NRMSUserEncoder(
            dim=dim,
            num_heads=int(model_cfg.get("self_attn_heads", 4)),
            content_prior=bool(model_cfg.get("content_prior", True)),
            dropout=float(model_cfg["dropout"]),
        )
    elif ue_type == "mean":
        user_encoder = MeanPoolUserEncoder(
            dim=dim,
            content_prior=bool(model_cfg.get("content_prior", True)),
            dropout=float(model_cfg["dropout"]),
        )
    else:
        raise ValueError(f"Unsupported user_encoder_type: {ue_type!r}")

    aux_subcat_weight = float(model_cfg.get("aux_subcat_weight", 0.0))
    model = PLMMINERModel(
        news_encoder=news_encoder,
        user_encoder=user_encoder,
        item_category=torch.as_tensor(item_category_np) if item_category_np is not None else None,
        item_subcategory=torch.as_tensor(item_subcat_1idx) if aux_subcat_weight > 0.0 else None,
        num_subcategories=num_subcategories if aux_subcat_weight > 0.0 else 0,
        disagreement_weight=float(model_cfg["disagreement_weight"]),
        aux_subcat_weight=aux_subcat_weight,
        in_batch_negatives=bool(model_cfg["in_batch_negatives"]),
    ).to(device)

    frozen_cache_info: dict[str, Any] | None = None
    if isinstance(news_encoder, PLMNewsEncoder) and bool(
        news_cfg.get("cache_frozen_layers", True)
    ):
        t_cache = time.perf_counter()
        frozen_cache_info = news_encoder.prepare_frozen_cache(
            storage=str(news_cfg.get("frozen_cache_device", "auto"))
        )
        if frozen_cache_info is not None:
            frozen_cache_info["build_seconds"] = round(time.perf_counter() - t_cache, 1)
            logger.info(f"Precomputed frozen PLM lower layers: {frozen_cache_info}")

    cuda_setup_allocated_gb: float | None = None
    if device.type == "cuda":
        cuda_setup_allocated_gb = round(torch.cuda.memory_allocated(device) / (1024**3), 3)
        torch.cuda.reset_peak_memory_stats(device)
        logger.info(
            f"CUDA memory after model/cache setup: allocated={cuda_setup_allocated_gb:.2f} GB, "
            f"reserved={torch.cuda.memory_reserved(device) / (1024**3):.2f} GB"
        )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"PLM-MINER parameters: {trainable_params:,} trainable / {total_params:,} total "
        f"(backbone={news_cfg['backbone']})"
    )

    logger.info(f"Loading train impressions from {data_cfg['train_impressions']}")
    train_arrays = load_impressions(
        data_cfg["train_impressions"], data_cfg["max_train_impressions"]
    )
    observed_item_mask = train_arrays.observed_item_mask(num_items)
    val_path = data_cfg.get("val_impressions")
    refit_mode = not bool(val_path)
    if refit_mode:
        val_arrays: ImpressionArrays | None = None
        logger.info(
            "Refit mode enabled (val_impressions=None): training on full training split "
            "with locked budget and zero Val/Dev peeking."
        )
    else:
        val_arrays = load_impressions(val_path, data_cfg["max_val_impressions"])
    max_history = int(model_cfg["max_history"])
    dataset = ClickSampleDataset(
        train_arrays,
        num_items,
        max_history=max_history,
        num_negatives=int(model_cfg["num_negatives"]),
        seed=int(cfg["seed"]),
    )
    popular_items, item_scores = _popularity_fallback(
        dataset.click_counts(), top_k=int(train_cfg.get("popular_top_k", 5000))
    )

    num_workers = int(train_cfg["num_workers"])
    batch_size = int(train_cfg["batch_size"])
    epochs = int(train_cfg["epochs"])
    max_steps = train_cfg.get("max_steps_per_epoch")
    max_total_steps = train_cfg.get("max_total_steps")
    max_total_opt = int(max_total_steps) if max_total_steps is not None else None
    drop_last = len(dataset) >= batch_size
    full_loader_len = (len(dataset) // batch_size) if drop_last else (1 if len(dataset) > 0 else 0)
    steps_per_epoch = full_loader_len if max_steps is None else min(full_loader_len, int(max_steps))
    epoch_target_samples = steps_per_epoch * batch_size if drop_last else len(dataset)
    accum = max(1, int(train_cfg["grad_accum"]))
    planned_opt_steps = max(1, (steps_per_epoch * epochs) // accum)
    total_opt_steps = (
        min(planned_opt_steps, max_total_opt) if max_total_opt is not None else planned_opt_steps
    )
    logger.info(f"{len(dataset):,} click samples across {train_arrays.num_impressions:,} impressions")

    optimizer, scheduler = _build_optimizer(model, train_cfg, total_opt_steps)

    use_amp = bool(train_cfg["amp"]) and device.type == "cuda"
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    eval_every = train_cfg.get("eval_every_steps")
    save_resume_every = int(train_cfg.get("save_resume_every_steps") or 0)
    resume_out_path = _resolve_resume_path(cfg)
    budget_h = train_cfg.get("time_budget_hours")
    deadline = run_started + 3600.0 * float(budget_h) if budget_h else None

    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {
        "val_ndcg@10": -1.0,
        "val_auc": 0.0,
        "val_catalog_cold_ndcg@10": None,
        "epoch": 0,
        "global_step": 0,
        "opt_step": 0,
        "table": None,
        "user_state": None,
    }
    start_epoch = 1
    start_samples_in_epoch = 0
    global_step = 0
    opt_step = 0
    last_eval_opt_step = -1
    total_clicks = 0
    total_train_seconds = 0.0

    resume_from = train_cfg.get("resume_from")
    if resume_from:
        resume_file = Path(resume_from)
        if not resume_file.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_file}")
        ckpt = torch.load(resume_file, map_location="cpu", weights_only=False)
        ckpt_size = int(ckpt.get("dataset_size", len(dataset)))
        if ckpt_size != len(dataset):
            raise ValueError(
                f"Resume dataset size mismatch: checkpoint={ckpt_size:,} vs current={len(dataset):,}"
            )
        ckpt_eff_bs = int(ckpt.get("effective_batch_size", batch_size * accum))
        if ckpt_eff_bs != batch_size * accum:
            logger.warning(
                f"Effective batch size changed on resume ({ckpt_eff_bs} -> {batch_size * accum}); "
                "continuing with restored optimizer/scheduler step count."
            )
        news_kind = ckpt.get("news_encoder_kind", "plm_trainable")
        strict_news = news_kind == "full"
        missing_n, unexpected_n = model.news_encoder.load_state_dict(
            ckpt["news_encoder_state"], strict=strict_news
        )
        if unexpected_n:
            raise ValueError(f"Unexpected news_encoder keys in resume checkpoint: {unexpected_n}")
        if not strict_news:
            trainable_n = {
                n for n, p in model.news_encoder.named_parameters() if p.requires_grad
            }
            missing_tr = sorted(trainable_n.intersection(missing_n))
            if missing_tr:
                raise ValueError(f"Missing trainable news_encoder keys in resume: {missing_tr}")
        model.user_encoder.load_state_dict(ckpt["user_encoder_state"], strict=True)
        if model.aux_subcat_head is not None and ckpt.get("aux_subcat_head_state") is not None:
            model.aux_subcat_head.load_state_dict(ckpt["aux_subcat_head_state"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if ckpt.get("scaler_state"):
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt.get("resume_epoch", 1))
        start_samples_in_epoch = int(ckpt.get("resume_samples_in_epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        opt_step = int(ckpt.get("opt_step", 0))
        last_eval_opt_step = int(ckpt.get("last_eval_opt_step", -1))
        total_clicks = int(ckpt.get("total_clicks", 0))
        total_train_seconds = float(ckpt.get("total_train_seconds", 0.0))
        history = list(ckpt.get("history", []))
        saved_best = ckpt.get("best") or {}
        if saved_best.get("user_state") is not None:
            best.update(saved_best)
            existing_table = Path(cfg["output"]["news_table"])
            if existing_table.is_file():
                best["table"] = torch.from_numpy(np.load(existing_table))
        logger.info(
            f"Resumed from {resume_file}: opt_step={opt_step}/{total_opt_steps}, "
            f"next_epoch={start_epoch}, sample_offset={start_samples_in_epoch:,}, "
            f"best_val_ndcg@10={best['val_ndcg@10']}"
        )

    summary: dict[str, Any] = {
        "config": cfg,
        "refit_mode": refit_mode,
        "completed": False,
        "resumed_from": str(resume_from) if resume_from else None,
        "resume_checkpoint": str(resume_out_path) if save_resume_every > 0 else None,
        "num_items": num_items,
        "observed_train_items": int(observed_item_mask.sum()),
        "device": str(device),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "batch_size": batch_size,
        "grad_accum": accum,
        "effective_batch_size": batch_size * accum,
        "planned_opt_steps": total_opt_steps,
        "history": history,
    }
    if best["user_state"] is not None:
        summary["best_epoch"] = best["epoch"]
        summary["best_global_step"] = best["global_step"]
        summary["best_opt_step"] = best["opt_step"]
        summary["best_val_ndcg@10"] = best["val_ndcg@10"]
        summary["best_val_auc"] = best["val_auc"]
        if best["val_catalog_cold_ndcg@10"] is not None:
            summary["best_val_catalog_cold_ndcg@10"] = best["val_catalog_cold_ndcg@10"]
    if frozen_cache_info is not None:
        summary["frozen_cache"] = frozen_cache_info
    if cuda_setup_allocated_gb is not None:
        summary["cuda_setup_allocated_gb"] = cuda_setup_allocated_gb

    last_resume_opt_step = opt_step if resume_from else -1

    def persist_resume(next_epoch: int, next_sample_offset: int) -> None:
        nonlocal last_resume_opt_step
        if save_resume_every <= 0 or opt_step <= 0 or last_resume_opt_step == opt_step:
            return
        _save_resume_checkpoint(
            resume_out_path,
            cfg=cfg,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            dataset_size=len(dataset),
            effective_batch_size=batch_size * accum,
            total_opt_steps=total_opt_steps,
            resume_epoch=next_epoch,
            resume_samples_in_epoch=next_sample_offset,
            global_step=global_step,
            opt_step=opt_step,
            last_eval_opt_step=last_eval_opt_step,
            total_clicks=total_clicks,
            total_train_seconds=total_train_seconds,
            history=history,
            best=best,
            logger=logger,
        )
        last_resume_opt_step = opt_step

    def checkpoint_if_best(
        epoch_idx: int, step_idx: int, global_step: int, opt_step: int, avg_ce: float
    ) -> None:
        nonlocal last_eval_opt_step
        if val_arrays is None:
            return
        last_eval_opt_step = opt_step
        metrics, table = evaluate_val(model, val_arrays, num_items, max_history, device)
        record = {
            "epoch": epoch_idx,
            "step": step_idx,
            "global_step": global_step,
            "opt_step": opt_step,
            "train_ce": round(avg_ce, 5),
            **metrics,
            "elapsed_seconds": round(time.perf_counter() - run_started, 1),
        }
        if device.type == "cuda":
            record["cuda_peak_allocated_gb"] = round(
                torch.cuda.max_memory_allocated(device) / (1024**3), 3
            )
            record["cuda_peak_reserved_gb"] = round(
                torch.cuda.max_memory_reserved(device) / (1024**3), 3
            )
        history.append(record)
        logger.info(f"[eval] {record}")
        if metrics["val_ndcg@10"] > best["val_ndcg@10"]:
            best["val_ndcg@10"] = metrics["val_ndcg@10"]
            best["val_auc"] = metrics["val_auc"]
            best["val_catalog_cold_ndcg@10"] = metrics.get("val_catalog_cold_ndcg@10")
            best["epoch"] = epoch_idx
            best["global_step"] = global_step
            best["opt_step"] = opt_step
            best["table"] = table.detach().cpu()
            best["user_state"] = {
                k: v.detach().cpu().clone() for k, v in model.user_encoder.state_dict().items()
            }
            summary["best_epoch"] = best["epoch"]
            summary["best_global_step"] = best["global_step"]
            summary["best_opt_step"] = best["opt_step"]
            summary["best_val_ndcg@10"] = best["val_ndcg@10"]
            summary["best_val_auc"] = best["val_auc"]
            if best["val_catalog_cold_ndcg@10"] is not None:
                summary["best_val_catalog_cold_ndcg@10"] = best["val_catalog_cold_ndcg@10"]
            summary["total_seconds"] = round(time.perf_counter() - run_started, 1)
            if device.type == "cuda":
                summary["cuda_peak_allocated_gb"] = round(
                    torch.cuda.max_memory_allocated(device) / (1024**3), 3
                )
                summary["cuda_peak_reserved_gb"] = round(
                    torch.cuda.max_memory_reserved(device) / (1024**3), 3
                )
            if getattr(model.user_encoder, "category_lambda", None) is not None:
                summary["best_category_lambda"] = round(
                    float(model.user_encoder.category_lambda.detach().cpu().item()), 5
                )
            if getattr(model.user_encoder, "caum_gate", None) is not None:
                summary["best_caum_gate"] = round(
                    float(model.user_encoder.caum_gate.detach().cpu().item()), 5
                )
            _save_outputs(
                cfg,
                best["table"],
                model.user_encoder,
                max_history,
                item_category_np,
                popular_items,
                item_scores,
                summary,
                logger,
                observed_item_mask=observed_item_mask,
                news_encoder=model.news_encoder,
                category_vocab=cat_vocab,
                subcategory_vocab=subcat_vocab,
            )

    budget_stop = False
    step_limit_reached = bool(max_total_opt is not None and opt_step >= max_total_opt)
    model.train()
    for epoch in range(start_epoch, epochs + 1):
        if deadline is not None and time.perf_counter() >= deadline:
            budget_stop = True
            break
        if step_limit_reached:
            break
        epoch_offset = start_samples_in_epoch if epoch == start_epoch else 0
        if epoch_offset >= epoch_target_samples:
            continue
        sampler = _EpochSliceSampler(
            len(dataset), int(cfg["seed"]), epoch, start_offset=epoch_offset
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            drop_last=drop_last,
        )
        steps_already_done = epoch_offset // batch_size
        running_ce, running_dis, count = 0.0, 0.0, 0
        epoch_clicks = 0
        epoch_train_seconds = 0.0
        epoch_samples_seen = epoch_offset
        last_opt_epoch_samples = epoch_offset
        optimizer.zero_grad(set_to_none=True)
        for local_step, batch in enumerate(loader):
            epoch_step = steps_already_done + local_step
            if epoch_step >= steps_per_epoch:
                break
            if deadline is not None and time.perf_counter() >= deadline:
                logger.info(f"Time budget reached at epoch {epoch} step {epoch_step}")
                budget_stop = True
                break
            step_started = time.perf_counter()
            step_clicks = int(batch["candidates"].shape[0])
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                loss, stats = model(batch)
            scaler.scale(loss / accum).backward()
            did_opt_step = False
            is_last_epoch_step = (epoch_step + 1) == steps_per_epoch or (local_step + 1) == len(
                loader
            )
            if (local_step + 1) % accum == 0 or is_last_epoch_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_step += 1
                did_opt_step = True
            step_elapsed = time.perf_counter() - step_started
            epoch_train_seconds += step_elapsed
            total_train_seconds += step_elapsed
            epoch_clicks += step_clicks
            total_clicks += step_clicks
            epoch_samples_seen += step_clicks
            if did_opt_step:
                last_opt_epoch_samples = epoch_samples_seen
            running_ce += stats["ce"]
            running_dis += stats["disagreement"]
            count += 1
            global_step += 1
            display_step = epoch_step + 1

            log_every = int(train_cfg["log_every"] or 0)
            if log_every and display_step % log_every == 0:
                sec_per_step = epoch_train_seconds / count
                clicks_per_sec = epoch_clicks / max(1e-9, epoch_train_seconds)
                vram_msg = ""
                if device.type == "cuda":
                    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**3)
                    peak_res = torch.cuda.max_memory_reserved(device) / (1024**3)
                    vram_msg = f" vram_peak={peak_alloc:.2f}GB(res={peak_res:.2f}GB)"
                logger.info(
                    f"[epoch {epoch}/{epochs}] step {display_step}/{steps_per_epoch} (opt={opt_step}/{total_opt_steps}) "
                    f"ce={running_ce / count:.4f} dis={running_dis / count:.4f} "
                    f"lr_head={scheduler.get_last_lr()[0]:.2e} ({sec_per_step:.3f} s/step, "
                    f"{clicks_per_sec:.1f} clicks/s{vram_msg})"
                )
            did_eval_this_step = False
            if (
                not refit_mode
                and eval_every
                and did_opt_step
                and opt_step % int(eval_every) == 0
                and display_step < steps_per_epoch
            ):
                checkpoint_if_best(epoch, display_step, global_step, opt_step, running_ce / count)
                did_eval_this_step = True
            if (
                save_resume_every > 0
                and did_opt_step
                and (did_eval_this_step or opt_step % save_resume_every == 0)
                and not is_last_epoch_step
            ):
                persist_resume(epoch, last_opt_epoch_samples)
            if max_total_opt is not None and opt_step >= max_total_opt:
                logger.info(f"Reached locked optimizer step budget: opt_step={opt_step}")
                step_limit_reached = True
                break

        final_epoch_step = steps_already_done + count
        if count > 0 and not refit_mode and last_eval_opt_step != opt_step:
            checkpoint_if_best(epoch, final_epoch_step, global_step, opt_step, running_ce / count)
        elif count > 0 and refit_mode:
            history.append(
                {
                    "epoch": epoch,
                    "step": final_epoch_step,
                    "global_step": global_step,
                    "opt_step": opt_step,
                    "train_ce": round(running_ce / count, 5),
                    "elapsed_seconds": round(time.perf_counter() - run_started, 1),
                }
            )
        if count > 0 and save_resume_every > 0:
            if budget_stop or step_limit_reached:
                next_ep, next_off = (
                    (epoch + 1, 0)
                    if last_opt_epoch_samples >= epoch_target_samples
                    else (epoch, last_opt_epoch_samples)
                )
                persist_resume(next_ep, next_off)
            else:
                persist_resume(epoch + 1, 0)
        if budget_stop or step_limit_reached:
            break

    if best["user_state"] is not None:
        model.user_encoder.load_state_dict(best["user_state"])
        final_table = best["table"] if best["table"] is not None else export_table(model, device)
        # Best news_encoder delta weights were already saved at best Val step; avoid overwriting
        # them with later (worse) epoch weights when returning from Val-selected training.
        save_enc = None
    else:
        final_table = export_table(model, device)
        save_enc = model.news_encoder

    if getattr(model.user_encoder, "category_lambda", None) is not None:
        summary["final_category_lambda"] = round(
            float(model.user_encoder.category_lambda.detach().cpu().item()), 5
        )
    if getattr(model.user_encoder, "caum_gate", None) is not None:
        summary["final_caum_gate"] = round(
            float(model.user_encoder.caum_gate.detach().cpu().item()), 5
        )
    summary["final_global_step"] = global_step
    summary["final_opt_step"] = opt_step
    summary["total_clicks"] = total_clicks
    summary["train_loop_seconds"] = round(total_train_seconds, 2)
    summary["throughput_clicks_per_sec"] = (
        round(total_clicks / total_train_seconds, 1) if total_train_seconds > 0 else 0.0
    )
    if device.type == "cuda":
        summary["cuda_peak_allocated_gb"] = round(
            torch.cuda.max_memory_allocated(device) / (1024**3), 3
        )
        summary["cuda_peak_reserved_gb"] = round(
            torch.cuda.max_memory_reserved(device) / (1024**3), 3
        )
    summary["stopped_by_time_budget"] = budget_stop
    summary["stopped_by_step_budget"] = step_limit_reached
    summary["completed"] = not budget_stop
    summary["total_seconds"] = round(time.perf_counter() - run_started, 1)
    logger.info(
        f"Training finished: opt_steps={opt_step}, clicks={total_clicks:,}, "
        f"throughput={summary['throughput_clicks_per_sec']:.1f} clicks/s"
        + (
            f", peak_vram={summary['cuda_peak_allocated_gb']:.2f}GB "
            f"(reserved={summary['cuda_peak_reserved_gb']:.2f}GB)"
            if device.type == "cuda"
            else ""
        )
    )
    return _save_outputs(
        cfg,
        final_table,
        model.user_encoder,
        max_history,
        item_category_np,
        popular_items,
        item_scores,
        summary,
        logger,
        observed_item_mask=observed_item_mask,
        news_encoder=save_enc,
        category_vocab=cat_vocab,
        subcategory_vocab=subcat_vocab,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PLM-MINER end-to-end news recommender")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epochs override")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional override per epoch")
    parser.add_argument(
        "--max-total-steps",
        type=int,
        default=None,
        help="Optional locked total optimizer-step budget (used by Option B Full Train refit)",
    )
    parser.add_argument(
        "--no-val",
        action="store_true",
        help="Disable validation evaluation (refit mode with zero Val/Dev peeking)",
    )
    parser.add_argument(
        "--max-val-impressions",
        type=int,
        default=None,
        help="Optional cap on validation impressions (useful for fast GPU smoke runs)",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override")
    parser.add_argument("--grad-accum", type=int, default=None, help="Optional grad accum override")
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=None,
        help="Optional override for periodic Val cadence (in optimizer steps)",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=None,
        help="Optional override for training log cadence (in microbatches)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Redirect checkpoint, news_table, trainable weights, and summary into an isolated directory",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable PLM gradient checkpointing",
    )
    parser.add_argument(
        "--cache-frozen-layers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Precompute frozen lower PLM layers once (~2.5-3x faster training)",
    )
    parser.add_argument(
        "--in-batch-negatives",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable in-batch negatives (default false: impression-matched npratio=4)",
    )
    parser.add_argument(
        "--frozen-cache-device",
        choices=("auto", "gpu", "cuda", "cpu"),
        default=None,
        help="Where to store the frozen lower-layer hidden cache",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a *_resume.pt checkpoint to resume training seamlessly on any GPU",
    )
    parser.add_argument(
        "--save-resume-every-steps",
        type=int,
        default=None,
        help="Save atomic resumable checkpoint every N optimizer steps (0 disables)",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Explicit output path for the atomic *_resume.pt checkpoint",
    )
    return parser


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply CLI overrides onto a loaded experiment config without mutating the caller's dict."""
    updated = copy.deepcopy(config)
    if args.epochs is not None:
        updated.setdefault("train", {})["epochs"] = args.epochs
    if args.max_steps is not None:
        updated.setdefault("train", {})["max_steps_per_epoch"] = args.max_steps
    if args.max_total_steps is not None:
        updated.setdefault("train", {})["max_total_steps"] = args.max_total_steps
    if args.no_val:
        updated.setdefault("data", {})["val_impressions"] = None
    if args.max_val_impressions is not None:
        updated.setdefault("data", {})["max_val_impressions"] = args.max_val_impressions
    if args.batch_size is not None:
        updated.setdefault("train", {})["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        updated.setdefault("train", {})["grad_accum"] = args.grad_accum
    if args.eval_every_steps is not None:
        updated.setdefault("train", {})["eval_every_steps"] = args.eval_every_steps
    if args.log_every is not None:
        updated.setdefault("train", {})["log_every"] = args.log_every
    if args.gradient_checkpointing is not None:
        updated.setdefault("news_encoder", {})["gradient_checkpointing"] = (
            args.gradient_checkpointing
        )
    if args.cache_frozen_layers is not None:
        updated.setdefault("news_encoder", {})["cache_frozen_layers"] = args.cache_frozen_layers
    if args.in_batch_negatives is not None:
        updated.setdefault("model", {})["in_batch_negatives"] = args.in_batch_negatives
    if args.frozen_cache_device is not None:
        updated.setdefault("news_encoder", {})["frozen_cache_device"] = args.frozen_cache_device
    if getattr(args, "resume", None) is not None:
        updated.setdefault("train", {})["resume_from"] = str(args.resume)
    if getattr(args, "save_resume_every_steps", None) is not None:
        updated.setdefault("train", {})["save_resume_every_steps"] = args.save_resume_every_steps
    if getattr(args, "resume_checkpoint", None) is not None:
        updated.setdefault("output", {})["resume_checkpoint"] = str(args.resume_checkpoint)
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        exp_name = str(updated.get("experiment_name") or "plm_miner")
        out_cfg = updated.setdefault("output", {})
        out_cfg["checkpoint"] = str(out_dir / f"{exp_name}_plm_miner.pkl")
        out_cfg["news_table"] = str(out_dir / f"{exp_name}_news_table.npy")
        out_cfg["resume_checkpoint"] = str(out_dir / f"{exp_name}_resume.pt")
        out_cfg["summary"] = str(out_dir / f"{exp_name}_training.json")
        if out_cfg.get("news_encoder_trainable") or (
            updated.get("news_encoder", {}).get("backbone", "plm") == "plm"
        ):
            out_cfg["news_encoder_trainable"] = str(
                out_dir / f"{exp_name}_news_encoder_trainable.pt"
            )
    return updated


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config = apply_cli_overrides(config, args)
    train_plm_miner(config)


if __name__ == "__main__":
    main()
