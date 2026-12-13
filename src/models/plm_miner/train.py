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
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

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
    load_news_metadata,
    num_items_from_mapping,
)
from src.models.plm_miner.model import PLMMINERModel
from src.models.plm_miner.news_encoder import FeatureNewsEncoder, PLMNewsEncoder, amp_dtype
from src.models.plm_miner.recommender import PLMMINERRecommender
from src.models.plm_miner.user_encoder import MINERUserEncoder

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
        "cache_dir": "data/processed/mind_large/features/plm_miner",
        "max_train_impressions": None,
        "max_val_impressions": 20000,
    },
    "news_encoder": {
        "backbone": "plm",
        "plm_name": "roberta-base",
        "max_tokens": 64,
        "trainable_layers": 4,
        "gradient_checkpointing": False,
        "cache_frozen_layers": True,
        "frozen_cache_device": "auto",
        "svd_dim": 128,
        "dropout": 0.1,
    },
    "model": {
        "name": "plm_miner",
        "dim": 256,
        "max_history": 50,
        "num_interests": 16,
        "category_aware": True,
        "category_dim": 64,
        "content_prior": True,
        "dropout": 0.1,
        "disagreement_weight": 0.05,
        "in_batch_negatives": True,
        "num_negatives": 4,
    },
    "train": {
        "device": "auto",
        "batch_size": 64,
        "grad_accum": 1,
        "epochs": 2,
        "lr_head": 3e-4,
        "lr_plm": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
        "amp": True,
        "num_workers": 4,
        "max_steps_per_epoch": None,
        "eval_every_steps": 10000,
        "time_budget_hours": None,
        "log_every": 250,
        "popular_top_k": 5000,
    },
    "output": {
        "checkpoint": "artifacts/checkpoints/plm_miner_plm_miner.pkl",
        "news_table": "artifacts/plm_miner/news_table.npy",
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
    """Compute NDCG@10 and official MIND AUC on Temporal Val."""
    was_training = model.training
    model.eval()
    try:
        if table is None:
            table = export_table(model, device)
        ndcgs: list[float] = []
        aucs: list[float] = []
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
            for i, (c, labels) in enumerate(cands):
                s = scores_np[i, : len(c)]
                order = np.argsort(-s, kind="stable")
                ranked = [int(c[j]) for j in order]
                truth = {int(c[j]) for j in np.flatnonzero(labels == 1)}
                ndcgs.append(ndcg_at_k(ranked, truth, 10))
                aucs.append(auc_score(s, labels == 1))
        metrics = {
            "val_ndcg@10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 5),
            "val_auc": round(float(np.mean(aucs)) if aucs else 0.0, 5),
        }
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
    user_encoder: MINERUserEncoder,
    max_history: int,
    item_category: np.ndarray | None,
    popular_items: list[int],
    item_scores: dict[int, float],
    summary: dict[str, Any],
    logger,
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
    )
    recommender.training_summary = summary
    out = cfg["output"]
    for key in ("news_table", "checkpoint", "summary"):
        Path(out[key]).parent.mkdir(parents=True, exist_ok=True)
    np.save(out["news_table"], table)
    recommender.save(out["checkpoint"])
    Path(out["summary"]).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.info(
        f"Saved PLM-MINER checkpoint (best_val_ndcg@10={summary.get('best_val_ndcg@10')}) "
        f"-> {out['checkpoint']}"
    )
    return recommender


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
    category, _ = category_ids(meta["category"])
    subcategory, _ = category_ids(meta["subcategory"])

    dim = int(model_cfg["dim"])
    if news_cfg["backbone"] == "plm":
        safe_name = news_cfg["plm_name"].replace("/", "_")
        max_tokens = int(news_cfg["max_tokens"])
        ids, mask = build_plm_tokens(
            meta,
            news_cfg["plm_name"],
            max_tokens,
            cache / f"tokens_{safe_name}_len{max_tokens}.npz",
        )
        news_encoder: torch.nn.Module = PLMNewsEncoder(
            ids,
            mask,
            model_name=news_cfg["plm_name"],
            dim=dim,
            trainable_layers=int(news_cfg["trainable_layers"]),
            gradient_checkpointing=bool(news_cfg["gradient_checkpointing"]),
            dropout=float(news_cfg.get("dropout", model_cfg["dropout"])),
        )
    else:
        dense = build_dense_features(
            data_cfg["feature_dir"],
            data_cfg["items_mapping"],
            cache / f"dense_svd{news_cfg['svd_dim']}.npy",
            svd_dim=int(news_cfg["svd_dim"]),
        )
        news_encoder = FeatureNewsEncoder(
            dense, category, subcategory, dim=dim, dropout=float(model_cfg["dropout"])
        )

    num_categories = int(category.max()) + 1 if category.size and category.max() >= 0 else 0
    category_aware = bool(model_cfg["category_aware"]) and num_categories > 0
    item_category_np = (category + 1).astype(np.int64) if category_aware else None

    user_encoder = MINERUserEncoder(
        dim=dim,
        num_interests=int(model_cfg["num_interests"]),
        num_categories=num_categories if category_aware else 0,
        category_dim=int(model_cfg["category_dim"]),
        content_prior=bool(model_cfg.get("content_prior", True)),
        dropout=float(model_cfg["dropout"]),
    )
    model = PLMMINERModel(
        news_encoder=news_encoder,
        user_encoder=user_encoder,
        item_category=torch.as_tensor(item_category_np) if item_category_np is not None else None,
        disagreement_weight=float(model_cfg["disagreement_weight"]),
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
    val_arrays = load_impressions(data_cfg["val_impressions"], data_cfg["max_val_impressions"])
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
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= int(train_cfg["batch_size"]),
        persistent_workers=num_workers > 0,
    )
    logger.info(f"{len(dataset):,} click samples across {train_arrays.num_impressions:,} impressions")

    epochs = int(train_cfg["epochs"])
    max_steps = train_cfg.get("max_steps_per_epoch")
    steps_per_epoch = len(loader) if max_steps is None else min(len(loader), int(max_steps))
    accum = max(1, int(train_cfg["grad_accum"]))
    total_opt_steps = max(1, (steps_per_epoch * epochs) // accum)
    optimizer, scheduler = _build_optimizer(model, train_cfg, total_opt_steps)

    use_amp = bool(train_cfg["amp"]) and device.type == "cuda"
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    eval_every = train_cfg.get("eval_every_steps")
    budget_h = train_cfg.get("time_budget_hours")
    deadline = run_started + 3600.0 * float(budget_h) if budget_h else None

    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {
        "val_ndcg@10": -1.0,
        "val_auc": 0.0,
        "epoch": 0,
        "global_step": 0,
        "table": None,
        "user_state": None,
    }
    summary: dict[str, Any] = {
        "config": cfg,
        "num_items": num_items,
        "device": str(device),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "history": history,
    }

    def checkpoint_if_best(epoch_idx: int, step_idx: int, global_step: int, avg_ce: float) -> None:
        metrics, table = evaluate_val(model, val_arrays, num_items, max_history, device)
        record = {
            "epoch": epoch_idx,
            "step": step_idx,
            "global_step": global_step,
            "train_ce": round(avg_ce, 5),
            **metrics,
            "elapsed_seconds": round(time.perf_counter() - run_started, 1),
        }
        history.append(record)
        logger.info(f"[eval] {record}")
        if metrics["val_ndcg@10"] > best["val_ndcg@10"]:
            best["val_ndcg@10"] = metrics["val_ndcg@10"]
            best["val_auc"] = metrics["val_auc"]
            best["epoch"] = epoch_idx
            best["global_step"] = global_step
            best["table"] = table.detach().cpu()
            best["user_state"] = {
                k: v.detach().cpu().clone() for k, v in model.user_encoder.state_dict().items()
            }
            summary["best_epoch"] = best["epoch"]
            summary["best_global_step"] = best["global_step"]
            summary["best_val_ndcg@10"] = best["val_ndcg@10"]
            summary["best_val_auc"] = best["val_auc"]
            summary["total_seconds"] = round(time.perf_counter() - run_started, 1)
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
            )

    global_step = 0
    budget_stop = False
    model.train()
    for epoch in range(1, epochs + 1):
        if deadline is not None and time.perf_counter() >= deadline:
            budget_stop = True
            break
        epoch_start = time.perf_counter()
        running_ce, running_dis, count = 0.0, 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            if step >= steps_per_epoch:
                break
            if deadline is not None and time.perf_counter() >= deadline:
                logger.info(f"Time budget reached at epoch {epoch} step {step}")
                budget_stop = True
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                loss, stats = model(batch)
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0 or (step + 1) == steps_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            running_ce += stats["ce"]
            running_dis += stats["disagreement"]
            count += 1
            global_step += 1

            log_every = int(train_cfg["log_every"] or 0)
            if log_every and count % log_every == 0:
                sec_per_step = (time.perf_counter() - epoch_start) / count
                logger.info(
                    f"[epoch {epoch}/{epochs}] step {count}/{steps_per_epoch} "
                    f"ce={running_ce / count:.4f} dis={running_dis / count:.4f} "
                    f"lr_head={scheduler.get_last_lr()[0]:.2e} ({sec_per_step:.3f} s/step)"
                )
            if eval_every and count % int(eval_every) == 0 and count < steps_per_epoch:
                checkpoint_if_best(epoch, count, global_step, running_ce / count)

        if count > 0:
            checkpoint_if_best(epoch, count, global_step, running_ce / count)
        if budget_stop:
            break

    if best["user_state"] is not None:
        model.user_encoder.load_state_dict(best["user_state"])
        final_table = best["table"]
    else:
        final_table = export_table(model, device)

    summary["stopped_by_time_budget"] = budget_stop
    summary["total_seconds"] = round(time.perf_counter() - run_started, 1)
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
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PLM-MINER end-to-end news recommender")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional override per epoch")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override")
    parser.add_argument("--grad-accum", type=int, default=None, help="Optional grad accum override")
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
        "--frozen-cache-device",
        choices=("auto", "gpu", "cuda", "cpu"),
        default=None,
        help="Where to store the frozen lower-layer hidden cache",
    )
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if args.max_steps is not None:
        config.setdefault("train", {})["max_steps_per_epoch"] = args.max_steps
    if args.batch_size is not None:
        config.setdefault("train", {})["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        config.setdefault("train", {})["grad_accum"] = args.grad_accum
    if args.gradient_checkpointing is not None:
        config.setdefault("news_encoder", {})["gradient_checkpointing"] = args.gradient_checkpointing
    if args.cache_frozen_layers is not None:
        config.setdefault("news_encoder", {})["cache_frozen_layers"] = args.cache_frozen_layers
    if args.frozen_cache_device is not None:
        config.setdefault("news_encoder", {})["frozen_cache_device"] = args.frozen_cache_device
    train_plm_miner(config)


if __name__ == "__main__":
    main()
