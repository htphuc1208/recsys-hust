"""Train CoG-News (stage 1: text encoder + MI-CASRec; stage 2: RGAT on the frozen table).

    python -m src.models.cog_news.train --config configs/experiment/exp13_mind_cog_news.yaml

Backbones: ``features`` (CPU smoke runs / frozen-feature ablation) or ``plm``
(DeBERTa-v3 / RoBERTa fine-tuning; run on Kaggle/Colab GPU). Model selection uses NDCG@10
on Temporal Val impressions; Dev is never touched during training.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.common.logger import setup_logger
from src.common.seed import set_seed
from src.evaluation.ranking_metrics import ndcg_at_k
from src.models.cog_news.data import (
    ClickSampleDataset,
    ImpressionArrays,
    load_impressions,
    pad_history,
    user_click_sequences,
)
from src.models.cog_news.graph_encoder import (
    NewsEntityGraphEncoder,
    build_graph,
    mine_coclick_edges,
)
from src.models.cog_news.inputs import (
    build_dense_features,
    build_plm_tokens,
    category_ids,
    entity_inputs,
    load_news_metadata,
)
from src.models.cog_news.model import CoGNewsModel
from src.models.cog_news.news_encoder import FeatureNewsEncoder, PLMNewsEncoder, amp_dtype
from src.models.cog_news.recommender import CoGNewsRecommender
from src.models.cog_news.user_encoder import MICASRecUserEncoder

DEFAULTS: dict[str, Any] = {
    "experiment_name": "exp13_mind_cog_news",
    "seed": 42,
    "data": {
        "train_impressions": "data/processed/mind_large/temporal/subtrain/impressions",
        "val_impressions": "data/processed/mind_large/temporal/val/impressions",
        "items_mapping": "data/processed/mind_large/mappings/items",
        "users_mapping": "data/processed/mind_large/mappings/users",
        "news_paths": [
            "data/processed/mind_large/train/news",
            "data/processed/mind_large/dev/news",
            "data/processed/mind_large/test/news",
        ],
        "feature_dir": "data/processed/mind_large/features/b4",
        "cache_dir": "data/processed/mind_large/features/cog",
        "entity_vec_paths": [
            "data/raw/mind_large/MINDlarge_train/entity_embedding.vec",
            "data/raw/mind_large/MINDlarge_dev/entity_embedding.vec",
            "data/raw/mind_large/MINDlarge_test/entity_embedding.vec",
        ],
        "max_train_impressions": None,
        "max_val_impressions": 20000,
        # PP-Rec recency: first impression time of every news (python -m src.models.cog_news.data)
        "item_first_seen": "data/processed/mind_large/features/item_first_seen.npy",
    },
    "news_encoder": {
        "backbone": "features",
        "plm_name": "microsoft/deberta-v3-base",
        "max_tokens": 96,
        "trainable_layers": 4,
        "gradient_checkpointing": True,
        "svd_dim": 128,
        "history_cache": "auto",  # auto = on for PLM, off for features
        # SpeedyFeed cache (Algorithm 2): lookup probability 1 - exp(-beta t), expiry gamma.
        "cache_beta": 2e-3,
        "cache_expire_steps": 20,
        "cache_max_encode": None,  # per-step cap on news encoded with gradient (None = paper)
        "cache_refresh_steps": None,  # periodic full re-encode of the fallback cache
        "cache_refresh_at": [],
    },
    "model": {
        "dim": 256,
        "max_history": 50,
        "layers": 2,
        "heads": 8,
        "num_interests": 16,
        "user_residual": True,
        "user_dropout": 0.25,
        "dropout": 0.1,
        "disagreement_weight": 0.05,
        "in_batch_negatives": True,
        "in_batch_logq": False,  # logQ correction of the in-batch block (Yi et al. 2019)
        "num_negatives": 4,
        "category_aware": True,  # MINER category-aware attention weighting
        "category_dim": 64,
        "popularity": True,  # PP-Rec time-aware popularity + personalized gate
        "recency_buckets": 32,
    },
    "graph": {
        "enabled": True,
        "coclick_top_k": 10,
        "coclick_window": 20,
        "coclick_min_count": 2,
        "layers": 2,
        "heads": 4,
    },
    "train": {
        "device": "auto",
        "batch_size": 64,
        "epochs_text": 2,
        "epochs_graph": 1,
        "lr_head": 3e-4,
        "lr_plm": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
        # "steps": warmup + cosine over the planned steps (the selected Kaggle run).
        # "time": progress = max(step, elapsed-budget fraction); see ``lr_factor``.
        "lr_schedule": "steps",
        "grad_accum": 1,
        "amp": True,
        "num_workers": 2,
        "max_steps_per_epoch": None,
        "max_steps_per_epoch_graph": None,  # stage-specific override (full-graph steps)
        # Wall-clock budget for the whole run (Kaggle sessions die at 12 h). Each stage stops
        # early enough to still run its Val evaluation; the stage-1 model is saved before
        # stage 2 starts, so a killed session still leaves a usable checkpoint.
        "time_budget_hours": None,
        "graph_time_fraction": 0.35,  # share of the remaining budget reserved for stage 2
        "eval_reserve_minutes": 10.0,  # Val evaluation + export after a budget stop
        "log_every": 200,
    },
    "output": {
        "checkpoint": "artifacts/checkpoints/exp13_mind_cog_news.pkl",
        "news_table": "artifacts/cog_news/exp13_news_table.npy",
        "summary": "reports/metrics/exp13_mind_cog_news_training.json",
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


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate_ndcg(
    model: CoGNewsModel,
    arrays: ImpressionArrays,
    num_items: int,
    max_history: int,
    device: torch.device,
    table: torch.Tensor | None = None,
    batch_impressions: int = 64,
) -> float:
    """NDCG@10 over val impressions (padded candidate batches; table lookups only)."""
    model.eval()
    if table is None:
        table = export_table(model, num_items, device)
        if model.mode == "text" and model.history_cache is not None:
            model.history_cache = table.detach().to(model.history_cache.dtype)  # epoch refresh
    values: list[float] = []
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
        users = torch.as_tensor(arrays.user_idx[chunk], dtype=torch.long)
        times = torch.as_tensor([arrays.time(r) for r in chunk], dtype=torch.long)
        scores, _ = model.score(
            history.to(device),
            cand_ids.clamp(0, num_items - 1).to(device),
            users.to(device),
            table,
            times.to(device),
        )
        scores = scores.float().cpu().numpy()
        for i, (c, labels) in enumerate(cands):
            order = np.argsort(-scores[i, : len(c)], kind="stable")
            ranked = [int(c[j]) for j in order]
            truth = {int(c[j]) for j in np.flatnonzero(labels == 1)}
            values.append(ndcg_at_k(ranked, truth, 10))
    model.train()
    return float(np.mean(values)) if values else 0.0


@torch.no_grad()
def export_table(model: CoGNewsModel, num_items: int, device: torch.device) -> torch.Tensor:
    """Full news table, always computed in eval mode (no dropout), training mode restored."""
    was_training = model.training
    model.eval()
    try:
        if model.mode == "graph":
            return model.item_table().float()
        assert model.news_encoder is not None
        encoder = model.news_encoder
        if hasattr(encoder, "encode_all"):
            return encoder.encode_all().float().to(device)
        raise TypeError("news encoder cannot export a table")
    finally:
        model.train(was_training)


def lr_factor(
    step: int, total_steps: int, warmup_ratio: float, time_fraction: float | None = None
) -> float:
    """Linear warmup + cosine decay over the training *progress* in ``[0, 1]``.

    Progress is the step fraction or, with ``lr_schedule: time`` on a time-budgeted stage,
    the elapsed fraction of the budget when that is larger (budgeted training, Li et al.,
    ICLR 2020), so a budget stop lands on an annealed learning rate.

    Kaggle T4 evidence (06/12/2026, one run each): "time" also compressed the warmup from
    1,200 to ~400 steps, and that run failed (train CE plateaued ~0.2 nats higher from step
    ~1K, Temporal Val NDCG@10 0.2960 text / 0.3441 graph) while "steps" (cosine truncated at
    ~74% of the peak LR) reached 0.3830 / 0.3846, hence "steps" is the default.
    """
    progress = (step + 1) / max(1, total_steps)
    if time_fraction is not None:
        progress = max(progress, time_fraction)
    progress = min(1.0, progress)
    if progress < warmup_ratio:
        return progress / warmup_ratio
    decay = (progress - warmup_ratio) / max(1e-12, 1.0 - warmup_ratio)
    return 0.5 * (1.0 + math.cos(math.pi * decay))


def _optimizer(
    model: CoGNewsModel,
    cfg: dict[str, Any],
    total_steps: int,
    time_fraction: Callable[[], float] | None = None,
):
    plm_params, head_params = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (plm_params if "backbone." in name else head_params).append(parameter)
    groups = [{"params": head_params, "lr": cfg["lr_head"]}]
    if plm_params:
        groups.append({"params": plm_params, "lr": cfg["lr_plm"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    warmup_ratio = float(cfg["warmup_ratio"])

    def schedule(step: int) -> float:
        fraction = None if time_fraction is None else time_fraction()
        return lr_factor(step, total_steps, warmup_ratio, fraction)

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def _run_stage(
    name: str,
    model: CoGNewsModel,
    loader: DataLoader,
    epochs: int,
    cfg: dict[str, Any],
    device: torch.device,
    evaluate,
    logger,
    deadline: float | None = None,
) -> dict[str, Any]:
    if epochs <= 0:
        return {"epochs": 0}
    reserve = 60.0 * float(cfg.get("eval_reserve_minutes") or 0.0)
    stop_at = None if deadline is None else deadline - reserve
    budget_stop = False
    max_steps = cfg.get(f"max_steps_per_epoch_{name}") or cfg.get("max_steps_per_epoch")
    steps_per_epoch = len(loader) if max_steps is None else min(len(loader), int(max_steps))
    accum = max(1, int(cfg["grad_accum"]))
    stage_started = time.perf_counter()
    time_fraction = None
    if stop_at is not None and cfg.get("lr_schedule", "steps") == "time":
        span = max(1e-6, stop_at - stage_started)

        def time_fraction() -> float:
            return (time.perf_counter() - stage_started) / span

    optimizer, scheduler = _optimizer(
        model, cfg, max(1, steps_per_epoch * epochs // accum), time_fraction
    )
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)
    history: list[dict[str, float]] = []
    best = {"ndcg": -1.0, "state": None, "epoch": 0}
    model.train()
    for epoch in range(1, epochs + 1):
        if stop_at is not None and time.perf_counter() >= stop_at:
            logger.info(f"[{name}] time budget reached before epoch {epoch}; stopping stage")
            budget_stop = True
            break
        started = time.perf_counter()
        running, count = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            if step >= steps_per_epoch:
                break
            if stop_at is not None and time.perf_counter() >= stop_at:
                logger.info(f"[{name}] time budget reached at epoch {epoch} step {step}")
                budget_stop = True
                break
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                loss, stats = model(batch)
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            if model.cache_refresh_due():
                model.refresh_history_cache()
            running += stats["ce"]
            count += 1
            if cfg["log_every"] and count % int(cfg["log_every"]) == 0:
                logger.info(
                    f"[{name}] epoch {epoch} step {count}/{steps_per_epoch} ce={running / count:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} "
                    f"({(time.perf_counter() - started) / count:.3f} s/step)"
                )
        if count == 0:
            break
        train_seconds = time.perf_counter() - started
        val_ndcg = evaluate()
        record = {
            "epoch": epoch,
            "steps": count,
            "train_ce": round(running / max(1, count), 5),
            "train_seconds": round(train_seconds, 1),
            "val_ndcg@10": round(val_ndcg, 5),
            "seconds": round(time.perf_counter() - started, 1),
        }
        history.append(record)
        logger.info(f"[{name}] {record}")
        if val_ndcg > best["ndcg"]:
            best = {
                "ndcg": val_ndcg,
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
        if budget_stop:
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return {
        "epochs": epochs,
        "stopped_by_time_budget": budget_stop,
        "history": history,
        "best_epoch": best["epoch"],
        "best_val_ndcg@10": round(best["ndcg"], 5),
    }


def _as_tensor(values: np.ndarray | None) -> torch.Tensor | None:
    return None if values is None else torch.as_tensor(values)


def _load_first_seen(path: str | None, num_items: int, logger) -> np.ndarray | None:
    if not path or not Path(path).is_file():
        logger.info("No item_first_seen file: PP-Rec recency uses the 'unknown age' bucket")
        return None
    first_seen = np.load(path).astype(np.int64)
    if first_seen.shape != (num_items,):
        raise ValueError(f"item_first_seen has shape {first_seen.shape}, expected ({num_items},)")
    return first_seen


def train_cog_news(config: dict[str, Any] | None = None) -> CoGNewsRecommender:
    cfg = merge_config(config)
    run_started = time.perf_counter()
    logger = setup_logger("cog_news")
    set_seed(int(cfg["seed"]))
    device = _device(cfg["train"]["device"])
    data_cfg, news_cfg, model_cfg, graph_cfg, train_cfg = (
        cfg["data"],
        cfg["news_encoder"],
        cfg["model"],
        cfg["graph"],
        cfg["train"],
    )
    cache = Path(data_cfg["cache_dir"])

    from src.models.cog_news.inputs import _num_items

    num_items, _ = _num_items(data_cfg["items_mapping"])
    meta = load_news_metadata(data_cfg["news_paths"], num_items)
    category, _ = category_ids(meta["category"])
    subcategory, _ = category_ids(meta["subcategory"])

    dim = int(model_cfg["dim"])
    if news_cfg["backbone"] == "plm":
        safe_name = news_cfg["plm_name"].replace("/", "_")
        ids, mask = build_plm_tokens(
            meta,
            news_cfg["plm_name"],
            int(news_cfg["max_tokens"]),
            cache / f"tokens_{safe_name}.npz",
        )
        news_encoder: torch.nn.Module = PLMNewsEncoder(
            ids,
            mask,
            news_cfg["plm_name"],
            dim=dim,
            trainable_layers=int(news_cfg["trainable_layers"]),
            gradient_checkpointing=bool(news_cfg["gradient_checkpointing"]),
        )
    else:
        dense = build_dense_features(
            data_cfg["feature_dir"],
            data_cfg["items_mapping"],
            cache / f"dense_svd{news_cfg['svd_dim']}.npy",
            svd_dim=int(news_cfg["svd_dim"]),
        )
        news_encoder = FeatureNewsEncoder(dense, category, subcategory, dim=dim)

    import pyarrow.dataset as ds

    num_users = (
        int(ds.dataset(data_cfg["users_mapping"], format="parquet").count_rows())
        if model_cfg["user_residual"]
        else 0
    )
    num_categories = int(category.max()) + 1 if category.size and category.max() >= 0 else 0
    category_aware = bool(model_cfg["category_aware"]) and num_categories > 0
    use_popularity = bool(model_cfg["popularity"])
    recency_buckets = int(model_cfg["recency_buckets"])
    first_seen = _load_first_seen(data_cfg.get("item_first_seen"), num_items, logger)
    side = {
        "item_category": (category + 1).astype(np.int64) if category_aware else None,
        "item_first_seen": first_seen if use_popularity else None,
        "recency_buckets": recency_buckets,
    }
    user_encoder = MICASRecUserEncoder(
        dim=dim,
        max_len=int(model_cfg["max_history"]),
        layers=int(model_cfg["layers"]),
        heads=int(model_cfg["heads"]),
        num_interests=int(model_cfg["num_interests"]),
        num_users=num_users,
        user_dropout=float(model_cfg["user_dropout"]),
        dropout=float(model_cfg["dropout"]),
        num_categories=num_categories if category_aware else 0,
        category_dim=int(model_cfg["category_dim"]),
        popularity=use_popularity,
        recency_buckets=recency_buckets,
    )
    model = CoGNewsModel(
        user_encoder,
        news_encoder=news_encoder,
        disagreement_weight=float(model_cfg["disagreement_weight"]),
        in_batch_negatives=bool(model_cfg["in_batch_negatives"]),
        item_category=_as_tensor(side["item_category"]),
        item_first_seen=_as_tensor(side["item_first_seen"]),
        recency_buckets=recency_buckets,
        in_batch_logq=bool(model_cfg["in_batch_logq"]),
        cache_beta=float(news_cfg["cache_beta"]),
        cache_expire_steps=int(news_cfg["cache_expire_steps"]),
        cache_max_encode=(
            int(news_cfg["cache_max_encode"]) if news_cfg["cache_max_encode"] else None
        ),
        cache_refresh_steps=(
            int(news_cfg["cache_refresh_steps"]) if news_cfg["cache_refresh_steps"] else None
        ),
        cache_refresh_at=list(news_cfg.get("cache_refresh_at") or []),
    ).to(device)

    use_cache = news_cfg.get("history_cache", "auto")
    if use_cache is True or (use_cache == "auto" and news_cfg["backbone"] == "plm"):
        logger.info("Initialising the history cache (one pass over all news)...")
        model.eval()
        model.history_cache = export_table(model, num_items, device).detach()
        model.train()

    logger.info(f"Loading train impressions from {data_cfg['train_impressions']}")
    train_arrays = load_impressions(
        data_cfg["train_impressions"], data_cfg["max_train_impressions"]
    )
    val_arrays = load_impressions(data_cfg["val_impressions"], data_cfg["max_val_impressions"])
    dataset = ClickSampleDataset(
        train_arrays,
        num_items,
        max_history=int(model_cfg["max_history"]),
        num_negatives=int(model_cfg["num_negatives"]),
        seed=int(cfg["seed"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(train_cfg["num_workers"]),
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=int(train_cfg["num_workers"]) > 0,
    )
    logger.info(f"{len(dataset):,} click samples, {train_arrays.num_impressions:,} impressions")
    if model.in_batch_logq:
        counts = dataset.click_counts()
        prior = (counts + 1.0) / (counts.sum() + num_items)  # in-batch sampling probability
        model.log_item_prior = torch.as_tensor(np.log(prior), dtype=torch.float32, device=device)
    max_history = int(model_cfg["max_history"])

    summary: dict[str, Any] = {"config": cfg, "num_items": num_items, "device": str(device)}
    graph_planned = bool(graph_cfg["enabled"]) and int(train_cfg["epochs_graph"]) > 0
    budget_h = train_cfg.get("time_budget_hours")
    run_deadline = run_started + 3600.0 * float(budget_h) if budget_h else None
    text_deadline = run_deadline
    if run_deadline is not None and graph_planned:
        remaining = run_deadline - time.perf_counter()
        text_deadline = time.perf_counter() + remaining * (1.0 - train_cfg["graph_time_fraction"])
    summary["stage_text"] = _run_stage(
        "text",
        model,
        loader,
        int(train_cfg["epochs_text"]),
        train_cfg,
        device,
        lambda: evaluate_ndcg(model, val_arrays, num_items, max_history, device),
        logger,
        deadline=text_deadline,
    )
    text_table = export_table(model, num_items, device).detach()
    summary["selected_stage"] = "text"
    summary["cache_stats"] = dict(model.cache_stats)
    if graph_planned:
        # Checkpoint stage 1 now: if the session dies during stage 2 this is the result.
        _save_outputs(
            cfg, text_table, model.user_encoder, max_history, num_users, summary, logger, side
        )
    # Snapshot stage-1 result: stage 2 must beat it on Temporal Val to be kept.
    text_user_state = {
        k: v.detach().cpu().clone() for k, v in model.user_encoder.state_dict().items()
    }
    text_val = float(summary["stage_text"].get("best_val_ndcg@10", -1.0))

    if graph_planned:
        item_entities, entity_vectors = entity_inputs(meta, data_cfg["entity_vec_paths"])
        edges, weights = mine_coclick_edges(
            user_click_sequences(train_arrays, num_items),  # train-only interactions
            num_items,
            top_k=int(graph_cfg["coclick_top_k"]),
            window=int(graph_cfg["coclick_window"]),
            min_count=int(graph_cfg["coclick_min_count"]),
        )
        graph = build_graph(num_items, item_entities, len(entity_vectors), edges, weights).to(
            device
        )
        summary["graph"] = {
            "entities": len(entity_vectors),
            "membership_edges": int(graph.edges["news_to_entity"].shape[1]),
            "coclick_edges": int(edges.shape[1]),
            "items_with_entity": int(sum(1 for e in item_entities if e)),
        }
        logger.info(f"Graph: {summary['graph']}")
        model.news_encoder = None  # stage 2 runs on the frozen text table
        model.history_cache = None
        news_encoder.cpu()  # free GPU memory for the full-graph RGAT
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.graph_encoder = NewsEntityGraphEncoder(
            dim,
            len(entity_vectors),
            entity_vectors,
            layers=int(graph_cfg["layers"]),
            heads=int(graph_cfg["heads"]),
            dropout=float(model_cfg["dropout"]),
        ).to(device)
        model.graph = graph
        model.text_table = text_table.float()
        summary["stage_graph"] = _run_stage(
            "graph",
            model,
            loader,
            int(train_cfg["epochs_graph"]),
            train_cfg,
            device,
            lambda: evaluate_ndcg(model, val_arrays, num_items, max_history, device),
            logger,
            deadline=run_deadline,
        )
        graph_val = float(summary["stage_graph"].get("best_val_ndcg@10", -1.0))
        if graph_val > text_val:
            final_table = export_table(model, num_items, device).detach()
            summary["selected_stage"] = "graph"
        else:
            logger.info(
                f"Graph stage val NDCG@10 {graph_val:.5f} <= text stage {text_val:.5f}: "
                "keeping the stage-1 model."
            )
            model.user_encoder.load_state_dict(text_user_state)
            final_table = text_table
    else:
        final_table = text_table

    summary["total_seconds"] = round(time.perf_counter() - run_started, 1)
    return _save_outputs(
        cfg, final_table, model.user_encoder, max_history, num_users, summary, logger, side
    )


def _save_outputs(
    cfg: dict[str, Any],
    table_tensor: torch.Tensor,
    user_encoder: MICASRecUserEncoder,
    max_history: int,
    num_users: int,
    summary: dict[str, Any],
    logger,
    side: dict[str, Any] | None = None,
) -> CoGNewsRecommender:
    table = table_tensor.float().cpu().numpy()
    side = side or {}
    recommender = CoGNewsRecommender(
        news_table=table,
        # The recommender moves its encoder to CPU/eval in place: hand it a copy so the
        # mid-run (stage-1) checkpoint does not pull the live encoder off the GPU.
        user_encoder=copy.deepcopy(user_encoder),
        max_history=max_history,
        num_known_users=num_users,
        training_config=cfg,
        item_category=side.get("item_category"),
        item_first_seen=side.get("item_first_seen"),
        recency_buckets=int(side.get("recency_buckets", 32)),
    )
    recommender.training_summary = summary
    out = cfg["output"]
    for key in ("news_table", "checkpoint", "summary"):
        Path(out[key]).parent.mkdir(parents=True, exist_ok=True)
    np.save(out["news_table"], table)
    recommender.save(out["checkpoint"])
    Path(out["summary"]).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.info(
        f"Saved CoG-News checkpoint ({summary.get('selected_stage')}) to {out['checkpoint']}"
    )
    return recommender


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CoG-News")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    train_cog_news(config)


if __name__ == "__main__":
    main()
