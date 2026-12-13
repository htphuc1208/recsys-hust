"""Probe peak CUDA VRAM and throughput (clicks/s) on real MIND Sub-Train batches.

Loads the real PLM-MINER model and precomputed frozen lower-layer cache once, then benchmarks
microbatch/checkpointing combinations at a fixed effective batch size (default 128) so you can
pick the fastest OOM-safe setting before launching a multi-hour GPU run.

Usage:
    python scripts/gpu/benchmark_gpu_batch.py --config configs/experiment/exp06_mind_plm_miner.yaml
    python scripts/gpu/benchmark_gpu_batch.py --config configs/experiment/exp06_mind_plm_miner.yaml \
        --candidates 32:ckpt,64:ckpt,128:ckpt,64:nockpt,128:nockpt \
        --json-out logs/gpu_run/gpu_batch_probe.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.seed import set_seed  # noqa: E402
from src.models.plm_miner.data import ClickSampleDataset, load_impressions  # noqa: E402
from src.models.plm_miner.inputs import (  # noqa: E402
    build_dense_features,
    build_plm_tokens,
    category_ids,
    load_entity_embeddings,
    load_news_metadata,
    num_items_from_mapping,
)
from src.models.plm_miner.model import PLMMINERModel  # noqa: E402
from src.models.plm_miner.news_encoder import (  # noqa: E402
    FeatureNewsEncoder,
    PLMNewsEncoder,
    amp_dtype,
)
from src.models.plm_miner.train import _build_optimizer, merge_config  # noqa: E402
from src.models.plm_miner.user_encoder import (  # noqa: E402
    MeanPoolUserEncoder,
    MINERUserEncoder,
    NRMSUserEncoder,
)

SUBTRAIN_TOTAL_CLICKS = 2_712_612


@dataclass(frozen=True)
class BatchCandidate:
    batch_size: int
    grad_accum: int
    gradient_checkpointing: bool

    @property
    def label(self) -> str:
        mode = "ckpt" if self.gradient_checkpointing else "nockpt"
        return f"bs={self.batch_size},accum={self.grad_accum},{mode}"


@dataclass
class ProbeResult:
    batch_size: int
    grad_accum: int
    effective_batch_size: int
    gradient_checkpointing: bool
    status: str
    measured_opt_steps: int = 0
    measured_clicks: int = 0
    unique_items_p50: float | None = None
    unique_items_max: int | None = None
    clicks_per_sec: float | None = None
    opt_steps_per_sec: float | None = None
    est_subtrain_epoch_hours: float | None = None
    peak_allocated_gb: float | None = None
    peak_reserved_gb: float | None = None
    headroom_gb: float | None = None
    error: str | None = None


def parse_candidates(spec: str, effective_batch: int = 128) -> list[BatchCandidate]:
    """Parse ``'32:ckpt,64:ckpt,128:nockpt'`` into validated ``BatchCandidate`` objects."""
    if effective_batch <= 0:
        raise ValueError(f"effective_batch must be positive, got {effective_batch}")
    candidates: list[BatchCandidate] = []
    seen: set[tuple[int, bool]] = set()
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != 2:
            raise ValueError(f"Expected '<batch_size>:<ckpt|nockpt>', got {token!r}")
        bs = int(parts[0].strip())
        mode = parts[1].strip().lower()
        if bs <= 0 or effective_batch % bs != 0:
            raise ValueError(
                f"batch_size={bs} must be positive and evenly divide effective_batch={effective_batch}"
            )
        if mode in ("ckpt", "on", "true", "1"):
            ckpt = True
        elif mode in ("nockpt", "off", "false", "0"):
            ckpt = False
        else:
            raise ValueError(f"Unsupported checkpointing flag in {token!r}; use 'ckpt' or 'nockpt'")
        key = (bs, ckpt)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            BatchCandidate(batch_size=bs, grad_accum=effective_batch // bs, gradient_checkpointing=ckpt)
        )
    if not candidates:
        raise ValueError("No batch candidates specified")
    return candidates


def select_recommended_candidate(
    results: list[ProbeResult], min_headroom_gb: float = 4.0
) -> ProbeResult | None:
    """Choose the fastest OOM-free candidate with at least ``min_headroom_gb`` VRAM headroom."""
    ok = [r for r in results if r.status == "ok" and (r.clicks_per_sec or 0.0) > 0.0]
    if not ok:
        return None
    safe = [r for r in ok if r.headroom_gb is None or r.headroom_gb >= min_headroom_gb]
    pool = safe if safe else ok
    return max(pool, key=lambda r: float(r.clicks_per_sec or 0.0))


def format_results_table(results: list[ProbeResult]) -> str:
    """Format benchmark results into an aligned plain-text summary table."""
    header = (
        f"{'bs':>4} {'accum':>5} {'ckpt':>6} {'status':>6} {'uniq_p50':>8} {'uniq_max':>8} "
        f"{'clicks/s':>9} {'h/epoch':>7} {'peak_GB':>8} {'res_GB':>7} {'free_GB':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        ckpt = "on" if r.gradient_checkpointing else "off"
        uniq_p50 = f"{r.unique_items_p50:.0f}" if r.unique_items_p50 is not None else "-"
        uniq_max = f"{r.unique_items_max}" if r.unique_items_max is not None else "-"
        cps = f"{r.clicks_per_sec:.1f}" if r.clicks_per_sec is not None else "-"
        h_ep = f"{r.est_subtrain_epoch_hours:.2f}" if r.est_subtrain_epoch_hours is not None else "-"
        peak = f"{r.peak_allocated_gb:.2f}" if r.peak_allocated_gb is not None else "-"
        res = f"{r.peak_reserved_gb:.2f}" if r.peak_reserved_gb is not None else "-"
        free = f"{r.headroom_gb:.2f}" if r.headroom_gb is not None else "-"
        lines.append(
            f"{r.batch_size:>4} {r.grad_accum:>5} {ckpt:>6} {r.status:>6} {uniq_p50:>8} {uniq_max:>8} "
            f"{cps:>9} {h_ep:>7} {peak:>8} {res:>7} {free:>7}"
        )
    return "\n".join(lines)


def _set_gradient_checkpointing(news_encoder: torch.nn.Module, enabled: bool) -> None:
    if not isinstance(news_encoder, PLMNewsEncoder):
        return
    news_encoder._gradient_checkpointing = bool(enabled)
    if enabled:
        if hasattr(news_encoder.backbone, "gradient_checkpointing_enable"):
            news_encoder._enable_checkpointing()
    elif hasattr(news_encoder.backbone, "gradient_checkpointing_disable"):
        news_encoder.backbone.gradient_checkpointing_disable()


def _build_model_and_dataset(
    cfg: dict[str, Any],
    device: torch.device,
    max_train_impressions: int,
) -> tuple[PLMMINERModel, ClickSampleDataset, dict[str, Any] | None]:
    data_cfg, news_cfg, model_cfg = cfg["data"], cfg["news_encoder"], cfg["model"]
    cache = Path(data_cfg["cache_dir"])
    num_items, _ = num_items_from_mapping(data_cfg["items_mapping"])
    meta = load_news_metadata(data_cfg["news_paths"], num_items)
    category, _ = category_ids(meta["category"])
    subcategory, _ = category_ids(meta["subcategory"])
    num_categories = int(category.max()) + 1 if category.size and category.max() >= 0 else 0
    num_subcategories = int(subcategory.max()) + 1 if subcategory.size and subcategory.max() >= 0 else 0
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
            gradient_checkpointing=True,
            dropout=float(news_cfg.get("dropout", model_cfg["dropout"])),
            meta_fusion=meta_fusion,
            category_ids=item_category_1idx if meta_fusion else None,
            subcategory_ids=item_subcat_1idx if meta_fusion else None,
            entity_embeddings=entity_emb,
            text_format=text_format,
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
    else:
        user_encoder = MeanPoolUserEncoder(
            dim=dim,
            content_prior=bool(model_cfg.get("content_prior", True)),
            dropout=float(model_cfg["dropout"]),
        )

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
    if isinstance(news_encoder, PLMNewsEncoder) and bool(news_cfg.get("cache_frozen_layers", True)):
        frozen_cache_info = news_encoder.prepare_frozen_cache(
            storage=str(news_cfg.get("frozen_cache_device", "auto"))
        )

    train_arrays = load_impressions(data_cfg["train_impressions"], max_train_impressions)
    dataset = ClickSampleDataset(
        train_arrays,
        num_items,
        max_history=max_history,
        num_negatives=int(model_cfg["num_negatives"]),
        seed=int(cfg["seed"]),
    )
    return model, dataset, frozen_cache_info


def _probe_one(
    model: PLMMINERModel,
    dataset: ClickSampleDataset,
    cfg: dict[str, Any],
    candidate: BatchCandidate,
    device: torch.device,
    *,
    warmup_opt_steps: int,
    measure_opt_steps: int,
    num_workers: int,
    total_vram_gb: float | None,
) -> ProbeResult:
    effective_batch = candidate.batch_size * candidate.grad_accum
    _set_gradient_checkpointing(model.news_encoder, candidate.gradient_checkpointing)
    model.train()

    use_amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    dtype = amp_dtype(device)
    total_opt = max(1, warmup_opt_steps + measure_opt_steps)
    optimizer, scheduler = _build_optimizer(model, cfg["train"], total_opt)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    loader = DataLoader(
        dataset,
        batch_size=candidate.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= candidate.batch_size,
    )
    data_iter = iter(loader)

    def _next_batch() -> dict[str, torch.Tensor]:
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            return next(data_iter)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    unique_counts: list[int] = []
    measured_clicks = 0
    t_start: float | None = None
    try:
        for opt_idx in range(warmup_opt_steps + measure_opt_steps):
            if opt_idx == warmup_opt_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                t_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            for _ in range(candidate.grad_accum):
                batch = _next_batch()
                joined = torch.cat(
                    [batch["history"].clamp_min(0), batch["candidates"].clamp_min(0)], dim=1
                )
                if opt_idx >= warmup_opt_steps:
                    unique_counts.append(int(torch.unique(joined).numel()))
                    measured_clicks += int(batch["candidates"].shape[0])
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                    loss, _ = model(batch)
                scaler.scale(loss / candidate.grad_accum).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = max(1e-9, time.perf_counter() - (t_start or time.perf_counter()))
        clicks_per_sec = measured_clicks / elapsed
        opt_per_sec = measure_opt_steps / elapsed
        est_epoch_h = SUBTRAIN_TOTAL_CLICKS / clicks_per_sec / 3600.0
        peak_alloc = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
            if device.type == "cuda"
            else None
        )
        peak_res = (
            round(torch.cuda.max_memory_reserved(device) / (1024**3), 3)
            if device.type == "cuda"
            else None
        )
        headroom = (
            round(total_vram_gb - peak_res, 3)
            if (total_vram_gb is not None and peak_res is not None)
            else None
        )
        return ProbeResult(
            batch_size=candidate.batch_size,
            grad_accum=candidate.grad_accum,
            effective_batch_size=effective_batch,
            gradient_checkpointing=candidate.gradient_checkpointing,
            status="ok",
            measured_opt_steps=measure_opt_steps,
            measured_clicks=measured_clicks,
            unique_items_p50=round(float(np.median(unique_counts)), 1) if unique_counts else None,
            unique_items_max=max(unique_counts) if unique_counts else None,
            clicks_per_sec=round(clicks_per_sec, 1),
            opt_steps_per_sec=round(opt_per_sec, 3),
            est_subtrain_epoch_hours=round(est_epoch_h, 2),
            peak_allocated_gb=peak_alloc,
            peak_reserved_gb=peak_res,
            headroom_gb=headroom,
        )
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        return ProbeResult(
            batch_size=candidate.batch_size,
            grad_accum=candidate.grad_accum,
            effective_batch_size=effective_batch,
            gradient_checkpointing=candidate.gradient_checkpointing,
            status="OOM",
            error=str(exc).splitlines()[0][:200],
        )
    finally:
        optimizer.zero_grad(set_to_none=True)
        del optimizer, scheduler, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark real MIND batch peak VRAM and throughput for PLM-MINER"
    )
    parser.add_argument(
        "--config",
        default="configs/experiment/exp06_mind_plm_miner.yaml",
        help="Path to experiment YAML config",
    )
    parser.add_argument(
        "--candidates",
        default="32:ckpt,64:ckpt,128:ckpt,64:nockpt,128:nockpt",
        help="Comma-separated '<batch_size>:<ckpt|nockpt>' candidates",
    )
    parser.add_argument(
        "--effective-batch",
        type=int,
        default=128,
        help="Target effective batch size (grad_accum = effective_batch // batch_size)",
    )
    parser.add_argument(
        "--warmup-opt-steps",
        type=int,
        default=1,
        help="Warmup optimizer steps per candidate before timing",
    )
    parser.add_argument(
        "--measure-opt-steps",
        type=int,
        default=4,
        help="Measured optimizer steps per candidate (same click count across all candidates)",
    )
    parser.add_argument(
        "--max-train-impressions",
        type=int,
        default=50000,
        help="Sub-Train impressions loaded to draw real click batches",
    )
    parser.add_argument(
        "--min-headroom-gb",
        type=float,
        default=4.0,
        help="Minimum free VRAM headroom (GB) required for recommendation",
    )
    parser.add_argument(
        "--frozen-cache-device",
        choices=("auto", "gpu", "cuda", "cpu"),
        default=None,
        help="Optional override for news_encoder.frozen_cache_device",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running on CPU (for sanity checks without CUDA)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save probe results as JSON",
    )
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as file:
        cfg = merge_config(yaml.safe_load(file))
    if args.frozen_cache_device is not None:
        cfg["news_encoder"]["frozen_cache_device"] = args.frozen_cache_device

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(device)
        total_vram_gb: float | None = round(
            torch.cuda.get_device_properties(device).total_memory / (1024**3), 2
        )
    elif args.allow_cpu:
        device = torch.device("cpu")
        gpu_name = "CPU"
        total_vram_gb = None
    else:
        raise SystemExit("ERROR: CUDA GPU not detected (pass --allow-cpu for non-GPU testing).")

    candidates = parse_candidates(args.candidates, effective_batch=args.effective_batch)
    set_seed(int(cfg["seed"]))
    model, dataset, frozen_cache_info = _build_model_and_dataset(
        cfg, device, max_train_impressions=args.max_train_impressions
    )

    print("============================================================")
    print(f" PLM-MINER Real-Batch GPU Probe — {cfg['experiment_name']}")
    print(f" Device: {gpu_name}" + (f" ({total_vram_gb:.2f} GB VRAM)" if total_vram_gb else ""))
    print(f" Frozen cache: {frozen_cache_info}")
    print(
        f" Effective batch: {args.effective_batch} | "
        f"Warmup: {args.warmup_opt_steps} opt steps | Measure: {args.measure_opt_steps} opt steps"
    )
    print("============================================================")

    num_workers = int(cfg["train"].get("num_workers", 2)) if device.type == "cuda" else 0
    results: list[ProbeResult] = []
    for cand in candidates:
        print(f"Probing {cand.label} ...", flush=True)
        res = _probe_one(
            model,
            dataset,
            cfg,
            cand,
            device,
            warmup_opt_steps=args.warmup_opt_steps,
            measure_opt_steps=args.measure_opt_steps,
            num_workers=num_workers,
            total_vram_gb=total_vram_gb,
        )
        results.append(res)

    print()
    print(format_results_table(results))
    best = select_recommended_candidate(results, min_headroom_gb=args.min_headroom_gb)
    if best is not None:
        ckpt_int = 1 if best.gradient_checkpointing else 0
        print()
        print(
            f"Recommended (>= {args.min_headroom_gb:.1f} GB headroom): "
            f"BATCH_SIZE={best.batch_size} GRAD_ACCUM={best.grad_accum} "
            f"GRADIENT_CHECKPOINTING={ckpt_int} "
            f"({best.clicks_per_sec:.1f} clicks/s, ~{best.est_subtrain_epoch_hours:.2f} h/epoch)"
        )
        print(
            f"Launch command:\n"
            f"  BATCH_SIZE={best.batch_size} GRAD_ACCUM={best.grad_accum} "
            f"GRADIENT_CHECKPOINTING={ckpt_int} bash scripts/gpu/run_cloud_gpu.sh"
        )
    else:
        print("\nWARNING: All probed candidates failed or ran OOM; try --frozen-cache-device cpu.")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": str(args.config),
            "device": gpu_name,
            "total_vram_gb": total_vram_gb,
            "frozen_cache": frozen_cache_info,
            "effective_batch": args.effective_batch,
            "results": [asdict(r) for r in results],
            "recommended": asdict(best) if best is not None else None,
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved probe report -> {args.json_out}")


if __name__ == "__main__":
    main()
