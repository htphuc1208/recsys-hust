"""Explicit GPU-only readiness commands. Importing this module runs no workload."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch

from src.features.neural_content_budgets import resolve_budget
from src.features.semantic_embeddings import FrozenSemanticEncoder, text_fields
from src.models.neural_content.collator import move_batch
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.losses import combined_loss
from src.models.neural_content.utils import (
    digest,
    ordered_history,
    read_json,
    require_device,
    write_json,
)


def required_budget_items(config):
    items = set()
    n_catalog = read_json(Path(config["paths"]["metadata"]) / "manifest.json")["catalog_size"]
    for split in ["train", "validation"]:
        manifest = resolve_budget(config, split)
        for row in ImpressionDataset(manifest["path"]).raw_rows():
            items.update(
                x
                for x in ordered_history(
                    row.get("history_item_idxs", []), config["model"].get("max_history_length", 50)
                )
                if x >= 0
            )
            items.update(x for x in row["candidate_item_idxs"] if x >= 0)
    indices = np.array(sorted(x for x in items if x < n_catalog), dtype=np.int64)
    path = Path(
        config.get("feature_store", {}).get(
            "required_items", Path(config["paths"]["output"]) / "required_items.npy"
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, indices)
    write_json(
        path.with_suffix(".manifest.json"),
        {
            "items": len(indices),
            "sha256_digest": digest(indices.tolist()),
            "split_identities": {
                s: digest(resolve_budget(config, s)) for s in ["train", "validation"]
            },
            "history_limit": config["model"].get("max_history_length", 50),
        },
    )
    print(
        f"Required semantic subset: {len(indices):,} original news indices (all candidates, bounded history)",
        flush=True,
    )
    return indices


def cpu_feature_benchmark(output, iterations=30):
    """Synthetic CPU measurements only; no extrapolation to T4 performance."""
    from src.models.neural_content.collator import ImpressionCollator
    from src.models.neural_content.feature_store import NewsFeatureStore
    from src.models.neural_content.smoke import synthetic_fixture

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    store, _, rows = synthetic_fixture(output / "fixture")
    dataset = list(ImpressionDataset(rows=rows[:8], max_history_length=10))

    def tensor_bytes(value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, dict):
            return sum(tensor_bytes(v) for v in value.values())
        return 0

    result = []
    for name, groups, dtype, dedup in [
        ("all_features", None, "float32", False),
        ("title_only", ["title"], "float32", False),
        ("title_fp16_lookup_dedup", ["title"], "float16", True),
    ]:
        active = NewsFeatureStore(
            store.metadata_dir,
            store.semantic_dir,
            fields=["title", "abstract"] if groups is None else ["title"],
            expected_semantic=store.expected_semantic,
            active_groups=groups,
            semantic_dtype=dtype,
            deduplicate_lookup=dedup,
        )
        collator = ImpressionCollator(active)
        timings = []
        batch = None
        for i in range(iterations + 3):
            started = time.perf_counter()
            batch = collator(dataset)
            if i >= 3:
                timings.append(time.perf_counter() - started)
        result.append(
            {
                "variant": name,
                "batch_size": 8,
                "iterations": iterations,
                "median_collator_ms": float(np.median(timings)) * 1000,
                "median_impressions_per_second": 8 / float(np.median(timings)),
                "tensor_bytes": tensor_bytes(batch),
            }
        )
    report = {
        "device": "cpu",
        "synthetic": True,
        "measurements": result,
        "gpu_performance_verified": False,
        "note": "Lookup-only deduplication reconstructs slots before the model; dropout semantics are unchanged.",
    }
    write_json(output / "cpu_feature_benchmark.json", report)
    return report


def benchmark_encoder(encoder, catalog, settings, device="cpu"):
    """Also accepts a synthetic encoder on CPU for correctness tests."""
    is_cuda = torch.device(device).type == "cuda"

    def sync():
        if is_cuda:
            torch.cuda.synchronize(device)

    rows = []
    has_tokens = hasattr(encoder, "tokenizer")
    for length in settings.get("max_lengths", [64, 128]):
        encoder.max_length = length
        for mode in settings.get("text_modes", ["title_only", "title_abstract_separate"]):
            fields = text_fields(catalog, mode)
            reference = None
            for batch_size in settings.get("batch_sizes", [16, 32, 64]):
                if is_cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                embeddings = {}
                tokens = 0
                has_tokens = hasattr(encoder, "tokenizer")
                sync()
                started = time.perf_counter()
                try:
                    for field, texts in fields.items():
                        output = np.zeros((len(texts), encoder.dimension), np.float32)
                        valid = np.array(
                            [i for i, text in enumerate(texts) if text.strip()], dtype=np.int64
                        )
                        for start in range(0, len(valid), batch_size):
                            indices = valid[start : start + batch_size]
                            batch = [texts[i] for i in indices]
                            output[indices] = encoder.encode(batch)
                            if has_tokens:
                                tokenized = encoder.tokenizer(
                                    batch, padding=False, truncation=True, max_length=length
                                )
                                tokens += sum(map(len, tokenized["input_ids"]))
                            print(
                                f"Semantic benchmark length={length} mode={mode} batch={batch_size} field={field} {min(start + batch_size, len(valid))}/{len(valid)}",
                                flush=True,
                            )
                        embeddings[field] = output
                    sync()
                    elapsed = time.perf_counter() - started
                    finite = all(np.isfinite(value).all() for value in embeddings.values())
                    if not finite:
                        raise FloatingPointError("Nonfinite benchmark embeddings")
                    difference = (
                        max(float(np.max(np.abs(embeddings[k] - reference[k]))) for k in embeddings)
                        if reference is not None
                        else 0.0
                    )
                    if reference is None:
                        reference = {k: v.copy() for k, v in embeddings.items()}
                    rows.append(
                        {
                            "status": "completed",
                            "max_length": length,
                            "text_mode": mode,
                            "batch_size": batch_size,
                            "news": len(catalog),
                            "seconds": elapsed,
                            "news_per_second": len(catalog) / max(elapsed, 1e-9),
                            "tokens_per_second": tokens / elapsed if has_tokens else None,
                            "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20
                            if is_cuda
                            else 0.0,
                            "finite_outputs": finite,
                            "max_abs_difference_from_first_batch": difference,
                            "batch_consistent": difference
                            <= settings.get("consistency_atol", 0.01),
                            "estimated_full_catalog_seconds": settings.get(
                                "catalog_size", len(catalog)
                            )
                            / max(len(catalog) / elapsed, 1e-9),
                        }
                    )
                except torch.cuda.OutOfMemoryError:
                    rows.append(
                        {
                            "status": "oom",
                            "max_length": length,
                            "text_mode": mode,
                            "batch_size": batch_size,
                        }
                    )
                    embeddings.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
    return {
        "synthetic": not has_tokens,
        "device": str(device),
        "measurements": rows,
        "estimates_are_not_full_extraction_measurements": True,
    }


def run_readiness(command, config, config_path, device, seed, output=None, resume=False):
    if not str(device).startswith("cuda"):
        raise ValueError(f"{command} requires an explicit CUDA device; CPU fallback is disabled")
    require_device(device)
    destination = Path(output or Path(config["paths"]["output"]) / (command + ".json"))
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if command == "semantic-benchmark":
        from src.models.neural_content.feature_store import load_catalog

        catalog, _ = load_catalog(config["paths"]["raw"], config["paths"]["processed"])
        settings = dict(config.get("semantic_benchmark", {}), catalog_size=len(catalog))
        chosen = np.random.default_rng(seed).choice(
            len(catalog), min(settings.get("num_news", 1000), len(catalog)), replace=False
        )
        encoder_cfg = config["semantic_encoder"]
        encoder = FrozenSemanticEncoder(
            encoder_cfg["model_id"],
            encoder_cfg["model_revision"],
            device,
            encoder_cfg.get("max_length", 128),
            encoder_cfg.get("normalize_embeddings", True),
        )
        result = benchmark_encoder(encoder, [catalog[i] for i in chosen], settings, device)
        result["model_id"] = encoder_cfg["model_id"]
        result["model_revision"] = encoder_cfg["model_revision"]
    elif command == "real-data-smoke":
        from src.models.neural_content.cli import main

        args = ["--config", str(config_path), "--device", device, "--seed", str(seed)]
        main(["train", *args, *(["--resume"] if resume else [])])
        metrics = main(
            [
                "evaluate",
                *args,
                "--checkpoint",
                str(Path(config["paths"]["output"]) / "last.pt"),
                "--output",
                str(destination.with_name(destination.stem + "_validation.json")),
            ]
        )
        result = {
            "device": device,
            "budget": "real_smoke",
            "requested_train_impressions": 1000,
            "validation_impressions": metrics["counts"]["all_labeled"],
            "optimizer_step_limit": config["experiment_budget"].get("max_optimizer_steps"),
            "metrics": metrics,
            "note": "Readiness smoke only; not a selected full-data MIND result",
        }
    else:
        from src.models.neural_content.cli import build_components

        cfg, store, model, collator = build_components(config, device)
        model.architecture["candidate_history_attention"] = True
        model.matcher.use_history = True
        available = (
            store.required_items if store.required_items is not None else np.arange(store.n_items)
        )
        rng = np.random.default_rng(seed)
        cases = config.get("stress_test", {}).get(
            "cases",
            [
                {"history": 50, "candidates": 119, "batch_size": 4, "chunk": 32},
                {"history": 100, "candidates": 185, "batch_size": 8, "chunk": 16},
                {"history": 150, "candidates": 300, "batch_size": 16, "chunk": 64},
            ],
        )
        measurements = []
        for case in cases:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            model.chunk_size = case["chunk"]
            # Grow only the stress position table, leaving trained checkpoints untouched.
            if model.user.position.num_embeddings < case["history"]:
                model.user.position = torch.nn.Embedding(
                    case["history"], cfg["model"]["hidden_dim"]
                ).to(device)
            rows = [
                {
                    "impression_id": i,
                    "user_idx": i,
                    "history_ids": rng.choice(
                        available, case["history"], replace=len(available) < case["history"]
                    ).tolist(),
                    "candidate_ids": rng.choice(
                        available, case["candidates"], replace=len(available) < case["candidates"]
                    ).tolist(),
                    "labels": [1] + [0] * (case["candidates"] - 1),
                }
                for i in range(case["batch_size"])
            ]
            started = time.perf_counter()
            batch = None
            prediction = None
            try:
                batch = move_batch(collator(rows), device, non_blocking=True)
                model.train()
                model.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    prediction = model(batch)
                loss, _ = combined_loss(prediction, batch)
                # Dynamic scaling is tested by real-data smoke; stress checks unscaled backward.
                loss.backward()
                finite = torch.isfinite(loss).item() and all(
                    torch.isfinite(p.grad).all().item()
                    for p in model.parameters()
                    if p.grad is not None
                )
                model.eval()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    scores = model(batch)["scores"]
                finite = finite and torch.isfinite(scores).all().item()
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                measurements.append(
                    dict(
                        case,
                        status="completed",
                        finite=finite,
                        seconds=elapsed,
                        impressions_per_second=case["batch_size"] / elapsed,
                        peak_vram_mb=torch.cuda.max_memory_allocated(device) / 2**20,
                        full_candidate_evaluation=True,
                    )
                )
            except torch.cuda.OutOfMemoryError:
                measurements.append(dict(case, status="oom"))
            finally:
                del batch, prediction
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
        result = {
            "device": device,
            "synthetic_impressions_using_real_content": True,
            "measurements": measurements,
            "tested_cases": len(cases),
            "cartesian_sweep": False,
        }
    write_json(destination, result)
    return result
