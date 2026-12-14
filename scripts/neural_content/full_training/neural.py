"""Actual T4 verification, full epochs and all-candidate checkpoint evaluation."""

from __future__ import annotations

import gc
import subprocess
import time
from copy import deepcopy
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from scripts.neural_content.full_training.classical import preserve_partial_exports
from scripts.neural_content.full_training.common import (
    ART,
    COUNTS,
    GROUPS,
    MODELS,
    REPORT,
    SPLITS,
    copy_verified,
    locked,
    model_config,
    restore_tree,
    save_config,
    status,
)
from src.models.neural_content.checkpoint import load_checkpoint
from src.models.neural_content.cli import build_components
from src.models.neural_content.collator import move_batch
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.evaluation import evaluate_model
from src.models.neural_content.losses import combined_loss
from src.models.neural_content.trainer import Trainer, clip_gradients
from src.models.neural_content.utils import (
    configure_device_protocol,
    digest,
    file_hash,
    read_json,
    seed_everything,
    write_json,
)


def plain_audit_config():
    cfg = model_config("NCB-Full")
    cfg["lexical"].pop("normalization_cache", None)
    cfg["feature_store"].pop("lexical_cache_paths", None)
    cfg["paths"]["drive_output"] = None
    return cfg


def readiness():
    from src.models.neural_content.cli import preflight

    cfg = plain_audit_config()
    configure_device_protocol(cfg)
    seed_everything(0)
    pre = preflight("cuda")
    assert "T4" in pre["gpu_name"], "This protocol requires the requested actual T4"
    write_json(REPORT / "runtime_environment.json", pre)
    cfg, store, model, collator = build_components(cfg, "cuda")
    source = read_json(SPLITS / "train_manifest.json")["path"]
    raw = list(islice(ImpressionDataset(source).raw_rows(), 256))
    assert len(raw) == 256
    raw[0] = dict(raw[0], history_item_idxs=[])
    rows = list(
        ImpressionDataset(
            rows=raw, training=True, negative_samples=20, max_history_length=50, shuffle_buffer=1
        )
    )
    table = []
    for batch_size in [64, 32, 16, 8]:
        status(
            "gpu_batch_benchmark", progress={"batch_size": batch_size, "effective_batch_size": 64}
        )
        seed_everything(0)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        scaler = torch.amp.GradScaler("cuda")
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-5
        )
        model.train()
        started = time.perf_counter()
        loading_seconds = 0.0
        record = {
            "batch_size": batch_size,
            "gradient_accumulation_steps": 64 // batch_size,
            "effective_batch_size": 64,
        }
        try:
            for start in range(0, 64, batch_size):
                loading_started = time.perf_counter()
                batch = move_batch(collator(rows[start : start + batch_size]), "cuda")
                torch.cuda.synchronize()
                loading_seconds += time.perf_counter() - loading_started
                with torch.autocast("cuda", dtype=torch.float16):
                    output = model(batch)
                with torch.autocast("cuda", enabled=False):
                    loss, _ = combined_loss(output, batch, **cfg["loss"])
                assert torch.isfinite(loss)
                scaler.scale(loss / (64 // batch_size)).backward()
            scaler.unscale_(optimizer)
            finite, norm = clip_gradients(model.parameters(), 1.0, True)
            assert finite
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            record.update(
                status="passed",
                seconds=seconds,
                impressions_per_second=64 / seconds,
                peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_vram_mib=torch.cuda.max_memory_reserved() / 2**20,
                cpu_process_rss_mib=__import__("psutil").Process().memory_info().rss / 2**20,
                gpu_observation=subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip(),
                actual_process_vram=subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,used_gpu_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip(),
                data_loading_and_transfer_seconds=loading_seconds,
                amp_skipped_updates=0 if finite else 1,
                gradient_norm=norm,
            )
        except torch.cuda.OutOfMemoryError:
            record.update(status="oom", peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20)
        table.append(record)
        del optimizer, scaler
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    safe = [
        r
        for r in table
        if r["status"] == "passed" and r["peak_vram_mib"] < pre["total_vram_gb"] * 1024 * 0.70
    ]
    assert safe, "No measured safe Full configuration on this GPU"
    # Conservative cap avoids extrapolating an average training batch to heavy entities/candidates.
    selected = max(
        [r for r in safe if r["batch_size"] <= 16] or safe, key=lambda r: r["batch_size"]
    )
    write_json(
        REPORT / "gpu_batch_benchmark.json",
        {
            "gpu": pre["gpu_name"],
            "real_cached_news": True,
            "quality_pilot": False,
            "cases": table,
            "selected": selected,
            "candidate_chunk_size": cfg["model"]["candidate_chunk_size"],
        },
    )
    model.eval()
    batch = move_batch(move_batch(collator(rows[:16]), "cpu"), "cuda")
    with torch.no_grad():
        model.chunk_size = 1
        one = model(batch)["scores"]
        model.chunk_size = 32
        many = model(batch)["scores"]
    maximum = float((one - many).abs().max())
    assert torch.allclose(one, many, atol=2e-5, rtol=2e-4), maximum
    model.zero_grad(set_to_none=True)
    output = model(batch)
    loss, _ = combined_loss(output, batch, **cfg["loss"])
    loss.backward()
    gradients = [
        {
            "name": n,
            "parameters": p.numel(),
            "requires_grad": p.requires_grad,
            "gradient_norm": float(p.grad.float().norm()) if p.grad is not None else None,
            "finite": bool(torch.isfinite(p.grad).all()) if p.grad is not None else None,
        }
        for n, p in model.named_parameters()
    ]
    missing = [
        r["name"]
        for r in gradients
        if r["requires_grad"]
        and (r["gradient_norm"] is None or not r["finite"] or r["gradient_norm"] <= 0)
    ]
    assert not missing, missing
    write_json(
        REPORT / "gradient_audit.json",
        {
            "device": "actual T4",
            "real_impressions": 16,
            "loss": cfg["loss"],
            "parameters": gradients,
            "missing_active_gradients": missing,
            "chunk_score_max_abs_difference": maximum,
            "interest_shape": list(output["interests"].shape),
            "frozen_inactive_modules": model.frozen_inactive_parameters,
            "entity_vectors_trainable": False,
            "id_embeddings": False,
        },
    )
    assert output["interests"].shape[1] == 4
    with torch.no_grad():
        cpu_model = deepcopy(model).cpu().eval()
        cpu_output = cpu_model(move_batch(batch, "cpu"))["scores"]
        gpu_output = model(batch)["scores"].cpu()
        cpu_gpu_difference = float((cpu_output - gpu_output).abs().max())
        assert torch.allclose(cpu_output, gpu_output, atol=3e-5, rtol=3e-4), cpu_gpu_difference
        del cpu_model
    evaluation_rows = ImpressionDataset(rows=raw[:16])
    evaluation_result = evaluate_model(
        model,
        evaluation_rows,
        collator,
        "cuda",
        batch_size=8,
        precision="fp16",
        scope="GPU readiness only; not a quality experiment",
    )
    write_json(
        REPORT / "gpu_evaluation_benchmark.json",
        {
            "impressions": 16,
            "all_candidates": True,
            "cpu_gpu_fp32_score_max_abs_difference": cpu_gpu_difference,
            **evaluation_result["computational"],
        },
    )
    del model, output, batch
    torch.cuda.empty_cache()
    counts = []
    for name in MODELS:
        count_cfg = model_config(name)
        count_cfg["lexical"].pop("normalization_cache", None)
        count_cfg["feature_store"].pop("lexical_cache_paths", None)
        _, _, candidate, _ = build_components(count_cfg, "cpu")
        counts.append(
            {
                "model": name,
                "total_parameters": sum(p.numel() for p in candidate.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in candidate.parameters() if p.requires_grad
                ),
                "frozen_ranker_parameters": sum(
                    p.numel() for p in candidate.parameters() if not p.requires_grad
                ),
                "PLM_in_ranker": False,
            }
        )
        del candidate
    write_json(REPORT / "trainable_parameter_counts.json", counts)
    # Real Full trajectory: two updates, save, two more; compare with uninterrupted four.
    cfg["training"].update(batch_size=8, gradient_accumulation_steps=1, epochs=2)
    cfg["checkpoint"]["save_every_optimizer_steps"] = 1000
    cfg["logging"]["every_optimizer_steps"] = 1000
    cfg["experiment_budget"]["max_optimizer_steps"] = None
    cfg["paths"]["drive_output"] = None
    base = ART / "readiness" / ("trajectory_" + str(time.time_ns()))
    train = ImpressionDataset(rows=raw[:64], training=True, negative_samples=20, seed=0)

    def construct(output_path):
        seed_everything(37)
        actual, local_store, ranker, gather = build_components(cfg, "cuda")
        trainer = Trainer(
            ranker, actual, output_path, "cuda", 0, digest(raw[:64]), local_store.manifest_hash
        )
        return trainer, gather

    continuous, gather = construct(base / "continuous")
    continuous.fit(train, None, gather, stop_after_optimizer_steps=4)
    expected = {name: p.detach().cpu().clone() for name, p in continuous.model.state_dict().items()}
    del continuous
    torch.cuda.empty_cache()
    split, gather = construct(base / "split")
    split.fit(train, None, gather, stop_after_optimizer_steps=2)
    del split
    torch.cuda.empty_cache()
    resumed, gather = construct(base / "split")
    resumed.fit(train, None, gather, resume=base / "split/last.pt", stop_after_optimizer_steps=2)
    differences = [
        float((value.detach().cpu() - expected[name]).abs().max())
        for name, value in resumed.model.state_dict().items()
    ]
    assert max(differences) == 0.0, max(differences)
    from scripts.neural_content.full_training.common import DRIVE

    checkpoint_started = time.perf_counter()
    checkpoint_hash = copy_verified(
        base / "split/last.pt", DRIVE / "readiness/full_resume_checkpoint.pt"
    )
    checkpoint_seconds = time.perf_counter() - checkpoint_started
    write_json(
        REPORT / "gpu_resume_verification.json",
        {
            "passed": True,
            "model": "NCB-Full",
            "optimizer_steps": 4,
            "checkpoint_at_step": 2,
            "max_abs_state_difference": max(differences),
            "real_rows": True,
            "gpu": pre["gpu_name"],
            "skipped_amp_updates": resumed.skipped,
            "checkpoint_local_write_seconds": resumed.timings.get("checkpoint_write", 0.0),
            "checkpoint_drive_copy_and_verify_seconds": checkpoint_seconds,
            "checkpoint_sha256": checkpoint_hash,
        },
    )
    return {
        "selected_batch_size": selected["batch_size"],
        "full_exact_resume": True,
        "gradient_audit": True,
    }


def train_neural(name, seed, scope="internal", epochs=None):
    cfg = model_config(name, seed, scope, epochs)
    config_path = save_config(cfg)
    output = Path(cfg["paths"]["output"])
    restore_tree(cfg["paths"]["drive_output"], output)
    done = output / "completed.json"
    if done.exists():
        assert read_json(done)["config_sha256"] == file_hash(config_path)
        return read_json(done)
    status(
        f"train/{scope}/{name}/seed_{seed}", model=name, seed=seed, training_output_path=str(output)
    )
    from src.models.neural_content.cli import main

    arguments = [
        "refit" if scope == "official" else "train",
        "--config",
        str(config_path),
        "--device",
        "cuda",
        "--seed",
        str(seed),
    ]
    if (output / "last.pt").exists():
        arguments.append("--resume")
    history = main(arguments)
    expected = COUNTS["official_train" if scope == "official" else "internal_train"]
    assert history and all(row["processed_impressions"] == expected for row in history)
    assert cfg["experiment_budget"]["max_optimizer_steps"] is None
    if scope == "official":
        assert len(history) == epochs
    last = load_checkpoint(output / "last.pt", "cpu")
    finite = all(
        torch.isfinite(tensor).all().item() for tensor in last["model_state_dict"].values()
    )
    assert finite
    metadata = {
        "experiment": cfg["experiment_name"],
        "config_sha256": file_hash(config_path),
        "epoch": last["epoch"],
        "global_step": last["global_step"],
        "weights_finite": finite,
        "resume_protocol": last["resume_protocol"],
        "dataset_manifest_hash": last["dataset_manifest_hash"],
        "feature_store_manifest_hash": last["feature_store_manifest_hash"],
        "checkpoint_components": [
            name
            for name in [
                "optimizer_state_dict",
                "scheduler_state_dict",
                "scaler_state_dict",
                "random_states",
                "sampler_state",
            ]
            if name in last
        ],
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": file_hash(path)}
            for path in output.glob("*.pt")
        },
    }
    del last
    write_json(REPORT / "checkpoint_metadata" / (cfg["experiment_name"] + ".json"), metadata)
    result = {
        "model": name,
        "seed": seed,
        "scope": scope,
        "epochs": len(history),
        "config_sha256": file_hash(config_path),
        "impressions_per_epoch": expected,
        "history": history,
        "final_skipped_amp_updates": history[-1]["skipped_amp_updates"],
        "checkpoint": str(output / ("last.pt" if scope == "official" else "best.pt")),
    }
    write_json(done, result)
    copy_verified(done, Path(cfg["paths"]["drive_output"]) / done.name)
    write_json(REPORT / "histories" / (cfg["experiment_name"] + ".json"), result)
    return result


def evaluate_neural(name, seed, scope="internal"):
    if scope == "official":
        lock = locked()
        epochs = lock["epoch_budgets"][name]
    else:
        epochs = None
    cfg = model_config(name, seed, scope, epochs)
    if scope == "official" and cfg["lexical"]["enabled"]:
        from scripts.neural_content.full_training.common import SCOPE_ROOT

        cfg["feature_store"]["lexical_cache_paths"].append(str(SCOPE_ROOT / "official/cache/dev"))
    restore_tree(cfg["paths"]["drive_output"], Path(cfg["paths"]["output"]))
    configure_device_protocol(cfg)
    cfg, store, model, collator = build_components(cfg, "cuda")
    output = Path(cfg["paths"]["output"])
    split = "dev" if scope == "official" else "validation"
    if scope == "official":
        paths = [output / "last.pt"]
    else:
        history = read_json(output / "training_summary.json")["history"]
        best_monitor = max(history, key=lambda row: row["validation_ndcg_at_10"])["epoch"]
        paths = [
            output / f"epoch_{epoch:03d}.pt"
            for epoch in sorted({best_monitor, history[-1]["epoch"]})
        ]
    assert paths, "No actual completed epoch checkpoints"
    manifest = read_json(Path(cfg["paths"]["splits"]) / (split + "_manifest.json"))
    dataset = ImpressionDataset(
        manifest["path"], seen_item_indices=np.load(cfg["paths"]["evaluation_seen_items"])
    )
    assert len(dataset) == COUNTS[split]
    results = []
    for checkpoint in paths:
        metric_path = (
            REPORT / "metrics" / f"{name}_{scope}_seed_{seed}_{checkpoint.stem}_{split}.json"
        )
        if metric_path.exists():
            result = read_json(metric_path)
        else:
            preserve_partial_exports(metric_path)
            state = load_checkpoint(checkpoint, "cuda")
            assert state["feature_store_manifest_hash"] == store.manifest_hash
            assert digest(state["training_config"]["model"]) == digest(cfg["model"])
            model.load_state_dict(state["model_state_dict"])
            del state
            status(
                f"evaluate/{name}/seed_{seed}/{checkpoint.stem}/{split}",
                model=name,
                seed=seed,
                checkpoint=str(checkpoint),
                training_output_path=None,
            )
            started = time.time()
            result = evaluate_model(
                model,
                dataset,
                collator,
                "cuda",
                cfg["evaluation"]["batch_size"],
                bootstrap=False,
                export_path=metric_path.with_suffix(".predictions.json"),
                export_matching_features=False,
                prediction_format="columnar",
                contribution_path=metric_path.with_suffix(".contributions.npz"),
                n_catalog=store.n_items,
                train_click_counts=np.load(Path(cfg["paths"]["splits"]) / "train_click_counts.npy"),
                item_categories=np.load(Path(cfg["paths"]["metadata"]) / "category.npy"),
                scope=f"full {split}; {len(dataset)} impressions, all candidates",
                precision="fp16",
                progress_every=10000,
            )
            result.update(
                model=name,
                seed=seed,
                fit_scope=scope,
                checkpoint=str(checkpoint),
                checkpoint_sha256=file_hash(checkpoint),
                evaluation_seconds=time.time() - started,
            )
            assert result["counts"]["all_labeled"] == COUNTS[split]
            write_json(metric_path, result)
        assert result["counts"]["all_labeled"] == COUNTS[split]
        results.append(
            {
                "path": str(metric_path),
                "checkpoint": str(checkpoint),
                "ndcg_at_10": result["project_metrics"]["NDCG@10"],
                "epoch": int(checkpoint.stem.split("_")[-1]) if scope == "internal" else epochs,
            }
        )
        # Full prediction arrays remain separately on Drive; reports zip contains manifests and contributions.
        from scripts.neural_content.full_training.package import persist_predictions

        persist_predictions()
        if scope == "internal":
            # Avoid retaining enormous per-epoch predictions on local disk once checksummed on Drive.
            for file in metric_path.parent.glob(metric_path.stem + ".predictions.*.gz"):
                file.unlink()
    best = max(results, key=lambda row: row["ndcg_at_10"])
    selection = {
        "model": name,
        "seed": seed,
        "scope": scope,
        "contenders": results,
        "selected": best,
        "selection_protocol": "pre-specified best fixed-monitoring checkpoint and last completed epoch evaluated on full internal validation; no OfficialDev selection"
        if scope == "internal"
        else "locked fixed epochs; no selection on Dev",
    }
    write_json(REPORT / "selections" / f"{name}_{scope}_seed_{seed}.json", selection)
    return selection


def full_diagnostics():
    selected = read_json(REPORT / "selections/NCB-Full_internal_seed_0.json")["selected"]
    cfg = model_config("NCB-Full")
    restore_tree(cfg["paths"]["drive_output"], Path(cfg["paths"]["output"]))
    configure_device_protocol(cfg)
    cfg, store, model, collator = build_components(cfg, "cuda")
    state = load_checkpoint(selected["checkpoint"], "cuda")
    model.load_state_dict(state["model_state_dict"])
    del state
    raw = list(
        islice(
            ImpressionDataset(read_json(SPLITS / "validation_manifest.json")["path"]).raw_rows(), 64
        )
    )
    rows = list(ImpressionDataset(rows=raw, training=True, negative_samples=20, shuffle_buffer=1))
    batches, norms, interest_cosines, weights, sensitivity = (
        [],
        [],
        [],
        [],
        {name: [] for name in [*GROUPS, "lexical"]},
    )
    gradient_sums = {}
    model.eval()
    for start in range(0, len(rows), 8):
        batch = move_batch(move_batch(collator(rows[start : start + 8]), "cpu"), "cuda")
        model.zero_grad(set_to_none=True)
        output = model(batch)
        loss, components = combined_loss(output, batch, **cfg["loss"])
        loss.backward()
        batches.append(
            {"loss": float(loss), **{key: float(value) for key, value in components.items()}}
        )
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.grad is not None:
                gradient_sums[name] = gradient_sums.get(name, 0.0) + float(
                    parameter.grad.float().norm()
                )
        with torch.no_grad():
            interest = torch.nn.functional.normalize(output["interests"].float(), dim=-1)
            gram = interest @ interest.transpose(-1, -2)
            mask = ~torch.eye(4, device="cuda", dtype=torch.bool)
            interest_cosines.append(float(gram[:, mask].abs().mean()))
            embeddings, _ = model.news(batch["candidates"])
            norms.append(
                {
                    "mean_norm": float(embeddings.float().norm(dim=-1).mean()),
                    "embedding_dimension_std": float(
                        embeddings.float().std(dim=0, unbiased=False).mean()
                    ),
                }
            )
            weights.append(output["fusion_weights"].float().mean((0, 1)).cpu().tolist())
            original = output["scores"].detach()
            for group in sensitivity:
                ablated = deepcopy(batch)
                if group == "lexical":
                    ablated["lexical"].zero_()
                else:
                    for side in ["history", "candidates"]:
                        if group in ["title", "abstract"]:
                            ablated[side][group + "_mask"].zero_()
                        elif group in ["category", "subcategory"]:
                            ablated[side][group].fill_(1)
                        else:
                            ablated[side][group]["mask"].zero_()
                            ablated[side][group]["vector_mask"].zero_()
                changed = model(ablated)["scores"]
                sensitivity[group].append(
                    float((original - changed).abs()[batch["candidate_mask"]].mean())
                )
    result = {
        "checkpoint": selected,
        "diagnostic_impressions": len(rows),
        "scope": "Internal Validation diagnostic only, no optimizer update",
        "loss_component_means": {
            key: float(np.mean([row[key] for row in batches])) for key in batches[0]
        },
        "fusion_group_order": GROUPS,
        "fusion_mean_weights": np.mean(weights, axis=0).tolist(),
        "mean_abs_interest_cosine": float(np.mean(interest_cosines)),
        "embedding_summaries": norms,
        "branch_score_sensitivity_mean_abs": {
            name: float(np.mean(values)) for name, values in sensitivity.items()
        },
        "gradient_norm_sums": gradient_sums,
        "conclusion": "Các số đo là chẩn đoán trực tiếp của checkpoint đã train: kiểm gradient, mức dùng fusion, interest similarity và branch sensitivity. Cấu hình đơn giản hơn được phép thắng theo full validation; không suy diễn causal benefit từ số module.",
    }
    competitors = {
        name: read_json(REPORT / f"selections/{name}_internal_seed_0.json")["selected"][
            "ndcg_at_10"
        ]
        for name in MODELS
    }
    fusion_mean = np.mean(weights, axis=0)
    history = read_json(Path(cfg["paths"]["output"]) / "training_summary.json")["history"]
    findings = []
    if selected["ndcg_at_10"] < max(competitors.values()):
        findings.append(
            "Full thua ít nhất một cấu hình đơn giản trên full Internal Validation; không ưu tiên Full chỉ vì kiến trúc phức tạp."
        )
    if float(np.mean(interest_cosines)) > 0.95:
        findings.append(
            "Interest cosine vượt 0,95: có dấu hiệu interest collapse; xem diversity loss và gradient."
        )
    if float(fusion_mean.max()) > 0.8:
        findings.append(
            "Một nhóm chiếm hơn 80% fusion weight trung bình trong diagnostic sample; có dấu hiệu fusion dominance."
        )
    if (
        len(history) > 1
        and history[-1]["train_loss"] < history[0]["train_loss"]
        and history[-1]["validation_ndcg_at_10"]
        < max(row["validation_ndcg_at_10"] for row in history)
    ):
        findings.append(
            "Train loss giảm nhưng monitoring validation cuối thấp hơn đỉnh: dấu hiệu overfitting trên monitoring subset, không dùng Dev để xử lý."
        )
    inactive = [name for name, values in sensitivity.items() if np.mean(values) < 1e-7]
    if inactive:
        findings.append(
            "Các nhánh gần như không đổi score trong sample khi ablate: " + ", ".join(inactive)
        )
    result["full_validation_seed_0_competitors"] = competitors
    result["diagnostic_thresholds_not_tuning"] = {
        "interest_cosine": 0.95,
        "fusion_weight": 0.8,
        "branch_score_sensitivity": 1e-7,
    }
    result["conclusion"] = (
        " ".join(findings)
        or "Không thấy cảnh báo theo các ngưỡng diagnostic đã ghi trong sample này; điều này không chứng minh Full tốt hơn. Chọn model bằng full validation và nhiều seeds."
    )
    write_json(REPORT / "full_model_diagnostics.json", result)
    return result
