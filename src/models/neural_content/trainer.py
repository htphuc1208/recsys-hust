from __future__ import annotations

import csv
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from src.models.neural_content.checkpoint import (
    atomic_save,
    capture_random,
    compatibility_hash,
    load_checkpoint,
    restore_random,
    sync_artifacts,
)
from src.models.neural_content.collator import move_batch
from src.models.neural_content.dataset import DynamicBatchSampler
from src.models.neural_content.evaluation import evaluate_model
from src.models.neural_content.losses import combined_loss
from src.models.neural_content.utils import require_device, seed_everything, write_json


def write_history(path, rows):
    if not rows:
        return
    temp = path.with_name(path.name + ".tmp")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def clip_gradients(parameters, max_norm, amp):
    """Let GradScaler skip nonfinite gradients; avoid norm overflow on finite ones."""
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        return True, 0.0
    norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in gradients])
    )
    if not torch.isfinite(norm):
        finite = torch.stack([torch.isfinite(g).all() for g in gradients]).all().item()
        if not finite:
            if not amp:
                raise FloatingPointError("Nonfinite FP32 gradients")
            return False, float("inf")
        norm = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(g.detach().double()) for g in gradients])
        )
    factor = (float(max_norm) / (norm + 1e-12)).clamp(max=1.0)
    for grad in gradients:
        grad.mul_(factor.to(grad.dtype))
    return True, float(norm)


class Trainer:
    """Exact serial-iterator resume at optimizer boundaries; prefetch is disabled."""

    def __init__(
        self,
        model,
        config,
        output,
        device="cpu",
        seed=0,
        dataset_manifest_hash="",
        feature_store_manifest_hash="",
    ):
        self.device = require_device(device)
        self.config = dict(config, seed=seed)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.model = model.to(self.device)
        seed_everything(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        training = config["training"]
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=training.get("learning_rate", 3e-4),
            weight_decay=training.get("weight_decay", 1e-5),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, training.get("scheduler_t_max", training.get("epochs", 10))),
        )
        self.amp = (
            self.device.type == "cuda"
            and config.get("device", {}).get("precision", "fp16") == "fp16"
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.protocol = {
            "version": "optimizer-boundary-v2",
            "device_type": self.device.type,
            "amp": self.amp,
            "precision": "fp16" if self.amp else "fp32",
            "torch_version": torch.__version__,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        }
        if self.device.type == "cuda":
            self.protocol["accelerator"] = {
                "name": torch.cuda.get_device_name(self.device),
                "capability": list(torch.cuda.get_device_capability(self.device)),
                "cuda_runtime": torch.version.cuda,
            }
            self.protocol["cuda_math"] = {
                "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
            }
        else:
            self.protocol["cpu_threads"] = torch.get_num_threads()
        self.epoch, self.step, self.best, self.bad_epochs = 0, 0, None, 0
        self.attempts, self.skipped, self.processed_impressions = 0, 0, 0
        self.dataset_hash, self.feature_hash = dataset_manifest_hash, feature_store_manifest_hash
        self.history = []
        self.progress = []
        self.running = None
        self.batch_state = None
        self.timings = {}
        self.log_every = config.get("logging", {}).get("every_optimizer_steps", 100)
        self.save_every = config.get("checkpoint", {}).get("save_every_optimizer_steps", 1000)
        self.keep_steps = config.get("checkpoint", {}).get("keep_last_step_checkpoints", 3)
        self.synchronize = config.get("benchmark", {}).get("synchronize_cuda", False)
        if self.log_every < 1 or self.save_every < 1 or self.keep_steps < 1:
            raise ValueError("Invalid logging/checkpoint intervals")
        if config.get("feature_store", {}).get("prefetch_batches", 0):
            raise ValueError("Asynchronous prefetch is disabled for exact iterator resume")

    @contextmanager
    def phase(self, name):
        if self.device.type == "cuda" and self.synchronize:
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        yield
        if self.device.type == "cuda" and self.synchronize:
            torch.cuda.synchronize(self.device)
        self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - started

    def resume(self, path):
        state = load_checkpoint(path, self.device)
        if state.get("resume_protocol") != self.protocol:
            raise ValueError("Resume precision/device/protocol incompatible")
        if state["config_hash"] != compatibility_hash(self.config):
            raise ValueError("Resume config incompatible")
        if (
            state["dataset_manifest_hash"] != self.dataset_hash
            or state["feature_store_manifest_hash"] != self.feature_hash
        ):
            raise ValueError("Resume dataset/feature manifest mismatch")
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.scaler.load_state_dict(state["scaler_state_dict"])
        self.epoch, self.step = state["epoch"], state["global_step"]
        self.best, self.bad_epochs = (
            state["best_validation_metric"],
            state["early_stopping_state"]["bad_epochs"],
        )
        self.attempts, self.skipped, self.processed_impressions = (
            state["optimizer_attempts"],
            state["skipped_amp_updates"],
            state["processed_impressions"],
        )
        self.history, self.progress = state["history"], state.get("progress_history", [])
        self.running, self.batch_state = state["running_statistics"], state["sampler_state"]
        self.timings = state.get("benchmark_timings", {})
        restore_random(state["random_states"], self.device)
        return state

    def checkpoint(self, name, dataset, iterator=None):
        sampler_state = iterator.state_dict() if iterator else None
        state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "epoch": self.epoch,
            "global_step": self.step,
            "best_validation_metric": self.best,
            "early_stopping_state": {"bad_epochs": self.bad_epochs},
            "random_states": capture_random(self.device),
            "sampling_state": {
                "seed": dataset.seed,
                "next_epoch": self.epoch,
                "boundary": "optimizer" if iterator else "epoch",
            },
            "sampler_state": sampler_state,
            "running_statistics": self.running,
            "processed_impressions": self.processed_impressions,
            "optimizer_attempts": self.attempts,
            "skipped_amp_updates": self.skipped,
            "resume_protocol": self.protocol,
            "training_config": self.config,
            "config_hash": compatibility_hash(self.config),
            "dataset_manifest_hash": self.dataset_hash,
            "feature_store_manifest_hash": self.feature_hash,
            "history": self.history,
            "progress_history": self.progress,
            "benchmark_timings": self.timings,
        }
        atomic_save(self.output / name, state)

    def retain_and_sync(self):
        files = sorted(self.output.glob("step_*.pt"))
        for path in files[: -self.keep_steps]:
            path.unlink()
        drive = self.config.get("paths", {}).get("drive_output")
        if drive and self.config.get("checkpoint", {}).get("sync_to_drive", True):
            with self.phase("checkpoint_sync"):
                sync_artifacts(
                    self.output,
                    drive,
                    retain_step_checkpoints=self.keep_steps,
                    cache_verified_files=self.config.get("checkpoint", {}).get(
                        "cache_verified_files", False
                    ),
                )

    def save_benchmark(self):
        keys = [
            "dataset_reading",
            "feature_gathering",
            "cpu_to_device",
            "forward",
            "backward",
            "optimizer_step",
            "validation",
            "checkpoint_sync",
        ]
        write_json(
            self.output / "benchmark_timings.json",
            {
                "seconds": {k: self.timings.get(k, 0.0) for k in keys},
                "cuda_synchronized": self.synchronize,
                "timing_protocol": "synchronized wall time"
                if self.synchronize
                else "CPU wall time; CUDA launches asynchronous",
                "device": str(self.device),
            },
        )

    def log_progress(self, total, started):
        r = self.running
        elapsed = max(time.perf_counter() - started, 1e-9)
        record = {
            "epoch": self.epoch + 1,
            "global_step": self.step,
            "optimizer_attempts": self.attempts,
            "processed_impressions": r["samples"],
            "processed_impressions_all_epochs": self.processed_impressions,
            "total_impressions": total,
            "progress_percent": 100 * r["samples"] / max(total, 1),
            "running_loss": r["loss_sum"] / max(r["batches"], 1),
            "loss_components": {
                key: value / max(r["batches"], 1) for key, value in r["parts"].items()
            },
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "impressions_per_second": (r["samples"] - r.get("session_start_samples", 0)) / elapsed,
            "gpu_memory_allocated": torch.cuda.memory_allocated(self.device) / 2**20
            if self.device.type == "cuda"
            else 0.0,
            "gpu_memory_reserved": torch.cuda.memory_reserved(self.device) / 2**20
            if self.device.type == "cuda"
            else 0.0,
            "peak_gpu_memory": torch.cuda.max_memory_allocated(self.device) / 2**20
            if self.device.type == "cuda"
            else 0.0,
            "skipped_amp_updates": self.skipped,
            "budget": self.config.get("experiment_budget", {}).get("mode", "full"),
        }
        self.progress.append(record)
        write_history(self.output / "step_progress.csv", self.progress)
        write_json(self.output / "training_state.json", dict(record, resume_boundary="optimizer"))
        print(
            f"epoch={record['epoch']} step={self.step} impressions={r['samples']:,}/{total:,} ({record['progress_percent']:.1f}%) loss={record['running_loss']:.5f} skipped_amp={self.skipped}",
            flush=True,
        )

    def fit(
        self,
        train,
        validation,
        collator,
        resume=None,
        stop_after_epochs=None,
        stop_after_optimizer_steps=None,
    ):
        cfg = self.config["training"]
        if resume:
            state = self.resume(resume)
            if state["sampling_state"]["seed"] != train.seed:
                raise ValueError("Resume sampling seed mismatch")
        elif (self.output / "last.pt").exists():
            raise FileExistsError(
                "Training checkpoint exists; use --resume or a fresh experiment output"
            )
        start_epoch = self.epoch
        start_step = self.step
        accum = cfg.get("gradient_accumulation_steps", 4)
        if accum < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        maximum = self.config.get("experiment_budget", {}).get("max_optimizer_steps")
        while self.epoch < cfg.get("epochs", 10):
            if maximum is not None and self.step >= maximum:
                break
            if validation is not None and self.bad_epochs >= cfg.get("early_stopping_patience", 3):
                break
            train.set_epoch(self.epoch)
            epoch_start_step = self.step
            sampler = DynamicBatchSampler(
                train, cfg.get("batch_size", 16), cfg.get("max_batch_tokens", 50000)
            )
            iterator = sampler.iterator(self.batch_state)
            self.batch_state = None
            if self.running is None:
                self.running = {
                    "samples": 0,
                    "batches": 0,
                    "loss_sum": 0.0,
                    "parts": {},
                    "updates": 0,
                }
            self.running["session_start_samples"] = self.running["samples"]
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            microbatches = 0
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            def update(remainder, started=started, iterator=iterator):
                if remainder != accum:
                    for parameter in self.model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(accum / remainder)
                with self.phase("optimizer_step"):
                    self.scaler.unscale_(self.optimizer)
                    finite, _ = clip_gradients(
                        self.model.parameters(), cfg.get("gradient_clip_norm", 1.0), self.amp
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                self.attempts += 1
                if finite:
                    self.step += 1
                    self.running["updates"] = self.running.get("updates", 0) + 1
                else:
                    self.skipped += 1
                if self.attempts % self.log_every == 0 or not finite:
                    self.log_progress(len(train), started)
                periodic = finite and self.step % self.save_every == 0
                stop = (
                    stop_after_optimizer_steps is not None
                    and self.step - start_step >= stop_after_optimizer_steps
                ) or (maximum is not None and self.step >= maximum)
                if periodic or stop:
                    self.log_progress(len(train), started)
                    with self.phase("checkpoint_write"):
                        self.checkpoint("last.pt", train, iterator)
                        self.checkpoint(f"step_{self.step:09d}.pt", train, iterator)
                    self.retain_and_sync()
                    self.save_benchmark()
                return stop

            while True:
                with self.phase("dataset_reading"):
                    try:
                        rows = next(iterator)
                    except StopIteration:
                        rows = None
                if rows is None:
                    break
                with self.phase("feature_gathering"):
                    batch = collator(rows)
                with self.phase("cpu_to_device"):
                    batch = move_batch(
                        batch,
                        self.device,
                        non_blocking=self.config.get("feature_store", {}).get(
                            "non_blocking", False
                        ),
                    )
                with self.phase("forward"):
                    with torch.autocast(
                        device_type=self.device.type, dtype=torch.float16, enabled=self.amp
                    ):
                        output = self.model(batch)
                    with torch.autocast(device_type=self.device.type, enabled=False):
                        loss, components = combined_loss(
                            output, batch, **self.config.get("loss", {})
                        )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        "Nonfinite forward loss; loss scaling cannot repair forward overflow"
                    )
                with self.phase("backward"):
                    self.scaler.scale(loss / accum).backward()
                scalars = (
                    torch.stack([loss.detach(), *[v.detach() for v in components.values()]])
                    .float()
                    .cpu()
                    .tolist()
                )
                self.running["batches"] += 1
                self.running["samples"] += len(rows)
                self.processed_impressions += len(rows)
                self.running["loss_sum"] += scalars[0]
                for key, value in zip(components, scalars[1:], strict=True):
                    self.running["parts"][key] = self.running["parts"].get(key, 0.0) + value
                microbatches += 1
                if microbatches == accum:
                    microbatches = 0
                    if update(accum):
                        return self.history
            if microbatches and update(microbatches):
                return self.history
            if not self.running["batches"]:
                raise ValueError("Empty training dataset")
            self.log_progress(len(train), started)
            training_seconds = time.perf_counter() - started
            validation_before = self.timings.get("validation", 0.0)
            with self.phase("validation"):
                metrics = (
                    evaluate_model(
                        self.model,
                        validation,
                        collator,
                        self.device,
                        self.config.get("evaluation", {}).get("batch_size", 32),
                        progress_every=self.config.get("logging", {}).get(
                            "validation_every_impressions", 1000
                        ),
                        precision="fp16" if self.amp else "fp32",
                    )
                    if validation is not None
                    else {"project_metrics": {}, "official_mind": {}}
                )
            metric = metrics["project_metrics"].get("NDCG@10")
            if validation is not None and metric is None:
                raise ValueError("Validation has no project-evaluable positive impressions")
            improved = validation is None or self.best is None or metric > self.best
            self.best = (
                max(self.best, metric) if self.best is not None and metric is not None else metric
            )
            self.bad_epochs = 0 if improved else self.bad_epochs + 1
            if self.step > epoch_start_step or (
                self.running is not None and self.running.get("updates", 0) > 0
            ):
                self.scheduler.step()
            self.epoch += 1
            record = dict(
                epoch=self.epoch,
                global_step=self.step,
                train_loss=self.running["loss_sum"] / self.running["batches"],
                **{
                    key: value / self.running["batches"]
                    for key, value in self.running["parts"].items()
                },
                learning_rate=self.optimizer.param_groups[0]["lr"],
                validation_ndcg_at_10=metric,
                validation_ndcg_at_5=metrics["project_metrics"].get("NDCG@5"),
                validation_ndcg_at_20=metrics["project_metrics"].get("NDCG@20"),
                validation_recall_at_10=metrics["project_metrics"].get("Recall@10"),
                validation_mrr_at_10=metrics["project_metrics"].get("MRR@10"),
                validation_mrr=metrics["official_mind"].get("MRR"),
                validation_auc=metrics["official_mind"].get("AUC"),
                processed_impressions=self.running["samples"],
                skipped_amp_updates=self.skipped,
                validation_scope=metrics.get("scope", "fixed-epoch refit"),
                training_seconds=training_seconds,
                validation_seconds=self.timings.get("validation", 0.0) - validation_before,
                peak_vram_mib=torch.cuda.max_memory_allocated(self.device) / 2**20
                if self.device.type == "cuda"
                else 0.0,
                epoch_duration=time.perf_counter() - started,
            )
            weights = self.config.get("loss", {})
            for component, weight in [
                ("listwise_loss", "listwise_weight"),
                ("lambdarank_loss", "lambda_rank"),
                ("diversity_loss", "lambda_div"),
            ]:
                record["weighted_" + component] = record.get(component, 0.0) * weights.get(
                    weight, 1.0 if weight == "listwise_weight" else 0.0
                )
            write_json(self.output / f"epoch_{self.epoch:03d}_validation.json", metrics)
            self.history.append(record)
            self.running = None
            self.checkpoint("last.pt", train)
            self.checkpoint(f"epoch_{self.epoch:03d}.pt", train)
            if improved:
                self.checkpoint("best.pt", train)
            write_history(self.output / "training_history.csv", self.history)
            write_history(
                self.output / "validation_history.csv",
                [
                    {
                        k: v
                        for k, v in r.items()
                        if k in ["epoch", "global_step", "validation_scope"]
                        or k.startswith("validation_")
                    }
                    for r in self.history
                ],
            )
            write_json(
                self.output / "training_summary.json",
                {
                    "history": self.history,
                    "seed": self.seed,
                    "dataset_manifest_hash": self.dataset_hash,
                    "feature_store_manifest_hash": self.feature_hash,
                    "trainable_parameters": sum(
                        p.numel() for p in self.model.parameters() if p.requires_grad
                    ),
                    "frozen_parameters_in_ranker": sum(
                        p.numel() for p in self.model.parameters() if not p.requires_grad
                    ),
                    "plm_parameters_in_cache_process": "not loaded by ranker",
                    "skipped_amp_updates": self.skipped,
                },
            )
            write_json(
                self.output / "benchmark_timings.json",
                {
                    "seconds": self.timings,
                    "cuda_synchronized": self.synchronize,
                    "timing_protocol": "synchronized wall time"
                    if self.synchronize
                    else "CPU wall time; CUDA launches asynchronous",
                    "device": str(self.device),
                },
            )
            self.retain_and_sync()
            print(
                f"Epoch {self.epoch}: loss={record['train_loss']:.5f}, validation NDCG@10={metric}",
                flush=True,
            )
            if stop_after_epochs and self.epoch - start_epoch >= stop_after_epochs:
                break
        return self.history
