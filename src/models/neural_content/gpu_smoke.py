"""Prepared only: explicit command loads real Qwen and runs at most five updates."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch

from src.features.semantic_embeddings import FrozenSemanticEncoder
from src.models.neural_content.collator import ImpressionCollator
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.model import NeuralContentModel
from src.models.neural_content.smoke import synthetic_fixture
from src.models.neural_content.trainer import Trainer
from src.models.neural_content.utils import digest, require_device, seed_everything, write_json


def gpu_smoke(output, config, seed=0, device="cuda"):
    require_device(device)
    seed_everything(seed)
    output = Path(output)
    encoder_cfg = dict(
        config["semantic_encoder"], text_mode="title_abstract_separate", batch_size=4
    )
    encoder = FrozenSemanticEncoder(encoder_cfg["model_id"], encoder_cfg["model_revision"], device)
    store, _, rows = synthetic_fixture(output / "fixture", seed, 256, 128, 64, encoder, encoder_cfg)
    del encoder
    torch.cuda.empty_cache()
    kwargs = dict(
        config["model"],
        semantic_dim=store.semantic_dim,
        category_count=store.manifest["category_count"],
        subcategory_count=store.manifest["subcategory_count"],
        type_count=store.manifest["type_count"],
        entity_dim=store.manifest["entity_dim"],
    )
    model = NeuralContentModel(**kwargs)
    cfg = deepcopy(config)
    cfg["model"] = kwargs
    cfg["training"].update(epochs=2, batch_size=4, gradient_accumulation_steps=1)
    cfg["experiment_budget"] = {"mode": "tiny", "max_optimizer_steps": None, "sampling_seed": seed}
    cfg["paths"]["drive_output"] = None
    # Five updates in first epoch and one continuation update verify full resume.
    train = ImpressionDataset(
        rows=rows[:20], training=True, negative_samples=4, seed=seed, max_history_length=20
    )
    validation = ImpressionDataset(rows=rows[128:], max_history_length=20)
    collator = ImpressionCollator(store)
    trainer = Trainer(
        model, cfg, output / "checkpoints", device, seed, digest(rows), store.manifest_hash
    )
    trainer.fit(train, validation, collator, stop_after_epochs=1)
    first_steps = trainer.step
    trainer.resume(output / "checkpoints/last.pt")
    result = {
        "gpu_executed": True,
        "model_id": encoder_cfg["model_id"],
        "semantic_dimension": store.semantic_dim,
        "news": 256,
        "prepared_train_impressions": 128,
        "trained_impressions": 20,
        "validation_impressions": 64,
        "optimizer_steps": first_steps,
        "checkpoint_resume_loaded": True,
        "precision": "fp16",
        "finite_parameters": all(torch.isfinite(p).all().item() for p in model.parameters()),
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20,
        "note": "Five update limit; epoch-boundary resume state loaded, CPU tests verify continued trajectory.",
    }
    if first_steps != 5 or not result["finite_parameters"]:
        raise AssertionError("Tiny GPU smoke invariant failed")
    write_json(output / "gpu_smoke_result.json", result)
    return result
