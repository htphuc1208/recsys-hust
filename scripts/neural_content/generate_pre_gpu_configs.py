"""Prepare budgets and a short experiment order; never execute an experiment."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

from src.features.neural_content_budgets import BUDGETS


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def generate():
    root = Path("configs/experiment/neural_content")
    for path in (root / "semantic").glob("*_raw.yaml"):
        current = yaml.safe_load(path.read_text(encoding="utf-8"))
        current.setdefault("model", {})["empty_history"] = "baseline_zero_score"
        write(path, current)
    for eid in ["S07", "S08", "S07_raw", "S08_raw"]:
        path = root / "semantic" / f"{eid}.yaml"
        current = yaml.safe_load(path.read_text(encoding="utf-8"))
        current.update(
            status="deferred", reason="Qwen 4B awaits 0.6B pilot results and T4 VRAM review."
        )
        write(path, current)
    for mode, (train, validation) in BUDGETS.items():
        write(
            root / "budgets" / f"{mode}.yaml",
            {
                "extends": "../base.yaml",
                "experiment_name": "budget_" + mode,
                "experiment_budget": {
                    "mode": mode,
                    "max_train_impressions": train,
                    "max_validation_impressions": validation,
                    "max_optimizer_steps": 5 if mode in ["tiny", "real_smoke"] else None,
                    "sampling_seed": 42,
                },
            },
        )
    write(
        root / "classical/C00.yaml",
        {
            "extends": "../base.yaml",
            "experiment_name": "C00_internal",
            "paths": {
                "output": "artifacts/neural_content/C00_internal",
                "lexical": "data/processed/mind_large/features/neural_content/c00_internal.pkl",
            },
            "classical": {"variant": "C00"},
            "lexical": {"enabled": False, "ngram_range": [1, 1]},
            "model": {"max_history_length": None},
            "evaluation": {"original_official_dev_reference": 0.39147},
        },
    )
    priority = [
        ("C00", "classical"),
        ("C01", "classical"),
        ("C06", "classical"),
        ("C07", "classical"),
        ("S04_raw", "semantic"),
        ("S04", "semantic"),
        ("S06", "semantic"),
        ("N08", "news_encoder"),
        ("U05", "user_encoder"),
        ("U09", "user_encoder"),
        ("R06", "ranking"),
        ("R04", "ranking"),
    ]
    matrix = []
    for order, (eid, group) in enumerate(priority, 1):
        paths = {}
        for mode in ["benchmark", "pilot_1", "pilot_2"]:
            train, validation = BUDGETS[mode]
            path = root / "pilots" / mode / f"{eid}.yaml"
            name = f"{eid[:-4]}_{mode}_raw" if eid.endswith("_raw") else f"{eid}_{mode}"
            write(
                path,
                {
                    "extends": f"../../{group}/{eid}.yaml",
                    "experiment_name": name,
                    "paths": {"output": f"artifacts/neural_content/{name}"},
                    "experiment_budget": {
                        "mode": mode,
                        "max_train_impressions": train,
                        "max_validation_impressions": validation,
                        "max_optimizer_steps": None,
                        "sampling_seed": 42,
                    },
                },
            )
            paths[mode] = path.as_posix()
        matrix.append(
            {
                "priority": order,
                "experiment_id": eid,
                "parent": priority[order - 2][0] if order > 1 else "",
                "pilot_1_config": paths["pilot_1"],
                "pilot_2_config": paths["pilot_2"],
                "benchmark_config": paths["benchmark"],
                "status": "prepared",
                "validation_metrics": "",
                "runtime": "",
                "peak_vram": "",
                "decision": "Select next manually using fixed internal validation, runtime and VRAM",
            }
        )
    real = {
        "extends": "../base.yaml",
        "experiment_name": "t4_real_smoke",
        "paths": {"output": "artifacts/neural_content/t4_real_smoke"},
        "experiment_budget": {
            "mode": "real_smoke",
            "max_train_impressions": 1000,
            "max_validation_impressions": 500,
            "max_optimizer_steps": 5,
            "sampling_seed": 42,
        },
        "training": {
            "batch_size": 4,
            "gradient_accumulation_steps": 1,
            "negative_samples": 20,
            "epochs": 1,
        },
        "model": {
            "hidden_dim": 256,
            "transformer_layers": 2,
            "max_history_length": 50,
            "num_interests": 4,
            "candidate_history_attention": True,
        },
        "feature_store": {
            "required_items": "data/splits/neural_content/budgets/seed_42/real_smoke/required_items.npy"
        },
        "logging": {"every_optimizer_steps": 1, "validation_every_impressions": 100},
        "checkpoint": {"save_every_optimizer_steps": 1, "keep_last_step_checkpoints": 3},
        "benchmark": {"synchronize_cuda": True},
    }
    write(root / "readiness/real_smoke.yaml", real)
    stress = {
        "extends": "real_smoke.yaml",
        "experiment_name": "t4_stress",
        "paths": {"output": "artifacts/neural_content/t4_stress"},
        "stress_test": {
            "cases": [
                {"history": 50, "candidates": 119, "batch_size": 4, "chunk": 32},
                {"history": 100, "candidates": 185, "batch_size": 8, "chunk": 16},
                {"history": 150, "candidates": 300, "batch_size": 16, "chunk": 64},
            ]
        },
    }
    write(root / "readiness/stress.yaml", stress)
    write(
        root / "readiness/semantic_benchmark.yaml",
        {
            "extends": "../base.yaml",
            "experiment_name": "semantic_benchmark",
            "paths": {"output": "artifacts/neural_content/semantic_benchmark"},
            "semantic_benchmark": {
                "num_news": 1000,
                "batch_sizes": [16, 32, 64],
                "max_lengths": [64, 128],
                "text_modes": ["title_only", "title_abstract_separate"],
                "consistency_atol": 0.01,
            },
        },
    )
    output = Path("reports/neural_content/pilot_experiment_matrix.csv")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    return matrix


if __name__ == "__main__":
    generate()
