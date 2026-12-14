"""Materialize progressive experiments, never execute them."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


def generate():
    root = Path("configs/experiment/neural_content")
    revisions = json.loads(Path("reports/neural_content/model_revisions.json").read_text())
    rows = []

    def add(group, eid, parent, updates, status="prepared", notes=""):
        path = root / group / f"{eid}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        updates = dict(updates)
        artifact_paths = dict(updates.pop("paths", {}))
        config = dict(extends="../base.yaml", experiment_name=eid, paths=artifact_paths, **updates)
        # Updates may supply cache paths in addition to per-experiment output.
        config["paths"].setdefault("output", f"artifacts/neural_content/{eid}")
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        rows.append(
            {
                "experiment_id": eid,
                "parent_experiment": parent,
                "config_path": path.as_posix(),
                "seed": 0,
                "status": status,
                "checkpoint_path": "",
                "feature_store_path": config.get("paths", {}).get("semantic", "inherited"),
                "validation_metrics": "",
                "runtime": "",
                "peak_vram": "",
                "notes": notes,
            }
        )

    for i in range(8):
        eid = f"C{i:02}"
        updates = {
            "classical": {"variant": eid},
            "lexical": {"ngram_range": [1, 1] if i in [0, 1] else [1, 2]},
        }
        updates["paths"] = {
            "lexical": "data/processed/mind_large/features/neural_content/"
            + ("lexical_unigram.pkl" if i in [0, 1] else "lexical.pkl")
        }
        if i == 0:
            updates["paths"]["lexical"] = (
                "data/processed/mind_large/features/neural_content/c00_internal.pkl"
            )
        add(
            "classical",
            eid,
            "C00" if i else "",
            updates,
            notes="Fair internal C00 executor; refit exp05 features on internal train only."
            if i == 0
            else "Run classical --variant " + eid,
        )
    models = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-large-en-v1.5",
        "google-bert/bert-base-uncased",
        "Qwen/Qwen3-Embedding-0.6B",
        "Qwen/Qwen3-Embedding-0.6B",
        "Qwen/Qwen3-Embedding-0.6B",
        "Qwen/Qwen3-Embedding-4B",
        "Qwen/Qwen3-Embedding-4B",
    ]
    modes = ["title_only"] * 4 + [
        "title_abstract_joint",
        "title_abstract_separate",
        "title_only",
        "title_abstract_joint",
    ]
    for i, (model, mode) in enumerate(zip(models, modes, strict=False), 1):
        # cache per model; each title/abstract/joint cache is independently resumable.
        cache = model.split("/")[-1].replace(".", "_")
        if model == "Qwen/Qwen3-Embedding-0.6B":
            cache = "qwen3_0_6b"
        updates = {
            "semantic_encoder": {
                "model_id": model,
                "model_revision": revisions[model],
                "text_mode": mode,
                "embedding_dim": 2560
                if "4B" in model
                else 384
                if "MiniLM" in model
                else 768
                if "bert-base" in model
                else 1024,
            },
            "model": {
                "groups": ["title", "abstract"] if mode == "title_abstract_separate" else ["title"],
                "user_encoder": "mean_pooling",
                "recency": "none",
                "transformer_layers": 0,
                "ranking": "cosine_similarity",
            },
            "paths": {
                "semantic": f"data/processed/mind_large/features/neural_content/semantic/{cache}"
            },
        }
        add(
            "semantic",
            f"S{i:02}",
            "C06",
            updates,
            notes="Frozen encoder + projection; raw comparison in paired _raw config. 4B unbenchmarked on T4."
            if i >= 7
            else "Frozen encoder + projection.",
        )
        if i >= 7:
            updates["status"] = "deferred"
            updates["reason"] = (
                "Qwen 4B remains deferred until 0.6B pilot results and T4 memory measurements are reviewed."
            )
            # Persist the status on the projection variant too.
            path = root / "semantic" / f"S{i:02}.yaml"
            current = yaml.safe_load(path.read_text(encoding="utf-8"))
            current.update(status=updates["status"], reason=updates["reason"])
            path.write_text(yaml.safe_dump(current, sort_keys=False), encoding="utf-8")
        raw = dict(updates)
        raw["model"] = dict(
            updates["model"],
            projection="none",
            fusion="weighted_sum",
            hidden_dim=updates["semantic_encoder"]["embedding_dim"],
            empty_history="baseline_zero_score",
        )
        add(
            "semantic",
            f"S{i:02}_raw",
            f"S{i:02}",
            raw,
            notes="Raw frozen cosine; no optimizer required; compare after preparing cache.",
        )
    groups = ["title", "abstract"]
    for i in range(1, 9):
        if i in [2, 3, 4, 5]:
            groups = groups + [
                {2: "category", 3: "subcategory", 4: "title_entities", 5: "abstract_entities"}[i]
            ]
        add(
            "news_encoder",
            f"N{i:02}",
            f"N{i - 1:02}" if i > 1 else "S06",
            {
                "model": {
                    "groups": groups.copy(),
                    "entity_metadata": i >= 6,
                    "entity_pooling": "attention" if i >= 7 else "mean",
                    "fusion": "attention_fusion" if i >= 8 else "weighted_sum",
                }
            },
        )
    user_modes = [
        "mean_pooling",
        "recency_weighted_pooling",
        "additive_attention",
        "self_attention",
        "multi_interest_attention",
        "additive_attention",
        "multi_interest_attention",
        "multi_interest_attention",
        "multi_interest_attention",
    ]
    for i, mode in enumerate(user_modes, 1):
        add(
            "user_encoder",
            f"U{i:02}",
            f"U{i - 1:02}" if i > 1 else "N08",
            {
                "model": {
                    "user_encoder": mode,
                    "recency": "learnable_position_embedding" if i >= 8 else "none",
                    "matching": "learnable_interest_attention" if i >= 6 else "mean_interest_score",
                    "candidate_history_attention": i in [6, 9],
                }
            },
        )
    for i in range(1, 8):
        updates = {
            "model": {"ranking": "dot_product" if i == 1 else "learned_mlp"},
            "loss": {
                "listwise_weight": 0.0 if i == 3 else 1.0,
                "lambda_rank": 1.0 if i in [3, 4] else 0.0,
            },
            "lexical": {"enabled": i in [6, 7]},
        }
        if i in [5, 7]:
            updates.update(
                status="deferred",
                reason="R05 uses classical C07 command; R07 needs separate temporal neural holdout exports before stacking.",
            )
        add(
            "ranking",
            f"R{i:02}",
            f"R{i - 1:02}" if i > 1 else "U09",
            updates,
            status="not_started" if i in [5, 7] else "prepared",
            notes="C07 provides classical LambdaRank. Neural stacking deferred."
            if i in [5, 7]
            else "",
        )
    ablations = {
        "full_model": {},
        "without_title": {
            "groups": ["abstract", "category", "subcategory", "title_entities", "abstract_entities"]
        },
        "without_abstract": {
            "groups": ["title", "category", "subcategory", "title_entities", "abstract_entities"]
        },
        "without_category": {
            "groups": ["title", "abstract", "subcategory", "title_entities", "abstract_entities"]
        },
        "without_subcategory": {
            "groups": ["title", "abstract", "category", "title_entities", "abstract_entities"]
        },
        "without_entities": {"groups": ["title", "abstract", "category", "subcategory"]},
        "without_title_entities": {
            "groups": ["title", "abstract", "category", "subcategory", "abstract_entities"]
        },
        "without_abstract_entities": {
            "groups": ["title", "abstract", "category", "subcategory", "title_entities"]
        },
        "without_entity_metadata": {"entity_metadata": False},
        "without_recency": {"recency": "none"},
        "without_multi_interest": {"user_encoder": "self_attention", "num_interests": 1},
        "without_candidate_aware": {
            "matching": "mean_interest_score",
            "candidate_history_attention": False,
        },
        "without_lexical_features": {},
        "without_time_context": {"time_context": False},
        "without_diversity_loss": {},
        "without_task_adaptive_projection": {"projection": "none", "hidden_dim": 1024},
    }
    for name, override in ablations.items():
        updates = {
            "model": override,
            "lexical": {"enabled": name != "without_lexical_features"},
            "loss": {"lambda_div": 0.0 if name == "without_diversity_loss" else 0.01},
        }
        updates["model"].setdefault("time_context", name != "without_time_context")
        updates["model"].setdefault("candidate_history_attention", True)
        add(
            "ablation",
            name,
            "full_model" if name != "full_model" else "R06",
            updates,
            notes="Retrain each architecture independently on internal train; no inference-only masking.",
        )
    for i in range(1, 6):
        add(
            "finetuning",
            f"F{i:02}",
            "S06",
            {
                "status": "deferred",
                "reason": "Requires frozen validation review and raw-token training; cached features cannot fine-tune PLM.",
            },
            status="not_started",
            notes="F01 frozen projection already available as S06; F02-F05 are deferred designs. No fine-tuning executor.",
        )
    out = Path("reports/neural_content/experiment_registry.csv")
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    generate()
