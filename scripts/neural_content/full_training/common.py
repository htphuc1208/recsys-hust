"""Full-data protocol, immutable phase receipts and Drive persistence."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from src.models.neural_content.utils import digest, file_hash, read_json, write_json

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports/neural_content/full_training"
ART = ROOT / "artifacts/neural_content/full_training"
DRIVE = Path(
    os.environ.get("NCB_FULL_DRIVE", "/content/drive/MyDrive/RecSys-HUST/NCB_V2/full_training")
)
SCOPE_ROOT = ROOT / "data/processed/mind_large/features/neural_content/full_training"
SPLITS = ROOT / "data/splits/neural_content"
COUNTS = {"internal_train": 1801231, "validation": 431517, "official_train": 2232748, "dev": 376471}
MODELS = ["NCB-Full", "H01", "S06", "S04"]
GROUPS = ["title", "abstract", "category", "subcategory", "title_entities", "abstract_entities"]


def copy_verified(source, destination):
    source, destination = Path(source), Path(destination)
    expected = file_hash(source)
    if (
        destination.exists()
        and destination.stat().st_size == source.stat().st_size
        and file_hash(destination) == expected
    ):
        return expected
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, tmp)
    if file_hash(tmp) != expected:
        raise OSError("Persistence checksum mismatch: " + str(destination))
    tmp.replace(destination)
    return expected


def sync_small():
    for base, dest in [(REPORT, DRIVE / "reports"), (ART / "configs", DRIVE / "configs")]:
        for source in sorted(base.rglob("*")):
            if (
                source.is_file()
                and not source.name.endswith(".tmp")
                and source.name not in ["background_status.json", "execution_log.txt"]
                and source.suffix != ".log"
                and ".interrupted-" not in source.name
                and not (".predictions." in source.name and source.name.endswith(".gz"))
                and source.stat().st_size < 100 * 1024**2
            ):
                copy_verified(source, dest / source.relative_to(base))


def restore_tree(source, destination):
    if not Path(source).exists():
        return
    for path in sorted(Path(source).rglob("*")):
        if (
            path.is_file()
            and not path.name.endswith(".tmp")
            and path.name != "persistence_manifest.json"
        ):
            copy_verified(path, Path(destination) / path.relative_to(source))


def status(stage, **extra):
    path = REPORT / "background_status.json"
    state = read_json(path) if path.exists() else {}
    if state.get("current_stage") != stage:
        for name in ["progress", "checkpoint", "training", "validation", "training_output_path"]:
            state.pop(name, None)
    state.update(
        status="running",
        classification="INCOMPLETE",
        current_stage=stage,
        updated_unix=time.time(),
        **extra,
    )
    write_json(path, state)
    write_json(DRIVE / "background_status.json", state)
    print(stage + (" " + str(extra) if extra else ""), flush=True)


def receipt(name, identity, result):
    path = REPORT / "receipts" / (name + ".json")
    value = {
        "phase": name,
        "identity": identity,
        "identity_hash": digest(identity),
        "completed_unix": time.time(),
        "result": result,
    }
    if path.exists() and read_json(path)["identity_hash"] != value["identity_hash"]:
        raise ValueError("Completed phase identity changed: " + name)
    write_json(path, value)
    sync_small()
    return result


def completed(name, identity):
    path = REPORT / "receipts" / (name + ".json")
    if not path.exists():
        return None
    value = read_json(path)
    if value["identity_hash"] != digest(identity):
        raise ValueError("Refuse to reuse a completed phase under different source/config: " + name)
    return value["result"]


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if digest(read_json(path)) != digest(value):
            raise ValueError("Immutable protocol differs: " + str(path))
    else:
        write_json(path, value)


def locked():
    value = read_json(REPORT / "locked_configuration.json")
    assert value["evaluation"]["configuration_locked"] is True
    return value


def model_config(name, seed=0, scope="internal", epochs=None):
    from src.models.neural_content.config import load_config

    cfg = load_config(ROOT / "configs/experiment/neural_content/base.yaml")
    cfg["experiment_name"] = f"{name}_{scope}_seed_{seed}"
    cfg["seed"] = seed
    cfg["device"].update(type="cuda", precision="fp16", deterministic=True)
    cfg["experiment_budget"].update(
        mode="full",
        max_optimizer_steps=None,
        max_train_impressions=None,
        max_validation_impressions=None,
    )
    cfg["model"].update(
        freeze_inactive_modules=True,
        normalize_metadata_groups=name == "NCB-Full",
        candidate_history_attention=name == "NCB-Full",
        time_context=False,
    )
    if name != "NCB-Full":
        cfg["model"].update(
            groups=["title"] if name == "S04" else ["title", "abstract"],
            transformer_layers=0,
            user_encoder="mean_pooling",
            recency="none",
            ranking="learned_mlp" if name == "H01" else "cosine_similarity",
        )
    cfg["semantic_encoder"]["text_mode"] = (
        "title_only" if name == "S04" else "title_abstract_separate"
    )
    cfg["lexical"].update(enabled=name in ["NCB-Full", "H01"], groups=GROUPS)
    cfg["loss"].update(
        listwise_weight=1.0,
        lambda_rank=1.0 if name in ["NCB-Full", "H01"] else 0.0,
        lambda_div=0.01 if name == "NCB-Full" else 0.0,
    )
    cfg["training"].update(
        epochs=epochs or 10,
        scheduler_t_max=10,
        batch_size=16,
        gradient_accumulation_steps=4,
        negative_samples=20,
        early_stopping_patience=3,
        max_batch_tokens=200000,
    )
    cfg["checkpoint"].update(
        save_every_optimizer_steps=250,
        keep_last_step_checkpoints=1,
        sync_to_drive=True,
        cache_verified_files=True,
    )
    cfg["logging"].update(every_optimizer_steps=100, validation_every_impressions=10000)
    cfg["evaluation"].update(
        batch_size=32,
        bootstrap=False,
        prediction_format="columnar",
        export_contributions=True,
        export_matching_features=False,
        monitoring_manifest=str(REPORT / "monitoring_manifest.json"),
        configuration_locked=scope == "official",
    )
    cfg["evaluation"]["full_validation_contenders"] = (
        "best fixed-monitoring checkpoint and last completed epoch; deduplicated; select on full validation"
    )
    cfg["evaluation"]["batch_size"] = 8 if name == "NCB-Full" else 32
    scope_dir = SCOPE_ROOT / scope
    cfg["paths"].update(
        metadata=str(scope_dir / "metadata"),
        lexical=str(scope_dir / "lexical.pkl"),
        splits=str(SPLITS if scope == "internal" else scope_dir / "splits"),
        evaluation_seen_items=str(
            (SPLITS if scope == "internal" else scope_dir / "splits") / "train_item_indices.npy"
        ),
        output=str(ART / "checkpoints" / cfg["experiment_name"]),
        drive_output=str(DRIVE / "checkpoints" / cfg["experiment_name"]),
    )
    if scope == "official":
        cfg["paths"]["official_train_manifest"] = str(scope_dir / "splits/train_manifest.json")
    if cfg["lexical"]["enabled"]:
        cfg["lexical"]["normalization_cache"] = str(scope_dir / "cache/train")
        cfg["feature_store"]["lexical_cache_paths"] = [
            str(scope_dir / "cache" / split)
            for split in (["train", "validation"] if scope == "internal" else ["train"])
        ]
    benchmark = REPORT / "gpu_batch_benchmark.json"
    if benchmark.exists():
        choice = read_json(benchmark)["selected"]
        cfg["training"].update(
            batch_size=choice["batch_size"], gradient_accumulation_steps=64 // choice["batch_size"]
        )
    cfg["benchmark"] = {"synchronize_cuda": False}
    return cfg


def save_config(cfg):
    import yaml

    path = ART / "configs" / (cfg["experiment_name"] + ".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert digest(yaml.safe_load(path.read_text())) == digest(cfg), "Config overwrite refused"
    else:
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    copy_verified(path, REPORT / "configs" / path.name)
    return path
