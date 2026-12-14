"""Explicit stage CLI. No import-time CUDA initialization or model downloads."""

from __future__ import annotations

import argparse
import pickle
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from src.models.neural_content.config import load_config
from src.models.neural_content.utils import (
    configure_device_protocol,
    digest,
    file_hash,
    read_json,
    require_device,
    seed_everything,
    write_json,
)

DEFAULT_CONFIG = "configs/experiment/neural_content/base.yaml"


def build_components(config, device="cpu"):
    from src.models.neural_content.collator import ImpressionCollator
    from src.models.neural_content.feature_store import NewsFeatureStore
    from src.models.neural_content.model import NeuralContentModel

    paths = config["paths"]
    fields = config.get("semantic_encoder", {}).get("text_mode", "title_abstract_separate")
    fields = {
        "title_only": ["title"],
        "abstract_only": ["abstract"],
        "title_abstract_joint": ["joint"],
        "title_abstract_separate": ["title", "abstract"],
    }[fields]
    model_cfg = dict(config["model"])
    active = model_cfg.get(
        "groups",
        ["title", "abstract", "category", "subcategory", "title_entities", "abstract_entities"],
    )
    fields = [field for field in fields if ("title" if field == "joint" else field) in active]
    feature_cfg = config.get("feature_store", {})
    required = np.load(feature_cfg["required_items"]) if feature_cfg.get("required_items") else None
    if required is not None:
        from src.features.neural_content_budgets import resolve_budget

        required_manifest = read_json(
            Path(feature_cfg["required_items"]).with_suffix(".manifest.json")
        )
        if required_manifest["sha256_digest"] != digest(required.tolist()) or required_manifest[
            "history_limit"
        ] != model_cfg.get("max_history_length", 50):
            raise ValueError("Required semantic item list/config identity mismatch")
        if required_manifest["split_identities"] != {
            s: digest(resolve_budget(config, s)) for s in ["train", "validation"]
        }:
            raise ValueError("Required semantic subset/dataset identity mismatch")
    store = NewsFeatureStore(
        paths["metadata"],
        paths["semantic"],
        fields,
        expected_semantic=config["semantic_encoder"],
        active_groups=active,
        semantic_dtype="float16" if str(device).startswith("cuda") else "float32",
        deduplicate_lookup=feature_cfg.get("deduplicate_lookup", False),
        required_items=required,
    )
    model_cfg.update(
        semantic_dim=store.semantic_dim,
        category_count=store.manifest["category_count"],
        subcategory_count=store.manifest["subcategory_count"],
        type_count=store.manifest["type_count"],
        entity_dim=store.manifest["entity_dim"],
    )
    lexical = None
    if config.get("lexical", {}).get("enabled", False):
        with Path(paths["lexical"]).open("rb") as stream:
            bundle = pickle.load(stream)
        if (
            bundle["mapping_hash"] != store.mapping_hash
            or bundle["train_indices_hash"] != store.manifest["identity"]["train_indices_hash"]
        ):
            raise ValueError("Lexical store mapping/train scope mismatch")
        lexical = bundle["matcher"]
        requested = config.get("lexical", {})
        fitted = bundle.get("config", {})
        if tuple(fitted.get("ngram_range", [1, 2])) != tuple(requested.get("ngram_range", [1, 2])):
            raise ValueError("Lexical vocabulary/ngram artifact mismatch")
        lexical.max_history = model_cfg.get("max_history_length", 50)
        lexical.recency = requested.get("recency", "exponential")
        lexical.decay = requested.get("decay", 0.1)
        # Lexical content groups are independent of neural news-encoder groups.
        lexical.active_groups = requested.get("groups", model_cfg.get("groups"))
        model_cfg["lexical_dim"] = len(lexical.names)
        model_cfg["lexical_artifact_hash"] = file_hash(paths["lexical"])
        if feature_cfg.get("lexical_cache_paths") or requested.get("normalization_cache"):
            from src.features.neural_content_lexical_cache import CachedLexicalFeatures

            normalization = requested.get("normalization_cache")
            if normalization:
                model_cfg["lexical_normalization_hash"] = file_hash(
                    Path(normalization) / "manifest.json"
                )
            lexical = CachedLexicalFeatures(
                lexical,
                feature_cfg.get("lexical_cache_paths", []),
                normalization_path=normalization,
                expected_lexical_hash=model_cfg["lexical_artifact_hash"],
            )
    protocol = {}
    for split in ["train", "validation"]:
        path = Path(paths["splits"]) / f"{split}_manifest.json"
        if path.exists():
            protocol[split] = digest(read_json(path))
    config = dict(config, model=model_cfg, data_protocol=protocol)
    model = NeuralContentModel(**model_cfg).to(require_device(device))
    return (
        config,
        store,
        model,
        ImpressionCollator(
            store,
            lexical,
            pin_memory=feature_cfg.get("pin_memory", False) and str(device).startswith("cuda"),
            time_context=model_cfg.get("time_context", False),
        ),
    )


def preflight(device):
    import importlib.metadata
    import sys

    from packaging.version import Version

    if sys.version_info < (3, 10) or Version(torch.__version__).release < (2, 3):
        raise RuntimeError(
            "NCB-V2 requires Python >=3.10 and PyTorch >=2.3 for torch.amp.GradScaler"
        )
    selected = require_device(device)
    info = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(selected),
        "disk_free_gb": shutil.disk_usage(".").free / 2**30,
    }
    info["dependency_versions"] = {}
    for name in ["numpy", "pyarrow", "transformers", "sentence-transformers", "lightgbm"]:
        try:
            info["dependency_versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            info["dependency_versions"][name] = None
    try:
        import psutil

        info["available_ram_gb"] = psutil.virtual_memory().available / 2**30
    except ImportError:
        info["available_ram_gb"] = None
    if selected.type == "cuda":
        prop = torch.cuda.get_device_properties(selected)
        info.update(
            gpu_name=prop.name,
            capability=list(torch.cuda.get_device_capability(selected)),
            total_vram_gb=prop.total_memory / 2**30,
            fp16_supported=prop.major >= 5,
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
        subprocess.run(["nvidia-smi"], check=True)
    return info


def parser():
    root = argparse.ArgumentParser(description="NCB-V2: one explicit stage per command")
    commands = root.add_subparsers(dest="command", required=True)
    for command in [
        "audit",
        "prepare",
        "prepare-lexical",
        "extract",
        "extract_title",
        "extract_abstract",
        "extract_joint",
        "verify",
        "train",
        "evaluate",
        "smoke",
        "gpu-smoke",
        "preflight",
        "classical",
        "sync",
        "compare",
        "export",
        "refit",
        "prepare-budgets",
        "semantic-benchmark",
        "real-data-smoke",
        "stress-test",
        "benchmark-cpu",
    ]:
        sub = commands.add_parser(command)
        sub.add_argument("--config", default=DEFAULT_CONFIG)
        sub.add_argument("--device", default="cpu" if command in ["smoke", "preflight"] else "cuda")
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--resume", action="store_true")
        sub.add_argument("--checkpoint")
        sub.add_argument("--split", choices=["train", "validation", "dev"], default="validation")
        sub.add_argument("--output")
        sub.add_argument(
            "--variant",
            default=None,
            choices=["C00", "C01", "C02", "C03", "C04", "C05", "C06", "C07"],
        )
        sub.add_argument("--baseline-predictions")
        sub.add_argument("--new-predictions")
        sub.add_argument(
            "--modes", nargs="+", choices=["tiny", "real_smoke", "benchmark", "pilot_1", "pilot_2"]
        )
        sub.add_argument("--subset-budget", action="store_true")
        sub.add_argument("--full-validation", action="store_true")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    config = load_config(args.config)
    if config.get("status") == "deferred" and (
        args.command.startswith("extract")
        or args.command
        in ["train", "refit", "gpu-smoke", "real-data-smoke", "stress-test", "semantic-benchmark"]
    ):
        raise ValueError("This experiment is deferred; see its config for the unmet prerequisites.")
    paths = config["paths"]
    configure_device_protocol(config)
    seed_everything(args.seed)
    if args.command == "benchmark-cpu":
        from src.models.neural_content.readiness import cpu_feature_benchmark

        return cpu_feature_benchmark(
            args.output or "artifacts/neural_content/pre_gpu/cpu_benchmark"
        )
    if args.command == "prepare-budgets":
        from src.features.neural_content_budgets import BUDGETS, budget_settings, prepare_budgets

        budget = budget_settings(config)
        requests = (
            {mode: BUDGETS[mode] for mode in args.modes}
            if args.modes
            else {
                budget["mode"]: (
                    budget["max_train_impressions"],
                    budget["max_validation_impressions"],
                )
            }
        )
        if "full" in requests:
            raise ValueError("Full uses original split manifests; no subset copy is needed")
        root = (
            Path(paths.get("budgets", Path(paths["splits"]) / "budgets"))
            / f"seed_{budget['sampling_seed']}"
        )
        return prepare_budgets(
            paths["splits"], root, requests, budget["sampling_seed"], args.resume
        )
    if args.command in ["semantic-benchmark", "stress-test", "real-data-smoke"]:
        from src.models.neural_content.readiness import run_readiness

        return run_readiness(
            args.command, config, args.config, args.device, args.seed, args.output, args.resume
        )
    if args.command == "preflight":
        result = preflight(args.device)
        print(result)
        if args.output:
            write_json(args.output, result)
        return result
    if args.command == "audit":
        from src.analysis.mind_neural_content_audit import audit

        return audit(paths["raw"], paths["processed"], args.output or paths["audit"])
    if args.command == "prepare":
        from src.features.neural_content_splits import prepare_splits
        from src.models.neural_content.feature_store import load_catalog, prepare_metadata

        result = prepare_splits(paths["processed"], paths["splits"], args.resume)
        catalog, mapping = load_catalog(paths["raw"], paths["processed"])
        entity_paths = sorted(Path(paths["raw"]).rglob("entity_embedding.vec"))
        prepare_metadata(
            catalog,
            mapping,
            np.load(Path(paths["splits"]) / "train_item_indices.npy"),
            entity_paths,
            paths["metadata"],
            config.get("entities", {}).get("max_title_entities", 10),
            config.get("entities", {}).get("max_abstract_entities", 20),
            args.resume,
        )
        return result
    if args.command == "prepare-lexical":
        from src.features.lexical_matching import LexicalMatcher, OriginalContentMatcher
        from src.models.neural_content.feature_store import load_catalog

        catalog, mapping = load_catalog(paths["raw"], paths["processed"])
        indices = np.load(Path(paths["splits"]) / "train_item_indices.npy")
        identity = {
            "mapping_hash": mapping,
            "train_indices_hash": digest(indices.tolist()),
            "config": config.get("lexical", {}),
        }
        path = Path(paths["lexical"])
        if path.exists():
            if args.resume:
                with path.open("rb") as stream:
                    bundle = pickle.load(stream)
                if all(bundle.get(k) == v for k, v in identity.items()):
                    return identity
            raise FileExistsError("Lexical artifact exists or identity differs")
        lexical_cfg = config.get("lexical", {})
        original = config.get("classical", {}).get("variant") == "C00"
        if original:
            matcher = OriginalContentMatcher(catalog, indices)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as stream:
                pickle.dump(dict(identity, matcher=matcher), stream)
            tmp.replace(path)
            return identity
        matcher = LexicalMatcher(
            catalog,
            indices,
            ngram_range=tuple(lexical_cfg.get("ngram_range", [1, 2])),
            decay=lexical_cfg.get("decay", 0.1),
            recency=lexical_cfg.get("recency", "exponential"),
            max_history=config["model"].get("max_history_length", 50),
        )
        # Reuse train-scope metadata store entity vectors for cosine features.
        meta = Path(paths["metadata"])
        table = np.load(meta / "entity_table.npy", mmap_mode="r")
        ids = np.load(meta / "title_entity_ids.npy", mmap_mode="r")
        matcher.entity_vectors = np.zeros((len(catalog), table.shape[1]), np.float32)
        for start in range(0, len(catalog), 2048):
            block = ids[start : start + 2048]
            matcher.entity_vectors[start : start + len(block)] = table[block].sum(1) / np.maximum(
                (block > 0).sum(1, keepdims=True), 1
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as stream:
            pickle.dump(dict(identity, matcher=matcher), stream)
        tmp.replace(path)
        return identity
    if args.command.startswith("extract"):
        from src.features.semantic_embeddings import extract_catalog
        from src.models.neural_content.feature_store import load_catalog

        require_device(args.device)
        catalog, mapping = load_catalog(paths["raw"], paths["processed"])
        semantic = dict(config["semantic_encoder"])
        modes = {
            "extract_title": "title_only",
            "extract_abstract": "abstract_only",
            "extract_joint": "title_abstract_joint",
        }
        if args.command in modes:
            semantic["text_mode"] = modes[args.command]
        required = None
        if args.subset_budget:
            from src.models.neural_content.readiness import required_budget_items

            required = required_budget_items(config)
        return extract_catalog(
            catalog,
            mapping,
            paths["semantic"],
            semantic,
            args.device,
            args.resume,
            item_indices=required,
        )
    if args.command == "verify":
        from src.models.neural_content.feature_store import NewsFeatureStore

        manifests = sorted(Path(paths["semantic"]).glob("*/manifest.json"))
        if not manifests:
            raise FileNotFoundError("No semantic cache manifests")
        required = (
            np.load(config["feature_store"]["required_items"])
            if config.get("feature_store", {}).get("required_items")
            else None
        )
        NewsFeatureStore(
            paths["metadata"],
            paths["semantic"],
            fields=[m.parent.name for m in manifests],
            expected_semantic=config["semantic_encoder"],
            required_items=required,
        )
        return {"semantic_caches_verified": len(manifests)}
    if args.command in ["smoke", "gpu-smoke"]:
        from src.models.neural_content.smoke import smoke

        if args.command == "gpu-smoke":
            if not args.device.startswith("cuda"):
                raise ValueError("gpu-smoke requires --device cuda")
            from src.models.neural_content.gpu_smoke import gpu_smoke

            return gpu_smoke(
                args.output or "artifacts/neural_content/gpu_smoke", config, args.seed, args.device
            )
        return smoke(args.output or "artifacts/neural_content/cpu_smoke", args.seed, args.device)
    if args.command == "sync":
        from src.models.neural_content.checkpoint import sync_artifacts

        if not args.output:
            raise ValueError("sync requires --output destination")
        return sync_artifacts(paths["output"], args.output)
    if args.command == "compare":
        from src.models.neural_content.comparison import compare_predictions

        if not args.baseline_predictions or not args.new_predictions:
            raise ValueError("Both prediction paths required")
        result = compare_predictions(args.baseline_predictions, args.new_predictions)
        write_json(args.output or "reports/neural_content/paired_comparison.json", result)
        return result
    if args.command == "classical":
        from src.models.neural_content.classical_experiment import run_classical

        return run_classical(
            config,
            args.variant or config.get("classical", {}).get("variant", "C06"),
            args.output,
            args.seed,
        )
    config, store, model, collator = build_components(config, args.device)
    from src.models.neural_content.dataset import ImpressionDataset

    split_root = Path(paths["splits"])
    if args.command == "export":
        from src.models.neural_content.checkpoint import load_checkpoint
        from src.models.neural_content.recommender import NeuralContentRecommender

        checkpoint = load_checkpoint(
            args.checkpoint or Path(paths["output"]) / "best.pt", args.device
        )
        if checkpoint["feature_store_manifest_hash"] != store.manifest_hash:
            raise ValueError("Export feature store mismatch")
        if digest(checkpoint["training_config"]["model"]) != digest(config["model"]):
            raise ValueError("Export architecture/config mismatch")
        model.load_state_dict(checkpoint["model_state_dict"])
        output = Path(args.output or Path(paths["output"]) / "inference.pkl")
        if output.exists():
            raise FileExistsError(output)
        NeuralContentRecommender(
            model,
            store,
            collator.lexical,
            args.device,
            lexical_path=paths["lexical"] if collator.lexical else None,
        ).save(output)
        return str(output)
    if args.command in ["train", "refit"]:
        from src.features.neural_content_budgets import resolve_budget
        from src.models.neural_content.trainer import Trainer

        train_manifest = resolve_budget(config, "train")
        validation_manifest = resolve_budget(config, "validation")
        monitoring_manifest = config.get("evaluation", {}).get("monitoring_manifest")
        if monitoring_manifest and args.command == "train":
            validation_manifest = read_json(monitoring_manifest)
        quick = config.get("evaluation", {}).get("training_validation_budget")
        if quick and args.command == "train":
            from src.features.neural_content_budgets import BUDGETS

            fast_config = dict(
                config,
                experiment_budget=dict(
                    config.get("experiment_budget", {}),
                    mode=quick,
                    max_train_impressions=BUDGETS[quick][0],
                    max_validation_impressions=BUDGETS[quick][1],
                ),
            )
            validation_manifest = resolve_budget(fast_config, "validation")
        if args.command == "refit":
            if not config.get("evaluation", {}).get("configuration_locked", False):
                raise ValueError(
                    "Refit requires configuration_locked after internal validation selection"
                )
            config = dict(config, training=dict(config["training"], final_refit=True))
            train_manifest = (
                read_json(paths["official_train_manifest"])
                if paths.get("official_train_manifest")
                else {
                    "path": str(Path(paths["processed"]) / "train/impressions"),
                    "inputs": [train_manifest, validation_manifest],
                    "protocol": "fixed epochs on all official train",
                }
            )
        train = ImpressionDataset(
            train_manifest["path"],
            training=True,
            negative_samples=config["training"].get("negative_samples", 20),
            seed=args.seed,
            max_history_length=config["model"]["max_history_length"],
        )
        validation = (
            ImpressionDataset(
                validation_manifest["path"],
                max_history_length=config["model"]["max_history_length"],
                seen_item_indices=np.load(paths["evaluation_seen_items"])
                if paths.get("evaluation_seen_items")
                else None,
            )
            if args.command == "train"
            else None
        )
        if validation is not None:
            validation.evaluation_scope = f"{validation_manifest.get('budget', 'full internal validation')}: fixed impressions/all candidates"
        trainer = Trainer(
            model,
            config,
            paths["output"],
            args.device,
            args.seed,
            digest({"train": train_manifest, "validation": validation_manifest}),
            store.manifest_hash,
        )
        checkpoint = (
            (args.checkpoint or str(Path(paths["output"]) / "last.pt")) if args.resume else None
        )
        return trainer.fit(train, validation, collator, checkpoint)
    if args.command == "evaluate":
        from src.models.neural_content.checkpoint import load_checkpoint
        from src.models.neural_content.evaluation import evaluate_model

        if not (
            config["model"].get("projection") == "none"
            and config["experiment_name"].endswith("_raw")
            and not args.checkpoint
        ):
            checkpoint = load_checkpoint(
                args.checkpoint or Path(paths["output"]) / "best.pt", args.device
            )
            if checkpoint["feature_store_manifest_hash"] != store.manifest_hash:
                raise ValueError("Evaluation checkpoint feature store mismatch")
            if digest(checkpoint["training_config"]["model"]) != digest(config["model"]):
                raise ValueError("Evaluation architecture/config mismatch")
            if checkpoint["training_config"].get("data_protocol") != config.get("data_protocol"):
                raise ValueError("Evaluation dataset split protocol mismatch")
            model.load_state_dict(checkpoint["model_state_dict"])
        from src.features.neural_content_budgets import resolve_budget

        manifest = resolve_budget(config, args.split)
        if args.full_validation:
            if args.split != "validation":
                raise ValueError("--full-validation applies only to internal validation")
            manifest = read_json(split_root / "validation_manifest.json")
        if args.split == "dev" and not config.get("evaluation", {}).get(
            "configuration_locked", False
        ):
            raise ValueError(
                "Lock configuration after internal validation before official Dev evaluation"
            )
        dataset = ImpressionDataset(
            manifest["path"],
            max_history_length=config["model"]["max_history_length"],
            seen_item_indices=np.load(paths["evaluation_seen_items"])
            if paths.get("evaluation_seen_items")
            else None,
        )
        output = Path(
            args.output or f"reports/neural_content/{config['experiment_name']}_{args.split}.json"
        )
        if output.exists():
            raise FileExistsError(output)
        result = evaluate_model(
            model,
            dataset,
            collator,
            args.device,
            config.get("evaluation", {}).get("batch_size", 32),
            bootstrap=config.get("evaluation", {}).get("bootstrap", True),
            export_path=output.with_suffix(
                ".predictions.json"
                if config.get("evaluation", {}).get("prediction_format") == "columnar"
                else ".predictions.jsonl"
            ),
            n_catalog=store.n_items,
            train_click_counts=np.load(split_root / "train_click_counts.npy"),
            scope=f"{manifest.get('budget', 'full ' + args.split)}: fixed impressions/all candidates",
            precision=config.get("device", {}).get("precision", "fp16"),
            seed=args.seed,
            export_matching_features=config.get("evaluation", {}).get(
                "export_matching_features", True
            ),
            prediction_format=config.get("evaluation", {}).get("prediction_format", "jsonl"),
            contribution_path=output.with_suffix(".contributions.npz")
            if config.get("evaluation", {}).get("export_contributions", False)
            else None,
        )
        write_json(output, result)
        return result


if __name__ == "__main__":
    main()
