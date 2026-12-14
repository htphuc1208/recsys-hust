"""Execute exactly one named stage and publish checksummed output inventory."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from src.models.neural_content.config import load_config
from src.models.neural_content.utils import digest, file_hash, read_json, write_json

STAGES = {
    "stage_00_environment_check": "preflight",
    "stage_01_data_audit": "audit",
    "stage_02_prepare_splits": "prepare",
    "stage_03_gpu_smoke": "gpu-smoke",
    "stage_04_semantic_extraction": "extract",
    "stage_05_classical_baselines": "classical",
    "stage_06_neural_semantic_baselines": "train",
    "stage_07_news_encoder": "train",
    "stage_08_user_encoder": "train",
    "stage_09_ranking": "train",
    "stage_10_ablation": "train",
    "stage_11_finetuning": None,
    "stage_12_final_evaluation": "evaluate",
}


def input_artifacts(cfg, command, extra):
    paths = cfg["paths"]
    selected = []
    if command in ["audit", "prepare", "extract"]:
        selected.extend(
            p
            for p in Path(paths["raw"]).rglob("*")
            if p.is_file()
            and (
                p.suffix in [".tsv", ".vec"]
                if command == "audit"
                else p.name != "behaviors.tsv" and p.suffix in [".tsv", ".vec"]
            )
        )
    if command in ["audit", "prepare"]:
        for relative in ["mappings/items", "train/impressions"]:
            selected.extend((Path(paths["processed"]) / relative).glob("*.parquet"))
    if command in ["train", "evaluate", "classical", "extract"]:
        selected.extend(Path(paths["splits"]).glob("*.json"))
        selected.extend(Path(paths["metadata"]).glob("manifest.json"))
        selected.extend(Path(paths["semantic"]).glob("*/manifest.json"))
        lexical = Path(paths["lexical"])
        if lexical.is_file():
            selected.append(lexical)
        if cfg.get("experiment_budget", {}).get("mode", "full") != "full":
            from src.features.neural_content_budgets import resolve_budget

            for split in ["train", "validation"]:
                m = resolve_budget(cfg, split)
                selected.extend(Path(m["path"]).glob("*.parquet"))
    if command == "evaluate":
        checkpoint = (
            Path(extra[extra.index("--checkpoint") + 1])
            if "--checkpoint" in extra
            else Path(paths["output"]) / "best.pt"
        )
        if checkpoint.is_file():
            selected.append(checkpoint)
    return [
        {"path": p.as_posix(), "size": p.stat().st_size, "sha256": file_hash(p)}
        for p in sorted(set(selected))
    ]


def run(stage, config_path, device="cuda", seed=0, resume=False, extra=()):
    cfg = load_config(config_path)
    if STAGES[stage] is None:
        raise ValueError(
            "Fine-tuning is deferred pending frozen results; there is no fine-tuning executor."
        )
    root = Path("artifacts/neural_content/stages") / cfg["experiment_name"] / stage
    root.mkdir(parents=True, exist_ok=True)
    extra = list(extra)
    if (
        STAGES[stage] in ["preflight", "evaluate", "classical", "gpu-smoke"]
        and "--output" not in extra
    ):
        extra += [
            "--output",
            str(root / "result.json") if STAGES[stage] != "gpu-smoke" else str(root / "gpu"),
        ]
    command = [
        sys.executable,
        "-m",
        "src.models.neural_content.cli",
        STAGES[stage],
        "--config",
        str(config_path),
        "--device",
        device,
        "--seed",
        str(seed),
        *extra,
    ]
    if resume:
        command.append("--resume")
    inputs = input_artifacts(cfg, STAGES[stage], extra)
    input_hash = digest(
        {
            "config": cfg,
            "stage": stage,
            "device": device,
            "seed": seed,
            "extra": list(extra),
            "artifacts": inputs,
        }
    )
    complete = root / "output_manifest.json"
    if complete.exists() and resume:
        state = read_json(complete)
        if state["input_hash"] == input_hash and all(
            Path(x["path"]).is_file() and file_hash(x["path"]) == x["sha256"]
            for x in state["outputs"]
        ):
            print(f"Skipping verified stage {stage}")
            return 0
    write_json(
        root / "input_manifest.json",
        {"input_hash": input_hash, "config": cfg, "command": command, "artifacts": inputs},
    )
    started = time.perf_counter()
    with (root / "stage.log").open("a", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        write_json(
            root / "failure.json", {"exit_code": result.returncode, "input_hash": input_hash}
        )
        return result.returncode
    directory = (
        cfg["paths"]["audit"]
        if STAGES[stage] == "audit"
        else cfg["paths"]["splits"]
        if STAGES[stage] == "prepare"
        else cfg["paths"]["semantic"]
        if STAGES[stage] == "extract"
        else root / "gpu"
        if STAGES[stage] == "gpu-smoke"
        else root
        if STAGES[stage] in ["preflight", "evaluate", "classical"]
        else cfg["paths"]["output"]
    )
    outputs = [
        {"path": p.as_posix(), "file_size": p.stat().st_size, "sha256": file_hash(p)}
        for p in Path(directory).rglob("*")
        if p.is_file()
        and not p.name.endswith(".tmp")
        and p.name
        not in ["input_manifest.json", "output_manifest.json", "stage.log", "failure.json"]
    ]
    if STAGES[stage] == "prepare":
        outputs.extend(
            {"path": p.as_posix(), "file_size": p.stat().st_size, "sha256": file_hash(p)}
            for p in Path(cfg["paths"]["metadata"]).rglob("*")
            if p.is_file() and not p.name.endswith(".tmp")
        )
    # Preflight/evaluation output paths may be explicitly supplied by the caller.
    if "--output" in extra:
        p = Path(extra[list(extra).index("--output") + 1])
        if p.is_file():
            outputs.append(
                {"path": p.as_posix(), "file_size": p.stat().st_size, "sha256": file_hash(p)}
            )
    if not outputs and STAGES[stage] != "preflight":
        raise RuntimeError("Stage returned success without verifiable artifacts")
    write_json(
        complete,
        {
            "input_hash": input_hash,
            "exit_code": 0,
            "outputs": outputs,
            "duration_seconds": time.perf_counter() - started,
            "complete": True,
        },
    )
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args, extra = parser.parse_known_args()
    return run(args.stage, args.config, args.device, args.seed, args.resume, extra)


if __name__ == "__main__":
    raise SystemExit(main())
