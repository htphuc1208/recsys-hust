from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from src.models.neural_content.utils import digest, file_hash, write_json


def atomic_save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def capture_random(device):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_random(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def compatibility_hash(config):
    return digest(
        {
            k: config.get(k)
            for k in [
                "model",
                "training",
                "semantic_encoder",
                "seed",
                "loss",
                "lexical",
                "entities",
                "device",
                "feature_store",
                "experiment_budget",
                "data_protocol",
            ]
        }
    )


def load_checkpoint(path, device="cpu"):
    # Only load locally created trusted training artifacts (optimizer/RNG need pickle).
    return torch.load(path, map_location=device, weights_only=False)


_VERIFIED_SYNC_FILES = {}


def sync_artifacts(source, destination, retain_step_checkpoints=None, cache_verified_files=False):
    """Copy changed complete files; publish checksum inventory last at boundaries."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents:
        raise ValueError("Persistence destination must be outside source artifact tree")
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint sync: {source} -> {destination}", flush=True)
    if retain_step_checkpoints is not None:
        source_steps = {p.name for p in source.glob("step_*.pt")}
        for old in destination.glob("step_*.pt"):
            if old.name not in source_steps:
                old.unlink()
    inventory = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        relative = path.relative_to(source)
        target = destination / relative
        key = (str(path), str(target))

        def signature(file):
            stat = file.stat()
            return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

        signatures = (signature(path), signature(target)) if target.exists() else None
        cached = _VERIFIED_SYNC_FILES.get(key) if cache_verified_files else None
        if cached and signatures == cached[0]:
            inventory.append(
                {"path": relative.as_posix(), "file_size": path.stat().st_size, "sha256": cached[1]}
            )
            continue
        checksum = file_hash(path)
        if (
            not target.exists()
            or target.stat().st_size != path.stat().st_size
            or file_hash(target) != checksum
        ):
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            shutil.copyfile(path, tmp)
            if file_hash(tmp) != checksum:
                raise OSError(f"Artifact copy corrupted: {relative}")
            os.replace(tmp, target)
        if cache_verified_files:
            _VERIFIED_SYNC_FILES[key] = ((signature(path), signature(target)), checksum)
        inventory.append(
            {"path": relative.as_posix(), "file_size": path.stat().st_size, "sha256": checksum}
        )
    write_json(destination / "persistence_manifest.json", {"complete": True, "files": inventory})
    print(f"Checkpoint sync complete: {len(inventory)} files verified", flush=True)
    return inventory
