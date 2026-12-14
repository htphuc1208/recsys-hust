from __future__ import annotations

import hashlib
import json
import os
import random
import threading
from pathlib import Path

import numpy as np


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def file_hash(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # CPU verification never initializes CUDA.


def configure_device_protocol(config):
    """Opt-in deterministic CUDA setup, before seeding or initializing CUDA."""
    import torch

    if not config.get("device", {}).get("deterministic", False):
        return
    workspace = ":4096:8"
    if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != workspace:
        raise RuntimeError("Set deterministic CUDA protocol before CUDA initialization")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_device(device):
    import torch

    value = torch.device(device)
    if value.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; CPU fallback is disabled.")
    return value


def ordered_history(history, maximum=None, deduplicate=True):
    """Retain latest occurrence, preserving relative order; no timestamp inference."""
    items = list(history)
    if deduplicate:
        seen = set()
        kept = []
        for item in reversed(items):
            if item not in seen:
                seen.add(item)
                kept.append(item)
        items = kept[::-1]
    return items[-maximum:] if maximum else items
