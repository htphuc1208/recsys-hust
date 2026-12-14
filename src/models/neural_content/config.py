from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


def merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = merge(result.get(key, {}), value) if isinstance(value, dict) else value
    return result


def load_config(path, _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError("Cyclic config inheritance")
    seen.add(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = config.pop("extends", None)
    if parent:
        config = merge(load_config(path.parent / parent, seen), config)
    seen.remove(path)
    if config.get("training", {}).get("negative_samples", "all") not in ["all", 4, 10, 20]:
        raise ValueError("negative_samples must be 4, 10, 20 or all")
    if config.get("device", {}).get("precision", "fp16") not in ["fp16", "fp32"]:
        raise ValueError("Only FP16/FP32 supported; T4 does not default to BF16")
    if not config.get("evaluation", {}).get("use_all_candidates", True):
        raise ValueError("Evaluation must use all candidates")
    return config
