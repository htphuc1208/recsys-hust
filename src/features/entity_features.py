"""Entity parsing with explicit missing-vector and missing-metadata masks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def parse_entities(raw, strict=True):
    try:
        values = json.loads(raw or "[]") if isinstance(raw, str) else (raw or [])
        if not isinstance(values, list) or any(not isinstance(v, dict) for v in values):
            raise ValueError("Entities must be a JSON array of objects")
    except (ValueError, TypeError):
        if strict:
            raise ValueError("Invalid entity JSON") from None
        return []
    result = []
    for value in values:
        if not isinstance(value.get("WikidataId"), str) or not value["WikidataId"]:
            continue
        conf = value.get("Confidence")
        valid_conf = isinstance(conf, (int, float)) and np.isfinite(conf)
        offsets = value.get("OccurrenceOffsets", [])
        if not isinstance(offsets, list):
            offsets = []
        offsets = [x for x in offsets if isinstance(x, (int, float)) and np.isfinite(x) and x >= 0]
        result.append(
            {
                "id": value["WikidataId"],
                "label": value.get("Label") or "",
                "type": value.get("Type") or "",
                "confidence": float(np.clip(conf, 0, 1)) if valid_conf else 0.0,
                "confidence_mask": valid_conf,
                "offsets": offsets,
                "surface_forms": value.get("SurfaceForms")
                if isinstance(value.get("SurfaceForms"), list)
                else [],
            }
        )
    return result


def load_vectors(paths, needed=None):
    vectors = {}
    dimension = None
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                parts = line.split()
                if not parts or (needed is not None and parts[0] not in needed):
                    continue
                vector = np.asarray(parts[1:], dtype=np.float32)
                if not np.isfinite(vector).all():
                    raise ValueError(f"Nonfinite entity vector: {parts[0]}")
                dimension = dimension or len(vector)
                if len(vector) != dimension:
                    raise ValueError("Inconsistent entity vector dimensions")
                vectors.setdefault(parts[0], vector)
    return vectors, dimension or 100


def entity_arrays(entities, vectors, type_vocab, maximum, text_length, source):
    dim = len(next(iter(vectors.values()))) if vectors else 100
    result = {
        "vectors": np.zeros((maximum, dim), np.float32),
        "vector_mask": np.zeros(maximum, bool),
        "mask": np.zeros(maximum, bool),
        "types": np.zeros(maximum, np.int64),
        "sources": np.zeros(maximum, np.int64),
        "metadata": np.zeros((maximum, 6), np.float32),
    }
    for i, entity in enumerate(entities[:maximum]):
        result["mask"][i] = True
        result["types"][i] = type_vocab.get(entity["type"], 1)
        result["sources"][i] = source
        offsets = entity["offsets"]
        result["metadata"][i] = [
            entity["confidence"],
            bool(entity["confidence_mask"]),
            min(offsets) / max(1, text_length) if offsets else 0.0,
            bool(offsets),
            np.log1p(len(offsets)),
            bool(entity["type"]),
        ]
        if entity["id"] in vectors:
            result["vectors"][i] = vectors[entity["id"]]
            result["vector_mask"][i] = True
    return result
