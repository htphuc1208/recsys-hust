"""Lossless, streaming prediction export without a giant matching-feature JSON file."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.models.neural_content.utils import file_hash, write_json


class ColumnarPredictionWriter:
    def __init__(self, manifest_path):
        self.path = Path(manifest_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.alignment = self.path.with_suffix(".alignment.jsonl.gz")
        self.scores = self.path.with_suffix(".scores.f32.gz")
        if any(path.exists() for path in [self.path, self.alignment, self.scores]):
            raise FileExistsError("Prediction export already exists: " + str(self.path))
        self.rows = gzip.open(
            self.alignment.with_name(self.alignment.name + ".tmp"),
            "wt",
            encoding="utf-8",
            compresslevel=3,
        )
        self.values = gzip.open(
            self.scores.with_name(self.scores.name + ".tmp"), "wb", compresslevel=3
        )
        self.count = self.candidates = 0
        self.digest = hashlib.sha256()

    def write_prediction(self, row):
        scores = np.asarray(row["scores"], dtype="<f4")
        if not np.isfinite(scores).all() or len(scores) != len(row["candidate_ids"]):
            raise ValueError("Prediction candidate/score mismatch or nonfinite values")
        alignment = {
            key: row[key] for key in ["impression_id", "user_id", "candidate_ids", "labels"]
        }
        line = json.dumps(alignment, separators=(",", ":"), ensure_ascii=False) + "\n"
        self.digest.update(line.encode("utf-8"))
        self.rows.write(line)
        self.values.write(scores.tobytes())
        self.count += 1
        self.candidates += len(scores)

    def close(self):
        self.rows.close()
        self.values.close()
        for path in [self.alignment, self.scores]:
            path.with_name(path.name + ".tmp").replace(path)
        write_json(
            self.path,
            {
                "format": "aligned-content-predictions-v1",
                "impressions": self.count,
                "candidate_occurrences": self.candidates,
                "scores_dtype": "little-endian float32",
                "alignment_sha256": self.digest.hexdigest(),
                "files": {
                    path.name: {"bytes": path.stat().st_size, "sha256": file_hash(path)}
                    for path in [self.alignment, self.scores]
                },
                "semantics": "All candidates in original impression order; no score rounding or candidate filtering",
            },
        )


def iter_predictions(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    else:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["format"] != "aligned-content-predictions-v1":
            raise ValueError("Unknown prediction format")
        alignment = next(name for name in manifest["files"] if name.endswith(".jsonl.gz"))
        values = next(name for name in manifest["files"] if name.endswith(".f32.gz"))
        count = candidates = 0
        with (
            gzip.open(path.parent / alignment, "rt", encoding="utf-8") as rows,
            gzip.open(path.parent / values, "rb") as scores,
        ):
            for line in rows:
                row = json.loads(line)
                size = len(row["candidate_ids"])
                raw = scores.read(4 * size)
                if len(raw) != 4 * size:
                    raise ValueError("Truncated prediction scores")
                row["scores"] = np.frombuffer(raw, dtype="<f4").astype(np.float64).tolist()
                count += 1
                candidates += size
                yield row
            if scores.read(1):
                raise ValueError("Unexpected extra prediction scores")
        if count != manifest["impressions"] or candidates != manifest["candidate_occurrences"]:
            raise ValueError("Prediction export coverage mismatch")
