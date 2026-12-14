"""Last observed train day holdout, preserving the original impression schema."""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from src.models.neural_content.utils import digest, file_hash, read_json, write_json


def source_signature(path):
    path = Path(path)
    return [
        {"name": p.name, "size": p.stat().st_size, "sha256": file_hash(p)}
        for p in sorted(path.glob("*.parquet"))
    ]


def prepare_splits(processed_root, output, resume=False):
    processed_root, output = Path(processed_root), Path(output)
    source = processed_root / "train/impressions"
    signatures = source_signature(source)
    if not signatures:
        raise FileNotFoundError(source)
    signature = digest(signatures)
    done = output / "split_integrity.json"
    if done.exists():
        state = read_json(done)
        if resume and state["source_hash"] == signature:
            for split in ["train", "validation", "dev"]:
                manifest = read_json(output / f"{split}_manifest.json")
                if split != "dev" and source_signature(output / split) != manifest["files"]:
                    raise ValueError("Split artifact checksum mismatch")
            return state
        raise FileExistsError("Split output exists; use --resume with identical source.")
    if any((output / s).exists() for s in ["train", "validation"]):
        raise FileExistsError("Partial split output found; use a fresh output directory.")
    output.mkdir(parents=True, exist_ok=True)
    dataset = ds.dataset(str(source), format="parquet")
    days = Counter()
    for batch in dataset.to_batches(columns=["timestamp"], batch_size=65536):
        for day in pc.strftime(batch.column(0), format="%Y-%m-%d").to_pylist():
            days[day] += 1
    if len(days) < 2:
        raise ValueError("At least two observed train dates required for a temporal holdout.")
    cutoff = datetime.fromisoformat(max(days))
    cutoff_scalar = pa.scalar(cutoff, type=dataset.schema.field("timestamp").type)
    n_items = ds.dataset(str(processed_root / "mappings/items"), format="parquet").count_rows()
    fit_items, fit_users, seen_ids, counts = set(), set(), set(), np.zeros(n_items, dtype=np.int64)
    manifests = {}
    for split, condition in [
        ("train", ds.field("timestamp") < cutoff_scalar),
        ("validation", ds.field("timestamp") >= cutoff_scalar),
    ]:
        directory = output / split
        directory.mkdir()
        total = 0
        id_hash = hashlib.sha256()
        minimum, maximum = None, None
        for part, batch in enumerate(dataset.to_batches(filter=condition, batch_size=32768)):
            data = batch.to_pydict()
            for i, iid in enumerate(data["impression_id"]):
                if iid in seen_ids:
                    raise ValueError(f"Duplicate or overlapping impression ID: {iid}")
                seen_ids.add(iid)
                id_hash.update(f"{iid}\n".encode())
                if split == "train":
                    fit_users.add(int(data["user_idx"][i]))
                    fit_items.update(x for x in data["history_item_idxs"][i] if 0 <= x < n_items)
                    fit_items.update(x for x in data["candidate_item_idxs"][i] if 0 <= x < n_items)
                    for item, label in zip(
                        data["candidate_item_idxs"][i], data["labels"][i], strict=False
                    ):
                        if label == 1 and 0 <= item < n_items:
                            counts[item] += 1
            times = data["timestamp"]
            if times:
                lo, hi = min(times), max(times)
                minimum = min(minimum, lo) if minimum else lo
                maximum = max(maximum, hi) if maximum else hi
            pq.write_table(
                pa.Table.from_batches([batch]),
                directory / f"part-{part:05d}.parquet",
                compression="zstd",
            )
            total += batch.num_rows
        manifest = {
            "split": split,
            "path": (output / split).as_posix(),
            "rows": total,
            "source_hash": signature,
            "source_files": signatures,
            "cutoff": cutoff.isoformat(),
            "timestamp_min": minimum.isoformat(),
            "timestamp_max": maximum.isoformat(),
            "impression_ids_hash": id_hash.hexdigest(),
            "files": source_signature(directory),
            "protocol": "last observed official-train date held out; no online history augmentation",
        }
        manifests[split] = manifest
        write_json(output / f"{split}_manifest.json", manifest)
        print(f"{split}: {total:,} impressions", flush=True)
    dev_path = processed_root / "dev/impressions"
    dev = {
        "split": "dev",
        "path": dev_path.as_posix(),
        "rows": ds.dataset(str(dev_path), format="parquet").count_rows(),
        "purpose": "final evaluation only; not model selection",
        "files": source_signature(dev_path),
    }
    write_json(output / "dev_manifest.json", dev)
    np.save(output / "train_item_indices.npy", np.array(sorted(fit_items), dtype=np.int64))
    np.save(output / "train_user_indices.npy", np.array(sorted(fit_users), dtype=np.int64))
    np.save(output / "train_click_counts.npy", counts)
    result = {
        "source_hash": signature,
        "disjoint": True,
        "duplicate_impressions": 0,
        "chronological": manifests["train"]["timestamp_max"]
        < manifests["validation"]["timestamp_min"],
        "official_dev_untouched": True,
        "observed_dates": dict(sorted(days.items())),
        "reason": "Six observed days: first five train, last validation."
        if len(days) == 6
        else f"{len(days)} observed days: hold out the last observed day.",
        "train_fit_items": len(fit_items),
        "train_fit_users": len(fit_users),
        "artifact_hashes": {p.name: file_hash(p) for p in output.glob("*.npy")},
    }
    write_json(done, result)
    write_json(
        output / "split_statistics.json",
        dict(result, rows={s: m["rows"] for s, m in manifests.items()}, dev_rows=dev["rows"]),
    )
    return result
