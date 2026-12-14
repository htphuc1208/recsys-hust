"""Fixed, stratified impression subsets; no candidate-level table in memory."""

from __future__ import annotations

import hashlib
import heapq
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.features.neural_content_splits import source_signature
from src.models.neural_content.utils import digest, read_json, write_json

BUDGETS = {
    "tiny": (128, 64),
    "real_smoke": (1000, 500),
    "benchmark": (10000, 2000),
    "pilot_1": (50000, 5000),
    "pilot_2": (200000, 20000),
    "full": (None, None),
}


def budget_settings(config):
    settings = dict(config.get("experiment_budget", {"mode": "full"}))
    mode = settings.get("mode", "full")
    if mode == "pilot":
        mode = "pilot_1"
    if mode not in BUDGETS:
        raise ValueError(f"Unknown experiment budget: {mode}")
    a, b = BUDGETS[mode]
    settings.update(mode=mode, sampling_seed=settings.get("sampling_seed", 42))
    settings.setdefault("max_train_impressions", a)
    settings.setdefault("max_validation_impressions", b)
    for key in ["max_train_impressions", "max_validation_impressions", "max_optimizer_steps"]:
        if settings.get(key) is not None and int(settings[key]) < 1:
            raise ValueError(f"{key} must be positive or null")
    return settings


def stratum(row):
    def bucket(value, bounds):
        return int(np.searchsorted(bounds, value, side="left"))

    h = len(row.get("history_item_idxs", row.get("history_ids", [])))
    c = len(row.get("candidate_item_idxs", row.get("candidate_ids", [])))
    labels = row.get("labels")
    if labels is None:
        raise ValueError("Budget preparation accepts labeled internal splits only")
    timestamp = row["timestamp"]
    date = str(timestamp)[:10]
    return f"{date}|h{bucket(h, [0, 5, 20, 50, 100])}|c{bucket(c, [5, 20, 50, 100, 200])}|p{bucket(sum(labels), [0, 1, 2])}"


def quotas(counts, target):
    total = sum(counts.values())
    target = total if target is None else min(int(target), total)
    if not total:
        raise ValueError("Cannot sample empty split")
    allocation = {key: value * target // total for key, value in counts.items()}
    remaining = target - sum(allocation.values())
    order = sorted(counts, key=lambda key: (-(counts[key] * target % total), key))
    for key in order[:remaining]:
        allocation[key] += 1
    return allocation


def index_rows(source, seed):
    """Arrow reductions avoid converting every candidate/history element to Python."""
    ordinal = 0
    columns = ["impression_id", "timestamp", "history_item_idxs", "candidate_item_idxs", "labels"]
    for path in sorted(Path(source).glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
            table = pa.Table.from_batches([batch]).combine_chunks()
            hist = np.searchsorted(
                [0, 5, 20, 50, 100],
                pc.list_value_length(table["history_item_idxs"]).to_numpy(),
                side="left",
            )
            cand = np.searchsorted(
                [5, 20, 50, 100, 200],
                pc.list_value_length(table["candidate_item_idxs"]).to_numpy(),
                side="left",
            )
            labels = table["labels"].chunk(0)
            if labels.null_count:
                raise ValueError("Budget preparation requires labels")
            offsets = labels.offsets.to_numpy()
            prefix = np.r_[0, np.cumsum(labels.values.to_numpy(), dtype=np.int64)]
            positives = prefix[offsets[1:]] - prefix[offsets[:-1]]
            clicks = np.searchsorted([0, 1, 2], positives, side="left")
            dates = pc.strftime(table["timestamp"], format="%Y-%m-%d").to_pylist()
            ids = table["impression_id"].to_pylist()
            for i, iid in enumerate(ids):
                key = f"{dates[i]}|h{hist[i]}|c{cand[i]}|p{clicks[i]}"
                priority = int.from_bytes(
                    hashlib.blake2b(f"{seed}:{iid}".encode(), digest_size=8).digest(), "little"
                )
                yield {"ordinal": ordinal, "stratum": key, "priority": priority}
                ordinal += 1


def build_index(source, output, seed, resume):
    output.mkdir(parents=True, exist_ok=True)
    identity = digest({"files": source_signature(source), "seed": seed, "version": "strata-v1"})
    manifest = output / "manifest.json"
    if manifest.exists() and resume:
        saved = read_json(manifest)
        if saved["identity"] != identity:
            raise ValueError("Budget source/index identity mismatch")
        if source_signature(output) != saved["files"]:
            raise ValueError("Budget index checksum mismatch")
        return saved
    if manifest.exists():
        raise FileExistsError(manifest)
    schema = pa.schema(
        [("ordinal", pa.int64()), ("stratum", pa.string()), ("priority", pa.uint64())]
    )
    tmp = output / "index.tmp"
    counts = Counter()
    buffer = []
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for row in index_rows(source, seed):
            counts[row["stratum"]] += 1
            buffer.append(row)
            if len(buffer) >= 8192:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                buffer = []
            if row["ordinal"] and row["ordinal"] % 250000 == 0:
                print(f"Budget index: {row['ordinal']:,} impressions", flush=True)
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
    tmp.replace(output / "index.parquet")
    saved = {
        "identity": identity,
        "rows": sum(counts.values()),
        "strata": dict(counts),
        "files": source_signature(output),
    }
    write_json(manifest, saved)
    return saved


def prepare_budgets(split_root, output, requests, seed=42, resume=False):
    """Build several budgets in one source scan; requests={name:(train,val)}."""
    split_root, output = Path(split_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifests = {
        name: {
            "mode": name,
            "sampling_seed": seed,
            "splits": {},
            "protocol": "fixed proportional strata: date/history/candidates/clicks; priority sampling v1",
        }
        for name in requests
    }
    pending = {}
    for name, limits in requests.items():
        target = output / name / "manifest.json"
        if target.exists():
            if not resume:
                raise FileExistsError(target)
            saved = read_json(target)
            if saved["sampling_seed"] != seed or saved["requested_limits"] != list(limits):
                raise ValueError("Budget request identity mismatch")
            for split, m in saved["splits"].items():
                if (
                    source_signature(m["path"]) != m["files"]
                    or digest(read_json(split_root / f"{split}_manifest.json"))
                    != m["source_manifest_hash"]
                ):
                    raise ValueError("Budget source/artifact checksum mismatch")
            manifests[name] = saved
        else:
            pending[name] = limits
    if not pending:
        return manifests
    for split, limit_index in [("train", 0), ("validation", 1)]:
        source_manifest = read_json(split_root / f"{split}_manifest.json")
        source = Path(source_manifest["path"])
        index_dir = output / "_index" / f"seed_{seed}" / split
        index = build_index(source, index_dir, seed, resume)
        allocations = {
            name: quotas(index["strata"], limits[limit_index]) for name, limits in pending.items()
        }
        largest = {key: max(q[key] for q in allocations.values()) for key in index["strata"]}
        heaps = {key: [] for key, k in largest.items() if k}
        for batch in pq.ParquetFile(index_dir / "index.parquet").iter_batches(batch_size=16384):
            for row in batch.to_pylist():
                key = row["stratum"]
                limit = largest[key]
                if not limit:
                    continue
                item = (-row["priority"], -row["ordinal"])
                heap = heaps[key]
                if len(heap) < limit:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
        selections = {name: [] for name in pending}
        for key, heap in heaps.items():
            ranked = sorted((-a, -b) for a, b in heap)
            for name, allocation in allocations.items():
                selections[name].extend(ordinal for _, ordinal in ranked[: allocation[key]])
        selected = {
            name: np.array(sorted(values), dtype=np.int64) for name, values in selections.items()
        }
        writers = {}
        counts = dict.fromkeys(pending, 0)
        try:
            ordinal = 0
            for source_file in sorted(source.glob("*.parquet")):
                for batch in pq.ParquetFile(source_file).iter_batches(batch_size=8192):
                    for name, indices in selected.items():
                        a, b = np.searchsorted(indices, [ordinal, ordinal + batch.num_rows])
                        if a == b:
                            continue
                        table = pa.Table.from_batches([batch]).take(
                            pa.array(indices[a:b] - ordinal)
                        )
                        if name not in writers:
                            directory = output / name / split
                            directory.mkdir(parents=True, exist_ok=True)
                            writers[name] = pq.ParquetWriter(
                                directory / "part-00000.parquet", table.schema, compression="zstd"
                            )
                        writers[name].write_table(table)
                        counts[name] += table.num_rows
                    ordinal += batch.num_rows
        finally:
            for writer in writers.values():
                writer.close()
        for name in pending:
            directory = output / name / split
            manifests[name]["splits"][split] = {
                "path": directory.as_posix(),
                "rows": counts[name],
                "source_manifest_hash": digest(source_manifest),
                "files": source_signature(directory),
                "selection_hash": digest(selected[name].tolist()),
                "strata": allocations[name],
                "source_rows": index["rows"],
            }
            print(f"Budget {name}/{split}: {counts[name]:,} fixed impressions", flush=True)
    for name, limits in pending.items():
        manifests[name]["requested_limits"] = list(limits)
        write_json(output / name / "manifest.json", manifests[name])
    return manifests


def resolve_budget(config, split):
    settings = budget_settings(config)
    root = Path(config["paths"]["splits"])
    original = read_json(root / f"{split}_manifest.json")
    if split == "dev" or settings["mode"] == "full":
        return original
    path = (
        Path(config["paths"].get("budgets", root / "budgets"))
        / f"seed_{settings['sampling_seed']}"
        / settings["mode"]
        / "manifest.json"
    )
    manifest = read_json(path)
    expected = [settings["max_train_impressions"], settings["max_validation_impressions"]]
    if (
        manifest["requested_limits"] != expected
        or manifest["sampling_seed"] != settings["sampling_seed"]
    ):
        raise ValueError("Fixed budget manifest/config mismatch")
    selected = manifest["splits"][split]
    if (
        selected["source_manifest_hash"] != digest(original)
        or source_signature(selected["path"]) != selected["files"]
    ):
        raise ValueError("Budget source/artifact checksum mismatch")
    return dict(selected, budget=settings["mode"], budget_manifest_hash=digest(manifest))
