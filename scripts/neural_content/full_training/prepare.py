"""Prepare train-scoped resources; Official Dev is never consulted for fitting."""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.neural_content.full_training.common import (
    COUNTS,
    DRIVE,
    GROUPS,
    REPORT,
    ROOT,
    SCOPE_ROOT,
    SPLITS,
    copy_verified,
    immutable_json,
    restore_tree,
    status,
)
from src.features.neural_content_splits import source_signature
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.feature_store import load_catalog, prepare_metadata
from src.models.neural_content.utils import digest, file_hash, read_json, write_json


def fixed_monitor():
    path = REPORT / "monitoring_manifest.json"
    directory = SCOPE_ROOT / "monitoring_validation"
    restore_tree(DRIVE / "resources/monitoring_validation", directory)
    if path.exists():
        assert source_signature(read_json(path)["path"]) == read_json(path)["files"]
        return read_json(path)
    source = read_json(SPLITS / "validation_manifest.json")
    assert source["rows"] == COUNTS["validation"]
    indices = np.sort(np.random.default_rng(42).choice(source["rows"], 10000, replace=False))
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "part-00000.parquet"
    # An interrupted writer has no completion manifest; preserve it for inspection.
    if target.exists():
        target.replace(target.with_suffix(".interrupted-" + str(target.stat().st_mtime_ns)))
    cursor = 0
    writer = None
    try:
        for filename in sorted(Path(source["path"]).glob("*.parquet")):
            for batch in pq.ParquetFile(filename).iter_batches(batch_size=8192):
                a, b = np.searchsorted(indices, [cursor, cursor + len(batch)])
                if b > a:
                    table = pa.Table.from_batches([batch]).take(pa.array(indices[a:b] - cursor))
                    if writer is None:
                        writer = pq.ParquetWriter(target, table.schema, compression="zstd")
                    writer.write_table(table)
                cursor += len(batch)
    finally:
        if writer:
            writer.close()
    manifest = {
        "path": str(directory),
        "rows": 10000,
        "seed": 42,
        "selection_hash": digest(indices.tolist()),
        "source_manifest_hash": digest(source),
        "files": source_signature(directory),
        "purpose": "fixed monitoring only; every epoch contender evaluated on all 431517 before lock",
        "budget": "fixed_monitoring_10000",
    }
    write_json(path, manifest)
    restore_tree(directory, DRIVE / "resources/monitoring_validation")
    return manifest


def prepare_scope(scope):
    directory = SCOPE_ROOT / scope
    persisted = DRIVE / "resources" / scope
    restore_tree(persisted / "metadata", directory / "metadata")
    restore_tree(persisted / "splits", directory / "splits")
    for name in ["lexical.pkl", "C00.pkl"]:
        if not (directory / name).exists() and (persisted / name).exists():
            copy_verified(persisted / name, directory / name)
    catalog, mapping = load_catalog(
        ROOT / "data/raw/mind_large", ROOT / "data/processed/mind_large"
    )
    directory.mkdir(parents=True, exist_ok=True)
    if scope == "internal":
        splits = SPLITS
        indices = np.load(SPLITS / "train_item_indices.npy")
        metadata = directory / "metadata"
        assert read_json(splits / "train_manifest.json")["rows"] == COUNTS["internal_train"]
        assert read_json(splits / "validation_manifest.json")["rows"] == COUNTS["validation"]
        fixed_monitor()
    else:
        # Fit vocabularies on exactly the source exp05 OfficialTrain catalog.
        # No Dev labels are loaded here (Dev file metadata is allowed for row count).
        from src.features.news_content import load_item_mapping

        _, _, first_seen = load_item_mapping(ROOT / "data/processed/mind_large")
        indices = np.flatnonzero(np.asarray(first_seen) == "train").astype(np.int64)
        splits = directory / "splits"
        splits.mkdir(exist_ok=True)
        official = ROOT / "data/processed/mind_large/train/impressions"
        train_manifest = {
            "path": str(official),
            "rows": COUNTS["official_train"],
            "files": source_signature(official),
            "protocol": "all OfficialTrain; fixed epoch budget locked before Dev",
        }
        immutable_json(splits / "train_manifest.json", train_manifest)
        # Needed for component identity; never read as training/early-stop data.
        immutable_json(
            splits / "validation_manifest.json",
            {
                "path": str(SPLITS / "validation"),
                "purpose": "unused during fixed OfficialTrain refit",
                "rows": COUNTS["validation"],
            },
        )
        dev = ROOT / "data/processed/mind_large/dev/impressions"
        immutable_json(
            splits / "dev_manifest.json",
            {
                "path": str(dev),
                "rows": COUNTS["dev"],
                "files": source_signature(dev),
                "purpose": "locked final evaluation only",
            },
        )
        np.save(splits / "train_item_indices.npy", indices)
        counts_file = splits / "train_click_counts.npy"
        if not counts_file.exists():
            counts = np.zeros(len(catalog), dtype=np.int64)
            rows = ImpressionDataset(official)
            assert len(rows) == COUNTS["official_train"]
            for ordinal, row in enumerate(rows.raw_rows()):
                for item, label in zip(row["candidate_item_idxs"], row["labels"], strict=True):
                    if label and 0 <= item < len(counts):
                        counts[item] += 1
                if (ordinal + 1) % 100000 == 0:
                    status(
                        "prepare_official_train_click_counts",
                        progress={"processed": ordinal + 1, "total": len(rows)},
                    )
            np.save(counts_file, counts)
        metadata = directory / "metadata"
        restore_tree(splits, persisted / "splits")
    entity_sources = [
        p
        for p in (ROOT / "data/raw/mind_large").rglob("entity_embedding.vec")
        if "train" in p.parent.name.lower()
    ]
    assert len(entity_sources) == 1, (
        "One actual OfficialTrain pretrained entity vector source required"
    )
    prepare_metadata(catalog, mapping, indices, entity_sources, metadata, resume=True)
    restore_tree(metadata, persisted / "metadata")
    identity = {
        "scope": scope,
        "mapping_hash": mapping,
        "train_indices_hash": digest(indices.tolist()),
        "groups": GROUPS,
        "ngram_range": [1, 2],
    }
    for name in ["C00", "lexical"]:
        path = directory / (name + ".pkl")
        if path.exists():
            with path.open("rb") as stream:
                bundle = pickle.load(stream)
            assert (
                bundle["train_indices_hash"] == identity["train_indices_hash"]
                and bundle["mapping_hash"] == mapping
            )
            continue
        status(f"prepare_{scope}_{name}_vocabularies")
        from src.features.lexical_matching import LexicalMatcher, OriginalContentMatcher

        matcher = (
            OriginalContentMatcher(catalog, indices)
            if name == "C00"
            else LexicalMatcher(catalog, indices)
        )
        if name == "lexical":
            matcher.active_groups = GROUPS
            table = np.load(metadata / "entity_table.npy", mmap_mode="r")
            ids = np.load(metadata / "title_entity_ids.npy", mmap_mode="r")
            matcher.entity_vectors = np.zeros((len(catalog), table.shape[1]), np.float32)
            for start in range(0, len(catalog), 2048):
                block = ids[start : start + 2048]
                matcher.entity_vectors[start : start + len(block)] = table[block].sum(
                    1
                ) / np.maximum((block > 0).sum(1, keepdims=True), 1)
        temporary = path.with_suffix(".pkl.tmp")
        with temporary.open("wb") as stream:
            pickle.dump(dict(identity, config={"ngram_range": [1, 2]}, matcher=matcher), stream)
        temporary.replace(path)
        copy_verified(path, persisted / path.name)
        del matcher
    write_json(
        REPORT / (scope + "_scope.json"),
        dict(
            identity,
            metadata=str(metadata),
            train_click_counts=str(splits / "train_click_counts.npy"),
            catalog_cold_definition="absent from scope train_item_indices; OfficialTrain uses first_seen_split=train",
            zero_click_definition="zero positive candidate labels in this training scope; statistics never ranking inputs",
        ),
    )
    return identity


def prepare_cache(scope, split):
    if split == "dev":
        from scripts.neural_content.full_training.common import locked

        locked()
    from src.features.neural_content_lexical_cache import build_lexical_cache

    directory = SCOPE_ROOT / scope
    splits = SPLITS if scope == "internal" else directory / "splits"
    path = read_json(splits / (split + "_manifest.json"))["path"]
    with (directory / "lexical.pkl").open("rb") as stream:
        matcher = pickle.load(stream)["matcher"]
    identity = {
        "scope": scope,
        "split": split,
        "lexical_sha256": file_hash(directory / "lexical.pkl"),
        "source_files": source_signature(path),
    }
    output = directory / "cache" / split
    persisted = DRIVE / "feature_cache" / scope / split
    output.mkdir(parents=True, exist_ok=True)
    persisted.mkdir(parents=True, exist_ok=True)
    # Restore committed compressed chunks only, then verify every array in builder.
    remote_manifest = persisted / "manifest.json"
    if not (output / "manifest.json").exists() and remote_manifest.exists():
        manifest = read_json(remote_manifest)
        assert manifest["identity"] == identity
        for chunk in manifest["chunks"]:
            archive = persisted / (chunk["directory"] + ".zip")
            expected = read_json(archive.with_suffix(".sha256.json"))["sha256"]
            assert file_hash(archive) == expected
            with zipfile.ZipFile(archive) as z:
                assert z.testzip() is None
                assert all(
                    (output / name).resolve().is_relative_to(output.resolve())
                    for name in z.namelist()
                )
                z.extractall(output)
        for name in manifest.get("index_checksums", {}):
            copy_verified(persisted / name, output / name)
        copy_verified(remote_manifest, output / "manifest.json")

    def boundary(local, relative, manifest):
        if relative:
            existing = persisted / (relative + ".zip")
            record = persisted / (relative + ".sha256.json")
            if existing.exists() and record.exists():
                metadata = read_json(record)
                chunk = next(row for row in manifest["chunks"] if row["directory"] == relative)
                if (
                    metadata.get("array_checksums") == chunk["checksums"]
                    and file_hash(existing) == metadata["sha256"]
                ):
                    write_json(persisted / "manifest.json", manifest)
                    return
            archive = directory / (relative + ".zip")
            with zipfile.ZipFile(
                archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
            ) as z:
                for file in sorted(local.glob("*.npy")):
                    z.write(file, relative + "/" + file.name)
            expected = copy_verified(archive, persisted / archive.name)
            chunk = next(row for row in manifest["chunks"] if row["directory"] == relative)
            write_json(
                persisted / (relative + ".sha256.json"),
                {"sha256": expected, "array_checksums": chunk["checksums"]},
            )
            archive.unlink()
        else:
            for name in manifest["index_checksums"]:
                copy_verified(output / name, persisted / name)
        # Commit manifest last: never reference an unpersisted chunk.
        write_json(persisted / "manifest.json", manifest)

    def progress(processed, total):
        status(
            f"lexical_cache/{scope}/{split}",
            progress={
                "processed_impressions": processed,
                "total_impressions": total,
                "percent": 100 * processed / max(total, 1),
            },
        )

    result = build_lexical_cache(
        ImpressionDataset(path), matcher, output, identity, boundary=boundary, progress=progress
    )
    write_json(REPORT / f"lexical_cache_{scope}_{split}.json", result.manifest)
    return {
        "path": str(output),
        "manifest_sha256": file_hash(output / "manifest.json"),
        "candidate_rows": result.row_count,
    }
