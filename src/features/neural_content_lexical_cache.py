"""Chunked, resumable content-feature cache for full-data ranking.

Candidate positions select precomputed content vectors after training negatives are
sampled. No impression/candidate ID or position is included in ranking features.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import numpy as np

from src.models.neural_content.utils import file_hash, read_json, write_json


class LexicalFeatureCache:
    def __init__(self, root, *, allow_partial=False, max_open_chunks=3):
        self.root = Path(root)
        self.manifest = read_json(self.root / "manifest.json")
        if not allow_partial and not self.manifest["complete"]:
            raise ValueError("Lexical feature cache incomplete: " + str(root))
        self.chunks = self.manifest["chunks"]
        self.starts = [row["candidate_start"] for row in self.chunks]
        self.row_count = sum(row["candidate_rows"] for row in self.chunks)
        self.impression_count = sum(row["impressions"] for row in self.chunks)
        self.feature_count = len(self.manifest["feature_names"])
        self._open = OrderedDict()
        self.max_open_chunks = max_open_chunks
        self.ids = None
        self.order = None
        self.offsets = None
        if self.manifest["complete"]:
            for name, expected in self.manifest.get("index_checksums", {}).items():
                if file_hash(self.root / name) != expected:
                    raise ValueError("Lexical index checksum mismatch: " + name)
            self.ids = np.load(self.root / "sorted_impression_ids.npy", mmap_mode="r")
            self.order = np.load(self.root / "sorted_impression_ordinals.npy", mmap_mode="r")
            self.offsets = np.load(self.root / "impression_offsets.npy", mmap_mode="r")

    def _arrays(self, index):
        if index not in self._open:
            path = self.root / self.chunks[index]["directory"]
            self._open[index] = {
                name: np.load(path / (name + ".npy"), mmap_mode="r")
                for name in ["features", "labels", "groups", "impression_ids"]
            }
        value = self._open.pop(index)
        self._open[index] = value
        while len(self._open) > self.max_open_chunks:
            self._open.popitem(last=False)
        return value

    def rows(self, selection):
        if isinstance(selection, (int, np.integer)):
            if selection < 0 or selection >= self.row_count:
                raise IndexError(selection)
            index = bisect_right(self.starts, int(selection)) - 1
            return np.array(
                self._arrays(index)["features"][int(selection) - self.starts[index]], copy=True
            )
        if isinstance(selection, slice):
            start, stop, step = selection.indices(self.row_count)
            if step != 1:
                return self.rows(np.arange(start, stop, step))
            result = np.empty((max(0, stop - start), self.feature_count), dtype=np.float32)
            cursor = start
            while cursor < stop:
                index = bisect_right(self.starts, cursor) - 1
                end = min(stop, self.starts[index] + self.chunks[index]["candidate_rows"])
                result[cursor - start : end - start] = self._arrays(index)["features"][
                    cursor - self.starts[index] : end - self.starts[index]
                ]
                cursor = end
            return result
        selected = np.asarray(selection, dtype=np.int64)
        result = np.empty((len(selected), self.feature_count), dtype=np.float32)
        chunks = np.searchsorted(self.starts, selected, side="right") - 1
        if np.any((selected < 0) | (selected >= self.row_count)):
            raise IndexError("Feature row outside cache")
        for index in np.unique(chunks):
            take = np.flatnonzero(chunks == index)
            result[take] = self._arrays(int(index))["features"][selected[take] - self.starts[index]]
        return result

    def impression(self, impression_id, candidate_positions):
        if self.ids is None:
            raise ValueError("Impression lookup requires a complete lexical cache")
        index = int(np.searchsorted(self.ids, int(impression_id)))
        if index >= len(self.ids) or self.ids[index] != int(impression_id):
            raise KeyError(impression_id)
        ordinal = int(self.order[index])
        start, end = map(int, self.offsets[ordinal : ordinal + 2])
        selected = np.asarray(candidate_positions, dtype=np.int64)
        if np.any((selected < 0) | (selected >= end - start)):
            raise ValueError("Cached candidate alignment mismatch")
        return self.rows(start + selected)

    def labels_and_groups(self):
        labels = np.lib.format.open_memmap(
            self.root / "all_labels.npy", mode="w+", dtype=np.float32, shape=(self.row_count,)
        )
        groups = np.empty(self.impression_count, dtype=np.int32)
        candidate = impression = 0
        for index, row in enumerate(self.chunks):
            arrays = self._arrays(index)
            labels[candidate : candidate + row["candidate_rows"]] = arrays["labels"]
            groups[impression : impression + row["impressions"]] = arrays["groups"]
            candidate += row["candidate_rows"]
            impression += row["impressions"]
        labels.flush()
        return labels, groups

    def lightgbm_sequence(self):
        from lightgbm import Sequence

        cache = self

        class BoundedSequence(Sequence):
            batch_size = 16384

            def __len__(self):
                return cache.row_count

            def __getitem__(self, selection):
                # Native Sequence sampling accepts double precision without a full copy.
                return cache.rows(selection).astype(np.float64, copy=False)

        return BoundedSequence()


def build_lexical_cache(
    dataset, matcher, output, identity, *, chunk_impressions=5000, boundary=None, progress=None
):
    """Publish each chunk only after arrays are flushed and checksummed."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    expected = {
        "identity": identity,
        "feature_names": list(matcher.names),
        "history_limit": dataset.max_history_length,
        "deduplicate": dataset.deduplicate_history,
        "dataset_key": str(dataset.path.resolve()),
    }
    if path.exists():
        manifest = read_json(path)
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("Lexical cache scope/config identity mismatch")
        for chunk_index, chunk in enumerate(manifest["chunks"]):
            for filename, checksum in chunk["checksums"].items():
                if file_hash(output / chunk["directory"] / filename) != checksum:
                    raise ValueError("Lexical cache chunk corrupted")
            if boundary:
                replay = dict(
                    manifest,
                    complete=False,
                    chunks=manifest["chunks"][: chunk_index + 1],
                    completed_impressions=sum(
                        row["impressions"] for row in manifest["chunks"][: chunk_index + 1]
                    ),
                )
                replay.pop("index_checksums", None)
                boundary(output / chunk["directory"], chunk["directory"], replay)
        if manifest["complete"]:
            if boundary:
                boundary(output, None, manifest)
            return LexicalFeatureCache(output)
    else:
        manifest = dict(
            expected,
            complete=False,
            chunks=[],
            completed_impressions=0,
            total_impressions=len(dataset),
        )
        write_json(path, manifest)
    start = manifest["completed_impressions"]
    candidate_start = sum(row["candidate_rows"] for row in manifest["chunks"])
    iterator = iter(dataset.raw_rows(start))
    done = False
    from numpy.random import default_rng

    rng = default_rng(0)
    # training=False/all-candidate preparation consumes no sampling randomness.
    assert not dataset.training and dataset.negative_samples == "all"
    while not done:
        rows = []
        for _ in range(chunk_impressions):
            try:
                raw = next(iterator)
            except StopIteration:
                done = True
                break
            rows.append(dataset.prepare_row(raw, rng))
        if not rows:
            break
        values = []
        labels = []
        groups = []
        ids = []
        for index, row in enumerate(rows):
            feature = matcher.features(row["history_ids"], row["candidate_ids"])
            if (
                feature.shape != (len(row["candidate_ids"]), len(matcher.names))
                or not np.isfinite(feature).all()
            ):
                raise ValueError("Invalid lexical features")
            values.append(feature)
            labels.extend(row["labels"])
            groups.append(len(feature))
            ids.append(int(row["impression_id"]))
            if progress and (index + 1) % 1000 == 0:
                progress(start + index + 1, len(dataset))
        index = len(manifest["chunks"])
        relative = f"chunk_{index:06d}"
        directory = output / relative
        directory.mkdir(exist_ok=True)
        arrays = {
            "features": np.concatenate(values),
            "labels": np.asarray(labels, dtype=np.float32),
            "groups": np.asarray(groups, dtype=np.int32),
            "impression_ids": np.asarray(ids, dtype=np.int64),
        }
        for name, array in arrays.items():
            temporary = directory / (name + ".npy.tmp")
            with temporary.open("wb") as stream:
                np.save(stream, array, allow_pickle=False)
            temporary.replace(directory / (name + ".npy"))
        manifest["chunks"].append(
            {
                "directory": relative,
                "impression_start": start,
                "impressions": len(rows),
                "candidate_start": candidate_start,
                "candidate_rows": len(labels),
                "checksums": {
                    name + ".npy": file_hash(directory / (name + ".npy")) for name in arrays
                },
            }
        )
        start += len(rows)
        candidate_start += len(labels)
        manifest["completed_impressions"] = start
        write_json(path, manifest)
        if boundary:
            boundary(directory, relative, manifest)
        if progress:
            progress(start, len(dataset))
    assert start == len(dataset)
    all_ids = np.concatenate(
        [np.load(output / row["directory"] / "impression_ids.npy") for row in manifest["chunks"]]
    )
    all_groups = np.concatenate(
        [np.load(output / row["directory"] / "groups.npy") for row in manifest["chunks"]]
    )
    order = np.argsort(all_ids, kind="stable")
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError("Duplicate cached impression IDs")
    np.save(output / "sorted_impression_ids.npy", all_ids[order], allow_pickle=False)
    np.save(output / "sorted_impression_ordinals.npy", order.astype(np.int32), allow_pickle=False)
    np.save(
        output / "impression_offsets.npy",
        np.r_[0, np.cumsum(all_groups, dtype=np.int64)],
        allow_pickle=False,
    )
    # Moments use feature values only, never labels, and are fitted on train cache only.
    if identity.get("split") == "train":
        sums = np.zeros(len(matcher.names), dtype=np.float64)
        squares = sums.copy()
        for chunk in manifest["chunks"]:
            values = np.load(output / chunk["directory"] / "features.npy", mmap_mode="r")
            for start in range(0, len(values), 16384):
                block = values[start : start + 16384].astype(np.float64)
                sums += block.sum(0)
                squares += (block * block).sum(0)
        mean = sums / max(candidate_start, 1)
        scale = np.sqrt(np.maximum(0, squares / max(candidate_start, 1) - mean * mean))
        manifest.update(
            feature_mean=mean.tolist(), feature_scale=np.where(scale < 1e-6, 1, scale).tolist()
        )
    manifest.update(
        complete=True,
        candidate_rows=candidate_start,
        index_checksums={
            name: file_hash(output / name)
            for name in [
                "sorted_impression_ids.npy",
                "sorted_impression_ordinals.npy",
                "impression_offsets.npy",
            ]
        },
    )
    write_json(path, manifest)
    if boundary:
        boundary(output, None, manifest)
    return LexicalFeatureCache(output)


class CachedLexicalFeatures:
    """Identical raw content features; optional train-fitted scaling for an MLP."""

    def __init__(self, matcher, paths, *, normalization_path=None, expected_lexical_hash=None):
        self.matcher = matcher
        self.names = list(matcher.names)
        self.caches = {}
        for path in paths:
            cache = LexicalFeatureCache(path)
            if cache.manifest["feature_names"] != self.names:
                raise ValueError("Cached lexical feature schema differs")
            if (
                expected_lexical_hash
                and cache.manifest["identity"]["lexical_sha256"] != expected_lexical_hash
            ):
                raise ValueError("Cached lexical vocabulary/statistics differ")
            if cache.manifest["history_limit"] != matcher.max_history:
                raise ValueError("Cached history preprocessing differs")
            self.caches[cache.manifest["dataset_key"]] = cache
        self.mean = self.scale = None
        self.normalization_path = normalization_path
        if normalization_path:
            train = read_json(Path(normalization_path) / "manifest.json")
            if train["identity"].get("split") != "train":
                raise ValueError("Lexical normalization must be fitted on train only")
            if (
                expected_lexical_hash
                and train["identity"]["lexical_sha256"] != expected_lexical_hash
            ):
                raise ValueError("Normalization vocabulary differs")
            self.mean = np.asarray(train["feature_mean"], dtype=np.float32)
            self.scale = np.asarray(train["feature_scale"], dtype=np.float32)

    def _normalize(self, values):
        return (
            ((values - self.mean) / self.scale).astype(np.float32)
            if self.mean is not None
            else values
        )

    def features_for_row(self, row):
        cache = self.caches.get(row.get("_dataset_key"))
        if cache is None:
            return self.features(row["history_ids"], row["candidate_ids"])
        values = cache.impression(row["impression_id"], row["candidate_positions"])
        return self._normalize(values)

    def features(self, history, candidates):
        return self._normalize(self.matcher.features(history, candidates))
