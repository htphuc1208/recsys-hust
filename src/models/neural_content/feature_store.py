"""Memory-mapped original-index features, with train-scope metadata vocabularies."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from src.features.entity_features import load_vectors, parse_entities
from src.features.news_content import load_item_mapping
from src.features.semantic_embeddings import SemanticCache, semantic_identity, text_fields
from src.models.neural_content.utils import digest, file_hash, read_json, write_json


def load_catalog(raw_root, processed_root):
    mapping, news_ids, _ = load_item_mapping(Path(processed_root))
    catalog = [
        {
            "news_id": n,
            "title": "",
            "abstract": "",
            "category": "",
            "subcategory": "",
            "title_entities": [],
            "abstract_entities": [],
        }
        for n in news_ids
    ]
    loaded = set()
    for split in ["train", "dev", "test"]:
        matches = [p for p in Path(raw_root).rglob("news.tsv") if split in p.parent.name.lower()]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous {split} raw catalog")
        for path in matches:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    values = line.rstrip("\r\n").split("\t")
                    if len(values) != 8:
                        raise ValueError("Invalid news schema")
                    nid, cat, sub, title, abstract, _, te, ae = values
                    if nid not in mapping or nid in loaded:
                        continue
                    loaded.add(nid)
                    catalog[mapping[nid]] = {
                        "news_id": nid,
                        "title": title,
                        "abstract": abstract,
                        "category": cat,
                        "subcategory": sub,
                        "title_entities": parse_entities(te, strict=False),
                        "abstract_entities": parse_entities(ae, strict=False),
                    }
    if len(loaded) != len(mapping):
        raise ValueError(f"{len(mapping) - len(loaded)} mapped news missing raw metadata")
    return catalog, digest(sorted((idx, nid) for nid, idx in mapping.items()))


def save_array(path, array):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(tmp, path)


def prepare_metadata(
    catalog,
    mapping_hash,
    train_indices,
    entity_paths,
    output,
    max_title_entities=10,
    max_abstract_entities=20,
    resume=False,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_indices = np.asarray(train_indices, dtype=np.int64)
    identity = {
        "mapping_hash": mapping_hash,
        "train_indices_hash": digest(train_indices.tolist()),
        "catalog_hash": digest(catalog),
        "max_title_entities": max_title_entities,
        "max_abstract_entities": max_abstract_entities,
        "entity_sources": [{"name": Path(p).name, "sha256": file_hash(p)} for p in entity_paths],
    }
    text_hashes = {
        field: digest(texts)
        for mode in ["title_abstract_separate", "title_abstract_joint"]
        for field, texts in text_fields(catalog, mode).items()
    }
    if (output / "manifest.json").exists():
        manifest = read_json(output / "manifest.json")
        if not resume or manifest["identity"] != identity:
            raise ValueError("Metadata store already exists or identity differs")
        for name, checksum in manifest["checksums"].items():
            if file_hash(output / name) != checksum:
                raise ValueError("Metadata checksum mismatch")
        if manifest.get("semantic_text_hashes") != text_hashes:
            manifest["semantic_text_hashes"] = text_hashes
            write_json(output / "manifest.json", manifest)
        return manifest
    vocabularies = {}
    for field in ["category", "subcategory"]:
        vocabulary = sorted({catalog[i].get(field, "") for i in train_indices} - {""})
        vocabularies[field] = {v: i + 2 for i, v in enumerate(vocabulary)}
    type_vocab = {
        v: i + 2
        for i, v in enumerate(
            sorted(
                {
                    e["type"]
                    for i in train_indices
                    for field in ["title_entities", "abstract_entities"]
                    for e in catalog[i].get(field, [])
                    if e["type"]
                }
            )
        )
    }
    needed = {
        e["id"]
        for row in catalog
        for field in ["title_entities", "abstract_entities"]
        for e in row.get(field, [])
    }
    vectors, entity_dim = load_vectors(entity_paths, needed)
    entity_ids = {eid: i + 1 for i, eid in enumerate(sorted(vectors))}
    table = np.zeros((len(vectors) + 1, entity_dim), dtype=np.float32)
    for eid, idx in entity_ids.items():
        table[idx] = vectors[eid]
    arrays = {"entity_table": table}
    n = len(catalog)
    for field, vocab in vocabularies.items():
        arrays[field] = np.array(
            [vocab.get(r.get(field, ""), 1) if r.get(field) else 0 for r in catalog], dtype=np.int64
        )
    arrays["lengths"] = np.array(
        [[len(r.get(f, "").split()) for f in ["title", "abstract"]] for r in catalog],
        dtype=np.float32,
    )
    for source, maximum in [("title", max_title_entities), ("abstract", max_abstract_entities)]:
        ids = np.zeros((n, maximum), dtype=np.int64)
        types = ids.copy()
        mask = np.zeros((n, maximum), dtype=bool)
        meta = np.zeros((n, maximum, 6), dtype=np.float32)
        for i, row in enumerate(catalog):
            for j, entity in enumerate(row.get(source + "_entities", [])[:maximum]):
                ids[i, j] = entity_ids.get(entity["id"], 0)
                types[i, j] = type_vocab.get(entity["type"], 1)
                mask[i, j] = True
                offsets = entity["offsets"]
                meta[i, j] = [
                    entity["confidence"],
                    entity["confidence_mask"],
                    min(offsets) / max(1, len(row.get(source, ""))) if offsets else 0,
                    bool(offsets),
                    np.log1p(len(offsets)),
                    bool(entity["type"]),
                ]
        arrays.update(
            {
                f"{source}_entity_ids": ids,
                f"{source}_entity_types": types,
                f"{source}_entity_mask": mask,
                f"{source}_entity_metadata": meta,
            }
        )
    for name, array in arrays.items():
        save_array(output / f"{name}.npy", array)
    manifest = {
        "identity": identity,
        "catalog_size": n,
        "item_mapping_hash": mapping_hash,
        "vocabularies": vocabularies,
        "type_vocabulary": type_vocab,
        "category_count": len(vocabularies["category"]) + 2,
        "subcategory_count": len(vocabularies["subcategory"]) + 2,
        "type_count": len(type_vocab) + 2,
        "entity_dim": entity_dim,
        "entity_label_semantics": "deferred; no synthetic label vectors",
        "semantic_text_hashes": text_hashes,
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
        "checksums": {f"{name}.npy": file_hash(output / f"{name}.npy") for name in arrays},
    }
    write_json(output / "manifest.json", manifest)
    return manifest


class NewsFeatureStore:
    def __init__(
        self,
        metadata_dir,
        semantic_dir,
        fields=("title", "abstract"),
        mapping_hash=None,
        expected_semantic=None,
        active_groups=None,
        semantic_dtype="float32",
        deduplicate_lookup=False,
        required_items=None,
    ):
        self.metadata_dir, self.semantic_dir = Path(metadata_dir), Path(semantic_dir)
        self.manifest = read_json(self.metadata_dir / "manifest.json")
        for filename, checksum in self.manifest["checksums"].items():
            if file_hash(self.metadata_dir / filename) != checksum:
                raise ValueError(f"Metadata checksum mismatch: {filename}")
        self.n_items = self.manifest["catalog_size"]
        self.mapping_hash = self.manifest["item_mapping_hash"]
        if mapping_hash and mapping_hash != self.mapping_hash:
            raise ValueError("Feature mapping mismatch")
        if expected_semantic is None:
            raise ValueError("Explicit expected_semantic identity required")
        self.expected_semantic = expected_semantic
        self.active_groups = active_groups
        self.semantic_dtype = np.dtype(semantic_dtype)
        self.deduplicate_lookup = deduplicate_lookup
        self.required_items = (
            np.asarray(required_items, dtype=np.int64) if required_items is not None else None
        )
        if self.required_items is not None and np.any(
            (self.required_items < 0) | (self.required_items >= self.n_items)
        ):
            raise ValueError("Required cache item indices out of range")
        self.arrays = {
            name: np.load(self.metadata_dir / f"{name}.npy", mmap_mode="r")
            for name in self.manifest["arrays"]
        }
        for name, array in self.arrays.items():
            schema = self.manifest["arrays"][name]
            if list(array.shape) != schema["shape"] or str(array.dtype) != schema["dtype"]:
                raise ValueError(f"Metadata array schema mismatch: {name}")
        self.semantic = {}
        for field in fields:
            cache = SemanticCache(self.semantic_dir / field, read_only=True)
            if (
                cache.manifest["item_mapping_hash"] != self.mapping_hash
                or len(cache.completed) != self.n_items
            ):
                raise ValueError("Semantic mapping mismatch")
            if "semantic_text_hashes" not in self.manifest:
                raise ValueError("Metadata lacks independent text hashes; rerun prepare --resume")
            expected = semantic_identity(
                expected_semantic,
                field,
                self.n_items,
                self.mapping_hash,
                self.manifest["semantic_text_hashes"][field],
            )
            if any(cache.manifest.get(k) != v for k, v in expected.items()) or cache.manifest[
                "identity_hash"
            ] != digest(expected):
                raise ValueError(f"Semantic cache identity mismatch: {field}")
            cache.verify(require_complete=required_items is None, checksums=True)
            if self.required_items is not None and not cache.completed[self.required_items].all():
                raise ValueError("Semantic cache does not cover required budget items")
            self.semantic[field] = cache
        self.semantic_dim = (
            next(iter(self.semantic.values())).manifest["embedding_dim"]
            if self.semantic
            else expected_semantic["embedding_dim"]
        )
        if any(c.manifest["embedding_dim"] != self.semantic_dim for c in self.semantic.values()):
            raise ValueError("Semantic dimensions differ")
        self.manifest_hash = digest(
            {
                "metadata": self.manifest,
                "semantic": {k: v.manifest for k, v in self.semantic.items()},
            }
        )

    def gather(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        valid = (indices >= 0) & (indices < self.n_items)
        safe = np.where(valid, indices, 0)
        unique, inverse = (
            np.unique(safe, return_inverse=True) if self.deduplicate_lookup else (None, None)
        )

        def lookup(array):
            if unique is None:
                return np.array(array[safe])
            values = np.array(array[unique])
            return values[inverse].reshape((*safe.shape, *array.shape[1:]))

        active = (
            set(self.active_groups)
            if self.active_groups is not None
            else {
                "title",
                "abstract",
                "category",
                "subcategory",
                "title_entities",
                "abstract_entities",
            }
        )
        output = {}
        for field, cache in self.semantic.items():
            name = "title" if field == "joint" else field
            if name not in active:
                continue
            if np.any(valid & ~cache.completed[safe]):
                raise ValueError("Gather requested incomplete semantic items")
            values = lookup(cache.embeddings).astype(self.semantic_dtype, copy=False)
            values[~valid] = 0
            output[name] = torch.from_numpy(values)
            output[name + "_mask"] = torch.as_tensor(lookup(cache.mask) & valid)
        for field in ["category", "subcategory", "lengths"]:
            if field != "lengths" and field not in active:
                continue
            if field == "lengths" and not active.intersection({"title", "abstract"}):
                continue
            values = lookup(self.arrays[field])
            values[~valid] = 0
            output[field] = torch.from_numpy(values)
        for source, source_idx in [("title", 1), ("abstract", 2)]:
            if source + "_entities" not in active:
                continue
            ids = lookup(self.arrays[f"{source}_entity_ids"])
            mask = lookup(self.arrays[f"{source}_entity_mask"]) & valid[..., None]
            output[source + "_entities"] = {
                "vectors": torch.from_numpy(np.array(self.arrays["entity_table"][ids])),
                "vector_mask": torch.from_numpy((ids > 0) & mask),
                "mask": torch.from_numpy(mask),
                "types": torch.from_numpy(lookup(self.arrays[f"{source}_entity_types"])),
                "sources": torch.full(ids.shape, source_idx, dtype=torch.long),
                "metadata": torch.from_numpy(lookup(self.arrays[f"{source}_entity_metadata"])),
            }
        output["valid"] = torch.from_numpy(valid)
        return output
