"""Frozen encoder extraction with model-specific pooling and crash-safe progress."""

from __future__ import annotations

import gc
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.models.neural_content.utils import digest, file_hash, read_json, require_device, write_json

ENCODERS = {
    "sentence-transformers/all-MiniLM-L6-v2": ("mean", 384),
    "bert-base-uncased": ("mean", 768),
    "google-bert/bert-base-uncased": ("mean", 768),
    "BAAI/bge-large-en-v1.5": ("cls", 1024),
    "Qwen/Qwen3-Embedding-0.6B": ("last_token", 1024),
    "Qwen/Qwen3-Embedding-4B": ("last_token", 2560),
}
PREPROCESSING_HASH = digest("strip-missing-v1; joint=Title:newlineAbstract:; no IDs/no labels")


def semantic_identity(config, field, catalog_size, mapping_hash, text_hash):
    pooling, dimension = ENCODERS.get(
        config["model_id"], (config.get("pooling_method"), config.get("embedding_dim"))
    )
    if pooling is None or dimension is None:
        raise ValueError("Unknown encoder needs explicit pooling_method/embedding_dim")
    if config.get("embedding_dim", dimension) != dimension:
        raise ValueError("Semantic embedding dimension identity mismatch")
    if (
        config.get("pooling_method", pooling) != pooling
        or config.get("preprocessing_hash", PREPROCESSING_HASH) != PREPROCESSING_HASH
    ):
        raise ValueError("Unsupported semantic pooling/preprocessing identity")
    return {
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "pooling_method": pooling,
        "normalization": config.get("normalize_embeddings", True),
        "text_mode": field,
        "embedding_dim": dimension,
        "dtype": "float16",
        "max_length": config.get("max_length", 128),
        "catalog_size": catalog_size,
        "item_mapping_hash": mapping_hash,
        "text_hash": text_hash,
        "preprocessing_hash": PREPROCESSING_HASH,
    }


class FrozenSemanticEncoder:
    def __init__(self, model_id, revision, device="cuda", max_length=128, normalize=True):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if model_id not in ENCODERS:
            raise ValueError(f"Unsupported semantic model: {model_id}")
        if not revision or revision in {"main", "master"}:
            raise ValueError("Pin model_revision to an immutable Hugging Face commit hash.")
        self.device = require_device(device)
        self.model_id, self.revision = model_id, revision
        self.pooling, self.dimension = ENCODERS[model_id]
        self.max_length, self.normalize = max_length, normalize
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.tokenizer.padding_side = "left" if self.pooling == "last_token" else "right"
        self.model = (
            AutoModel.from_pretrained(
                model_id,
                revision=revision,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                attn_implementation="eager",
            )
            .to(self.device)
            .eval()
        )
        self.model.requires_grad_(False)
        actual = getattr(self.model.config, "_commit_hash", None)
        if actual and actual != revision:
            raise ValueError("Resolved model revision differs from requested revision")

    def encode(self, texts):
        import torch
        import torch.nn.functional as F

        tokens = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"]
            if self.pooling == "cls":
                pooled = hidden[:, 0]
            elif self.pooling == "last_token":
                positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
                last = positions.masked_fill(~mask.bool(), -1).max(dim=1).values
                pooled = hidden[torch.arange(len(texts), device=mask.device), last]
            else:
                pooled = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(
                    1, keepdim=True
                ).clamp_min(1)
            pooled = pooled.float()
            if self.normalize:
                pooled = F.normalize(pooled, dim=-1)
            return pooled.cpu().numpy()


class SemanticCache:
    """Each field is independently resumable and mapped to original item_idx."""

    def __init__(self, path, metadata=None, read_only=False):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        manifest_path = self.path / "manifest.json"
        if manifest_path.exists():
            self.manifest = read_json(manifest_path)
            if metadata is not None and self.manifest["identity_hash"] != digest(metadata):
                raise ValueError("Semantic cache identity mismatch (mapping/text/model/config).")
        elif metadata is not None:
            self.manifest = dict(
                metadata,
                identity_hash=digest(metadata),
                completed_count=0,
                created_at=datetime.now(timezone.utc).isoformat(),
                complete=False,
            )
            n, d = metadata["catalog_size"], metadata["embedding_dim"]
            for filename, shape, dtype in [
                ("embeddings.npy", (n, d), "float16"),
                ("mask.npy", (n,), "bool"),
                ("completed_items.npy", (n,), "bool"),
            ]:
                tmp = self.path / (filename + ".tmp")
                array = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
                array[:] = 0
                array.flush()
                del array
                os.replace(tmp, self.path / filename)
            write_json(manifest_path, self.manifest)
        else:
            raise FileNotFoundError(manifest_path)
        mode = "r" if read_only else "r+"
        self.embeddings = np.load(self.path / "embeddings.npy", mmap_mode=mode)
        self.mask = np.load(self.path / "mask.npy", mmap_mode=mode)
        self.completed = np.load(self.path / "completed_items.npy", mmap_mode=mode)
        n, d = self.manifest["catalog_size"], self.manifest["embedding_dim"]
        if (
            self.embeddings.shape != (n, d)
            or self.embeddings.dtype != np.float16
            or self.mask.shape != (n,)
            or self.completed.shape != (n,)
        ):
            raise ValueError("Invalid cache shape/dtype")

    def extract(
        self,
        texts,
        encoder,
        batch_size=32,
        resume=False,
        item_indices=None,
        progress_every=10,
        boundary_callback=None,
        sync_every_batches=500,
    ):
        if len(texts) != len(self.completed) or batch_size < 1 or sync_every_batches < 1:
            raise ValueError("Invalid extraction inputs")
        if self.completed.any() and not resume:
            raise FileExistsError("Cache has completed rows; specify --resume")
        eligible = (
            np.arange(len(texts))
            if item_indices is None
            else np.unique(np.asarray(item_indices, dtype=np.int64))
        )
        if np.any((eligible < 0) | (eligible >= len(texts))):
            raise ValueError("Extraction item index out of range")
        pending = eligible[~self.completed[eligible]]
        cursor = 0
        actual_batches = []
        started = time.perf_counter()
        previous = int(self.completed.sum())
        encoded_nonempty = 0
        while cursor < len(pending):
            ids = pending[cursor : cursor + batch_size]
            valid = np.array([bool(texts[i].strip()) for i in ids])
            values = np.zeros((len(ids), self.embeddings.shape[1]), dtype=np.float32)
            try:
                if valid.any():
                    encoded = encoder.encode([texts[i] for i in ids[valid]])
                    if (
                        encoded.shape != (int(valid.sum()), values.shape[1])
                        or not np.isfinite(encoded).all()
                    ):
                        raise ValueError("Encoder output dimensions/nonfinite values invalid")
                    values[valid] = encoded
            except Exception as exc:
                import torch

                if not isinstance(exc, torch.cuda.OutOfMemoryError) or batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"CUDA OOM: reducing extraction batch size to {batch_size}", flush=True)
                continue
            stored = values.astype(np.float16)
            if not np.isfinite(stored).all():
                raise ValueError("FP16 cache overflow")
            self.embeddings[ids], self.mask[ids] = stored, valid
            self.embeddings.flush()
            self.mask.flush()
            # Commit completion only after all feature bytes have been flushed.
            self.completed[ids] = True
            self.completed.flush()
            self.manifest.pop("checksums", None)
            cursor += len(ids)
            encoded_nonempty += int(valid.sum())
            actual_batches.append(len(ids))
            self.manifest.update(
                completed_count=int(self.completed.sum()),
                complete=bool(self.completed.all()),
                actual_batch_size=batch_size,
            )
            write_json(self.path / "manifest.json", self.manifest)
            if boundary_callback and len(actual_batches) % sync_every_batches == 0:
                self.finalize_checksums()
                boundary_callback(self)
            if len(actual_batches) % progress_every == 0 or cursor == len(pending):
                print(
                    f"Semantic extraction {self.path.name}: {cursor:,}/{len(pending):,} pending items, {cursor / max(time.perf_counter() - started, 1e-9):.1f} news/s, batch={batch_size}",
                    flush=True,
                )
        self.verify(require_complete=item_indices is None)
        self.finalize_checksums()
        if boundary_callback:
            boundary_callback(self)
        return {
            "previously_completed_items": previous,
            "newly_completed_items": cursor,
            "newly_encoded_nonempty_items": encoded_nonempty,
            "completed_items": int(self.completed.sum()),
            "wall_seconds": time.perf_counter() - started,
            "actual_batch_size": batch_size,
            "complete": bool(self.completed.all()),
        }

    def finalize_checksums(self):
        self.manifest["checksums"] = {
            name: file_hash(self.path / name)
            for name in ["embeddings.npy", "mask.npy", "completed_items.npy"]
        }
        write_json(self.path / "manifest.json", self.manifest)

    def verify(self, require_complete=True, checksums=False):
        if require_complete and not self.completed.all():
            raise ValueError("Semantic cache incomplete")
        for start in range(0, len(self.completed), 4096):
            data = self.embeddings[start : start + 4096]
            if not np.isfinite(data).all():
                raise ValueError("Nonfinite semantic cache")
        if checksums:
            if not self.manifest.get("checksums"):
                raise ValueError(
                    "Cache checksum manifest incomplete; resume extraction to finalize"
                )
            for name, expected in self.manifest.get("checksums", {}).items():
                if file_hash(self.path / name) != expected:
                    raise ValueError(f"Cache checksum mismatch: {name}")
        return True


def text_fields(catalog, mode):
    if mode == "title_only":
        return {"title": [r.get("title", "") or "" for r in catalog]}
    if mode == "abstract_only":
        return {"abstract": [r.get("abstract", "") or "" for r in catalog]}
    if mode == "title_abstract_separate":
        return {k: [r.get(k, "") or "" for r in catalog] for k in ["title", "abstract"]}
    if mode == "title_abstract_joint":
        return {
            "joint": [
                f"Title: {r.get('title', '')}\nAbstract: {r.get('abstract', '')}"
                if r.get("title") or r.get("abstract")
                else ""
                for r in catalog
            ]
        }
    raise ValueError(f"Invalid text mode: {mode}")


def extract_catalog(
    catalog,
    mapping_hash,
    output,
    config,
    device="cuda",
    resume=False,
    encoder=None,
    item_indices=None,
):
    if encoder is None and config["model_id"] not in ENCODERS:
        raise ValueError("Unsupported encoder")
    if config.get("batch_size", 32) < 1 or config.get("max_length", 128) < 1:
        raise ValueError("Semantic batch size/max length must be positive")
    import torch

    selected = require_device(device)
    if selected.type == "cuda":
        torch.cuda.reset_peak_memory_stats(selected)
    started = time.perf_counter()
    statistics = {}
    pooling, dimension = (
        (encoder.pooling, encoder.dimension) if encoder else ENCODERS[config["model_id"]]
    )
    for field, texts in text_fields(
        catalog, config.get("text_mode", "title_abstract_separate")
    ).items():
        metadata = semantic_identity(config, field, len(catalog), mapping_hash, digest(texts))
        if metadata["pooling_method"] != pooling or metadata["embedding_dim"] != dimension:
            raise ValueError("Encoder implementation/config identity mismatch")
        cache = SemanticCache(Path(output) / field, metadata)
        eligible = (
            np.arange(len(catalog))
            if item_indices is None
            else np.asarray(item_indices, dtype=np.int64)
        )
        if np.any((eligible < 0) | (eligible >= len(catalog))):
            raise ValueError("Extraction item index out of range")
        if not cache.completed[eligible].all() and encoder is None:
            encoder = FrozenSemanticEncoder(
                config["model_id"],
                config["model_revision"],
                device,
                config.get("max_length", 128),
                config.get("normalize_embeddings", True),
            )

        def boundary(cache):
            from src.models.neural_content.checkpoint import sync_artifacts

            sync_artifacts(cache.path, Path(config["sync_to_drive"]) / cache.path.name)

        statistics[field] = cache.extract(
            texts,
            encoder,
            config.get("batch_size", 32),
            resume,
            item_indices,
            config.get("progress_every_batches", 10),
            boundary if config.get("sync_to_drive") else None,
            config.get("sync_every_batches", 500),
        )
        if encoder is not None and hasattr(encoder, "model"):
            cache.manifest["frozen_encoder_parameters"] = sum(
                p.numel() for p in encoder.model.parameters()
            )
            write_json(cache.path / "manifest.json", cache.manifest)
    report = {
        "device": str(selected),
        "fields": statistics,
        "wall_seconds": time.perf_counter() - started,
        "peak_allocated_vram_mib": torch.cuda.max_memory_allocated(selected) / 2**20
        if selected.type == "cuda"
        else 0.0,
        "peak_reserved_vram_mib": torch.cuda.max_memory_reserved(selected) / 2**20
        if selected.type == "cuda"
        else 0.0,
        "subset_extraction": item_indices is not None,
    }
    if config.get("execution_report"):
        write_json(config["execution_report"], report)
    return report
