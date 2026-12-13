"""Leakage-free news metadata and tokenization utilities for PLM-MINER."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
from scipy import sparse

from src.models.plm_miner.news_encoder import build_news_text


def num_items_from_mapping(items_mapping: str | Path) -> tuple[int, np.ndarray]:
    table = ds.dataset(str(items_mapping), format="parquet").to_table(
        columns=["item_idx", "seen_in_train"]
    )
    item_idx = table["item_idx"].to_numpy()
    seen = np.zeros(int(item_idx.max()) + 1, dtype=bool)
    seen[item_idx] = table["seen_in_train"].to_numpy(zero_copy_only=False)
    return int(item_idx.max()) + 1, seen


def load_news_metadata(news_paths: list[str | Path], num_items: int) -> dict[str, list[str]]:
    """Read category, subcategory, title, and abstract per ``item_idx``."""
    fields = ("category", "subcategory", "title", "abstract")
    meta: dict[str, list[str]] = {name: [""] * num_items for name in fields}
    filled = np.zeros(num_items, dtype=bool)
    columns = ["item_idx", *fields]
    for path in news_paths:
        if not Path(path).exists():
            continue
        for batch in ds.dataset(str(path), format="parquet").to_batches(columns=columns):
            rows = batch.to_pydict()
            for i, item in enumerate(rows["item_idx"]):
                item = int(item)
                if not 0 <= item < num_items or filled[item]:
                    continue
                filled[item] = True
                for name in fields:
                    meta[name][item] = rows[name][i] or ""
    return meta


def category_ids(values: list[str]) -> tuple[np.ndarray, dict[str, int]]:
    vocabulary = {name: index for index, name in enumerate(sorted({v for v in values if v}))}
    return np.asarray([vocabulary.get(v, -1) for v in values], dtype=np.int64), vocabulary


def build_plm_tokens(
    meta: dict[str, list[str]],
    model_name: str,
    max_tokens: int,
    output_path: str | Path,
    text_format: str = "cat_title_abstract",
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize all catalog news once and cache as a compressed NPZ."""
    output = Path(output_path)
    if output.is_file():
        with np.load(output) as payload:
            if payload["input_ids"].shape == (len(meta["title"]), max_tokens):
                return payload["input_ids"], payload["attention_mask"]
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "right"
    texts = [
        build_news_text(c, s, t, a, text_format=text_format)
        for c, s, t, a in zip(
            meta["category"], meta["subcategory"], meta["title"], meta["abstract"], strict=True
        )
    ]
    ids = np.zeros((len(texts), max_tokens), dtype=np.int32)
    mask = np.zeros((len(texts), max_tokens), dtype=np.int8)
    for start in range(0, len(texts), 4096):
        encoded = tokenizer(
            texts[start : start + 4096],
            max_length=max_tokens,
            truncation=True,
            padding="max_length",
            return_tensors="np",
        )
        ids[start : start + 4096] = encoded["input_ids"]
        mask[start : start + 4096] = encoded["attention_mask"]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, input_ids=ids, attention_mask=mask)
    return ids, mask


def build_dense_features(
    feature_dir: str | Path,
    items_mapping: str | Path,
    output_path: str | Path,
    svd_dim: int = 128,
    seed: int = 42,
    fit_item_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compact dense text features for CPU smoke runs (SVD of train/subtrain-fit TF-IDF)."""
    from sklearn.decomposition import TruncatedSVD

    output = Path(output_path)
    if output.is_file():
        return np.load(output)
    root = Path(feature_dir)
    num_items, seen = num_items_from_mapping(items_mapping)
    fit_mask = np.asarray(fit_item_mask, dtype=bool) if fit_item_mask is not None else seen
    text = sparse.hstack(
        [sparse.load_npz(root / "title_tfidf.npz"), sparse.load_npz(root / "abstract_tfidf.npz")],
        format="csr",
        dtype=np.float32,
    )
    svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
    svd.fit(text[np.flatnonzero(fit_mask[: text.shape[0]])])
    reduced = svd.transform(text).astype(np.float32)
    reduced /= np.maximum(np.linalg.norm(reduced, axis=1, keepdims=True), 1e-8)
    features = reduced[:num_items]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, features)
    return features


def load_entity_embeddings(
    entity_path: str | Path | None, num_items: int
) -> np.ndarray | None:
    """Load precomputed per-item Wikidata entity embeddings ``[num_items, entity_dim]``."""
    if not entity_path:
        return None
    path = Path(entity_path)
    if not path.is_file():
        return None
    raw = np.asarray(np.load(path), dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] == 0:
        return None
    if raw.shape[0] >= num_items:
        return np.ascontiguousarray(raw[:num_items], dtype=np.float32)
    padded = np.zeros((num_items, raw.shape[1]), dtype=np.float32)
    padded[: raw.shape[0]] = raw
    return padded
