"""Build and cache CoG-News news-side inputs (all leakage-free: metadata only).

* dense text features for the CPU encoder: TruncatedSVD of the train-fit TF-IDF
  (title + abstract) **fit on train items only**, plus mean Wikidata title-entity vectors;
* category / subcategory ids;
* PLM token ids for every news item (``transformers`` tokenizer, GPU notebook);
* news → entity lists and pretrained entity vectors for the RGAT.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds
from scipy import sparse

from src.models.cog_news.news_encoder import build_news_text


def _num_items(items_mapping: str | Path) -> tuple[int, np.ndarray]:
    table = ds.dataset(str(items_mapping), format="parquet").to_table(
        columns=["item_idx", "seen_in_train"]
    )
    item_idx = table["item_idx"].to_numpy()
    seen = np.zeros(int(item_idx.max()) + 1, dtype=bool)
    seen[item_idx] = table["seen_in_train"].to_numpy(zero_copy_only=False)
    return int(item_idx.max()) + 1, seen


def load_news_metadata(news_paths: list[str | Path], num_items: int) -> dict[str, list[Any]]:
    """Category, subcategory, title, abstract and entity ids per ``item_idx``."""
    fields = ["category", "subcategory", "title", "abstract"]
    meta: dict[str, list[Any]] = {name: [""] * num_items for name in fields}
    meta["entities"] = [[] for _ in range(num_items)]
    filled = np.zeros(num_items, dtype=bool)
    columns = ["item_idx", *fields, "title_entity_ids", "abstract_entity_ids"]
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
                entities = (rows["title_entity_ids"][i] or []) + (
                    rows["abstract_entity_ids"][i] or []
                )
                meta["entities"][item] = list(dict.fromkeys(entities))
    return meta


def category_ids(values: list[str]) -> tuple[np.ndarray, dict[str, int]]:
    vocabulary = {name: index for index, name in enumerate(sorted({v for v in values if v}))}
    return np.asarray([vocabulary.get(v, -1) for v in values], dtype=np.int64), vocabulary


def build_dense_features(
    feature_dir: str | Path,
    items_mapping: str | Path,
    output_path: str | Path,
    svd_dim: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """[num_items, svd_dim + 100] float32: SVD(title|abstract TF-IDF) ⊕ entity mean."""
    from sklearn.decomposition import TruncatedSVD

    output = Path(output_path)
    if output.is_file():
        return np.load(output)
    root = Path(feature_dir)
    num_items, seen = _num_items(items_mapping)
    text = sparse.hstack(
        [sparse.load_npz(root / "title_tfidf.npz"), sparse.load_npz(root / "abstract_tfidf.npz")],
        format="csr",
        dtype=np.float32,
    )
    svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
    svd.fit(text[np.flatnonzero(seen[: text.shape[0]])])  # train news only
    reduced = svd.transform(text).astype(np.float32)
    reduced /= np.maximum(np.linalg.norm(reduced, axis=1, keepdims=True), 1e-8)
    entity = np.load(root / "title_entity_embeddings.npy").astype(np.float32)
    entity /= np.maximum(np.linalg.norm(entity, axis=1, keepdims=True), 1e-8)
    features = np.concatenate([reduced, entity], axis=1)[:num_items]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, features)
    return features


def build_plm_tokens(
    meta: dict[str, list[Any]],
    model_name: str,
    max_tokens: int,
    output_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    output = Path(output_path)
    if output.is_file():
        with np.load(output) as payload:
            return payload["input_ids"], payload["attention_mask"]
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "right"  # the encoder trims trailing all-pad columns
    texts = [
        build_news_text(c, s, t, a)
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


def entity_inputs(
    meta: dict[str, list[Any]], entity_vec_paths: list[str | Path], dim: int = 100
) -> tuple[list[list[int]], np.ndarray]:
    """Local entity ids per item and their pretrained vectors (zeros when missing)."""
    vocabulary: dict[str, int] = {}
    item_entities = []
    for entities in meta["entities"]:
        local = []
        for entity in entities:
            local.append(vocabulary.setdefault(entity, len(vocabulary)))
        item_entities.append(local)
    vectors = np.zeros((len(vocabulary), dim), dtype=np.float32)
    found = np.zeros(len(vocabulary), dtype=bool)
    for path in entity_vec_paths:
        if not Path(path).is_file():
            continue
        with open(path, encoding="utf-8") as file:
            for line in file:
                parts = line.rstrip().split("\t")
                index = vocabulary.get(parts[0])
                if index is None or found[index] or len(parts) < dim + 1:
                    continue
                vectors[index] = np.asarray(parts[1 : dim + 1], dtype=np.float32)
                found[index] = True
    return item_entities, vectors


def save_input_summary(path: str | Path, summary: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
