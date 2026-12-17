"""Lazy-loaded live unseen-article encoder using fine-tuned PLM-MINER delta weights.

Overlays the 29 MB trainable weights (top-2 BGE-base layers + Additive Attention + 256-d
projection) onto ``BAAI/bge-base-en-v1.5`` on first request, keeping normal ``/recommend``
startup and latency completely unaffected.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.models.plm_miner.news_encoder import PLMNewsEncoder, build_news_text
from src.serving.metadata import get_news_metadata_batch, get_sample_personas
from src.serving.resources import ServingResources

DEFAULT_DELTA_PATH = Path("artifacts/release/exp06_refit_news_encoder_trainable.pt")


def _category_to_ranker_id(resources: ServingResources, category: str) -> int:
    reranker = resources.reranker
    ranker = resources.ranker
    if reranker is None or ranker is None or getattr(ranker, "item_category", None) is None:
        return 0
    cats = getattr(reranker, "categories", None)
    if cats is None:
        return 0
    for idx, cat in enumerate(cats):
        if cat == category and idx < len(ranker.item_category):
            return int(ranker.item_category[idx])
    return 0


class LiveArticleEncoder:
    """Thread-safe lazy wrapper around fine-tuned PLMNewsEncoder delta weights."""

    def __init__(self, delta_path: str | Path = DEFAULT_DELTA_PATH) -> None:
        self.delta_path = Path(delta_path)
        self._lock = threading.Lock()
        self._encoder: PLMNewsEncoder | None = None
        self._tokenizer: Any | None = None
        self._meta: dict[str, Any] = {}
        self._norm_table: np.ndarray | None = None

    def _ensure_loaded(self) -> tuple[PLMNewsEncoder, Any, dict[str, Any]]:
        if self._encoder is not None and self._tokenizer is not None:
            return self._encoder, self._tokenizer, self._meta
        with self._lock:
            if self._encoder is not None and self._tokenizer is not None:
                return self._encoder, self._tokenizer, self._meta
            if not self.delta_path.is_file():
                raise FileNotFoundError(
                    f"Delta weights not found at {self.delta_path}. "
                    "Ensure artifacts/release/exp06_refit_news_encoder_trainable.pt exists."
                )
            from transformers import AutoTokenizer

            payload = torch.load(self.delta_path, map_location="cpu", weights_only=False)
            model_name = str(payload["model_name"])
            max_tokens = int(payload["max_tokens"])
            dummy = np.zeros((1, max_tokens), dtype=np.int64)
            encoder = PLMNewsEncoder(
                token_ids=dummy,
                attention_mask=dummy,
                model_name=model_name,
                dim=int(payload["dim"]),
                trainable_layers=int(payload["trainable_layers"]),
                text_format=str(payload["text_format"]),
                meta_fusion=bool(payload.get("meta_fusion", False)),
            )
            encoder.load_trainable_weights(self.delta_path, map_location="cpu")
            encoder.eval()
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            meta = {
                "model_name": model_name,
                "dim": int(payload["dim"]),
                "max_tokens": max_tokens,
                "trainable_layers": int(payload["trainable_layers"]),
                "text_format": str(payload["text_format"]),
                "delta_size_mb": round(self.delta_path.stat().st_size / (1024 * 1024), 2),
            }
            # One-time warmup pass so JIT/MKL init doesn't inflate measured encode time
            warm_text = build_news_text(
                category="news",
                subcategory="",
                title="Warmup headline",
                abstract="",
                text_format=meta["text_format"],
            )
            warm_enc = tokenizer(
                [warm_text],
                padding="max_length",
                truncation=True,
                max_length=max_tokens,
                return_tensors="np",
            )
            encoder.encode_new_articles(
                input_ids=warm_enc["input_ids"],
                attention_mask=warm_enc["attention_mask"],
                batch_size=1,
            )
            self._encoder = encoder
            self._tokenizer = tokenizer
            self._meta = meta
            return encoder, tokenizer, meta

    def _normalized_table(self, resources: ServingResources) -> np.ndarray:
        if self._norm_table is None:
            table = resources.ranker.news_table
            norms = np.linalg.norm(table, axis=1, keepdims=True).clip(min=1e-12)
            self._norm_table = np.asarray(table / norms, dtype=np.float32)
        return self._norm_table

    def _nearest_neighbors(
        self, resources: ServingResources, new_vec: np.ndarray, top_n: int = 5
    ) -> list[dict[str, Any]]:
        norm_table = self._normalized_table(resources)
        q = new_vec / max(float(np.linalg.norm(new_vec)), 1e-12)
        sims = norm_table @ q
        top_idxs = np.argpartition(-sims, top_n)[:top_n]
        top_idxs = top_idxs[np.argsort(-sims[top_idxs])]
        nids = [resources.mappings.idx_to_news[int(i)] for i in top_idxs]
        meta = get_news_metadata_batch(nids)
        out = []
        for idx, nid in zip(top_idxs, nids, strict=True):
            info = meta.get(nid, {})
            out.append(
                {
                    "news_id": nid,
                    "cosine": round(float(sims[int(idx)]), 4),
                    "category": info.get("category", ""),
                    "subcategory": info.get("subcategory", ""),
                    "title": info.get("title", ""),
                }
            )
        return out

    def _score_reader(
        self,
        resources: ServingResources,
        new_vec: np.ndarray,
        category: str,
        history_news_ids: list[str],
    ) -> dict[str, Any]:
        ranker = resources.ranker
        mappings = resources.mappings
        assert ranker is not None and ranker.news_table is not None
        assert ranker.user_encoder is not None
        hist_idxs = [
            mappings.news_to_idx[nid] for nid in history_news_ids if nid in mappings.news_to_idx
        ]
        hist_t = ranker._history_tensor(hist_idxs)
        mask = hist_t >= 0
        table = torch.from_numpy(ranker.news_table)
        hist_emb = table[hist_t.clamp_min(0)] * mask.unsqueeze(-1).float()
        cand_emb = torch.from_numpy(new_vec.reshape(1, 1, -1))
        extra: dict[str, torch.Tensor] = {}
        if ranker.item_category is not None:
            cat_table = torch.from_numpy(ranker.item_category)
            hist_cat = cat_table[hist_t.clamp_min(0)]
            cand_cat_id = _category_to_ranker_id(resources, category)
            extra = {
                "history_categories": torch.where(
                    hist_t >= 0, hist_cat, torch.zeros_like(hist_cat)
                ),
                "candidate_categories": torch.tensor([[cand_cat_id]], dtype=torch.long),
            }
        with torch.no_grad():
            score_tensor, _ = ranker.user_encoder(hist_emb, mask, cand_emb, **extra)
        score = float(score_tensor[0, 0].item())
        hypothetical_rank: int | None = None
        top200_max: float | None = None
        top200_median: float | None = None
        if hist_idxs:
            user_vecs = ranker.encode_history_multi_interest(hist_idxs)
            dots = ranker.news_table @ user_vecs.T
            best_sim = dots.max(axis=1)
            top200 = np.argpartition(-best_sim, 200)[:200]
            top200_scores = ranker.predict(
                np.array([-1], dtype=np.int64), top200, history_item_idxs=hist_idxs
            )
            hypothetical_rank = int(np.sum(top200_scores > score) + 1)
            top200_max = round(float(np.max(top200_scores)), 4)
            top200_median = round(float(np.median(top200_scores)), 4)
        return {
            "score": round(score, 4),
            "hypothetical_rank_in_top200": hypothetical_rank,
            "top200_max_score": top200_max,
            "top200_median_score": top200_median,
            "history_length": len(hist_idxs),
        }

    def encode_and_score(
        self,
        resources: ServingResources,
        *,
        title: str,
        abstract: str,
        category: str,
        subcategory: str = "",
        active_history: list[str] | None = None,
        active_label: str | None = None,
    ) -> dict[str, Any]:
        encoder, tokenizer, meta = self._ensure_loaded()
        text = build_news_text(
            category=category,
            subcategory=subcategory,
            title=title,
            abstract=abstract,
            text_format=meta["text_format"],
        )
        t0 = time.perf_counter()
        encoded = tokenizer(
            [text],
            padding="max_length",
            truncation=True,
            max_length=meta["max_tokens"],
            return_tensors="np",
        )
        vec = np.asarray(
            encoder.encode_new_articles(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                batch_size=1,
            )[0],
            dtype=np.float32,
        )
        encode_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        neighbors = self._nearest_neighbors(resources, vec, top_n=5)

        personas = get_sample_personas()
        finance_reader = next(
            (p for p in personas if p["id"] == "U655197"),
            next((p for p in personas if "Tài chính" in (p.get("category_pref") or "")), None),
        )
        sports_reader = next(
            (p for p in personas if p["id"] == "U375076"),
            next((p for p in personas if "Thể thao" in (p.get("category_pref") or "")), None),
        )

        comparisons: list[dict[str, Any]] = []
        if active_history:
            res = self._score_reader(resources, vec, category, active_history)
            comparisons.append(
                {
                    "key": "active_reader",
                    "label": active_label or "Hồ sơ đang chọn",
                    **res,
                }
            )
        if finance_reader is not None:
            res = self._score_reader(resources, vec, category, finance_reader["history_news_ids"])
            comparisons.append(
                {
                    "key": "finance_reader",
                    "label": f"{finance_reader['name']} (Tài chính · {finance_reader['id']})",
                    **res,
                }
            )
        if sports_reader is not None:
            res = self._score_reader(resources, vec, category, sports_reader["history_news_ids"])
            comparisons.append(
                {
                    "key": "sports_reader",
                    "label": f"{sports_reader['name']} (Thể thao · {sports_reader['id']})",
                    **res,
                }
            )
        prior_res = self._score_reader(resources, vec, category, [])
        comparisons.append(
            {
                "key": "empty_history_prior",
                "label": "Khách mới (Content Prior · 0 lịch sử)",
                **prior_res,
            }
        )

        return {
            "encoder": meta,
            "encode_latency_ms": encode_ms,
            "embedding_dim": int(vec.shape[0]),
            "embedding_l2_norm": round(float(np.linalg.norm(vec)), 4),
            "nearest_neighbors": neighbors,
            "reader_comparisons": comparisons,
        }
