"""Encode and score brand-new unseen articles using saved PLM-MINER delta weights.

Demonstrates post-deployment article cold-start: given any newly published article
(title, abstract, category, subcategory) not present in MIND, overlays the 29 MB
fine-tuned delta weights onto BGE-base, produces its 256-dim embedding in the exact
serving ``news_table`` vector space, finds nearest catalog neighbors, and scores it
against one or more reader histories with PLM-MINER on CPU.

Usage:
    python scripts/encode_new_article.py \
        --title "Federal Reserve signals cautious pause on interest rate cuts" \
        --abstract "Central bank officials cited steady inflation and strong payroll data." \
        --category finance --subcategory markets
    python scripts/encode_new_article.py --demo-suite
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.plm_miner.news_encoder import PLMNewsEncoder, build_news_text  # noqa: E402
from src.serving.config import load_serving_config  # noqa: E402
from src.serving.metadata import get_news_metadata_batch, get_sample_personas  # noqa: E402
from src.serving.resources import ServingResources  # noqa: E402

DEFAULT_DELTA_PATH = Path("artifacts/release/exp06_refit_news_encoder_trainable.pt")


def load_delta_encoder(
    delta_path: str | Path = DEFAULT_DELTA_PATH,
) -> tuple[PLMNewsEncoder, Any, dict[str, Any]]:
    from transformers import AutoTokenizer

    payload = torch.load(Path(delta_path), map_location="cpu", weights_only=False)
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
    encoder.load_trainable_weights(delta_path, map_location="cpu")
    encoder.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    meta = {
        "model_name": model_name,
        "dim": int(payload["dim"]),
        "max_tokens": max_tokens,
        "trainable_layers": int(payload["trainable_layers"]),
        "text_format": str(payload["text_format"]),
    }
    return encoder, tokenizer, meta


def encode_articles_live(
    encoder: PLMNewsEncoder,
    tokenizer: Any,
    articles: list[dict[str, str]],
    max_tokens: int,
    text_format: str,
) -> tuple[np.ndarray, float]:
    texts = [
        build_news_text(
            category=a.get("category", ""),
            subcategory=a.get("subcategory", ""),
            title=a.get("title", ""),
            abstract=a.get("abstract", ""),
            text_format=text_format,
        )
        for a in articles
    ]
    t0 = time.perf_counter()
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_tokens,
        return_tensors="np",
    )
    vecs = encoder.encode_new_articles(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        batch_size=max(1, len(articles)),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.asarray(vecs, dtype=np.float32), elapsed_ms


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


def score_new_embedding(
    resources: ServingResources,
    new_vec: np.ndarray,
    category: str,
    history_news_ids: list[str],
) -> dict[str, Any]:
    ranker = resources.ranker
    mappings = resources.mappings
    assert ranker is not None and ranker.news_table is not None and ranker.user_encoder is not None
    hist_idxs = [mappings.news_to_idx[nid] for nid in history_news_ids if nid in mappings.news_to_idx]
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
            "history_categories": torch.where(hist_t >= 0, hist_cat, torch.zeros_like(hist_cat)),
            "candidate_categories": torch.tensor([[cand_cat_id]], dtype=torch.long),
        }
    with torch.no_grad():
        score_tensor, _ = ranker.user_encoder(hist_emb, mask, cand_emb, **extra)
    score = float(score_tensor[0, 0].item())
    # Compare against top-200 retrieved candidates for this history to find hypothetical rank
    if hist_idxs:
        user_vecs = ranker.encode_history_multi_interest(hist_idxs)
        dots = ranker.news_table @ user_vecs.T
        best_sim = dots.max(axis=1)
        top200 = np.argpartition(-best_sim, 200)[:200]
        top200_scores = ranker.predict(
            np.array([-1], dtype=np.int64), top200, history_item_idxs=hist_idxs
        )
        hypothetical_rank = int(np.sum(top200_scores > score) + 1)
        top200_max = float(np.max(top200_scores))
        top200_median = float(np.median(top200_scores))
    else:
        hypothetical_rank = None
        top200_max = None
        top200_median = None
    return {
        "score": round(score, 4),
        "hypothetical_rank_in_top200": hypothetical_rank,
        "top200_max_score": round(top200_max, 4) if top200_max is not None else None,
        "top200_median_score": round(top200_median, 4) if top200_median is not None else None,
    }


def nearest_catalog_neighbors(
    resources: ServingResources, new_vec: np.ndarray, top_n: int = 5
) -> list[dict[str, Any]]:
    table = resources.ranker.news_table
    norms = np.linalg.norm(table, axis=1, keepdims=True).clip(min=1e-12)
    q = new_vec / max(float(np.linalg.norm(new_vec)), 1e-12)
    sims = (table / norms) @ q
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
                "title": info.get("title", ""),
            }
        )
    return out


def run_demo_suite(delta_path: Path, output_path: Path | None) -> dict[str, Any]:
    encoder, tokenizer, enc_meta = load_delta_encoder(delta_path)
    resources = ServingResources.load(load_serving_config())
    try:
        unseen_articles = [
            {
                "id": "UNSEEN_FINANCE_01",
                "category": "finance",
                "subcategory": "markets",
                "title": "Federal Reserve signals cautious pause on interest rate cuts amid resilient hiring",
                "abstract": (
                    "Treasury yields climbed as central bank officials emphasized waiting for "
                    "clearer inflation progress before lowering benchmark borrowing costs."
                ),
            },
            {
                "id": "UNSEEN_SPORTS_01",
                "category": "sports",
                "subcategory": "football_nfl",
                "title": "Quarterback leads fourth-quarter comeback to clinch AFC division title in overtime",
                "abstract": (
                    "A 78-yard game-winning drive sealed the playoff berth as the defense forced "
                    "two late turnovers in freezing stadium conditions."
                ),
            },
        ]
        # Warmup one pass so measured latency excludes one-time PyTorch JIT/MKL init
        encode_articles_live(
            encoder, tokenizer, unseen_articles[:1], enc_meta["max_tokens"], enc_meta["text_format"]
        )
        per_article_ms = []
        vecs = []
        for art in unseen_articles:
            v, ms = encode_articles_live(
                encoder, tokenizer, [art], enc_meta["max_tokens"], enc_meta["text_format"]
            )
            vecs.append(v[0])
            per_article_ms.append(round(ms, 2))
        batch_vecs, batch_ms = encode_articles_live(
            encoder, tokenizer, unseen_articles, enc_meta["max_tokens"], enc_meta["text_format"]
        )
        del batch_vecs

        personas = get_sample_personas()
        finance_reader = next(
            (p for p in personas if "Tài chính" in (p.get("category_pref") or "")), personas[0]
        )
        sports_reader = next(
            (p for p in personas if "Thể thao" in (p.get("category_pref") or "")), personas[1]
        )
        readers = {
            "finance_reader": (finance_reader["id"], finance_reader["history_news_ids"]),
            "sports_reader": (sports_reader["id"], sports_reader["history_news_ids"]),
            "empty_history_prior": (None, []),
        }
        results: list[dict[str, Any]] = []
        for art, vec, ms in zip(unseen_articles, vecs, per_article_ms, strict=True):
            reader_scores = {
                label: {
                    "reader_id": rid,
                    **score_new_embedding(resources, vec, art["category"], hist),
                }
                for label, (rid, hist) in readers.items()
            }
            results.append(
                {
                    "article": art,
                    "encode_latency_ms_cpu": ms,
                    "embedding_norm": round(float(np.linalg.norm(vec)), 4),
                    "nearest_mind_neighbors": nearest_catalog_neighbors(resources, vec, top_n=5),
                    "scores_by_reader": reader_scores,
                }
            )
        report = {
            "delta_checkpoint": str(delta_path),
            "delta_size_mb": round(delta_path.stat().st_size / (1024 * 1024), 2),
            "encoder": enc_meta,
            "batch2_encode_latency_ms_cpu": round(batch_ms, 2),
            "articles": results,
        }
    finally:
        resources.close()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode & score unseen articles with PLM-MINER delta weights")
    parser.add_argument("--delta", type=Path, default=DEFAULT_DELTA_PATH)
    parser.add_argument("--demo-suite", action="store_true", help="Run 2-article Finance/Sports cold-start suite")
    parser.add_argument("--title", default="")
    parser.add_argument("--abstract", default="")
    parser.add_argument("--category", default="news")
    parser.add_argument("--subcategory", default="")
    parser.add_argument("--history", nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.demo_suite or not args.title:
        report = run_demo_suite(args.delta, args.output)
    else:
        encoder, tokenizer, enc_meta = load_delta_encoder(args.delta)
        resources = ServingResources.load(load_serving_config())
        try:
            art = {
                "title": args.title,
                "abstract": args.abstract,
                "category": args.category,
                "subcategory": args.subcategory,
            }
            vecs, ms = encode_articles_live(
                encoder, tokenizer, [art], enc_meta["max_tokens"], enc_meta["text_format"]
            )
            vec = vecs[0]
            report = {
                "article": art,
                "encode_latency_ms_cpu": round(ms, 2),
                "nearest_mind_neighbors": nearest_catalog_neighbors(resources, vec, top_n=5),
                "reader_score": score_new_embedding(resources, vec, args.category, args.history),
            }
        finally:
            resources.close()
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
