"""Error analysis: why does a model miss (NDCG@10 = 0) on some impressions?

Every failed impression is tagged with (non-exclusive) causes, each measurable:

* ``empty_history``        — no click history at all,
* ``short_history``        — 1..5 history clicks,
* ``topic_shift``          — none of the clicked categories appears in the history,
* ``cold_click``           — a clicked item was never seen during training,
* ``no_entity_click``      — a clicked item has no Wikidata entity,
* ``no_abstract_click``    — a clicked item has an empty abstract,
* ``popular_click``        — a clicked item is in the train head (top 20% by clicks),
* ``many_candidates``      — more than 50 candidates in the impression.

Rates are compared between failed and successful impressions (lift = rate_fail / rate_ok),
and a handful of real MIND examples (titles) are exported as case studies.

    python -m src.analysis.error_analysis \\
        --checkpoint artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl \\
        --sample-size 20000
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds

from src.evaluation.item_slices import HEAD, build_item_popularity_groups
from src.evaluation.ranking_metrics import ndcg_at_k
from src.models.base import BaseRecommender
from src.reranking.pipeline import load_train_click_counts

CAUSES = (
    "empty_history",
    "short_history",
    "topic_shift",
    "cold_click",
    "no_entity_click",
    "no_abstract_click",
    "popular_click",
    "many_candidates",
)


def load_news_lookup(news_paths: list[str], num_items: int) -> dict[str, list[Any]]:
    lookup: dict[str, list[Any]] = {
        "category": [""] * num_items,
        "title": [""] * num_items,
        "has_entity": [False] * num_items,
        "has_abstract": [False] * num_items,
    }
    columns = [
        "item_idx",
        "category",
        "title",
        "abstract",
        "title_entity_ids",
        "abstract_entity_ids",
    ]
    for path in news_paths:
        if not Path(path).exists():
            continue
        for batch in ds.dataset(path, format="parquet").to_batches(columns=columns):
            rows = batch.to_pydict()
            for i, item in enumerate(rows["item_idx"]):
                if not 0 <= item < num_items or lookup["title"][item]:
                    continue
                lookup["category"][item] = rows["category"][i] or ""
                lookup["title"][item] = rows["title"][i] or ""
                lookup["has_abstract"][item] = bool(rows["abstract"][i])
                lookup["has_entity"][item] = bool(
                    (rows["title_entity_ids"][i] or []) + (rows["abstract_entity_ids"][i] or [])
                )
    return lookup


def tag_impression(
    history: list[int],
    clicked: list[int],
    num_candidates: int,
    seen_mask: dict[int, bool],
    news: dict[str, list[Any]],
    head_codes: np.ndarray,
) -> dict[str, bool]:
    history_categories = {news["category"][h] for h in history if 0 <= h < len(news["category"])}
    clicked_categories = {news["category"][c] for c in clicked}
    return {
        "empty_history": len(history) == 0,
        "short_history": 0 < len(history) <= 5,
        "topic_shift": bool(history) and not (clicked_categories & history_categories),
        "cold_click": any(not seen_mask.get(c, True) for c in clicked),
        "no_entity_click": any(not news["has_entity"][c] for c in clicked),
        "no_abstract_click": any(not news["has_abstract"][c] for c in clicked),
        "popular_click": any(head_codes[c] == HEAD for c in clicked if c < head_codes.size),
        "many_candidates": num_candidates > 50,
    }


def run_error_analysis(
    model: BaseRecommender,
    impressions_path: str,
    news_paths: list[str],
    train_interactions: str,
    num_items: int,
    sample_size: int | None = 20000,
    num_cases: int = 5,
) -> dict[str, Any]:
    news = load_news_lookup(news_paths, num_items)
    head_codes = build_item_popularity_groups(
        load_train_click_counts(train_interactions, num_items), head_fraction=0.20
    ).group_codes
    columns = [
        "impression_id",
        "user_idx",
        "history_item_idxs",
        "candidate_item_idxs",
        "labels",
        "candidate_seen_in_train_mask",
    ]
    counts = {"fail": dict.fromkeys(CAUSES, 0), "ok": dict.fromkeys(CAUSES, 0)}
    totals = {"fail": 0, "ok": 0}
    cases: list[dict[str, Any]] = []
    evaluated = 0
    for batch in ds.dataset(impressions_path, format="parquet").to_batches(columns=columns):
        rows = batch.to_pydict()
        for i in range(len(rows["user_idx"])):
            labels = rows["labels"][i] or []
            if sum(labels) == 0:
                continue
            candidates = [int(c) for c in rows["candidate_item_idxs"][i]]
            history = [int(h) for h in rows["history_item_idxs"][i] or []]
            clicked = [c for c, label in zip(candidates, labels, strict=True) if label]
            scores = np.asarray(
                model.predict(
                    np.array([int(rows["user_idx"][i])]),
                    np.asarray(candidates),
                    history_item_idxs=history,
                )
            ).reshape(-1)
            ranked = [candidates[j] for j in np.argsort(-scores, kind="stable")]
            ndcg = ndcg_at_k(ranked, set(clicked), 10)
            outcome = "fail" if ndcg == 0.0 else "ok"
            seen = dict(zip(candidates, rows["candidate_seen_in_train_mask"][i], strict=True))
            tags = tag_impression(history, clicked, len(candidates), seen, news, head_codes)
            totals[outcome] += 1
            for cause, active in tags.items():
                counts[outcome][cause] += int(active)
            if outcome == "fail" and len(cases) < num_cases and history and tags["topic_shift"]:
                cases.append(
                    {
                        "impression_id": int(rows["impression_id"][i]),
                        "causes": [c for c, v in tags.items() if v],
                        "recent_history": [
                            f"[{news['category'][h]}] {news['title'][h]}" for h in history[-5:]
                        ],
                        "clicked": [f"[{news['category'][c]}] {news['title'][c]}" for c in clicked],
                        "model_top3": [
                            f"[{news['category'][c]}] {news['title'][c]}" for c in ranked[:3]
                        ],
                    }
                )
            evaluated += 1
            if sample_size is not None and evaluated >= sample_size:
                break
        if sample_size is not None and evaluated >= sample_size:
            break

    table = []
    for cause in CAUSES:
        fail_rate = counts["fail"][cause] / max(1, totals["fail"])
        ok_rate = counts["ok"][cause] / max(1, totals["ok"])
        table.append(
            {
                "cause": cause,
                "fail_rate": round(fail_rate, 4),
                "ok_rate": round(ok_rate, 4),
                "lift": round(fail_rate / ok_rate, 3) if ok_rate > 0 else None,
            }
        )
    table.sort(key=lambda row: -(row["lift"] or 0))
    return {
        "impressions_path": impressions_path,
        "evaluated_impressions": evaluated,
        "failed_impressions": totals["fail"],
        "failure_rate": round(totals["fail"] / max(1, evaluated), 4),
        "causes": table,
        "case_studies": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Failure analysis of a recommender on Dev")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--impressions", default="data/processed/mind_large/dev/impressions")
    parser.add_argument(
        "--train-interactions", default="data/processed/mind_large/train/positive_interactions"
    )
    parser.add_argument(
        "--news-paths",
        nargs="*",
        default=[
            "data/processed/mind_large/train/news",
            "data/processed/mind_large/dev/news",
            "data/processed/mind_large/test/news",
        ],
    )
    parser.add_argument("--num-items", type=int, default=130379)
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--output", default="reports/tables/error_analysis")
    args = parser.parse_args()
    report = run_error_analysis(
        BaseRecommender.load(args.checkpoint),
        args.impressions,
        args.news_paths,
        args.train_interactions,
        args.num_items,
        args.sample_size,
    )
    report["checkpoint"] = args.checkpoint
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["cause", "fail_rate", "ok_rate", "lift"])
        writer.writeheader()
        writer.writerows(report["causes"])
    print(json.dumps({k: v for k, v in report.items() if k != "case_studies"}, indent=2))


if __name__ == "__main__":
    main()
