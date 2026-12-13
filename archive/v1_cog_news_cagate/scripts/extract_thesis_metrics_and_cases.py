"""Extract missing MIND benchmark metrics (AUC, MRR, nDCG@5, Cov@10, Gini@10)
and real Success Case Studies for Chapter 5 of the thesis.

1. Full Dev (376,471 impressions) AUC/MRR/nDCG@5 for fast baselines:
   exp00 (Random), exp01 (Popularity), exp02 (ItemKNN), exp03 (MF), exp04 (BPR).
2. Dev 20K (20,000 impressions) complete 4-metric MIND suite (AUC, MRR, nDCG@5, nDCG@10)
   + Beyond-Accuracy (Coverage@10, Gini@10) for exp05b (Content+Pop), exp13 (CoG-News GPU),
   and exp14t3 (CA-Gate + CoG-News).
3. Vivid real Success Case Studies comparing exp14t3 vs exp05b on MIND Dev:
   - Catalog-Cold News Win (seen_in_train == False, exp14t3 rank #1, exp05b rank > 10)
   - Multi-Interest User Win (user history spans >= 3 categories, exp14t3 rank #1, exp05b rank > 10)
   - Warm/Entity Semantic Win (exp14t3 rank #1, exp05b rank > 10)

Outputs:
  - reports/tables/thesis_metrics_supplement.json
  - reports/tables/success_cases_exp14t3.json
  - reports/tables/success_cases_exp14t3.md
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds
import torch

from src.analysis.error_analysis import load_news_lookup
from src.evaluation.beyond_accuracy import gini_from_exposure_counts
from src.evaluation.ranking_metrics import (
    auc_score,
    mind_mrr,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from src.models.base import BaseRecommender
from src.models.hybrid.ca_gate import _unix_seconds

ROOT = Path(__file__).resolve().parents[1]
DEV_IMPR = ROOT / "data" / "processed" / "mind_large" / "dev" / "impressions"
NEWS_PATHS = [
    str(ROOT / "data" / "processed" / "mind_large" / "train" / "news"),
    str(ROOT / "data" / "processed" / "mind_large" / "dev" / "news"),
    str(ROOT / "data" / "processed" / "mind_large" / "test" / "news"),
]
NUM_ITEMS = 130379

OUT_METRICS = ROOT / "reports" / "tables" / "thesis_metrics_supplement.json"
OUT_CASES_JSON = ROOT / "reports" / "tables" / "success_cases_exp14t3.json"
OUT_CASES_MD = ROOT / "reports" / "tables" / "success_cases_exp14t3.md"


def eval_model(
    ckpt_path: Path,
    sample_size: int | None = None,
    use_timestamp: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = BaseRecommender.load(ckpt_path)
    dataset = ds.dataset(str(DEV_IMPR), format="parquet")
    cols = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels", "candidate_seen_in_train_mask"]
    if use_timestamp and "timestamp" in dataset.schema.names:
        cols.append("timestamp")

    ndcg5_sum = 0.0
    ndcg10_sum = 0.0
    rec10_sum = 0.0
    mrr10_sum = 0.0
    auc_sum = 0.0
    mrr_sum = 0.0
    cold_ndcg5_sum = 0.0
    cold_ndcg10_sum = 0.0
    cold_count = 0
    exposure = np.zeros(NUM_ITEMS, dtype=np.int64)
    n = 0

    for batch in dataset.to_batches(columns=cols, batch_size=4096):
        rows = batch.to_pydict()
        for i in range(len(rows["user_idx"])):
            labels = rows["labels"][i] or []
            if sum(labels) == 0:
                continue
            u = int(rows["user_idx"][i])
            hist = rows["history_item_idxs"][i] or []
            cands = [int(c) for c in rows["candidate_item_idxs"][i]]
            seen_mask = rows["candidate_seen_in_train_mask"][i]
            truth = {cands[j] for j, lab in enumerate(labels) if int(lab) == 1}
            cold_truth = {cands[j] for j, lab in enumerate(labels) if int(lab) == 1 and not seen_mask[j]}
            kwargs: dict[str, Any] = {"history_item_idxs": hist}
            if use_timestamp and "timestamp" in rows:
                kwargs["impression_time"] = _unix_seconds(rows["timestamp"][i])

            scores = np.asarray(
                model.predict(np.array([u]), np.asarray(cands), **kwargs),
                dtype=np.float64,
            ).reshape(-1)
            order = np.argsort(-scores, kind="stable")
            ranked = [cands[j] for j in order]
            lab_arr = np.fromiter((c in truth for c in cands), dtype=bool, count=len(cands))

            ndcg5_sum += ndcg_at_k(ranked, truth, 5)
            ndcg10_sum += ndcg_at_k(ranked, truth, 10)
            rec10_sum += recall_at_k(ranked, truth, 10)
            mrr10_sum += mrr_at_k(ranked, truth, 10)
            auc_sum += auc_score(scores, lab_arr)
            mrr_sum += mind_mrr(scores, lab_arr)
            for item in ranked[:10]:
                if 0 <= item < NUM_ITEMS:
                    exposure[item] += 1
            if cold_truth:
                cold_ndcg5_sum += ndcg_at_k(ranked, cold_truth, 5)
                cold_ndcg10_sum += ndcg_at_k(ranked, cold_truth, 10)
                cold_count += 1

            n += 1
            if sample_size is not None and n >= sample_size:
                break
        if sample_size is not None and n >= sample_size:
            break

    elapsed = time.perf_counter() - t0
    cov10 = float((exposure > 0).sum()) / NUM_ITEMS
    gini10 = gini_from_exposure_counts(exposure)
    res = {
        "evaluated_impressions": n,
        "elapsed_seconds": round(elapsed, 2),
        "NDCG@5": round(ndcg5_sum / n, 6),
        "NDCG@10": round(ndcg10_sum / n, 6),
        "Recall@10": round(rec10_sum / n, 6),
        "MRR@10": round(mrr10_sum / n, 6),
        "AUC": round(auc_sum / n, 6),
        "MRR": round(mrr_sum / n, 6),
        "catalog_cold_count": cold_count,
        "catalog_cold_NDCG@5": round(cold_ndcg5_sum / max(cold_count, 1), 6),
        "catalog_cold_NDCG@10": round(cold_ndcg10_sum / max(cold_count, 1), 6),
        "Coverage@10": round(cov10, 6),
        "Gini@10": round(gini10, 6),
    }
    print(f"Done {ckpt_path.name} (n={n}) in {elapsed:.1f}s -> NDCG@5={res['NDCG@5']:.4f}, NDCG@10={res['NDCG@10']:.4f}, AUC={res['AUC']:.4f}, MRR={res['MRR']:.4f}")
    return res


def extract_success_cases(max_scan: int = 5000) -> list[dict[str, Any]]:
    """Find vivid Success Case Studies where exp14t3 ranks the clicked article #1 while exp05b misses Top-10."""
    print(f"Scanning up to {max_scan} Dev impressions for Success Case Studies...")
    news = load_news_lookup(NEWS_PATHS, NUM_ITEMS)
    m_main = BaseRecommender.load(ROOT / "artifacts" / "checkpoints" / "exp14t3_mind_cagate_cognews_ca_gate.pkl")
    m_base = BaseRecommender.load(ROOT / "artifacts" / "checkpoints" / "exp05b_mind_content_pop_content_based.pkl")
    branch_names = list(m_main.branches.keys())

    dataset = ds.dataset(str(DEV_IMPR), format="parquet")
    cols = ["impression_id", "user_idx", "history_item_idxs", "candidate_item_idxs", "labels", "candidate_seen_in_train_mask", "timestamp"]

    best_cases: dict[str, dict[str, Any]] = {}
    scanned = 0
    for batch in dataset.to_batches(columns=cols, batch_size=1024):
        rows = batch.to_pydict()
        for i in range(len(rows["user_idx"])):
            labels = rows["labels"][i] or []
            if sum(labels) == 0:
                continue
            scanned += 1
            u = int(rows["user_idx"][i])
            hist = [int(h) for h in (rows["history_item_idxs"][i] or [])]
            cands = [int(c) for c in rows["candidate_item_idxs"][i]]
            seen_mask = rows["candidate_seen_in_train_mask"][i]
            if len(hist) < 4 or len(cands) < 15 or len(cands) > 90:
                continue
            clicked_pos = [j for j, lab in enumerate(labels) if int(lab) == 1]
            clicked_items = [cands[j] for j in clicked_pos]
            hist_cats = {news["category"][h] for h in hist if 0 <= h < NUM_ITEMS and news["category"][h]}

            # Score baseline first (fast)
            s_base = np.asarray(
                m_base.predict(np.array([u]), np.asarray(cands), history_item_idxs=hist),
                dtype=np.float64,
            ).reshape(-1)
            r_base = [cands[j] for j in np.argsort(-s_base, kind="stable")]
            base_ranks = [r_base.index(c) + 1 for c in clicked_items]
            min_base_rank = min(base_ranks)
            if min_base_rank <= 10:
                continue  # we want clear wins where exp05b completely misses Top-10

            # Now score exp14t3 with explain
            ts = _unix_seconds(rows["timestamp"][i])
            out = m_main.explain(u, np.asarray(cands, dtype=np.int64), hist, impression_time=ts)
            s_main = np.asarray(out["score"], dtype=np.float64).reshape(-1)
            r_main = [cands[j] for j in np.argsort(-s_main, kind="stable")]
            main_ranks = [r_main.index(c) + 1 for c in clicked_items]
            min_main_rank = min(main_ranks)
            if min_main_rank != 1:
                continue  # we want rank #1 perfection!

            hit_item = r_main[0]
            hit_idx = cands.index(hit_item)
            is_cold = not bool(seen_mask[hit_idx])
            hit_weights = {b: round(float(out[f"w_{b}"][hit_idx]) * 100.0, 1) for b in branch_names}
            avg_weights = {b: round(float(np.mean(out[f"w_{b}"])) * 100.0, 1) for b in branch_names}

            # Classify into desired archetypes
            bucket = None
            if is_cold and "catalog_cold_win" not in best_cases and news["has_entity"][hit_item]:
                bucket = "catalog_cold_win"
            elif (not is_cold) and len(hist_cats) >= 4 and "multi_interest_win" not in best_cases:
                # Check that clicked category is in user's history but not the single most recent item
                last_cat = news["category"][hist[-1]]
                hit_cat = news["category"][hit_item]
                if hit_cat in hist_cats and hit_cat != last_cat:
                    bucket = "multi_interest_win"
            elif is_cold and "catalog_cold_win_2" not in best_cases:
                bucket = "catalog_cold_win_2"

            if bucket is not None:
                best_cases[bucket] = {
                    "case_type": bucket,
                    "impression_id": int(rows["impression_id"][i]),
                    "user_idx": u,
                    "history_len": len(hist),
                    "history_distinct_categories": len(hist_cats),
                    "num_candidates": len(cands),
                    "clicked_item_is_catalog_cold": is_cold,
                    "clicked_item_has_entity": bool(news["has_entity"][hit_item]),
                    "exp14t3_rank": int(min_main_rank),
                    "exp05b_rank": int(min_base_rank),
                    "exp14t3_ndcg10": round(ndcg_at_k(r_main, set(clicked_items), 10), 4),
                    "exp05b_ndcg10": round(ndcg_at_k(r_base, set(clicked_items), 10), 4),
                    "clicked_item_branch_weights_pct": hit_weights,
                    "impression_avg_branch_weights_pct": avg_weights,
                    "recent_history": [f"[{news['category'][h]}] {news['title'][h]}" for h in hist[-5:]],
                    "clicked_articles": [f"[{news['category'][c]}] {news['title'][c]}" for c in clicked_items],
                    "exp14t3_top3": [f"[{news['category'][c]}] {news['title'][c]}" for c in r_main[:3]],
                    "exp05b_top3": [f"[{news['category'][c]}] {news['title'][c]}" for c in r_base[:3]],
                }
                print(f"Found {bucket}: impr={rows['impression_id'][i]}, exp14t3 rank={min_main_rank} vs exp05b rank={min_base_rank}, cold={is_cold}")

            if "catalog_cold_win" in best_cases and "multi_interest_win" in best_cases:
                break
            if scanned >= max_scan:
                break
        if ("catalog_cold_win" in best_cases and "multi_interest_win" in best_cases) or scanned >= max_scan:
            break

    return [best_cases[k] for k in ("catalog_cold_win", "multi_interest_win", "catalog_cold_win_2") if k in best_cases][:2]


def main() -> None:
    torch.set_num_threads(1)
    results: dict[str, Any] = {"full_dev": {}, "dev_20k": {}}

    # 1. Fast baselines on Full Dev (376,471 impressions)
    fast_full = [
        ("exp00_mind_random", "exp00_mind_random_random.pkl"),
        ("exp01_mind_popularity", "exp01_mind_popularity_popularity.pkl"),
        ("exp02_mind_itemknn", "exp02_mind_itemknn_itemknn.pkl"),
        ("exp03_mind_mf", "exp03_mind_mf_matrix_factorization.pkl"),
        ("exp04_mind_bpr", "exp04_mind_bpr_bpr.pkl"),
    ]
    for key, fname in fast_full:
        p = ROOT / "artifacts" / "checkpoints" / fname
        if p.exists():
            results["full_dev"][key] = eval_model(p, sample_size=None, use_timestamp=False)

    # 2. Heavier models on Dev 20K (same first 20,000 Dev impressions) for nDCG@5 / AUC / MRR / Cov@10 / Gini@10
    dev20k_models = [
        ("exp05_mind_content", "exp05_mind_content_content_based.pkl", False),
        ("exp05b_mind_content_pop", "exp05b_mind_content_pop_content_based.pkl", False),
        ("exp10_mind_hybrid", "exp10_mind_hybrid_hybrid.pkl", False),
        ("exp13_mind_cog_news", "exp13_mind_cog_news_cog_news.pkl", True),
        ("exp14t3_mind_cagate_cognews", "exp14t3_mind_cagate_cognews_ca_gate.pkl", True),
    ]
    for key, fname, use_ts in dev20k_models:
        p = ROOT / "artifacts" / "checkpoints" / fname
        if p.exists():
            results["dev_20k"][key] = eval_model(p, sample_size=20000, use_timestamp=use_ts)

    OUT_METRICS.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_METRICS}")

    # 3. Extract vivid Success Case Studies
    cases = extract_success_cases(max_scan=5000)
    OUT_CASES_JSON.write_text(json.dumps({"cases": cases}, indent=2, ensure_ascii=False), encoding="utf-8")
    md_lines = ["# Success Case Studies — `exp14t3` vs `exp05b` (MIND Large Dev)\n"]
    for idx, c in enumerate(cases, 1):
        md_lines.append(f"## Success Case #{idx}: Impression `{c['impression_id']}` (`{c['case_type']}`, {c['num_candidates']} candidates)")
        md_lines.append(f"- **exp14t3 rank:** #{c['exp14t3_rank']} (`NDCG@10={c['exp14t3_ndcg10']}`) vs **exp05b rank:** #{c['exp05b_rank']} (`NDCG@10={c['exp05b_ndcg10']}`)")
        md_lines.append(f"- **Catalog-Cold:** `{c['clicked_item_is_catalog_cold']}`, **Has Wikidata Entity:** `{c['clicked_item_has_entity']}`")
        md_lines.append(f"- **Clicked Item CA-Gate Weights:** `{c['clicked_item_branch_weights_pct']}`")
        md_lines.append("- **Recent History:** " + "; ".join(c["recent_history"]))
        md_lines.append("- **Clicked:** " + "; ".join(c["clicked_articles"]))
        md_lines.append("- **exp14t3 Top-3:** " + "; ".join(c["exp14t3_top3"]))
        md_lines.append("- **exp05b Top-3:** " + "; ".join(c["exp05b_top3"]) + "\n")
    OUT_CASES_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved {OUT_CASES_JSON} and {OUT_CASES_MD}")


if __name__ == "__main__":
    main()
