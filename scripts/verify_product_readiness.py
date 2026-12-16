"""Comprehensive commercial-readiness verification against the live serving API.

Tests all four product-readiness layers:
1. Guest 30-second cold-start -> session personalization journey.
2. True multi-interest ranking on mixed 2-topic history (Sports + Finance).
3. Adaptive reranking contrast between a focused (1-category) and broad (5-category) reader,
   including verification of ``DIVERSIFIED_FOR_YOU`` reason labels on promoted items.
4. Dirty-data and boundary API stress tests (invalid IDs, duplicate IDs, 80-item long
   history, K=1/5/10/20/250 dynamic expansion, K=0/-1/501 Pydantic 422 validation).
5. Verification that 0-click cold-start catalog articles are actively retrieved and ranked
   into top-10 by the live FAISS + PLM-MINER service.

Usage:
    python scripts/verify_product_readiness.py --base-url http://127.0.0.1:8765 \
        --output reports/benchmarks/product_readiness.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.serving.reranking import load_rerank_metadata  # noqa: E402
from src.serving.resources import IdMappings  # noqa: E402


def _category_counts(resp: dict[str, Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in resp.get("recommendations", []):
        cat = item.get("article", {}).get("category") or "unknown"
        counts[cat] += 1
    return dict(counts.most_common())


def _pick_articles_by_category(
    bundle_dir: Path, category: str, count: int, *, min_clicks: int = 1
) -> list[str]:
    mappings = IdMappings.load(
        bundle_dir / "mappings" / "users.parquet", bundle_dir / "mappings" / "items.parquet"
    )
    categories, click_counts = load_rerank_metadata(bundle_dir / "rerank_metadata.npz")
    candidates = [
        (int(click_counts[i]), mappings.idx_to_news[i])
        for i, cat in enumerate(categories)
        if cat == category and click_counts[i] >= min_clicks and i in mappings.idx_to_news
    ]
    candidates.sort(key=lambda x: -x[0])
    # Skip the very top 3 mega-popular ones so we test mid-head/normal articles
    picked = [nid for _, nid in candidates[5 : 5 + count]]
    return picked


def _zero_click_news_ids(bundle_dir: Path) -> tuple[set[str], int, int]:
    mappings = IdMappings.load(
        bundle_dir / "mappings" / "users.parquet", bundle_dir / "mappings" / "items.parquet"
    )
    _, click_counts = load_rerank_metadata(bundle_dir / "rerank_metadata.npz")
    zero_ids = {
        mappings.idx_to_news[i]
        for i, cnt in enumerate(click_counts)
        if cnt == 0 and i in mappings.idx_to_news
    }
    return zero_ids, len(zero_ids), int(click_counts.size)


def _article_titles(bundle_dir: Path, news_ids: list[str]) -> dict[str, str]:
    db_path = bundle_dir / "metadata" / "news_metadata.sqlite"
    if not db_path.exists() or not news_ids:
        return {}
    conn = sqlite3.connect(str(db_path))
    try:
        placeholders = ",".join("?" for _ in news_ids)
        rows = conn.execute(
            f"SELECT news_id, title FROM news WHERE news_id IN ({placeholders})", news_ids
        ).fetchall()
        return {str(r[0]): str(r[1]) for r in rows}
    finally:
        conn.close()


def run_verification(base_url: str, bundle_dir: Path) -> dict[str, Any]:
    url = base_url.rstrip("/")
    results: dict[str, Any] = {"base_url": url, "checks": {}, "all_passed": False}

    sports_ids = _pick_articles_by_category(bundle_dir, "sports", 10)
    finance_ids = _pick_articles_by_category(bundle_dir, "finance", 10)
    health_ids = _pick_articles_by_category(bundle_dir, "health", 5)
    travel_ids = _pick_articles_by_category(bundle_dir, "travel", 5)
    food_ids = _pick_articles_by_category(bundle_dir, "foodanddrink", 5)
    autos_ids = _pick_articles_by_category(bundle_dir, "autos", 5)
    zero_click_ids, zero_count, total_items = _zero_click_news_ids(bundle_dir)

    with httpx.Client(timeout=60.0) as client:
        ready = client.get(f"{url}/ready")
        ready.raise_for_status()
        results["ready"] = ready.json()
        personas = client.get(f"{url}/api/personas").json()
        results["personas_count"] = len(personas)

        # Warmup
        client.post(f"{url}/recommend", json={"history_news_ids": sports_ids[:3], "top_k": 10})

        # 1A. Guest 30-second cold-start -> mark 3 sports articles -> session personalization
        r_guest = client.post(
            f"{url}/api/recommend-rich",
            json={"user_id": None, "history_news_ids": [], "top_k": 10, "diversify": False},
        )
        r_guest.raise_for_status()
        b_guest = r_guest.json()
        r_after = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": None,
                "history_news_ids": sports_ids[:3],
                "top_k": 10,
                "filter_seen": True,
                "diversify": False,
            },
        )
        r_after.raise_for_status()
        b_after = r_after.json()
        guest_ids = [x["news_id"] for x in b_guest["recommendations"]]
        after_ids = [x["news_id"] for x in b_after["recommendations"]]
        assert b_guest["fallback_reason"] == "COLD_USER"
        assert b_after["degraded"] is False and b_after["cold_user"] is True
        assert set(sports_ids[:3]).isdisjoint(after_ids), "filter_seen failed to hide read items"
        results["checks"]["1a_guest_to_session"] = {
            "guest_latency_ms": b_guest["latency_ms"],
            "guest_fallback": b_guest["fallback_reason"],
            "guest_categories": _category_counts(b_guest),
            "session_latency_ms": b_after["latency_ms"],
            "session_categories": _category_counts(b_after),
            "overlap_before_after": len(set(guest_ids) & set(after_ids)),
            "seen_hidden": set(sports_ids[:3]).isdisjoint(after_ids),
            "passed": True,
        }

        # 1B. True Multi-Interest: 3 Sports + 3 Finance mixed history
        mixed_history = [
            sports_ids[0],
            finance_ids[0],
            sports_ids[1],
            finance_ids[1],
            sports_ids[2],
            finance_ids[2],
        ]
        r_multi = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": None,
                "history_news_ids": mixed_history,
                "top_k": 10,
                "filter_seen": True,
                "diversify": False,
            },
        )
        r_multi.raise_for_status()
        b_multi = r_multi.json()
        multi_cats = _category_counts(b_multi)
        r_multi_div = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": None,
                "history_news_ids": mixed_history,
                "top_k": 10,
                "filter_seen": True,
                "diversify": True,
            },
        )
        r_multi_div.raise_for_status()
        b_multi_div = r_multi_div.json()
        multi_div_cats = _category_counts(b_multi_div)
        has_both_off = multi_cats.get("sports", 0) > 0 and multi_cats.get("finance", 0) > 0
        has_both_on = multi_div_cats.get("sports", 0) > 0 and multi_div_cats.get("finance", 0) > 0
        results["checks"]["1b_multi_interest_2topics"] = {
            "history_ids": mixed_history,
            "rerank_off_categories": multi_cats,
            "rerank_off_has_both": has_both_off,
            "rerank_on_categories": multi_div_cats,
            "rerank_on_has_both": has_both_on,
            "rerank_off_latency_ms": b_multi["latency_ms"],
            "rerank_on_latency_ms": b_multi_div["latency_ms"],
            "passed": bool(has_both_off and has_both_on),
        }

        # 1C. Adaptive Reranking Contrast: Real Focused (U375076: 24/24 sports, E_u=0)
        # vs Real Broad (U107107: 82 multi-topic articles, high E_u)
        persona_by_id = {p["id"]: p for p in personas}
        focused_persona = persona_by_id.get("U375076")
        broad_persona = persona_by_id.get("U107107")
        focused_hist = (
            focused_persona["history_news_ids"] if focused_persona else finance_ids[:6]
        )
        broad_hist = (
            broad_persona["history_news_ids"]
            if broad_persona
            else [sports_ids[0], finance_ids[0], health_ids[0], travel_ids[0], food_ids[0], autos_ids[0]]
        )

        def _contrast(user_id: str | None, hist: list[str]) -> dict[str, Any]:
            off = client.post(
                f"{url}/api/recommend-rich",
                json={
                    "user_id": user_id,
                    "history_news_ids": hist,
                    "top_k": 10,
                    "filter_seen": True,
                    "diversify": False,
                },
            ).json()
            on = client.post(
                f"{url}/api/recommend-rich",
                json={
                    "user_id": user_id,
                    "history_news_ids": hist,
                    "top_k": 10,
                    "filter_seen": True,
                    "diversify": True,
                },
            ).json()
            off_ids = [x["news_id"] for x in off["recommendations"]]
            on_ids = [x["news_id"] for x in on["recommendations"]]
            promoted = [
                {
                    "rank": x["rank"],
                    "news_id": x["news_id"],
                    "category": x["article"]["category"],
                    "reason_code": x["reason_code"],
                    "pre_rerank_rank": x["reason_evidence"].get("pre_rerank_rank"),
                }
                for x in on["recommendations"]
                if x["reason_code"] == "DIVERSIFIED_FOR_YOU"
            ]
            return {
                "user_id": user_id,
                "history_len": len(hist),
                "off_categories": _category_counts(off),
                "on_categories": _category_counts(on),
                "distinct_cats_off": len(_category_counts(off)),
                "distinct_cats_on": len(_category_counts(on)),
                "new_items_entered_top10": len(set(on_ids) - set(off_ids)),
                "positions_changed": sum(a != b for a, b in zip(off_ids, on_ids, strict=True)),
                "promoted_items": promoted,
            }

        focused_cmp = _contrast("U375076" if focused_persona else None, focused_hist)
        broad_cmp = _contrast("U107107" if broad_persona else None, broad_hist)
        # Also verify U655197 (N84306 Entertainment then N32909 Finance -> recent Finance) at K=5
        u655_off = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": "U655197",
                "history_news_ids": ["N84306", "N32909"],
                "top_k": 5,
                "filter_seen": True,
                "diversify": False,
            },
        ).json()
        u655_on = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": "U655197",
                "history_news_ids": ["N84306", "N32909"],
                "top_k": 5,
                "filter_seen": True,
                "diversify": True,
            },
        ).json()
        results["checks"]["1c_adaptive_focused_vs_broad"] = {
            "focused_1cat_reader": focused_cmp,
            "broad_multitopic_reader": broad_cmp,
            "u655197_k5_off_categories": _category_counts(u655_off),
            "u655197_k5_on_categories": _category_counts(u655_on),
            "u655197_k5_on_rank5_reason": u655_on["recommendations"][4]["reason_code"],
            "u655197_k5_on_rank5_evidence": u655_on["recommendations"][4]["reason_evidence"],
            "passed": (
                focused_cmp["positions_changed"] == 0
                and broad_cmp["distinct_cats_on"] > broad_cmp["distinct_cats_off"]
                and len(broad_cmp["promoted_items"]) > 0
            ),
        }

        # 2. API Dirty-Data & Boundary Stress Tests
        r_invalid = client.post(
            f"{url}/recommend",
            json={"user_id": "UNKNOWN_USER", "history_news_ids": ["INVALID_ID_999"], "top_k": 10},
        )
        assert r_invalid.status_code == 200 and r_invalid.json()["fallback_reason"] == "COLD_USER"

        r_dup = client.post(
            f"{url}/recommend",
            json={
                "user_id": "U655197",
                "history_news_ids": ["N32909", "N32909", "N84306", "N84306"],
                "top_k": 5,
                "diversify": False,
            },
        )
        r_clean = client.post(
            f"{url}/recommend",
            json={
                "user_id": "U655197",
                "history_news_ids": ["N32909", "N84306"],
                "top_k": 5,
                "diversify": False,
            },
        )
        assert r_dup.status_code == 200 and r_clean.status_code == 200
        dup_matches_clean = [x["news_id"] for x in r_dup.json()["recommendations"]] == [
            x["news_id"] for x in r_clean.json()["recommendations"]
        ]
        assert dup_matches_clean

        long_hist = (sports_ids + finance_ids + health_ids + travel_ids + food_ids + autos_ids) * 2
        long_hist = long_hist[:80]
        r_long = client.post(
            f"{url}/recommend",
            json={"user_id": None, "history_news_ids": long_hist, "top_k": 10},
        )
        assert r_long.status_code == 200 and r_long.json()["degraded"] is False

        k_checks = {}
        for k_val in (1, 5, 10, 20, 250):
            rk = client.post(
                f"{url}/recommend",
                json={"history_news_ids": sports_ids[:5], "top_k": k_val, "diversify": False},
            )
            assert rk.status_code == 200, f"K={k_val} failed with {rk.status_code}"
            bk = rk.json()
            assert len(bk["recommendations"]) == k_val, f"K={k_val} returned {len(bk['recommendations'])}"
            k_checks[f"k_{k_val}"] = {
                "status": rk.status_code,
                "returned": len(bk["recommendations"]),
                "latency_ms": bk["latency_ms"],
                "degraded": bk["degraded"],
            }

        bad_k_checks = {}
        for bad_k in (0, -1, 501):
            rb = client.post(f"{url}/recommend", json={"history_news_ids": [], "top_k": bad_k})
            assert rb.status_code == 422, f"bad K={bad_k} expected 422 got {rb.status_code}"
            bad_k_checks[f"k_{bad_k}"] = rb.status_code

        results["checks"]["2_dirty_data_and_boundaries"] = {
            "invalid_id_status": r_invalid.status_code,
            "invalid_id_fallback": r_invalid.json()["fallback_reason"],
            "duplicate_history_matches_clean": dup_matches_clean,
            "long_history_80_status": r_long.status_code,
            "long_history_80_latency_ms": r_long.json()["latency_ms"],
            "valid_k_checks": k_checks,
            "invalid_k_422_checks": bad_k_checks,
            "passed": True,
        }

        # 3A. Cold-start 0-click articles inside the 130,379 FAISS index
        zero_hits_total = 0
        zero_examples: list[dict[str, Any]] = []
        warm_personas = [p for p in personas if p.get("history_news_ids")]
        for p in warm_personas:
            rp = client.post(
                f"{url}/api/recommend-rich",
                json={
                    "user_id": p["id"],
                    "history_news_ids": p["history_news_ids"][-20:],
                    "top_k": 10,
                    "filter_seen": True,
                    "diversify": False,
                },
            ).json()
            for item in rp["recommendations"]:
                if item["news_id"] in zero_click_ids:
                    zero_hits_total += 1
                    if len(zero_examples) < 5:
                        zero_examples.append(
                            {
                                "persona_id": p["id"],
                                "rank": item["rank"],
                                "news_id": item["news_id"],
                                "category": item["article"]["category"],
                                "title": item["article"]["title"],
                                "score": round(item["score"], 4),
                            }
                        )
        results["checks"]["3a_catalog_zero_click_cold_start"] = {
            "total_indexed_articles": total_items,
            "zero_click_articles_in_index": zero_count,
            "zero_click_share_pct": round(100.0 * zero_count / total_items, 2),
            "warm_personas_tested": len(warm_personas),
            "zero_click_items_in_top10_total": zero_hits_total,
            "zero_click_share_in_top10_pct": round(
                100.0 * zero_hits_total / max(1, len(warm_personas) * 10), 2
            ),
            "sample_top10_zero_click_items": zero_examples,
            "passed": zero_hits_total > 0,
        }

    results["all_passed"] = all(v["passed"] for v in results["checks"].values())
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify commercial product readiness against live API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--bundle-dir", type=Path, default=Path("artifacts/serving/current"))
    parser.add_argument("--output", type=Path, default=Path("reports/benchmarks/product_readiness.json"))
    args = parser.parse_args()
    res = run_verification(args.base_url, args.bundle_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
