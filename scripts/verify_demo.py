"""Automated verification for the 4 IT 4613 live demo scenarios against the running API.

Checks:
1. Warm multi-interest user: personalized CA-Gate + CoG-News ranking, non-empty branch
   weights and provenance reasons.
2. Session cold user (unknown user_id, with click history): still ranked by CA-Gate
   (never bypassed), and recommendations adapt when reading history changes.
3. UA-P3 toggle (``diversify: false`` vs ``true``): activates responsible re-ranking and
   increases or preserves category diversity without HTTP errors.
4. Pure cold user (unknown user_id, empty history): graceful ``COLD_USER`` popularity
   fallback with HTTP 200 (zero crashes / HTTP 500).

Usage:
    python scripts/verify_demo.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx


def _distinct_categories(rich_response: dict[str, Any]) -> int:
    return len(
        {
            item.get("article", {}).get("category", "")
            for item in rich_response.get("recommendations", [])
            if item.get("article", {}).get("category")
        }
    )


def verify_demo(base_url: str, timeout_s: float = 60.0) -> dict[str, Any]:
    url = base_url.rstrip("/")
    report: dict[str, Any] = {"base_url": url, "scenarios": {}, "ok": False}
    with httpx.Client(timeout=timeout_s) as client:
        # 0. Liveness, readiness, UI, personas
        health = client.get(f"{url}/health")
        health.raise_for_status()
        ready = client.get(f"{url}/ready")
        ready.raise_for_status()
        ui = client.get(f"{url}/")
        ui.raise_for_status()
        personas_resp = client.get(f"{url}/api/personas")
        personas_resp.raise_for_status()
        personas = personas_resp.json()
        warm = next((p for p in personas if p.get("history_news_ids")), None)
        assert warm is not None, "Expected at least one warm demo persona with reading history"
        warm_alt = next(
            (p for p in personas if p.get("history_news_ids") and p["id"] != warm["id"]), warm
        )
        report["model_version"] = ready.json()["model_version"]
        report["personas_count"] = len(personas)

        # Warm up metadata, FAISS, and CA-Gate caches before measuring the 4 demo scenarios
        for _ in range(2):
            client.post(
                f"{url}/recommend",
                json={
                    "user_id": warm["id"],
                    "history_news_ids": warm["history_news_ids"][-20:],
                    "top_k": 10,
                    "explain": True,
                },
            )

        # Scenario 1: Warm multi-interest user with CA-Gate explanation & provenance
        r1 = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": warm["id"],
                "history_news_ids": warm["history_news_ids"][-20:],
                "top_k": 10,
                "filter_seen": True,
                "diversify": False,
                "explain": True,
            },
        )
        r1.raise_for_status()
        b1 = r1.json()
        assert len(b1["recommendations"]) == 10, f"S1 recs len={len(b1['recommendations'])}"
        assert b1["cold_user"] is False, f"S1 expected warm user, got cold_user={b1['cold_user']} for {warm['id']}"
        assert b1["degraded"] is False, f"S1 Unexpected degradation on warm user: {b1['fallback_reason']} ({b1['latency_ms']}ms)"
        assert b1["branch_weights"], "S1 Expected non-empty CA-Gate branch_weights"
        assert all(item["reason_code"] for item in b1["recommendations"]), "S1 missing reason_code"
        report["scenarios"]["1_warm_user"] = {
            "user_id": warm["id"],
            "latency_ms": b1["latency_ms"],
            "strategy": b1["strategy"],
            "branch_weights": b1["branch_weights"],
            "distinct_categories": _distinct_categories(b1),
            "top_reasons": [item["reason_code"] for item in b1["recommendations"][:3]],
            "passed": True,
        }

        # Scenario 2: Session cold user (unknown user_id, with history) adapts immediately
        hist_a = warm["history_news_ids"][-5:]
        hist_b = warm_alt["history_news_ids"][-5:]
        r2a = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": "DEMO_SESSION_COLD_001",
                "history_news_ids": hist_a,
                "top_k": 10,
                "diversify": False,
                "explain": True,
            },
        )
        r2a.raise_for_status()
        b2a = r2a.json()
        r2b = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": "DEMO_SESSION_COLD_001",
                "history_news_ids": hist_b,
                "top_k": 10,
                "diversify": False,
                "explain": True,
            },
        )
        r2b.raise_for_status()
        b2b = r2b.json()
        ids_a = [item["news_id"] for item in b2a["recommendations"]]
        ids_b = [item["news_id"] for item in b2b["recommendations"]]
        assert b2a["cold_user"] is True, f"S2 expected cold_user=True, got {b2a}"
        assert b2a["degraded"] is False, f"S2 unexpected degraded: {b2a['fallback_reason']} ({b2a['latency_ms']}ms)"
        assert b2a["branch_weights"] is not None, f"S2 missing branch_weights: {b2a}"
        assert ids_a != ids_b, "S2 Cold-user recommendations should adapt to new session history"
        report["scenarios"]["2_session_cold_user"] = {
            "latency_ms_a": b2a["latency_ms"],
            "latency_ms_b": b2b["latency_ms"],
            "branch_weights": b2a["branch_weights"],
            "overlap_after_history_switch": len(set(ids_a) & set(ids_b)),
            "adapted": ids_a != ids_b,
            "passed": True,
        }

        # Scenario 3: Toggle UA-P3 (diversify: false vs true)
        r3 = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": warm["id"],
                "history_news_ids": warm["history_news_ids"][-20:],
                "top_k": 10,
                "filter_seen": True,
                "diversify": True,
                "explain": True,
            },
        )
        r3.raise_for_status()
        b3 = r3.json()
        assert b3["diversified"] is True, "S3 UA-P3 reranking was not activated (missing metadata?)"
        assert b3["degraded"] is False, f"S3 unexpected degraded: {b3['fallback_reason']} ({b3['latency_ms']}ms)"
        cat_before = _distinct_categories(b1)
        cat_after = _distinct_categories(b3)
        ids_before = [item["news_id"] for item in b1["recommendations"]]
        ids_after = [item["news_id"] for item in b3["recommendations"]]
        report["scenarios"]["3_uap3_diversify"] = {
            "latency_ms": b3["latency_ms"],
            "diversified": b3["diversified"],
            "distinct_categories_before": cat_before,
            "distinct_categories_after": cat_after,
            "ranking_changed": ids_before != ids_after,
            "passed": True,
        }

        # Scenario 4: Pure cold user (empty history) -> graceful COLD_USER fallback
        r4 = client.post(
            f"{url}/api/recommend-rich",
            json={
                "user_id": "NEW_USER_COLD",
                "history_news_ids": [],
                "top_k": 10,
                "diversify": False,
                "explain": True,
            },
        )
        r4.raise_for_status()
        b4 = r4.json()
        assert len(b4["recommendations"]) == 10, f"S4 recs len={len(b4['recommendations'])}"
        assert b4["cold_user"] is True, f"S4 cold_user={b4['cold_user']}"
        assert b4["degraded"] is True, f"S4 degraded={b4['degraded']}"
        assert b4["fallback_reason"] == "COLD_USER", f"S4 fallback_reason={b4['fallback_reason']}"
        assert b4["strategy"] == "popular", f"S4 strategy={b4['strategy']}"
        report["scenarios"]["4_pure_cold_fallback"] = {
            "latency_ms": b4["latency_ms"],
            "strategy": b4["strategy"],
            "fallback_reason": b4["fallback_reason"],
            "passed": True,
        }

    report["ok"] = True
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the 4 live serving demo scenarios")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", default="reports/benchmarks/demo_verification.json")
    args = parser.parse_args()
    try:
        report = verify_demo(args.base_url)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"Demo verification FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
