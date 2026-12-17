"""Score Two-Tower retrieved top-200 candidates with the production PLM-MINER Refit ranker.

Reads ``two_tower_dev2000_candidates.npz`` produced by ``scripts/gpu/run_two_tower_retrieval.py``
on the exact first 2,000 labeled Dev impressions (matching ``scripts/run_refit_benchmarks.py``),
scores each retrieved candidate list with ``exp06_mind_plm_miner_refit_plm_miner.pkl`` using
batched CPU/GPU inference, and computes exact end-to-end ``NDCG@10`` and ``Recall@10``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.gpu.run_two_tower_retrieval import load_dev_eval_sample  # noqa: E402
from src.evaluation.ranking_metrics import ndcg_at_k, recall_at_k  # noqa: E402
from src.models.base import BaseRecommender  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Two-Tower -> PLM-MINER Refit end-to-end")
    p.add_argument(
        "--results-json",
        default="artifacts/logs/kaggle_two_tower/two_tower_retrieval_results.json",
    )
    p.add_argument(
        "--candidates-npz",
        default="artifacts/logs/kaggle_two_tower/two_tower_dev2000_candidates.npz",
    )
    p.add_argument(
        "--checkpoint",
        default="artifacts/checkpoints/exp06_mind_plm_miner_refit_plm_miner.pkl",
    )
    p.add_argument("--dev-impressions", default="data/processed/mind_large/dev/impressions")
    p.add_argument("--output", default="reports/benchmarks/two_tower_e2e_refit.json")
    args = p.parse_args()

    t0 = time.perf_counter()
    tt_results = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    npz = np.load(args.candidates_npz)
    sample_size = int(tt_results["protocol"]["eval_impressions"])
    dev_samples = load_dev_eval_sample(Path(args.dev_impressions), sample_size=sample_size)
    histories = [s["history"] for s in dev_samples]
    positives_list = [s["positives"] for s in dev_samples]

    model = BaseRecommender.load(args.checkpoint)
    print(f"Loaded refit ranker in {time.perf_counter() - t0:.2f}s", flush=True)

    summary: dict[str, Any] = {
        "protocol": tt_results["protocol"],
        "ranker_checkpoint": args.checkpoint,
        "variants": {},
    }

    for variant in ("two_tower_single", "two_tower_multi4"):
        summary["variants"][variant] = {
            "training": tt_results["variants"][variant]["training"],
            "windows": {},
        }
        for w_label in ("unlimited", "72h", "48h", "24h"):
            w_out: dict[str, Any] = {
                "max_age_hours": tt_results["variants"][variant]["windows"][w_label]["max_age_hours"],
                "mean_allowed_catalog": tt_results["variants"][variant]["windows"][w_label][
                    "mean_allowed_catalog"
                ],
            }
            for mode in ("pure", "rrf"):
                key = f"{variant}_{w_label}_{mode}"
                mat = npz[key]
                cand_lists = [row[row >= 0].astype(np.int64) for row in mat]
                scores_list = model.predict_batch(histories, cand_lists, batch_size=64)
                ndcgs, recs = [], []
                for cands, scores, pos in zip(cand_lists, scores_list, positives_list, strict=True):
                    if cands.size == 0:
                        ndcgs.append(0.0)
                        recs.append(0.0)
                        continue
                    order = np.argsort(-scores, kind="stable")
                    ranked = [int(cands[j]) for j in order]
                    ndcgs.append(ndcg_at_k(ranked, pos, 10))
                    recs.append(recall_at_k(ranked, pos, 10))
                ret_metrics = tt_results["variants"][variant]["windows"][w_label][mode]
                w_out[mode] = {
                    **ret_metrics,
                    "e2e_ndcg@10": round(float(np.mean(ndcgs)), 6),
                    "e2e_recall@10": round(float(np.mean(recs)), 6),
                }
                print(
                    f"[{variant:16s} | {w_label:9s} | {mode:4s}] "
                    f"R@200={ret_metrics['recall@200']:.4f} R@800={ret_metrics['recall@800']:.4f} "
                    f"Hit@800={ret_metrics['hit_rate@800']:.4f} "
                    f"E2E NDCG@10={w_out[mode]['e2e_ndcg@10']:.4f} E2E R@10={w_out[mode]['e2e_recall@10']:.4f}",
                    flush=True,
                )
            summary["variants"][variant]["windows"][w_label] = w_out

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
