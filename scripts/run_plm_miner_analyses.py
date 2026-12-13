"""Post-training analysis pipeline for PLM-MINER (Option B protocol).

Runs cleanly in 5 steps:
1. Paired user-clustered bootstrap comparison on Full Dev (PLM-MINER Refit vs Content+Pop).
2. Error analysis + qualitative case studies on Dev.
3. Stage 1 UA-P3 Pareto selection on Temporal Val (14/11) using Stage 1 Sub-Train checkpoint
   + Sub-Train positive interactions (strictly leakage-free, zero Dev peeking).
4. Stage 2 UA-P3 final reporting on Full Dev (15/11) using Stage 2 Full-Train refitted checkpoint
   + Full Train positive interactions.
5. Builds the simplified 1-FAISS-index Serving Bundle (all 130,379 indexable articles) and
   evaluates retrieval with strict per-impression timestamp filtering (0 future Test articles).

Usage:
    python scripts/run_plm_miner_analyses.py --sample-size 20000
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str], title: str) -> None:
    print(f"\n=== {title} ===")
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all post-training analyses for PLM-MINER")
    parser.add_argument(
        "--checkpoint",
        default="artifacts/checkpoints/exp06_mind_plm_miner_refit_plm_miner.pkl",
        help="Final Full-Train refitted PLM-MINER checkpoint for Dev reporting & serving",
    )
    parser.add_argument(
        "--stage1-checkpoint",
        default="artifacts/checkpoints/exp06_mind_plm_miner_plm_miner.pkl",
        help="Stage 1 Sub-Train PLM-MINER checkpoint for leakage-free UA-P3 tuning on Temporal Val",
    )
    parser.add_argument(
        "--reference-checkpoint",
        default="artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl",
    )
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--full-dev-compare", action="store_true")
    parser.add_argument("--retrieval-sample-size", type=int, default=2000)
    parser.add_argument("--model-version", default="v2.1.0-plm-miner-refit")
    args = parser.parse_args()

    ckpt = ROOT / args.checkpoint
    stage1_ckpt = ROOT / args.stage1_checkpoint
    if not ckpt.is_file():
        if stage1_ckpt.is_file():
            print(
                f"Refit checkpoint not found at {ckpt}; falling back to Stage 1 checkpoint {stage1_ckpt}."
            )
            args.checkpoint = args.stage1_checkpoint
            ckpt = stage1_ckpt
        else:
            raise FileNotFoundError(
                f"Trained PLM-MINER checkpoint not found: {ckpt}\n"
                "Run GPU training first (bash scripts/gpu/run_cloud_gpu.sh) and extract the results."
            )

    py = sys.executable

    # 1. Paired Bootstrap Comparison vs Content+Pop baseline (both Full Train)
    ref_ckpt = ROOT / args.reference_checkpoint
    if ref_ckpt.is_file():
        compare_cmd = [
            py,
            "-m",
            "src.evaluation.compare_models",
            "--model",
            f"content_pop_exp05b={args.reference_checkpoint}",
            "--model",
            f"plm_miner_exp06={args.checkpoint}",
            "--reference",
            "content_pop_exp05b",
            "--output",
            "reports/metrics/compare_plm_miner_vs_content.json",
        ]
        if not args.full_dev_compare:
            compare_cmd.extend(["--sample-size", str(args.sample_size)])
        _run(compare_cmd, "1/5 Paired Bootstrap: PLM-MINER vs Content+Pop")
    else:
        print(f"Skipping paired comparison: reference checkpoint not found at {ref_ckpt}")

    # 2. Error Analysis on Dev
    _run(
        [
            py,
            "-m",
            "src.analysis.error_analysis",
            "--checkpoint",
            args.checkpoint,
            "--impressions",
            "data/processed/mind_large/dev/impressions",
            "--sample-size",
            str(args.sample_size),
            "--output",
            "reports/tables/error_analysis_plm_miner.json",
        ],
        "2/5 Error Analysis & Case Studies on Dev",
    )

    # 3. Stage 1 UA-P3 hyperparameter selection on Temporal Val (Sub-Train checkpoint + Sub-Train clicks)
    if stage1_ckpt.is_file():
        _run(
            [
                py,
                "-m",
                "src.reranking.evaluate_uap3",
                "--checkpoint",
                args.stage1_checkpoint,
                "--impressions",
                "data/processed/mind_large/temporal/val/impressions",
                "--train-interactions",
                "data/processed/mind_large/temporal/subtrain/positive_interactions",
                "--sample-size",
                str(args.sample_size),
                "--output",
                "reports/reranking/uap3_plm_miner_val.json",
            ],
            "3/5 UA-P3 Selection on Temporal Val (Leakage-Free, Sub-Train clicks)",
        )
    else:
        print(f"Skipping Temporal Val UA-P3 sweep: Stage 1 checkpoint not found at {stage1_ckpt}")

    # 4. Stage 2 UA-P3 final evaluation on Full Dev (Refit checkpoint + Full Train clicks)
    _run(
        [
            py,
            "-m",
            "src.reranking.evaluate_uap3",
            "--checkpoint",
            args.checkpoint,
            "--impressions",
            "data/processed/mind_large/dev/impressions",
            "--train-interactions",
            "data/processed/mind_large/train/positive_interactions",
            "--sample-size",
            str(args.sample_size),
            "--output",
            "reports/reranking/uap3_plm_miner_dev.json",
        ],
        "4/5 UA-P3 Final Report on Dev (Full Train Refit + Full Train clicks)",
    )

    # 5. Build simplified 1-FAISS-index Serving Bundle & evaluate retrieval with temporal filtering
    _run(
        [
            py,
            "-m",
            "src.indexing.build_bundle",
            "--checkpoint",
            args.checkpoint,
            "--users-mapping",
            "data/processed/mind_large/mappings/users",
            "--items-mapping",
            "data/processed/mind_large/mappings/items",
            "--output-dir",
            "artifacts/serving/current",
            "--model-version",
            args.model_version,
            "--news-paths",
            "data/processed/mind_large/train/news",
            "data/processed/mind_large/dev/news",
            "data/processed/mind_large/test/news",
            "--train-interactions",
            "data/processed/mind_large/train/positive_interactions",
            "--overwrite",
        ],
        "5a/5 Build Simplified Serving Bundle (1 FAISS Index, All 130,379 Articles + UA-P3)",
    )
    _run(
        [
            py,
            "-m",
            "src.indexing.evaluate_retrieval",
            "--config",
            "configs/serving/mind_production.yaml",
            "--impressions",
            "data/processed/mind_large/dev/impressions",
            "--items-mapping",
            "data/processed/mind_large/mappings/items",
            "--catalog-filter",
            "timestamp",
            "--sample-size",
            str(args.retrieval_sample_size),
            "--output",
            "reports/metrics/retrieval_dev.json",
        ],
        "5b/5 Evaluate FAISS Retrieval on Dev (Strict Timestamp Filter, 0 Future Test Items)",
    )

    summary = {
        "checkpoint": args.checkpoint,
        "stage1_checkpoint": args.stage1_checkpoint,
        "model_version": args.model_version,
        "outputs": {
            "paired_comparison": "reports/metrics/compare_plm_miner_vs_content.json",
            "error_analysis": "reports/tables/error_analysis_plm_miner.json",
            "uap3_val_selection": "reports/reranking/uap3_plm_miner_val.json",
            "uap3_dev_report": "reports/reranking/uap3_plm_miner_dev.json",
            "serving_bundle": "artifacts/serving/current/manifest.json",
            "retrieval_dev": "reports/metrics/retrieval_dev.json",
        },
    }
    print("\nAll post-training analyses completed:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
