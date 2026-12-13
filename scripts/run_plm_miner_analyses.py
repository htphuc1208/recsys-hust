"""Post-training analysis pipeline for PLM-MINER (run locally after downloading GPU results).

Runs in one command:
1. Paired user-clustered bootstrap comparison on Full Dev (PLM-MINER vs Content+Pop).
2. Error analysis + qualitative case studies on Dev (20K impressions).
3. UA-P3 Pareto study (Baseline vs Static P3 vs UA-P3) on top of PLM-MINER.
4. Builds the simplified 1-FAISS-index production serving bundle (``artifacts/serving/current``).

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
        default="artifacts/checkpoints/exp06_mind_plm_miner_plm_miner.pkl",
    )
    parser.add_argument(
        "--reference-checkpoint",
        default="artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl",
    )
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--full-dev-compare", action="store_true")
    parser.add_argument("--model-version", default="v2.0.0-plm-miner")
    args = parser.parse_args()

    ckpt = ROOT / args.checkpoint
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Trained PLM-MINER checkpoint not found: {ckpt}\n"
            "Run GPU training first (bash scripts/gpu/run_cloud_gpu.sh) and extract the results."
        )

    py = sys.executable

    # 1. Paired Bootstrap Comparison vs Content+Pop baseline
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
        _run(compare_cmd, "1/4 Paired Bootstrap: PLM-MINER vs Content+Pop")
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
        "2/4 Error Analysis & Case Studies",
    )

    # 3. UA-P3 Pareto evaluation on top of PLM-MINER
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
        "3/4 UA-P3 Pareto Study on PLM-MINER",
    )

    # 4. Build simplified 1-FAISS-index Serving Bundle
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
        "4/4 Build Simplified Serving Bundle (1 FAISS Index + UA-P3)",
    )

    summary = {
        "checkpoint": args.checkpoint,
        "model_version": args.model_version,
        "outputs": {
            "paired_comparison": "reports/metrics/compare_plm_miner_vs_content.json",
            "error_analysis": "reports/tables/error_analysis_plm_miner.json",
            "uap3_pareto": "reports/reranking/uap3_plm_miner_dev.json",
            "serving_bundle": "artifacts/serving/current/manifest.json",
        },
    }
    print("\nAll post-training analyses completed:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
