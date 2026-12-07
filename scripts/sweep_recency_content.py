"""Select the Recency-Content half-life on Temporal Val (Day 6) — never on Dev.

Usage:
    python scripts/sweep_recency_content.py --sample-size 20000
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from src.evaluation.bootstrap import BootstrapSettings
from src.evaluation.compare_models import compare_models, format_comparison_markdown
from src.models.base import BaseRecommender


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", default="artifacts/checkpoints/exp05_mind_content_content_based.pkl"
    )
    parser.add_argument(
        "--impressions", default="data/processed/mind_large/temporal/val/impressions"
    )
    parser.add_argument("--half-lives", default="3,5,10,20,40")
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--output", default="reports/content_tuning/recency_sweep_val.json")
    args = parser.parse_args()

    base = BaseRecommender.load(args.checkpoint)
    base._ensure_features_loaded()
    variants = {"flat": base}
    for value in args.half_lives.split(","):
        model = copy.copy(base)  # shares loaded feature matrices
        model.recency_half_life = float(value)
        model.max_history = None
        variants[f"hl_{value}"] = model
    report = compare_models(
        variants,
        args.impressions,
        reference="flat",
        sample_size=args.sample_size,
        settings=BootstrapSettings(num_resamples=500),
    )
    overall = report["slices"]["overall"]["means"]
    best = max(overall, key=lambda name: overall[name]["NDCG@10"])
    report["selected_variant"] = best
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output.with_suffix(".md").write_text(
        f"Selected on Temporal Val: **{best}**\n\n" + format_comparison_markdown(report),
        encoding="utf-8",
    )
    print("selected:", best)
    print(format_comparison_markdown(report))


if __name__ == "__main__":
    main()
