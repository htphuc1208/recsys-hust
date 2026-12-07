"""Ablation study for the hybrid ranker with paired significance tests.

Variants (all share the *same* loaded branch checkpoints, so differences come only from
fusion):
  1. Adaptive gating — the gate trained by ``fit_gate`` (only when a trained hybrid
     checkpoint is supplied; an untrained gate is not a meaningful variant).
  2. Static fusion (signal-masked, renormalized weights).
  3. No CF / 4. No Sequential / 5. No Content branch.
  6. Every single branch alone (content-only, CF-only, sequential-only).

Every variant scores identical impressions; deltas vs the reference variant get a
user-clustered paired bootstrap CI and p-value (``src.evaluation.compare_models``).
Default sample is 50,000 impressions (the old runner used 500).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from src.common.logger import setup_logger
from src.evaluation.bootstrap import BootstrapSettings
from src.evaluation.compare_models import compare_models, format_comparison_markdown
from src.models.base import BaseRecommender
from src.models.hybrid import AdaptiveGatingHybrid

DEFAULT_CHECKPOINTS = {
    "cf": "artifacts/checkpoints/exp04_mind_bpr_bpr.pkl",
    "seq": "artifacts/checkpoints/exp05_mind_sasrec_sasrec.pkl",
    "content": "artifacts/checkpoints/exp05_mind_content_content_based.pkl",
}


def _variant(base: AdaptiveGatingHybrid, mode: str, weights: tuple[float, float, float]) -> Any:
    model = copy.copy(base)  # shallow: branch models and the gate are shared, not reloaded
    model.mode = mode
    model.static_weights = weights
    return model


def build_variants(
    hybrid_checkpoint: str | Path | None = None,
    checkpoints: dict[str, str] | None = None,
    static_weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
) -> dict[str, BaseRecommender]:
    if hybrid_checkpoint is not None:
        base = BaseRecommender.load(hybrid_checkpoint)
        if not isinstance(base, AdaptiveGatingHybrid):
            raise TypeError("hybrid checkpoint must contain an AdaptiveGatingHybrid")
    else:
        paths = {**DEFAULT_CHECKPOINTS, **(checkpoints or {})}
        base = AdaptiveGatingHybrid(
            mode="static",
            static_weights=static_weights,
            cf_checkpoint=paths["cf"],
            seq_checkpoint=paths["seq"],
            content_checkpoint=paths["content"],
        )
        base.is_fitted = True
    w_cf, w_seq, w_content = static_weights
    variants: dict[str, BaseRecommender] = {}
    if getattr(base, "gate_trained", False):
        variants["adaptive_gate"] = _variant(base, "adaptive", static_weights)
    variants.update(
        {
            "static_fusion": _variant(base, "static", static_weights),
            "no_cf": _variant(base, "no_cf", (0.0, w_seq, w_content)),
            "no_seq": _variant(base, "no_seq", (w_cf, 0.0, w_content)),
            "no_content": _variant(base, "no_content", (w_cf, w_seq, 0.0)),
            "content_only": base.content_model,
            "cf_only": base.cf_model,
            "seq_only": base.seq_model,
        }
    )
    return variants


def run_ablation_study(
    dev_path: str | Path,
    sample_size: int | None = 50_000,
    output_path: str | Path = "reports/metrics/ablation_study.json",
    hybrid_checkpoint: str | Path | None = None,
    reference: str | None = None,
    num_resamples: int = 1000,
) -> dict[str, Any]:
    logger = setup_logger("ablation_study")
    variants = build_variants(hybrid_checkpoint)
    reference = reference or ("adaptive_gate" if "adaptive_gate" in variants else "content_only")
    logger.info(f"Ablation: {list(variants)} | reference={reference} | sample_size={sample_size}")
    report = compare_models(
        variants,
        dev_path,
        reference=reference,
        sample_size=sample_size,
        settings=BootstrapSettings(num_resamples=num_resamples),
    )
    report["hybrid_checkpoint"] = str(hybrid_checkpoint) if hybrid_checkpoint else None
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_file.with_suffix(".md").write_text(format_comparison_markdown(report), encoding="utf-8")
    logger.info(f"Ablation study saved to {out_file}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid ablation with paired bootstrap CIs")
    parser.add_argument("--dev-impressions", default="data/processed/mind_large/dev/impressions")
    parser.add_argument("--sample-size", type=int, default=50_000, help="<=0 means full set")
    parser.add_argument("--hybrid-checkpoint", default=None)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--num-resamples", type=int, default=1000)
    parser.add_argument("--output", default="reports/metrics/ablation_study.json")
    args = parser.parse_args()
    run_ablation_study(
        dev_path=args.dev_impressions,
        sample_size=args.sample_size if args.sample_size and args.sample_size > 0 else None,
        output_path=args.output,
        hybrid_checkpoint=args.hybrid_checkpoint,
        reference=args.reference,
        num_resamples=args.num_resamples,
    )


if __name__ == "__main__":
    main()
