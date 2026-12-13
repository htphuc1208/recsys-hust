"""Full CA-Gate checkpoint from a gate variant trained on cached branch scores.

``src.experiments.gate_cache run --save-dir`` keeps only the gate and statistics (branches are
``None``). This attaches the real frozen branches of the base checkpoint plus the label-free
exposure prior, so the result predicts end-to-end (submission, serving, ``compare_models``)
exactly like ``python -m src.train`` would have built it from the variant's config:
same branch objects, same Sub-Train statistics, a gate trained on identical features
(``tests/unit/test_gate_cache.py`` checks cached and end-to-end training give the same gate).

    python -m src.experiments.assemble_gate_variant \\
        --base artifacts/checkpoints/exp14t3_mind_cagate_cognews_ca_gate.pkl \\
        --variant artifacts/gate_cache/variants/swap_exposure.pkl \\
        --config configs/experiment/temporal/exp15t_mind_cagate_exposure.yaml \\
        --output artifacts/checkpoints/exp15t_mind_cagate_exposure_ca_gate.pkl
"""

from __future__ import annotations

import argparse
import pickle

import yaml

from src.features.exposure import ExposureTable
from src.models.base import BaseRecommender
from src.models.hybrid.ca_gate import CAGateHybrid, ExposurePrior


def assemble(base: CAGateHybrid, variant: CAGateHybrid, model_cfg: dict) -> CAGateHybrid:
    """Attach live branches to ``variant`` in its own branch order and record its config."""
    branches = {}
    for name in variant.branches:
        if name == "exposure":
            table = ExposureTable.load(model_cfg["exposure_table"])
            branches[name] = ExposurePrior(table.select(model_cfg["exposure_half_life_hours"]))
        elif name in base.branches:
            branches[name] = base.branches[name]
        else:
            raise KeyError(f"branch '{name}' is not in the base checkpoint")
    expected = list(model_cfg.get("branch_checkpoints", {}))
    expected += ["popularity"] if model_cfg.get("include_popularity_prior", True) else []
    expected += ["exposure"] if model_cfg.get("exposure_table") else []
    if expected != list(branches):
        raise ValueError(f"config builds branches {expected}, variant has {list(branches)}")
    model = variant
    model.branches = branches
    model.branch_checkpoints = dict(model_cfg.get("branch_checkpoints", {}))
    model.include_popularity_prior = bool(model_cfg.get("include_popularity_prior", True))
    model.exposure_table = model_cfg.get("exposure_table")
    model.exposure_half_life_hours = float(model_cfg.get("exposure_half_life_hours", 6.0))
    model.gate_impressions = model_cfg.get("gate_impressions", base.gate_impressions)
    model.config = {key: value for key, value in model_cfg.items() if key != "name"}
    model.gate_training_summary = {
        **model.gate_training_summary,
        "impressions_path": model.gate_impressions,
        "trained_from": "src.experiments.gate_cache (cached branch scores)",
    }
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach frozen branches to a cached gate variant")
    parser.add_argument("--base", required=True, help="full CA-Gate checkpoint with the branches")
    parser.add_argument("--variant", required=True, help="light variant from gate_cache --save-dir")
    parser.add_argument("--config", required=True, help="experiment YAML of the variant")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        model_cfg = yaml.safe_load(handle)["model"]
    base = BaseRecommender.load(args.base)
    with open(args.variant, "rb") as handle:
        variant = pickle.load(handle)
    model = assemble(base, variant, model_cfg)
    model.save(args.output)
    print(f"saved {list(model.branches)} -> {args.output}")


if __name__ == "__main__":
    main()
