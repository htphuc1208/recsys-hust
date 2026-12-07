"""Refit CA-Gate branches on the full train window, keeping the gate learned on Temporal Val.

Protocol: branches on Sub-Train + gate on Day 6 (selection), then the *same* branch
configurations retrained on all 6 train days for the Dev/Test runs (gate frozen).

    python -m scripts.cagate_full_branches   # from the repo root (imports src)
"""

from __future__ import annotations

import argparse

import numpy as np
import pyarrow.dataset as ds

from src.models.base import BaseRecommender
from src.models.hybrid.ca_gate import PopularityPrior


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", default="artifacts/checkpoints/exp14t_mind_cagate_ca_gate.pkl")
    parser.add_argument("--cf", default="artifacts/checkpoints/exp04_mind_bpr_bpr.pkl")
    parser.add_argument(
        "--content", default="artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl"
    )
    parser.add_argument("--seq", default="artifacts/checkpoints/exp05_mind_sasrec_sasrec.pkl")
    parser.add_argument(
        "--train-interactions", default="data/processed/mind_large/train/positive_interactions"
    )
    parser.add_argument("--output", default="artifacts/checkpoints/exp14_mind_cagate_ca_gate.pkl")
    args = parser.parse_args()

    model = BaseRecommender.load(args.gate)
    table = ds.dataset(args.train_interactions, format="parquet").to_table(
        columns=["user_idx", "item_idx", "label"]
    )
    labels = table["label"].to_numpy()
    items = table["item_idx"].to_numpy()[labels == 1]
    users = table["user_idx"].to_numpy()[labels == 1]
    model.item_clicks = np.bincount(items[items >= 0]).astype(np.float64)
    model.user_clicks = np.bincount(users[users >= 0]).astype(np.float64)
    replacements = {"cf": args.cf, "content": args.content, "seq": args.seq}
    for name, path in replacements.items():
        if name in model.branches and path:
            model.branches[name] = BaseRecommender.load(path)
    if "popularity" in model.branches:
        model.branches["popularity"] = PopularityPrior(model.item_clicks)
    model.branch_checkpoints = {**model.branch_checkpoints, **replacements}
    model.gate_training_summary["branches_refit_on"] = "full train (09-14/11)"
    model.save(args.output)
    print(f"Saved {args.output} with branches {list(model.branches)}")


if __name__ == "__main__":
    main()
