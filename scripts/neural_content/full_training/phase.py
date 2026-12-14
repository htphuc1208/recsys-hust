"""One isolated, restartable phase; neural processes always require CUDA."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action")
    parser.add_argument("--scope", default="internal", choices=["internal", "official"])
    parser.add_argument("--split", default="validation", choices=["train", "validation", "dev"])
    parser.add_argument("--model", default="NCB-Full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--result", required=True)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    from src.models.neural_content.utils import write_json

    if args.action == "prepare":
        from scripts.neural_content.full_training.prepare import prepare_scope

        result = prepare_scope(args.scope)
    elif args.action == "cache":
        from scripts.neural_content.full_training.prepare import prepare_cache

        result = prepare_cache(args.scope, args.split)
    elif args.action == "readiness":
        from scripts.neural_content.full_training.neural import readiness

        result = readiness()
    elif args.action == "C00" or args.action == "Original-exp05":
        from scripts.neural_content.full_training.classical import evaluate_c00

        result = evaluate_c00(args.scope, args.split, args.action == "Original-exp05")
    elif args.action == "C07-train":
        from scripts.neural_content.full_training.classical import train_c07

        result = train_c07(args.scope)
    elif args.action == "C07-evaluate":
        from scripts.neural_content.full_training.classical import evaluate_c07

        result = evaluate_c07(args.scope, args.split)
    elif args.action == "neural-train":
        from scripts.neural_content.full_training.neural import train_neural

        result = train_neural(args.model, args.seed, args.scope, args.epochs)
    elif args.action == "neural-evaluate":
        from scripts.neural_content.full_training.neural import evaluate_neural

        result = evaluate_neural(args.model, args.seed, args.scope)
    elif args.action == "diagnostics":
        from scripts.neural_content.full_training.neural import full_diagnostics

        result = full_diagnostics()
    else:
        raise ValueError(args.action)
    from scripts.neural_content.full_training.common import sync_small
    from scripts.neural_content.full_training.package import persist_predictions

    persist_predictions()
    write_json(args.result, result)
    sync_small()
    return result


if __name__ == "__main__":
    main()
