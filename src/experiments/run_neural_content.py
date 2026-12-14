"""Select one registry experiment. Planning never starts training implicitly."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml

from src.models.neural_content.cli import main as run_cli
from src.models.neural_content.config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--registry", default="reports/neural_content/experiment_registry.csv")
    args = parser.parse_args(argv)
    path = Path(args.registry)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    matches = [row for row in rows if row["experiment_id"] == args.experiment_id]
    if len(matches) != 1:
        raise ValueError("Choose exactly one registered experiment ID")
    row = matches[0]
    config = load_config(row["config_path"])
    if config.get("status") == "deferred":
        raise ValueError("Deferred experiment; see registry notes")
    print(
        f"Experiment {args.experiment_id}; parent={row['parent_experiment']}; config={row['config_path']}"
    )
    if not args.execute:
        return
    output = Path(config["paths"]["output"]) / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    config["paths"]["output"] = output.as_posix()
    config["seed"] = args.seed
    runtime = output / "resolved_config.yaml"
    runtime.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    def save():
        temp = path.with_name(path.name + ".tmp")
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)

    row.update(seed=str(args.seed), status="running")
    save()
    command = (
        "classical"
        if args.experiment_id.startswith("C")
        else "evaluate"
        if args.experiment_id.endswith("_raw")
        else "train"
    )
    arguments = [
        command,
        "--config",
        str(runtime),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
    ]
    if command == "classical":
        arguments += ["--variant", args.experiment_id]
    if args.resume:
        arguments += ["--resume"]
    try:
        history = run_cli(arguments)
        row["status"] = "completed"
        if command == "train":
            row["checkpoint_path"] = str(output / "best.pt")
            if history:
                row["validation_metrics"] = str(history[-1].get("validation_ndcg_at_10"))
        save()
    except Exception:
        row["status"] = "failed"
        save()
        raise


if __name__ == "__main__":
    main()
