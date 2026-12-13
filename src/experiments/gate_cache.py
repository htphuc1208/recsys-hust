"""Cache frozen CA-Gate branch scores once; train / evaluate gate variants in minutes.

Scoring the frozen branches (CoG-News, SASRec, BPR, Content) costs ~10 ms per impression on a
laptop CPU, the gate itself almost nothing. This tool stores every branch's raw score and
signal mask for a fixed impression set (sharded, so an interrupted run resumes), then:

* trains gate variants on the cached Temporal Val gate set — with extra cheap branches (e.g.
  the label-free exposure prior) or without some branches — exactly like ``fit_gate`` would;
* evaluates variants through the unchanged ``compare_models`` code path, using replay models
  that rebuild each impression's gate inputs from the cache.

    python -m src.experiments.gate_cache subset --impressions .../temporal/val \\
        --skip-gate 50000 --limit 50000 --output artifacts/gate_cache/val_holdout
    python -m src.experiments.gate_cache cache --checkpoint exp14t3.pkl \\
        --impressions .../temporal/val --gate-sample 50000 --output artifacts/gate_cache/val_gate
    python -m src.experiments.gate_cache cache --checkpoint exp14t3.pkl \\
        --impressions artifacts/gate_cache/val_holdout --output artifacts/gate_cache/val_holdout_scores
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from src.evaluation.bootstrap import BootstrapSettings
from src.evaluation.compare_models import (
    collect_paired_metrics,
    format_comparison_markdown,
    report_from_slices,
)
from src.models.base import BaseRecommender
from src.models.hybrid.ca_gate import (
    CAGateHybrid,
    ColdAwareGateNetwork,
    _unix_seconds,
    iter_gate_impressions,
)
from src.models.hybrid.fusion import branch_signal_mask

SHARD_IMPRESSIONS = 25_000


# ----------------------------------------------------------------------------------------
# Impression sets
def iter_eval_impressions(impressions_path: str | Path) -> Iterator[dict[str, Any]]:
    """Impressions with >= 1 click in file order: exactly what ``compare_models`` scores."""
    dataset = ds.dataset(str(impressions_path), format="parquet")
    columns = ["user_idx", "history_item_idxs", "candidate_item_idxs", "labels"]
    if "timestamp" in dataset.schema.names:
        columns.append("timestamp")
    for batch in dataset.to_batches(columns=columns, batch_size=4096):
        rows = batch.to_pydict()
        for i in range(len(rows["user_idx"])):
            labels = rows["labels"][i] or []
            if sum(labels) == 0:
                continue
            stamp = rows["timestamp"][i] if "timestamp" in rows else None
            yield {
                "user_idx": int(rows["user_idx"][i]),
                "candidates": np.asarray(rows["candidate_item_idxs"][i], dtype=np.int64),
                "history": rows["history_item_idxs"][i] or [],
                "impression_time": _unix_seconds(stamp),
                "labels": np.asarray(labels, dtype=np.float32),
            }


def write_holdout_subset(
    impressions_path: str | Path, output: str | Path, skip_gate: int, limit: int | None
) -> dict[str, Any]:
    """Impressions with >= 1 click that come *after* the gate's first ``skip_gate`` usable
    impressions (file order), i.e. the part of Temporal Val the gate never trains on."""
    dataset = ds.dataset(str(impressions_path), format="parquet")
    labels = dataset.to_table(columns=["labels"]).column("labels").to_pylist()
    used, start = 0, None
    for row, values in enumerate(labels):
        values = values or []
        clicks = sum(values)
        if len(values) >= 2 and 0 < clicks < len(values):
            used += 1
            if used == skip_gate:
                start = row + 1
                break
    if start is None:
        raise ValueError(f"only {used} usable impressions; cannot skip {skip_gate}")
    keep = [row for row in range(start, len(labels)) if sum(labels[row] or []) > 0]
    if limit is not None:
        keep = keep[:limit]
    wanted = np.asarray(keep, dtype=np.int64)
    Path(output).mkdir(parents=True, exist_ok=True)
    writer, seen = None, 0
    for batch in dataset.to_batches(batch_size=20_000):  # one batch in memory at a time
        lo, hi = np.searchsorted(wanted, [seen, seen + batch.num_rows])
        if hi > lo:
            part = batch.take(pa.array(wanted[lo:hi] - seen))
            if writer is None:
                writer = pq.ParquetWriter(Path(output) / "part-0.parquet", part.schema)
            writer.write_batch(part)
        seen += batch.num_rows
    if writer is not None:
        writer.close()
    info = {
        "source": str(impressions_path),
        "skip_gate_usable": skip_gate,
        "first_row": start,
        "impressions": len(keep),
    }
    (Path(output) / "subset.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


# ----------------------------------------------------------------------------------------
# Cache
@dataclass
class BranchCache:
    """Per-impression branch outputs of a frozen CA-Gate, flat over candidates."""

    branch_names: list[str]
    offsets: np.ndarray  # [M + 1]
    candidates: np.ndarray  # [C] int64
    labels: np.ndarray  # [C] float32
    user_idx: np.ndarray  # [M] int64
    history_len: np.ndarray  # [M] int64
    impression_time: np.ndarray  # [M] int64, -1 = unknown
    raw: dict[str, np.ndarray]  # name -> [C] float64
    signal: dict[str, np.ndarray]  # name -> [C] bool

    def __len__(self) -> int:
        return self.user_idx.size

    def span(self, index: int) -> slice:
        return slice(int(self.offsets[index]), int(self.offsets[index + 1]))

    def time(self, index: int) -> int | None:
        value = int(self.impression_time[index])
        return None if value < 0 else value

    @classmethod
    def load(cls, directory: str | Path) -> BranchCache:
        parts = sorted(Path(directory).glob("part-*.npz"))
        if not parts:
            raise FileNotFoundError(f"no cache shards in {directory}")
        meta = json.loads((Path(directory) / "cache.json").read_text(encoding="utf-8"))
        names = meta["branch_names"]
        chunks: dict[str, list[np.ndarray]] = {}
        for part in parts:
            with np.load(part) as data:
                for key in data.files:
                    chunks.setdefault(key, []).append(data[key])
        lengths = np.concatenate([np.diff(o) for o in chunks["offsets"]])
        return cls(
            branch_names=names,
            offsets=np.r_[0, np.cumsum(lengths)].astype(np.int64),
            candidates=np.concatenate(chunks["candidates"]),
            labels=np.concatenate(chunks["labels"]),
            user_idx=np.concatenate(chunks["user_idx"]),
            history_len=np.concatenate(chunks["history_len"]),
            impression_time=np.concatenate(chunks["impression_time"]),
            raw={n: np.concatenate(chunks[f"raw_{n}"]) for n in names},
            signal={n: np.concatenate(chunks[f"signal_{n}"]) for n in names},
        )


def _write_shard(path: Path, rows: list[dict[str, Any]], names: list[str]) -> None:
    offsets = np.r_[0, np.cumsum([row["candidates"].size for row in rows])].astype(np.int64)
    arrays: dict[str, np.ndarray] = {
        "offsets": offsets,
        "candidates": np.concatenate([row["candidates"] for row in rows]),
        "labels": np.concatenate([row["labels"] for row in rows]).astype(np.float32),
        "user_idx": np.asarray([row["user_idx"] for row in rows], dtype=np.int64),
        "history_len": np.asarray([len(row["history"]) for row in rows], dtype=np.int64),
        "impression_time": np.asarray(
            [-1 if row["impression_time"] is None else row["impression_time"] for row in rows],
            dtype=np.int64,
        ),
    }
    for k, name in enumerate(names):
        arrays[f"raw_{name}"] = np.concatenate([row["outputs"][k][0] for row in rows])
        arrays[f"signal_{name}"] = np.concatenate([row["outputs"][k][1] for row in rows])
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)  # a shard exists only once complete


def build_cache(
    model: CAGateHybrid,
    rows: Iterator[dict[str, Any]],
    output: str | Path,
    shard_impressions: int = SHARD_IMPRESSIONS,
    limit: int | None = None,
) -> int:
    """Score ``rows`` with every branch of ``model`` and store the outputs as shards.

    Complete shards already on disk are skipped (resume after an interruption). ``limit`` must
    be a multiple of ``shard_impressions`` so a later, longer run can extend the same cache.
    """
    if limit is not None and limit % shard_impressions:
        raise ValueError(f"limit {limit} must be a multiple of {shard_impressions}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = list(model.branches)
    meta_path = output / "cache.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if previous["branch_names"] != names:
            raise ValueError(f"{output} caches branches {previous['branch_names']}, not {names}")
    meta_path.write_text(json.dumps({"branch_names": names}, indent=2), encoding="utf-8")
    shard: list[dict[str, Any]] = []
    total, shard_index, started = 0, 0, time.perf_counter()
    scored = 0
    for row in rows:
        path = output / f"part-{shard_index:05d}.npz"
        if not path.exists():
            row["outputs"] = model.branch_scores(
                row["user_idx"],
                row["candidates"],
                row["history"],
                **(
                    {}
                    if row["impression_time"] is None
                    else {"impression_time": row["impression_time"]}
                ),
            )
            shard.append(row)
            scored += 1
        total += 1
        if total % shard_impressions == 0 or (limit is not None and total >= limit):
            if shard:
                _write_shard(path, shard, names)
                rate = scored / max(1e-9, time.perf_counter() - started)
                print(
                    f"[gate_cache] {total:,} impressions -> {path.name} ({rate:.1f}/s)", flush=True
                )
            shard, shard_index = [], shard_index + 1
        if limit is not None and total >= limit:
            break
    if shard:
        _write_shard(output / f"part-{shard_index:05d}.npz", shard, names)
    meta_path.write_text(
        json.dumps({"branch_names": names, "impressions": total}, indent=2), encoding="utf-8"
    )
    return total


# ----------------------------------------------------------------------------------------
# Gate variants
def light_copy(model: CAGateHybrid) -> CAGateHybrid:
    """Copy of a CA-Gate without the heavy branch objects (gate, stats and order only)."""
    light = copy.copy(model)
    light.branches = dict.fromkeys(model.branches)  # type: ignore[misc]
    return light


def make_variant(
    base: CAGateHybrid, branch_names: list[str], extra: dict[str, BaseRecommender]
) -> CAGateHybrid:
    """New untrained gate over ``branch_names`` (cached ones + ``extra`` live branches), with
    the base model's hyperparameters, Sub-Train statistics and seed — like ``fit`` does."""
    from src.common.seed import set_seed

    variant = copy.copy(base)
    variant.branches = {name: extra.get(name) for name in branch_names}  # type: ignore[misc]
    set_seed(variant.seed)  # fit(): seed, then build the gate
    variant.gate = ColdAwareGateNetwork(len(branch_names), variant.hidden_dim, variant.dropout)
    variant.gate_trained = False
    variant.gate_training_summary = {}
    return variant


def branch_outputs(
    variant: CAGateHybrid, cache: BranchCache, index: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Outputs in ``variant.branches`` order: cached, or computed live for cheap branches."""
    span = cache.span(index)
    candidates = cache.candidates[span]
    user_idx = int(cache.user_idx[index])
    when = cache.time(index)
    outputs = []
    for name, model in variant.branches.items():
        if model is None:
            if name not in cache.raw:
                raise KeyError(f"branch '{name}' is neither cached nor provided")
            outputs.append((cache.raw[name][span], cache.signal[name][span]))
            continue
        kwargs = {} if when is None else {"impression_time": when}
        raw = np.asarray(
            model.predict(np.array([user_idx]), candidates, history_item_idxs=None, **kwargs),
            dtype=np.float64,
        ).reshape(-1)
        # Live branches must not need the history (cache keeps only its length).
        signal = branch_signal_mask(model, user_idx, candidates, None) & np.isfinite(raw)
        outputs.append((raw, signal))
    return outputs


def train_variant(variant: CAGateHybrid, cache: BranchCache) -> dict[str, Any]:
    contexts, zs, masks, labels = [], [], [], []
    for index in range(len(cache)):
        span = cache.span(index)
        context, z, mask = variant.assemble_features(
            int(cache.user_idx[index]),
            cache.candidates[span],
            int(cache.history_len[index]),
            branch_outputs(variant, cache, index),
        )
        contexts.append(context)
        zs.append(z)
        masks.append(mask)
        labels.append(cache.labels[span])
    return variant.train_gate(contexts, zs, masks, labels, "cache", reseed=True)


class ReplayGate(BaseRecommender):
    """Scores the cached impressions in order, so ``compare_models`` can evaluate a variant
    on exactly the impressions the cache was built from."""

    def __init__(self, variant: CAGateHybrid, cache: BranchCache):
        super().__init__()
        self.variant = variant
        self.cache = cache
        self.position = 0
        self.is_fitted = True

    def fit(self, train_df, val_df=None):
        return self

    def predict(self, user_ids, item_ids, history_item_idxs=None, **kwargs):
        index = self.position
        self.position += 1
        span = self.cache.span(index)
        candidates = np.asarray(item_ids, dtype=np.int64).reshape(-1)
        user = int(np.asarray(user_ids).reshape(-1)[0])
        if (
            not np.array_equal(self.cache.candidates[span], candidates)
            or int(self.cache.user_idx[index]) != user
        ):
            raise ValueError(f"impression {index} does not match the cache (wrong order?)")
        context, z, mask = self.variant.assemble_features(
            user,
            candidates,
            int(self.cache.history_len[index]),
            branch_outputs(self.variant, self.cache, index),
        )
        fused, _ = self.variant._fuse(context, z, mask)
        return fused

    def recommend(self, user_ids, top_k=10, filter_seen=True):
        raise NotImplementedError


def evaluate_variants(
    variants: dict[str, CAGateHybrid],
    cache: BranchCache,
    impressions_path: str | Path,
    reference: str,
    sample_size: int | None = None,
    extra_models: dict[str, BaseRecommender] | None = None,
) -> dict[str, Any]:
    reports = evaluate_against(
        variants, cache, impressions_path, [reference], sample_size, extra_models
    )
    return reports[reference]


def evaluate_against(
    variants: dict[str, CAGateHybrid],
    cache: BranchCache,
    impressions_path: str | Path,
    references: list[str],
    sample_size: int | None = None,
    extra_models: dict[str, BaseRecommender] | None = None,
) -> dict[str, dict[str, Any]]:
    """One scoring pass (replayed variants + live models), one paired report per reference."""
    models: dict[str, BaseRecommender] = dict(extra_models or {})
    models.update({name: ReplayGate(variant, cache) for name, variant in variants.items()})
    missing = [reference for reference in references if reference not in models]
    if missing:
        raise ValueError(f"references {missing} are not among the models")
    slices, info = collect_paired_metrics(models, impressions_path, sample_size)
    settings = BootstrapSettings()
    return {
        reference: report_from_slices(slices, info, list(models), reference, settings)
        for reference in references
    }


def _run_variants(args: argparse.Namespace) -> None:
    from src.features.exposure import ExposureTable
    from src.models.hybrid.ca_gate import ExposurePrior

    with open(args.light, "rb") as handle:
        base: CAGateHybrid = pickle.load(handle)
    extra: dict[str, BaseRecommender] = {}
    if args.exposure_table:
        table = ExposureTable.load(args.exposure_table).select(args.exposure_half_life)
        extra["exposure"] = ExposurePrior(table)
    gate_cache = BranchCache.load(args.gate_cache) if args.gate_cache else None
    variants: dict[str, CAGateHybrid] = {}
    summaries: dict[str, Any] = {}
    for spec in args.variant:
        name, _, value = spec.partition("=")
        if value == "@base":
            variants[name] = base
            continue
        if value.startswith("@"):
            with open(value[1:], "rb") as handle:
                variants[name] = pickle.load(handle)
            if "exposure" in variants[name].branches and "exposure" in extra:
                variants[name].branches["exposure"] = extra["exposure"]
            continue
        if gate_cache is None:
            raise ValueError(f"variant '{name}' needs --gate-cache to be trained")
        branches = [branch.strip() for branch in value.split(",") if branch.strip()]
        variant = make_variant(base, branches, extra)
        started = time.perf_counter()
        summaries[name] = train_variant(variant, gate_cache)
        summaries[name]["train_seconds"] = round(time.perf_counter() - started, 1)
        print(f"[gate_cache] trained {name}: {json.dumps(summaries[name])}", flush=True)
        variants[name] = variant
        if args.save_dir:
            Path(args.save_dir).mkdir(parents=True, exist_ok=True)
            saved = light_copy(variant)
            with open(Path(args.save_dir) / f"{name}.pkl", "wb") as handle:
                pickle.dump(saved, handle)
    live: dict[str, BaseRecommender] = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        live[name] = BaseRecommender.load(path)
    eval_cache = BranchCache.load(args.eval_cache)
    reports = evaluate_against(
        variants, eval_cache, args.eval_impressions, args.reference, args.sample_size, live
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for position, (reference, report) in enumerate(reports.items()):
        report["gate_training"] = summaries
        report["variants"] = {name: list(variant.branches) for name, variant in variants.items()}
        path = output if position == 0 else output.with_name(f"{output.stem}_vs_{reference}.json")
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        path.with_suffix(".md").write_text(format_comparison_markdown(report), encoding="utf-8")
        print(format_comparison_markdown(report))


# ----------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="CA-Gate branch-score cache")
    sub = parser.add_subparsers(dest="command", required=True)
    subset = sub.add_parser("subset", help="Val holdout parquet after the gate's sample")
    subset.add_argument("--impressions", required=True)
    subset.add_argument("--skip-gate", type=int, required=True)
    subset.add_argument("--limit", type=int, default=None)
    subset.add_argument("--output", required=True)
    cache = sub.add_parser("cache", help="score impressions with every branch, sharded")
    cache.add_argument("--checkpoint", required=True)
    cache.add_argument("--impressions", required=True)
    cache.add_argument(
        "--gate-sample", type=int, default=None, help="cache fit_gate's training rows instead"
    )
    cache.add_argument("--limit", type=int, default=None)
    cache.add_argument("--output", required=True)
    cache.add_argument("--light-output", default=None, help="also save the gate without branches")
    run = sub.add_parser("run", help="train gate variants on a cached gate set and compare them")
    run.add_argument("--light", required=True, help="light base model from `cache --light-output`")
    run.add_argument("--gate-cache", default=None, help="cached fit_gate rows (Temporal Val)")
    run.add_argument("--eval-cache", required=True)
    run.add_argument(
        "--eval-impressions", required=True, help="parquet the eval cache was built on"
    )
    run.add_argument(
        "--variant",
        action="append",
        required=True,
        help="name=branch,branch,... (trained here) or name=@base (the light model's own gate) "
        "or name=@file.pkl (a variant saved by --save-dir)",
    )
    run.add_argument("--exposure-table", default=None)
    run.add_argument("--exposure-half-life", type=float, default=6.0)
    run.add_argument(
        "--model", action="append", default=[], help="name=checkpoint.pkl, scored live"
    )
    run.add_argument(
        "--reference", action="append", required=True, help="repeat: one report per reference"
    )
    run.add_argument("--sample-size", type=int, default=None)
    run.add_argument("--save-dir", default=None, help="pickle each trained variant (light)")
    run.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.command == "subset":
        print(
            json.dumps(
                write_holdout_subset(args.impressions, args.output, args.skip_gate, args.limit)
            )
        )
        return
    if args.command == "run":
        _run_variants(args)
        return
    model = BaseRecommender.load(args.checkpoint)
    if not isinstance(model, CAGateHybrid):
        raise TypeError("--checkpoint must be a CA-Gate model")
    if args.light_output:
        with open(args.light_output, "wb") as handle:
            pickle.dump(light_copy(model), handle)
    rows = (
        iter_gate_impressions(args.impressions, args.gate_sample)
        if args.gate_sample
        else iter_eval_impressions(args.impressions)
    )
    total = build_cache(model, rows, args.output, limit=args.limit)
    print(f"[gate_cache] cached {total:,} impressions in {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
