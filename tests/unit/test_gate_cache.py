import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.evaluation.compare_models import compare_models
from src.experiments.gate_cache import (
    BranchCache,
    build_cache,
    evaluate_variants,
    iter_eval_impressions,
    light_copy,
    make_variant,
    train_variant,
    write_holdout_subset,
)
from src.features.exposure import build_exposure_table
from src.models.hybrid.ca_gate import CAGateHybrid, ExposurePrior, iter_gate_impressions
from tests.unit.test_ca_gate import HistoryBranch, NoisyCF, _train_df, _write_val

DAY0 = 1_573_257_600
KWARGS = {"gate_epochs": 5, "gate_batch_impressions": 16, "hidden_dim": 16, "seed": 0}


def _with_eval_columns(path, with_time=False):
    """Add the columns compare_models reads (and optionally impression times)."""
    part = path / "part-0.parquet"
    table = pq.read_table(part)
    lengths = [len(c) for c in table.column("candidate_item_idxs").to_pylist()]
    table = table.append_column(
        "candidate_seen_in_train_mask",
        pa.array([[True] * n for n in lengths], pa.list_(pa.bool_())),
    )
    if with_time:
        stamps = np.array([DAY0 + 900 * i for i in range(table.num_rows)], dtype="datetime64[s]")
        table = table.append_column("timestamp", pa.array(stamps).cast(pa.timestamp("ms")))
    pq.write_table(table, part)
    return path


def _model(gate_impressions=None, **extra):
    model = CAGateHybrid(gate_impressions=gate_impressions, **KWARGS, **extra)
    model.add_branch("content", HistoryBranch())
    model.add_branch("cf", NoisyCF())
    return model.fit(_train_df())


def test_gate_trained_from_cache_matches_fit_gate(tmp_path):
    _write_val(tmp_path / "val")
    end_to_end = _model(str(tmp_path / "val"))
    base = _model()  # same seed, untrained gate
    rows = iter_gate_impressions(tmp_path / "val", base.gate_sample_size)
    build_cache(base, rows, tmp_path / "cache", shard_impressions=7)
    variant = make_variant(light_copy(base), list(base.branches), {})
    train_variant(variant, BranchCache.load(tmp_path / "cache"))
    trained, cached = end_to_end.gate.state_dict(), variant.gate.state_dict()
    assert all(torch.equal(trained[key], cached[key]) for key in trained)


def test_replay_reproduces_compare_models_exactly(tmp_path):
    _write_val(tmp_path / "val")
    path = _with_eval_columns(tmp_path / "val")
    model = _model(str(path))
    direct = compare_models({"m": model, "ref": model}, path, "ref")
    build_cache(model, iter_eval_impressions(path), tmp_path / "cache", shard_impressions=9)
    replay = evaluate_variants(
        {"m": light_copy(model), "ref": light_copy(model)},
        BranchCache.load(tmp_path / "cache"),
        path,
        "ref",
    )
    for name in ("overall", "empty_history", "warm_user"):
        assert direct["slices"][name]["means"] == replay["slices"][name]["means"]


def test_interrupted_cache_resumes_without_rescoring_complete_shards(tmp_path):
    _write_val(tmp_path / "val")
    model = _model()
    rows = lambda: iter_gate_impressions(tmp_path / "val", None)  # noqa: E731
    build_cache(model, rows(), tmp_path / "cache", shard_impressions=10)
    complete = BranchCache.load(tmp_path / "cache")
    (tmp_path / "cache" / "part-00002.npz").unlink()  # lost in a power-off

    calls = []
    original = model.branch_scores
    model.branch_scores = lambda *a, **k: calls.append(1) or original(*a, **k)
    build_cache(model, rows(), tmp_path / "cache", shard_impressions=10)
    resumed = BranchCache.load(tmp_path / "cache")
    assert len(calls) == 10
    assert np.array_equal(resumed.candidates, complete.candidates)
    for name in complete.branch_names:
        assert np.array_equal(resumed.raw[name], complete.raw[name])


def test_variant_with_live_exposure_branch_trains_and_replays(tmp_path):
    _write_val(tmp_path / "val")
    path = _with_eval_columns(tmp_path / "val", with_time=True)
    table = build_exposure_table([path], 10, 600, (6.0,))
    base = _model()
    build_cache(base, iter_gate_impressions(path, None), tmp_path / "gate")
    build_cache(base, iter_eval_impressions(path), tmp_path / "eval")
    names = ["content", "cf", "exposure"]
    variant = make_variant(light_copy(base), names, {"exposure": ExposurePrior(table)})
    summary = train_variant(variant, BranchCache.load(tmp_path / "gate"))
    assert summary["branch_signal_rate"]["exposure"] == 1.0  # every impression has a time
    report = evaluate_variants(
        {"new": variant, "base": light_copy(base)},
        BranchCache.load(tmp_path / "eval"),
        path,
        "base",
    )
    assert report["evaluated_impressions"] == 60
    assert set(report["slices"]["overall"]["means"]) == {"new", "base"}


def test_holdout_subset_starts_after_the_gate_sample(tmp_path):
    _write_val(tmp_path / "val")
    info = write_holdout_subset(tmp_path / "val", tmp_path / "holdout", skip_gate=20, limit=15)
    gate_rows = list(iter_gate_impressions(tmp_path / "val", 20))
    holdout = pq.read_table(tmp_path / "holdout" / "part-0.parquet").to_pylist()
    assert info["impressions"] == len(holdout) == 15
    last_gate = gate_rows[-1]["candidates"].tolist()
    all_rows = pq.read_table(tmp_path / "val" / "part-0.parquet").to_pylist()
    first_index = info["first_row"]
    assert all_rows[first_index - 1]["candidate_item_idxs"] == last_gate
    assert holdout[0] == all_rows[first_index]


def test_run_cli_trains_saves_reloads_and_compares_variants(tmp_path, monkeypatch):
    import json
    import pickle
    import sys

    from src.experiments.gate_cache import main

    _write_val(tmp_path / "val")
    path = _with_eval_columns(tmp_path / "val", with_time=True)
    build_exposure_table([path], 10, 600, (6.0,)).save(tmp_path / "exposure.npz")
    base = _model(str(path))
    with open(tmp_path / "light.pkl", "wb") as handle:
        pickle.dump(light_copy(base), handle)
    build_cache(base, iter_gate_impressions(path, None), tmp_path / "gate")
    build_cache(base, iter_eval_impressions(path), tmp_path / "eval")
    common = [
        "gate_cache", "run", "--light", str(tmp_path / "light.pkl"),
        "--eval-cache", str(tmp_path / "eval"), "--eval-impressions", str(path),
        "--exposure-table", str(tmp_path / "exposure.npz"), "--reference", "base",
    ]  # fmt: skip
    monkeypatch.setattr(
        sys,
        "argv",
        common
        + ["--gate-cache", str(tmp_path / "gate"), "--variant", "base=@base"]
        + ["--variant", "swap=content,cf,exposure", "--save-dir", str(tmp_path / "variants")]
        + ["--reference", "swap", "--output", str(tmp_path / "first.json")],
    )
    main()
    first = json.loads((tmp_path / "first.json").read_text())
    versus_swap = json.loads((tmp_path / "first_vs_swap.json").read_text())
    assert first["reference"] == "base" and versus_swap["reference"] == "swap"
    assert versus_swap["slices"]["overall"]["means"] == first["slices"]["overall"]["means"]
    assert first["variants"]["swap"] == ["content", "cf", "exposure"]
    assert first["gate_training"]["swap"]["train_impressions"] == 60
    monkeypatch.setattr(
        sys,
        "argv",
        common
        + ["--variant", "base=@base", "--variant", f"swap=@{tmp_path / 'variants' / 'swap.pkl'}"]
        + ["--output", str(tmp_path / "second.json")],
    )
    main()
    second = json.loads((tmp_path / "second.json").read_text())
    assert second["slices"]["overall"]["means"] == first["slices"]["overall"]["means"]
    assert (tmp_path / "second.md").exists()


def test_assembled_variant_predicts_like_its_replay(tmp_path):
    from src.experiments.assemble_gate_variant import assemble
    from src.experiments.gate_cache import ReplayGate

    _write_val(tmp_path / "val")
    path = _with_eval_columns(tmp_path / "val", with_time=True)
    build_exposure_table([path], 10, 600, (6.0,)).save(tmp_path / "exposure.npz")
    base = _model()
    build_cache(base, iter_gate_impressions(path, None), tmp_path / "gate")
    build_cache(base, iter_eval_impressions(path), tmp_path / "eval")
    table = build_exposure_table([path], 10, 600, (6.0,))
    variant = make_variant(
        light_copy(base), ["content", "cf", "exposure"], {"exposure": ExposurePrior(table)}
    )
    train_variant(variant, BranchCache.load(tmp_path / "gate"))
    replay = ReplayGate(variant, BranchCache.load(tmp_path / "eval"))
    rows = list(iter_eval_impressions(path))
    expected = [
        replay.predict(np.array([r["user_idx"]]), r["candidates"], r["history"]) for r in rows
    ]
    config = {
        "branch_checkpoints": {"content": "c.pkl", "cf": "b.pkl"},
        "include_popularity_prior": False,
        "exposure_table": str(tmp_path / "exposure.npz"),
        "exposure_half_life_hours": 6.0,
    }
    model = assemble(base, light_copy(variant), config)
    assert model.branch_names == ["content", "cf", "exposure"]
    for row, scores in zip(rows, expected, strict=True):
        got = model.predict(
            np.array([row["user_idx"]]),
            row["candidates"],
            history_item_idxs=row["history"],
            impression_time=row["impression_time"],
        )
        np.testing.assert_allclose(got, scores, rtol=1e-6)
