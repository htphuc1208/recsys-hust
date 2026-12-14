from __future__ import annotations

import pickle

import numpy as np
import pytest

from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.smoke import synthetic_fixture
from src.models.neural_content.utils import digest, read_json, write_json


def test_fixed_stratified_budgets(tmp_path):
    from src.features.neural_content_budgets import prepare_budgets, resolve_budget

    _, _, rows = synthetic_fixture(tmp_path / "fixture", num_train=240, num_validation=96)
    split_root = tmp_path / "splits"
    for split in ["train", "validation"]:
        write_json(
            split_root / f"{split}_manifest.json",
            {"path": (tmp_path / "fixture" / split).as_posix()},
        )
    requests = {"pilot_1": (64, 32), "benchmark": (32, 16)}
    a = prepare_budgets(split_root, tmp_path / "budgets/seed_42", requests, 42)
    from collections import Counter

    from src.features.neural_content_budgets import stratum

    index = read_json(tmp_path / "budgets/seed_42/_index/seed_42/train/manifest.json")
    assert index["strata"] == dict(Counter(stratum(row) for row in rows[:240]))
    b = prepare_budgets(split_root, tmp_path / "repeat/seed_42", requests, 42)
    c = prepare_budgets(split_root, tmp_path / "other/seed_7", requests, 7)
    for split, count in [("train", 64), ("validation", 32)]:
        assert a["pilot_1"]["splits"][split]["rows"] == count
        assert (
            a["pilot_1"]["splits"][split]["selection_hash"]
            == b["pilot_1"]["splits"][split]["selection_hash"]
        )
        assert (
            a["pilot_1"]["splits"][split]["selection_hash"]
            != c["pilot_1"]["splits"][split]["selection_hash"]
        )
        assert sum(a["pilot_1"]["splits"][split]["strata"].values()) == count
    selected = list(ImpressionDataset(a["pilot_1"]["splits"]["train"]["path"]).raw_rows())
    assert max(r["impression_id"] for r in selected) > 200
    assert (
        min(r["timestamp"] for r in selected).date() != max(r["timestamp"] for r in selected).date()
    )
    original = {r["impression_id"]: r for r in rows}
    assert all(
        r["labels"] == original[r["impression_id"]]["labels"]
        and r["candidate_item_idxs"] == original[r["impression_id"]]["candidate_item_idxs"]
        for r in selected
    )
    resumed = prepare_budgets(split_root, tmp_path / "budgets/seed_42", requests, 42, resume=True)
    assert resumed == a
    config = {
        "paths": {"splits": str(split_root), "budgets": str(tmp_path / "budgets")},
        "experiment_budget": {
            "mode": "pilot",
            "max_train_impressions": 64,
            "max_validation_impressions": 32,
            "sampling_seed": 42,
        },
    }
    assert resolve_budget(config, "train")["rows"] == 64
    bad = dict(config, experiment_budget=dict(config["experiment_budget"], sampling_seed=0))
    with pytest.raises(FileNotFoundError):
        resolve_budget(bad, "train")


def test_c00_internal_executor_exports_paired_predictions(tmp_path):
    from src.features.lexical_matching import OriginalContentMatcher
    from src.models.neural_content.classical_experiment import run_classical
    from src.models.neural_content.comparison import compare_predictions

    store, catalog, rows = synthetic_fixture(tmp_path / "fixture")
    root = tmp_path / "splits"
    root.mkdir()
    for split in ["train", "validation"]:
        write_json(root / f"{split}_manifest.json", {"path": str(tmp_path / "fixture" / split)})
    indices = np.arange(80)
    np.save(root / "train_item_indices.npy", indices)
    np.save(root / "train_click_counts.npy", np.zeros(100, dtype=np.int64))
    matcher = OriginalContentMatcher(catalog, indices)
    artifact = tmp_path / "c00.pkl"
    with artifact.open("wb") as stream:
        pickle.dump(
            {
                "matcher": matcher,
                "train_indices_hash": digest(indices.tolist()),
                "mapping_hash": store.mapping_hash,
            },
            stream,
        )
    cfg = {
        "paths": {
            "splits": str(root),
            "lexical": str(artifact),
            "metadata": str(tmp_path / "fixture/metadata"),
        },
        "model": {"max_history_length": 1},
    }
    result = run_classical(cfg, "C00", tmp_path / "result.json")
    assert result["counts"]["all_labeled"] == 16 and result["reproduced_internal_result_only"]
    assert result["fit_identity"]["history_truncation"] is None
    paired = compare_predictions(
        tmp_path / "result.predictions.jsonl", tmp_path / "result.predictions.jsonl"
    )
    assert paired["absolute_delta"] == 0 and paired["number_of_paired_impressions"] == 16
