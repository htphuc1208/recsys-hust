"""Regression tests for audit bug #1: untrained gate + z-score noise on cold items."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.models.hybrid import AdaptiveGatingHybrid
from src.models.hybrid.fusion import (
    branch_signal_mask,
    masked_standardize,
    renormalize_weights,
)


def test_masked_standardize_ignores_unavailable_entries():
    scores = np.array([3.0, 1.0, 0.0, 0.0])
    available = np.array([True, True, False, False])
    out = masked_standardize(scores, available)
    assert out[2] == 0.0 and out[3] == 0.0
    assert out[0] == pytest.approx(1.0) and out[1] == pytest.approx(-1.0)


def test_renormalize_weights_drops_blind_branches():
    weights = np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]])
    available = np.array([[True, True, True], [False, False, True]])
    out = renormalize_weights(weights, available)
    np.testing.assert_allclose(out.sum(axis=1), [1.0, 1.0])
    assert out[1].tolist() == [0.0, 0.0, 1.0]


class _CF:
    num_items = 5
    observed_item_mask = np.array([True, True, True, False, False])

    def predict(self, user_ids, item_ids, **kwargs):
        return np.where(item_ids < 3, item_ids.astype(float), 0.0)


def test_cf_branch_has_no_signal_on_untrained_items():
    mask = branch_signal_mask(_CF(), 0, np.array([0, 3, 4, -1]), [1])
    assert mask.tolist() == [True, False, False, False]


def _train_df():
    return pd.DataFrame(
        {
            "user_idx": [0, 0, 0, 1, 1, 1, 2, 2, 2],
            "item_idx": [1, 2, 3, 2, 3, 4, 1, 3, 5],
            "label": [1] * 9,
            "timestamp": pd.date_range("2026-01-01", periods=9, freq="h"),
        }
    )


def _hybrid(**kwargs):
    model = AdaptiveGatingHybrid(
        embedding_dim=8,
        seed=0,
        cf_params={"epochs": 1, "batch_size": 4},
        seq_params={"epochs": 1, "batch_size": 4, "max_seq_len": 4},
        device="cpu",
        **kwargs,
    )
    return model.fit(_train_df())


def test_untrained_adaptive_gate_falls_back_to_static_weights():
    adaptive = _hybrid(mode="adaptive")
    static = _hybrid(mode="static")
    assert adaptive.gate_trained is False
    args = (np.array([0]), np.array([1, 2, 3, 4]))
    np.testing.assert_allclose(
        adaptive.predict(*args, history_item_idxs=[1, 2]),
        static.predict(*args, history_item_idxs=[1, 2]),
    )


def test_cold_candidate_is_scored_only_by_branches_with_signal():
    model = _hybrid(mode="static")
    model.cf_model.observed_item_mask = np.zeros_like(model.cf_model.observed_item_mask)
    candidates = np.array([1, 2, 3])
    z, available = model._branch_scores(np.array([0]), candidates, [1, 2], {})
    assert not available[:, 0].any()
    assert (z[:, 0] == 0.0).all()


def _write_val(path: Path) -> None:
    path.mkdir(parents=True)
    table = pa.table(
        {
            "user_idx": pa.array([0, 1, 2, 0], pa.int64()),
            "history_item_idxs": pa.array([[1, 2], [2, 3], [1], []], pa.list_(pa.int64())),
            "candidate_item_idxs": pa.array(
                [[1, 2, 3, 4], [2, 3, 4, 5], [1, 3, 5], [2, 4]], pa.list_(pa.int64())
            ),
            "labels": pa.array(
                [[0, 0, 1, 0], [0, 0, 1, 0], [1, 0, 0], [1, 0]], pa.list_(pa.int8())
            ),
        }
    )
    pq.write_table(table, path / "part-00000.parquet")


def test_fit_gate_trains_and_switches_to_learned_weights(tmp_path: Path):
    _write_val(tmp_path / "val")
    model = _hybrid(
        mode="adaptive",
        gate_impressions=str(tmp_path / "val"),
        gate_epochs=3,
        gate_batch_impressions=2,
    )
    assert model.gate_trained is True
    summary = model.gate_training_summary
    assert summary["train_impressions"] == 4
    assert len(summary["loss_per_epoch"]) == 3
    assert all(np.isfinite(summary["loss_per_epoch"]))
    scores = model.predict(np.array([0]), np.array([1, 2, 3, 4]), history_item_idxs=[1])
    assert np.isfinite(scores).all()


def test_ablation_variants_share_branches(tmp_path: Path):
    from src.experiments.run_ablation import build_variants

    model = _hybrid(mode="static")
    path = tmp_path / "hybrid.pkl"
    model.save(path)
    variants = build_variants(hybrid_checkpoint=path)
    assert "adaptive_gate" not in variants  # untrained gate is not a meaningful variant
    assert {"static_fusion", "no_cf", "no_seq", "no_content", "content_only"} <= set(variants)
    assert variants["no_cf"].cf_model is variants["static_fusion"].cf_model
    assert variants["no_cf"].mode == "no_cf"
    assert variants["static_fusion"].mode == "static"
