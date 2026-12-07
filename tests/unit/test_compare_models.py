from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.evaluation.bootstrap import BootstrapSettings
from src.evaluation.compare_models import compare_models, paired_model_comparison


class _Oracle:
    """Scores the clicked item highest (it is always the lowest id here)."""

    def predict(self, user_ids, item_ids, **kwargs):
        return -np.asarray(item_ids, dtype=float)


class _Reverse:
    def predict(self, user_ids, item_ids, **kwargs):
        return np.asarray(item_ids, dtype=float)


def _write(path: Path) -> None:
    path.mkdir(parents=True)
    n = 40
    table = pa.table(
        {
            "user_idx": pa.array([i % 10 if i % 7 else -1 for i in range(n)], pa.int64()),
            "history_item_idxs": pa.array(
                [[] if i % 5 == 0 else [1, 2, 3, 4, 5, 6] for i in range(n)],
                pa.list_(pa.int64()),
            ),
            "candidate_item_idxs": pa.array([[0, 1, 2, 3]] * n, pa.list_(pa.int64())),
            "labels": pa.array([[1, 0, 0, 0]] * n, pa.list_(pa.int8())),
            "candidate_seen_in_train_mask": pa.array(
                [[i % 2 == 0, True, True, True] for i in range(n)], pa.list_(pa.bool_())
            ),
        }
    )
    pq.write_table(table, path / "part-0.parquet")


def test_paired_comparison_detects_clear_winner(tmp_path):
    _write(tmp_path / "imp")
    report = compare_models(
        {"reverse": _Reverse(), "oracle": _Oracle()},
        tmp_path / "imp",
        reference="reverse",
        settings=BootstrapSettings(num_resamples=200),
    )
    overall = report["slices"]["overall"]
    assert overall["count"] == 40
    result = overall["vs_reference"]["oracle"]["NDCG@10"]
    assert result["delta"] > 0.5 and result["significant"] and result["p_value"] == 0.0
    assert report["slices"]["empty_history"]["count"] == 8
    assert report["slices"]["catalog_cold_item"]["count"] == 20
    assert report["slices"]["impression_with_cold_item"]["count"] == 20


def test_identical_models_are_not_significant():
    rng = np.random.default_rng(0)
    values = rng.random((200, 3))
    users = np.arange(200) % 50
    result = paired_model_comparison(
        users, values, values.copy(), ("a", "b", "c"), BootstrapSettings(num_resamples=200)
    )
    assert result["a"]["delta"] == 0.0
    assert result["a"]["significant"] is False
    assert result["a"]["p_value"] == 1.0
