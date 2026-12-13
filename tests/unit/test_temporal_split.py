from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from src.features.temporal_split import build_temporal_split

IMPRESSION_SCHEMA = pa.schema(
    [
        ("impression_id", pa.int64()),
        ("user_id", pa.string()),
        ("user_idx", pa.int64()),
        ("is_known_user", pa.bool_()),
        ("timestamp", pa.timestamp("ms")),
        ("history_news_ids", pa.list_(pa.string())),
        ("history_item_idxs", pa.list_(pa.int64())),
        ("history_known_mask", pa.list_(pa.bool_())),
        ("history_seen_in_train_mask", pa.list_(pa.bool_())),
        ("candidate_news_ids", pa.list_(pa.string())),
        ("candidate_item_idxs", pa.list_(pa.int64())),
        ("candidate_known_mask", pa.list_(pa.bool_())),
        ("candidate_seen_in_train_mask", pa.list_(pa.bool_())),
        ("labels", pa.list_(pa.int8())),
    ]
)


def _impression(imp_id, day, history, candidates, labels):
    return {
        "impression_id": imp_id,
        "user_id": f"U{imp_id}",
        "user_idx": imp_id,
        "is_known_user": True,
        "timestamp": datetime(2019, 11, day, 12),
        "history_news_ids": [f"N{i}" for i in history],
        "history_item_idxs": history,
        "history_known_mask": [True] * len(history),
        "history_seen_in_train_mask": [True] * len(history),
        "candidate_news_ids": [f"N{i}" for i in candidates],
        "candidate_item_idxs": candidates,
        "candidate_known_mask": [True] * len(candidates),
        "candidate_seen_in_train_mask": [True] * len(candidates),
        "labels": labels,
    }


def _write_fixture(root: Path) -> None:
    rows = [
        _impression(0, 12, [0], [1, 2], [1, 0]),
        _impression(1, 13, [1], [2, 3], [0, 1]),
        _impression(2, 14, [0, 4], [3, 5], [0, 1]),  # item 5 unseen in sub-train
    ]
    (root / "train" / "impressions").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(rows, schema=IMPRESSION_SCHEMA),
        root / "train" / "impressions" / "part-00000.parquet",
    )
    interactions = pa.table(
        {
            "user_idx": pa.array([0, 1, 2], pa.int64()),
            "item_idx": pa.array([1, 3, 5], pa.int64()),
            "timestamp": pa.array(
                [datetime(2019, 11, d, 12) for d in (12, 13, 14)], pa.timestamp("ms")
            ),
            "label": pa.array([1, 1, 1], pa.int8()),
        }
    )
    (root / "train" / "positive_interactions").mkdir(parents=True)
    pq.write_table(interactions, root / "train" / "positive_interactions" / "part-0.parquet")
    (root / "mappings" / "items").mkdir(parents=True)
    pq.write_table(
        pa.table({"item_idx": pa.array(range(6), pa.int64())}),
        root / "mappings" / "items" / "part-0.parquet",
    )


def test_split_is_strictly_temporal_and_remasks_val(tmp_path):
    _write_fixture(tmp_path)
    summary = build_temporal_split(tmp_path, cutoff="2019-11-14", include_pointwise=False)

    out = tmp_path / "temporal"
    sub = ds.dataset(str(out / "subtrain" / "impressions"), format="parquet").to_table()
    val = ds.dataset(str(out / "val" / "impressions"), format="parquet").to_table()
    assert sorted(sub["impression_id"].to_pylist()) == [0, 1]
    assert val["impression_id"].to_pylist() == [2]
    # Item 3 appeared in sub-train candidates, item 5 never did.
    assert val["candidate_seen_in_train_mask"].to_pylist() == [[True, False]]
    assert val["candidate_seen_in_full_train_mask"].to_pylist() == [[True, True]]
    # History item 4 never appeared in sub-train either.
    assert val["history_seen_in_train_mask"].to_pylist() == [[True, False]]

    assert summary["positive_interactions"] == {"subtrain": 2, "val": 1}
    assert summary["val_candidates_unseen_in_subtrain"] == 1
    assert summary["val_impressions_with_cold_candidate_pct"] == 100.0
    assert summary["subtrain_users"] == 2
    assert summary["val_impressions_unknown_in_subtrain_user"] == 1
    assert summary["val_impressions_unknown_in_subtrain_user_pct"] == 100.0
    # User 2 never appeared in Sub-Train -> is_known_user must be remasked False on Val,
    # while preserving user_idx=2 (for clustering) and is_known_in_full_train_user=True.
    assert val["user_idx"].to_pylist() == [2]
    assert val["is_known_user"].to_pylist() == [False]
    assert val["is_known_in_full_train_user"].to_pylist() == [True]

    mask = np.load(out / "subtrain_item_mask.npy")
    assert mask.tolist() == [True, True, True, True, False, False]
    user_mask = np.load(out / "subtrain_user_mask.npy")
    assert user_mask.tolist() == [True, True, False]


def test_evaluate_impressions_treats_remasked_unknown_val_user_as_cold(tmp_path):
    from src.evaluate import evaluate_impressions
    from src.models.baselines.random import RandomRecommender

    imp_dir = tmp_path / "val_imp"
    imp_dir.mkdir()
    # User has user_idx=42 (>=0) and history length 7 (>5), but is_known_user=False on Val!
    pq.write_table(
        pa.table(
            {
                "impression_id": pa.array([1], pa.int64()),
                "user_idx": pa.array([42], pa.int64()),
                "is_known_user": pa.array([False], pa.bool_()),
                "history_item_idxs": pa.array([[0, 1, 2, 3, 4, 5, 6]], pa.list_(pa.int64())),
                "candidate_item_idxs": pa.array([[7, 8]], pa.list_(pa.int64())),
                "labels": pa.array([[1, 0]], pa.list_(pa.int8())),
                "candidate_seen_in_train_mask": pa.array([[True, False]], pa.list_(pa.bool_())),
            }
        ),
        imp_dir / "part.parquet",
    )
    model = RandomRecommender(seed=0)
    results = evaluate_impressions(model, imp_dir, k_list=[5])
    assert results["slices"]["cold_user"]["count"] == 1
    assert results["slices"]["warm_user"]["count"] == 0
