"""Recency-weighted Content profile: giữ thứ tự thời gian thay vì np.unique trung bình đều."""

import numpy as np
import pytest

from src.models.content_based import ContentBasedRecommender
from tests.unit.test_content_based import create_features, create_train_data


def _model(tmp_path, **kwargs):
    tmp_path.mkdir(parents=True, exist_ok=True)
    feature_dir = create_features(tmp_path)
    model = ContentBasedRecommender(
        feature_dir=str(feature_dir),
        feature_weights={"title": 1.0},
        **kwargs,
    )
    return model.fit(create_train_data())


def test_recency_profile_prefers_latest_click(tmp_path):
    flat = _model(tmp_path / "flat")
    recent = _model(tmp_path / "recent", recency_half_life=1.0)
    history = [0, 1]  # đọc item 0 trước, item 1 gần nhất

    flat_scores = flat.predict(np.array([0]), np.array([0, 1]), history_item_idxs=history)
    recent_scores = recent.predict(np.array([0]), np.array([0, 1]), history_item_idxs=history)
    assert flat_scores[0] == pytest.approx(flat_scores[1])
    assert recent_scores[1] > recent_scores[0]


def test_duplicate_click_keeps_latest_position(tmp_path):
    model = _model(tmp_path, recency_half_life=1.0)
    assert model._ordered_history([0, 1, 0, -5, 99]).tolist() == [1, 0]


def test_max_history_truncates_oldest(tmp_path):
    model = _model(tmp_path, max_history=2)
    assert model._ordered_history([0, 1, 2]).tolist() == [1, 2]


def test_old_checkpoint_without_new_attributes_still_scores(tmp_path):
    model = _model(tmp_path)
    del model.recency_half_life
    del model.max_history
    scores = model.predict(np.array([0]), np.array([0, 1]), history_item_idxs=[0])
    assert scores[0] > scores[1]


def test_invalid_recency_arguments(tmp_path):
    with pytest.raises(ValueError):
        ContentBasedRecommender(feature_dir=str(tmp_path), recency_half_life=0.0)
    with pytest.raises(ValueError):
        ContentBasedRecommender(feature_dir=str(tmp_path), max_history=0)
