from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.models.hybrid.ca_gate import CAGateHybrid, PopularityPrior
from src.models.registry import get_model


class HistoryBranch:
    """Signal only with history; prefers even items (the clicked ones in the fixture)."""

    is_fitted = True

    def predict(self, user_ids, item_ids, history_item_idxs=None, **kwargs):
        if not history_item_idxs:
            return np.zeros(len(item_ids))
        return (np.asarray(item_ids) % 2 == 0).astype(float) + 0.01 * np.asarray(item_ids)

    def signal_mask(self, user_idx, items, history):
        return np.full(items.size, bool(history))


class NoisyCF:
    """Trained only on items < 4; random-ish elsewhere (masked out)."""

    is_fitted = True
    num_items = 10
    observed_item_mask = np.array([True] * 4 + [False] * 6)

    def predict(self, user_ids, item_ids, **kwargs):
        return np.sin(np.asarray(item_ids, dtype=float) * 3.0)


def _train_df():
    return pd.DataFrame(
        {"user_idx": [0, 0, 1, 2, 2, 2], "item_idx": [8, 8, 8, 6, 8, 1], "label": [1] * 6}
    )


def _write_val(path: Path, n: int = 60) -> None:
    path.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = {"user_idx": [], "history_item_idxs": [], "candidate_item_idxs": [], "labels": []}
    for i in range(n):
        cands = rng.permutation(10)[:5].tolist()
        if not any(c % 2 == 0 for c in cands):
            cands[0] = 2
        history = [1, 3] if i % 3 else []
        if history:
            labels = [int(c % 2 == 0) for c in cands]
        else:  # empty history: the popular item 8 is clicked
            cands[-1] = 8 if 8 not in cands else cands[-1]
            labels = [int(c == 8) for c in cands]
        rows["user_idx"].append(i % 4)
        rows["history_item_idxs"].append(history)
        rows["candidate_item_idxs"].append(cands)
        rows["labels"].append(labels)
    pq.write_table(
        pa.table(
            {
                "user_idx": pa.array(rows["user_idx"], pa.int64()),
                "history_item_idxs": pa.array(rows["history_item_idxs"], pa.list_(pa.int64())),
                "candidate_item_idxs": pa.array(rows["candidate_item_idxs"], pa.list_(pa.int64())),
                "labels": pa.array(rows["labels"], pa.list_(pa.int8())),
            }
        ),
        path / "part-0.parquet",
    )


def _model(tmp_path: Path, train_gate: bool) -> CAGateHybrid:
    if train_gate:
        _write_val(tmp_path / "val")
    model = CAGateHybrid(
        gate_impressions=str(tmp_path / "val") if train_gate else None,
        gate_epochs=30,
        gate_batch_impressions=16,
        hidden_dim=16,
        seed=0,
    )
    model.add_branch("content", HistoryBranch())
    model.add_branch("cf", NoisyCF())
    return model.fit(_train_df())


def test_registry_and_popularity_prior():
    assert isinstance(get_model("ca_gate"), CAGateHybrid)
    prior = PopularityPrior(np.array([0, 5, 1]))
    assert prior.predict(None, np.array([1, 2, 7])).tolist() == [np.log1p(5), np.log1p(1), 0.0]


def test_untrained_gate_uses_equal_weights_over_available_branches(tmp_path):
    model = _model(tmp_path, train_gate=False)
    assert model.branch_names == ["content", "cf", "popularity"]
    explanation = model.explain(0, np.array([2, 7]), history_item_idxs=[])
    # empty history: content blind; item 7 untrained in CF -> popularity only
    assert explanation["w_content"].tolist() == [0.0, 0.0]
    assert explanation["w_cf"][1] == 0.0 and explanation["w_popularity"][1] == 1.0


def test_trained_gate_learns_to_trust_reliable_branch_per_context(tmp_path):
    model = _model(tmp_path, train_gate=True)
    summary = model.gate_training_summary
    assert model.gate_trained and summary["loss_per_epoch"][-1] < summary["loss_per_epoch"][0]
    warm = model.explain(0, np.array([2, 4, 5, 7]), history_item_idxs=[1, 3])
    cold = model.explain(0, np.array([2, 4, 5, 7]), history_item_idxs=[])
    assert warm["w_content"].mean() > warm["w_cf"].mean()
    assert np.allclose(cold["w_content"], 0.0)
    scores = model.predict(np.array([0]), np.array([2, 4, 5, 7]), history_item_idxs=[1, 3])
    assert np.argsort(-scores)[:2].tolist() in ([0, 1], [1, 0])


def test_pickle_roundtrip(tmp_path):
    model = _model(tmp_path, train_gate=True)
    path = tmp_path / "ca.pkl"
    model.save(path)
    loaded = CAGateHybrid.load(path)
    args = (np.array([1]), np.array([2, 3, 8]))
    np.testing.assert_allclose(
        model.predict(*args, history_item_idxs=[1]), loaded.predict(*args, history_item_idxs=[1])
    )


def test_exposes_branches_for_serving_bundle(tmp_path):
    from src.indexing.branches import model_branches

    model = _model(tmp_path, train_gate=False)
    assert model.cf_model is not None and model.content_model is not None
    assert model.seq_model is None
    assert model.popular_items_fallback[0] == 8
    branches = model_branches(model)
    assert branches.content is None  # stub content branch has no feature_dir


def _exposure_table(tmp_path: Path):
    from src.features.exposure import build_exposure_table

    day0 = 1_573_257_600
    rows = [(day0 + 60, [1, 2]), (day0 + 120, [1]), (day0 + 180, [1, 3])]
    path = tmp_path / "exposure_logs"
    path.mkdir()
    stamps = np.array([t for t, _ in rows], dtype="datetime64[s]")
    pq.write_table(
        pa.table(
            {
                "timestamp": pa.array(stamps).cast(pa.timestamp("ms")),
                "candidate_item_idxs": pa.array([c for _, c in rows], pa.list_(pa.int64())),
            }
        ),
        path / "part-0.parquet",
    )
    table = build_exposure_table([path], 10, 600, (6.0,))
    table.save(tmp_path / "exposure.npz")
    return tmp_path / "exposure.npz", day0 + 3_600


def test_exposure_prior_scores_inverse_causal_exposure(tmp_path):
    from src.features.exposure import ExposureTable
    from src.models.hybrid.ca_gate import ExposurePrior

    path, later = _exposure_table(tmp_path)
    prior = ExposurePrior(ExposureTable.load(path))
    scores = prior.predict(None, np.array([1, 2, 4]), impression_time=later)
    assert scores[2] == 0.0 and scores[0] < scores[1] < 0.0  # shown 3x < shown 1x < never
    assert np.isnan(prior.predict(None, np.array([1]))).all()  # no time: no signal
    assert prior.signal_mask(None, np.array([-1, 1, 10]), []).tolist() == [False, True, False]
    context_time = prior.predict(None, np.array([1]), context={"impression_time": later})
    assert context_time[0] == scores[0]


def test_ca_gate_exposure_branch_is_masked_without_an_impression_time(tmp_path):
    path, later = _exposure_table(tmp_path)
    model = CAGateHybrid(exposure_table=str(path), exposure_half_life_hours=6.0, seed=0)
    model.add_branch("content", HistoryBranch())
    model.fit(_train_df())
    assert model.branch_names == ["content", "popularity", "exposure"]
    timed = model.explain(0, np.array([1, 2, 4]), history_item_idxs=[1], impression_time=later)
    untimed = model.explain(0, np.array([1, 2, 4]), history_item_idxs=[1])
    assert (timed["w_exposure"] > 0).all()
    assert np.allclose(untimed["w_exposure"], 0.0)
