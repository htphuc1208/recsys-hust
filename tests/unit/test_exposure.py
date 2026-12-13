import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.features.exposure import ExposureTable, build_exposure_table

DAY0 = 1_573_257_600  # 2019-11-09 00:00:00 UTC


def _write_impressions(path, rows):
    """rows: list of (unix seconds, [candidate item ids])."""
    path.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "timestamp": pa.array(np.array([int(t) for t, _ in rows], dtype="datetime64[s]")).cast(
                pa.timestamp("ms")
            ),
            "candidate_item_idxs": pa.array([items for _, items in rows], pa.list_(pa.int64())),
        }
    )
    pq.write_table(table, path / "part-0.parquet")
    return path


def _brute_force(rows, item, time, bucket_seconds, half_life_hours):
    total = 0.0
    for shown_at, items in rows:
        if shown_at // bucket_seconds < time // bucket_seconds:
            end = (shown_at // bucket_seconds + 1) * bucket_seconds
            total += items.count(item) * 2.0 ** (-(time - end) / (half_life_hours * 3600.0))
    return total


@pytest.mark.parametrize("bucket_seconds", [600, 3600])
def test_matches_brute_force_on_random_logs(tmp_path, bucket_seconds):
    rng = np.random.default_rng(0)
    rows = [
        (int(DAY0 + rng.integers(0, 2 * 86_400)), rng.integers(0, 20, rng.integers(1, 6)).tolist())
        for _ in range(300)
    ]
    # Two splits, unsorted in time, like train / dev / test files.
    first = _write_impressions(tmp_path / "a", rows[:180])
    second = _write_impressions(tmp_path / "b", rows[180:])
    half_lives = (1.0, 6.0, float("inf"))
    table = build_exposure_table([first, second], 20, bucket_seconds, half_lives)
    for _ in range(200):
        item = int(rng.integers(-1, 21))
        time = int(DAY0 + rng.integers(-3_600, 2 * 86_400 + 7_200))
        for half_life in half_lives:
            got = table.query(np.array([item]), time, half_life)[0]
            expected = _brute_force(rows, item, time, bucket_seconds, half_life)
            assert got == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_an_impression_never_counts_itself_or_its_own_bucket(tmp_path):
    t0 = DAY0 + 1_000  # bucket [600, 1200) of the day
    path = _write_impressions(tmp_path / "x", [(t0, [1, 2]), (t0 + 100, [1])])
    table = build_exposure_table([path], 5, 600, (1.0,))
    assert table.query(np.array([1, 2]), t0).tolist() == [0.0, 0.0]
    assert table.query(np.array([1]), t0 + 199).tolist() == [0.0]  # still the same bucket
    next_bucket = DAY0 + 1_200
    assert table.query(np.array([1, 2]), next_bucket).tolist() == [2.0, 1.0]
    one_hour_later = next_bucket + 3_600
    assert table.query(np.array([1]), one_hour_later)[0] == pytest.approx(1.0)


def test_out_of_range_items_and_times_get_zero(tmp_path):
    path = _write_impressions(tmp_path / "x", [(DAY0 + 50, [0, 3])])
    table = build_exposure_table([path], 4, 600, (24.0,))
    later = DAY0 + 86_400
    assert table.query(np.array([-1, 4, 99]), later).tolist() == [0.0, 0.0, 0.0]
    assert table.query(np.array([0, 3]), DAY0 - 10).tolist() == [0.0, 0.0]
    far_future = DAY0 + 30 * 86_400  # after the last bucket: everything counts, decayed
    assert table.query(np.array([3]), far_future)[0] == pytest.approx(
        2.0 ** (-(far_future - (DAY0 + 600)) / 86_400.0)
    )


def test_per_item_times_match_scalar_queries(tmp_path):
    rng = np.random.default_rng(1)
    rows = [
        (int(DAY0 + rng.integers(0, 86_400)), rng.integers(0, 8, 3).tolist()) for _ in range(80)
    ]
    table = build_exposure_table([_write_impressions(tmp_path / "x", rows)], 8, 600, (3.0,))
    items = rng.integers(0, 8, 50)
    times = DAY0 + rng.integers(0, 90_000, 50)
    batched = table.query(items, times)
    scalar = [table.query(np.array([i]), int(t))[0] for i, t in zip(items, times, strict=True)]
    assert np.allclose(batched, scalar)


def test_save_load_and_select_keep_values(tmp_path):
    rows = [(DAY0 + 10, [0, 1]), (DAY0 + 4_000, [1]), (DAY0 + 9_000, [0, 1])]
    table = build_exposure_table([_write_impressions(tmp_path / "x", rows)], 3, 600, (1.0, 6.0))
    table.save(tmp_path / "exposure.npz")
    loaded = ExposureTable.load(tmp_path / "exposure.npz")
    single = loaded.select(6.0)
    time = DAY0 + 20_000
    items = np.array([0, 1, 2])
    assert np.allclose(loaded.query(items, time, 6.0), table.query(items, time, 6.0))
    assert np.allclose(single.query(items, time), table.query(items, time, 6.0))
    assert single.states.shape[1] == 1
    with pytest.raises(KeyError):
        table.column(12.0)
