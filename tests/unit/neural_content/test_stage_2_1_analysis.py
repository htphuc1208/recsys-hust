import numpy as np
import pytest

from scripts.neural_content.stage_2_1.analysis_utils import mean_contributions, statistics


def test_seed_statistics_use_sample_std_and_keep_full_precision():
    values=[0.10000000001,0.20000000002,0.30000000003]
    result=statistics(values)
    assert result['std']==pytest.approx(0.10000000001)
    assert result['mean']==np.mean(values)
    assert result['mean']!=round(result['mean'],6)
    assert result['runs_completed']==3


def test_mean_metric_contributions_does_not_turn_seeds_into_independent_impressions():
    arrays=[np.array([[1.0],[0.0]]),np.array([[0.0],[1.0]]),np.array([[0.5],[0.5]])]
    result=mean_contributions(arrays)
    assert result.shape==(2,1)
    np.testing.assert_array_equal(result,[[.5],[.5]])
    with pytest.raises(ValueError):mean_contributions(arrays[:2])
    with pytest.raises(ValueError):mean_contributions([arrays[0],arrays[1][:1],arrays[2]])


def test_empty_slice_stays_na_instead_of_zero():
    result=statistics([])
    assert result['mean'] is None and result['std'] is None
    assert result['runs_completed']==0
