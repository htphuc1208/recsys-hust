from copy import deepcopy

import pytest

from scripts.neural_content.stage_2_1.common import assert_config_diff


def fixture_config():
    return {'seed': 0, 'experiment_name': 'S04', 'paths': {'output': 'old', 'drive_output': 'old-drive'}, 'training': {'learning_rate': 0.0003, 'batch_size': 64, 'negative_samples': 20}, 'model': {'groups': ['title']}, 'experiment_budget': {'sampling_seed': 42}}


def test_seed_run_changes_only_identity_and_destinations():
    before = fixture_config()
    after = deepcopy(before)
    after.update(seed=1, experiment_name='S04_seed_1')
    after['paths'].update(output='new', drive_output='new-drive')
    assert len(assert_config_diff(before, after)) == 4
    assert before['seed'] == 0


@pytest.mark.parametrize('section,key,value', [('training', 'learning_rate', .001), ('training', 'batch_size', 32), ('training', 'negative_samples', 10), ('model', 'groups', ['title', 'abstract']), ('experiment_budget', 'sampling_seed', 1)])
def test_multiseed_guard_rejects_hyperparameter_architecture_and_subset_changes(section, key, value):
    before = fixture_config()
    after = deepcopy(before)
    after[section][key] = value
    with pytest.raises(ValueError, match='Unapproved protocol'):
        assert_config_diff(before, after)
