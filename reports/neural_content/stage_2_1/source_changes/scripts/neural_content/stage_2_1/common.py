"""Audit and orchestration helpers; ranking/training implementations stay unchanged."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

EXPECTED_DATASET = '17c6659161ee956db93b76fabeb5a6646342481fdd093b32acd3b0e83737a9a3'
EXPECTED_FEATURES = {'S04': 'bb9f8a775c24215c620e2607918a4f565c4ea083f2787850fabc0f3156dd9142', 'S06': '079f03af8af787ffebb5ced4513580433bdaf55d18afbccd82a49e2773682224'}
EXPECTED_PARAMETERS = {'S04': 972893, 'S06': 1038430}
RUNS = [('S04', 1), ('S04', 2), ('S06', 1), ('S06', 2)]
ALLOWED_DIFFS = {'seed', 'experiment_name', 'paths.output', 'paths.drive_output'}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')
    temporary.replace(path)


def config_diff(before, after, prefix=''):
    rows = []
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            path = prefix + '.' + key if prefix else key
            if key not in before or key not in after:
                rows.append({'field': path, 'before': before.get(key), 'after': after.get(key)})
            else:
                rows.extend(config_diff(before[key], after[key], path))
    elif before != after:
        rows.append({'field': prefix, 'before': before, 'after': after})
    return rows


def assert_config_diff(before, after):
    changes = config_diff(before, after)
    unexpected = [row for row in changes if row['field'] not in ALLOWED_DIFFS]
    if unexpected:
        raise ValueError('Unapproved protocol changes: ' + json.dumps(unexpected))
    return changes


def dataset_identity(config):
    from src.features.neural_content_budgets import resolve_budget
    from src.models.neural_content.dataset import ImpressionDataset
    from src.models.neural_content.utils import digest

    manifests = {split: resolve_budget(config, split) for split in ['train', 'validation']}
    result = {'dataset_manifest_hash': digest(manifests), 'sampling_seed': config['experiment_budget']['sampling_seed'], 'splits': {}}
    sets = {}
    for split, manifest in manifests.items():
        hashes = {name: hashlib.sha256() for name in ['impression_ids', 'users_candidates_labels', 'history', 'full_rows']}
        ids = set()
        for row in ImpressionDataset(manifest['path']).raw_rows():
            key = str(row['impression_id'])
            assert key not in ids, 'Duplicate impression: ' + key
            ids.add(key)
            values = {'impression_ids': key, 'users_candidates_labels': [key, row['user_idx'], row['candidate_item_idxs'], row['labels']], 'history': [key, row.get('history_item_idxs')], 'full_rows': row}
            for name, value in values.items():
                hashes[name].update((json.dumps(value, sort_keys=True, separators=(',', ':'), default=str) + '\n').encode())
        result['splits'][split] = {'rows': len(ids), 'canonical_sha256': {name: h.hexdigest() for name, h in hashes.items()}, 'selection_hash': manifest['selection_hash'], 'files': manifest['files']}
        sets[split] = ids
    assert not sets['train'] & sets['validation'], 'Train/validation impression leakage'
    assert result['splits']['train']['rows'] == 50000 and result['splits']['validation']['rows'] == 5000
    assert result['sampling_seed'] == 42 and result['dataset_manifest_hash'] == EXPECTED_DATASET
    result['train_validation_disjoint'] = True
    return result


def prediction_identity(path):
    hashes = {name: hashlib.sha256() for name in ['alignment', 'scores']}
    ids = set()
    import math
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row['impression_id'])
            assert key not in ids
            ids.add(key)
            assert len(row['candidate_ids']) == len(row['labels']) == len(row['scores'])
            assert all(math.isfinite(x) for x in row['scores'])
            values = {'alignment': [key, row['user_id'], row['candidate_ids'], row['labels']], 'scores': [key, row['scores']]}
            for name, value in values.items():
                hashes[name].update((json.dumps(value, separators=(',', ':')) + '\n').encode())
    assert len(ids) == 5000
    return {'impressions': len(ids), 'alignment_sha256': hashes['alignment'].hexdigest(), 'scores_sha256': hashes['scores'].hexdigest(), 'file_sha256': sha(path), 'finite_scores': True}
