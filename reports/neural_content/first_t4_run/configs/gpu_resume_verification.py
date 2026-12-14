import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0, '/content/recsys-hust')
import numpy as np
import torch
import yaml
from src.features.neural_content_budgets import resolve_budget
from src.models.neural_content.cli import build_components
from src.models.neural_content.config import load_config
from src.models.neural_content.checkpoint import load_checkpoint
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.model import NeuralContentModel
from src.models.neural_content.trainer import Trainer
from src.models.neural_content.utils import digest, seed_everything

root = Path('/content/recsys-hust')
report = root / 'reports/neural_content/first_t4_run'
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
seed_everything(0)
torch.cuda.manual_seed_all(0)
config = load_config(report / 'configs/real_smoke_actual.yaml')
config['paths']['drive_output'] = None
config, store, template, collator = build_components(config, 'cuda')
initial = {k: v.detach().cpu().clone() for k, v in template.state_dict().items()}
del template
config_path = report / 'configs/gpu_resume_actual.yaml'
config_path.write_text(yaml.safe_dump(config, sort_keys=False))
manifests = {s: resolve_budget(config, s) for s in ['train', 'validation']}
train = ImpressionDataset(manifests['train']['path'], training=True, negative_samples=20, max_history_length=50, seed=0)
base = root / 'artifacts/neural_content/gpu_resume_verification'

def create(name):
    model = NeuralContentModel(**config['model'])
    model.load_state_dict(initial)
    return Trainer(model, config, base / name, 'cuda', 0, digest(manifests), store.manifest_hash)

continuous = create('continuous')
continuous.fit(train, None, collator)
a = load_checkpoint(base / 'continuous/last.pt', 'cpu')
del continuous
torch.cuda.empty_cache()
interrupted = create('resumed')
interrupted.fit(train, None, collator, stop_after_optimizer_steps=2)
boundary = load_checkpoint(base / 'resumed/last.pt', 'cpu')
assert boundary['global_step'] == 2 and boundary['sampler_state'] is not None
del interrupted
torch.cuda.empty_cache()
resumed = create('resumed')
resumed.fit(train, None, collator, resume=base / 'resumed/last.pt')
b = load_checkpoint(base / 'resumed/last.pt', 'cpu')
assert a['global_step'] == b['global_step'] == 5

def compare(left, right):
    differences = []
    maximum = 0.0

    def visit(x, y, path):
        nonlocal maximum
        if isinstance(x, torch.Tensor):
            equal = isinstance(y, torch.Tensor) and x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)
            if not equal:
                diff = float((x.double() - y.double()).abs().max()) if isinstance(y, torch.Tensor) and x.shape == y.shape and x.numel() else None
                if diff is not None:
                    maximum = max(maximum, diff)
                differences.append({'path': path, 'max_abs_difference': diff})
        elif isinstance(x, np.ndarray):
            if not isinstance(y, np.ndarray) or not np.array_equal(x, y):
                differences.append({'path': path})
        elif isinstance(x, dict):
            if not isinstance(y, dict) or x.keys() != y.keys():
                differences.append({'path': path, 'reason': 'different dictionary keys'})
            else:
                for key in x:
                    visit(x[key], y[key], path + '/' + str(key))
        elif isinstance(x, (tuple, list)):
            if not isinstance(y, (tuple, list)) or len(x) != len(y):
                differences.append({'path': path, 'reason': 'different sequence lengths'})
            else:
                for index, (xx, yy) in enumerate(zip(x, y)):
                    visit(xx, yy, path + '/' + str(index))
        elif x != y:
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                maximum = max(maximum, abs(float(x) - float(y)))
            differences.append({'path': path})

    visit(left, right, '')
    return {'bitwise_equal': not differences, 'max_abs_difference': maximum, 'different_entries': len(differences), 'examples': differences[:10]}

keys = ['global_step', 'processed_impressions', 'sampler_state', 'model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'scaler_state_dict', 'random_states', 'optimizer_attempts', 'skipped_amp_updates']
comparisons = {key: compare(a[key], b[key]) for key in keys}
running = lambda state: {k: v for k, v in state['running_statistics'].items() if k != 'session_start_samples'}
comparisons['loss_statistics'] = compare(running(a), running(b))
result = {
    'device': 'cuda', 'gpu_name': torch.cuda.get_device_name(0), 'precision': 'fp16',
    'seed': 0, 'continuous_steps': a['global_step'], 'interrupted_at_step': boundary['global_step'],
    'resumed_steps': b['global_step'], 'processed_impressions': b['processed_impressions'],
    'comparisons': comparisons, 'bitwise_equal': all(v['bitwise_equal'] for v in comparisons.values()),
    'maximum_parameter_absolute_difference': comparisons['model_state_dict']['max_abs_difference'],
    'resume_protocol': a['resume_protocol'], 'CUBLAS_WORKSPACE_CONFIG': os.environ['CUBLAS_WORKSPACE_CONFIG'],
    'excluded_runtime_fields': ['wall-clock timings', 'progress throughput/timestamps', 'running_statistics.session_start_samples'],
    'scope': 'real-smoke dataset; separate continuous/interrupted/resumed Trainer instances; deterministic CUDA protocol',
    'default_nondeterministic_cuda_protocol_verified': False,
}
(report / 'gpu_resume_verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
