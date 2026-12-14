import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

PROJECT = Path('/content/recsys-hust')
REPORTS = PROJECT / 'reports/neural_content/stage_2'
DRIVE = Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/stage_2')
REPORTS.mkdir(parents=True, exist_ok=True)
DRIVE.mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT)
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HOME'] = '/content/hf-cache'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'


def run_stage(name, commands):
    state_path = REPORTS / (name + '_execution.json')
    if state_path.exists() and json.loads(state_path.read_text()).get('status') == 'completed':
        print(f'{name}: already completed; preserving previous results', flush=True)
        return
    state = {'stage': name, 'status': 'running', 'commands': [], 'started_unix': time.time(), 'runtime_environment': {k: os.environ[k] for k in ('HF_HOME', 'TOKENIZERS_PARALLELISM', 'USE_TF', 'USE_FLAX')}}
    log_path = REPORTS / (name + '_execution.log')

    def publish():
        tmp = state_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        tmp.replace(state_path)

    publish()
    try:
        with log_path.open('a') as log:
            for argv in commands:
                print('Running: ' + ' '.join(argv), flush=True)
                log.write('\nCOMMAND ' + json.dumps(argv) + '\n')
                log.flush()
                started = time.perf_counter()
                done = threading.Event()

                def heartbeat():
                    while not done.wait(15):
                        print(f'{name}: running ({time.perf_counter() - started:.0f}s)', flush=True)

                thread = threading.Thread(target=heartbeat, daemon=True)
                thread.start()
                try:
                    child = subprocess.Popen(argv, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    for line in child.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end='', flush=True)
                    code = child.wait()
                finally:
                    done.set()
                    thread.join()
                state['commands'].append({'argv': argv, 'exit_code': code, 'elapsed_seconds': time.perf_counter() - started})
                publish()
                if code:
                    raise RuntimeError(f'{name}: command exited {code}')
        state['status'] = 'completed'
    except BaseException:
        state['status'] = 'failed'
        state['traceback'] = traceback.format_exc()
        raise
    finally:
        state['finished_unix'] = time.time()
        publish()
        for path in (state_path, log_path):
            if path.is_file():
                shutil.copyfile(path, DRIVE / path.name)
        print(f'{name}: {state["status"]}', flush=True)

import hashlib
import numpy as np
import yaml
from src.models.neural_content.config import load_config
from src.models.neural_content.utils import file_hash

name = 'S06'
selected = json.loads((REPORTS / 'selected_training_config.json').read_text())
config = load_config(f'configs/experiment/neural_content/pilots/pilot_1/{name}.yaml')
config['device'].update(precision='fp16', deterministic=True)
config['training'].update(epochs=5, batch_size=selected['batch_size'], gradient_accumulation_steps=selected['gradient_accumulation_steps'], max_batch_tokens=selected['max_batch_tokens'], negative_samples=20, learning_rate=3e-4, early_stopping_patience=2)
config['model'].update(max_history_length=50, candidate_chunk_size=32)
config['evaluation'].update(batch_size=64, training_validation_budget=None)
config['checkpoint'].update(save_every_optimizer_steps=250, keep_last_step_checkpoints=3, sync_to_drive=True)
config['logging'].update(every_optimizer_steps=100, validation_every_impressions=1000)
config.setdefault('benchmark', {})['synchronize_cuda'] = True
config['paths'].update(output=f'artifacts/neural_content/stage_2/{name}_pilot_1', drive_output=str(DRIVE / 'checkpoints' / name))
config['feature_store'].pop('required_items', None)
assert config['model']['groups'] == (['title'] if name == 'S04' else ['title','abstract'])
assert config['model']['user_encoder'] == 'mean_pooling'
assert config['model']['transformer_layers'] == 0 and config['model']['ranking'] == 'cosine_similarity'
assert not config['model']['candidate_history_attention'] and not config['lexical']['enabled']
assert config['experiment_budget']['mode'] == 'pilot_1'
assert config['experiment_budget']['max_optimizer_steps'] is None
config_path = REPORTS / 'configs' / (name + '_actual.yaml')
if config_path.is_file():
    assert yaml.safe_load(config_path.read_text()) == config, 'Preserve prior experiment config'
else:
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
out = REPORTS / name
out.mkdir(exist_ok=True)
artifact = PROJECT / config['paths']['output']
cache = PROJECT / config['paths']['semantic']
before = {field: file_hash(cache / field / 'manifest.json') for field in ('title','abstract')}
resume_args = ['--resume'] if (artifact / 'last.pt').is_file() else []
run_stage(name + '_pilot_training', [[
    'python','-u','-m','src.models.neural_content.cli','train','--config',str(config_path),'--device','cuda','--seed','0',*resume_args,
]])
assert (artifact / 'best.pt').is_file()
run_stage(name + '_best_validation', [[
    'python','-u','-m','src.models.neural_content.cli','evaluate','--config',str(config_path),'--checkpoint',str(artifact/'best.pt'),'--split','validation','--device','cuda','--seed','0','--output',str(out/'validation.json'),
]])
assert before == {field: file_hash(cache / field / 'manifest.json') for field in before}
for filename in ['training_history.csv','validation_history.csv','training_summary.json','benchmark_timings.json','step_progress.csv']:
    shutil.copyfile(artifact/filename, out/filename)
for path in artifact.glob('epoch_*_validation.json'):
    shutil.copyfile(path, out/path.name)
from src.models.neural_content.checkpoint import load_checkpoint
checkpoint = load_checkpoint(artifact/'best.pt','cpu')
metrics = json.loads((out/'validation.json').read_text())
assert metrics['counts']['all_labeled'] == 5000
assert all(np.isfinite(v.numpy()).all() for v in checkpoint['model_state_dict'].values())
status = {'status':'completed','best_epoch':checkpoint['epoch'],'best_global_step':checkpoint['global_step'],'checkpoint_best_validation_ndcg10':checkpoint['best_validation_metric'],'final_export_ndcg10':metrics['project_metrics']['NDCG@10'],'training_seed':0,'sampling_seed':42,'validation_impressions':5000,'history_length':50,'groups':config['model']['groups'],'user_encoder':config['model']['user_encoder'],'transformer_layers':0,'candidate_history_attention':False,'empty_history_policy':config['model']['empty_history'],'initialization':'fresh seed 0, no real-smoke or other pilot weights','resumed_existing_stage2_checkpoint':bool(resume_args),'semantic_manifests_unchanged':True,'effective_batch_nominal':selected['nominal_effective_batch_size']}
(out/'experiment_status.json').write_text(json.dumps(status,indent=2)+'\n')
from src.models.neural_content.checkpoint import sync_artifacts
sync_artifacts(out,DRIVE/'models'/name)
print(json.dumps(status,indent=2),flush=True)
