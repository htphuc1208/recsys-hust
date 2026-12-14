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

import yaml
from src.models.neural_content.config import load_config
from src.models.neural_content.checkpoint import sync_artifacts

name = 'C01'
config = load_config(f'configs/experiment/neural_content/pilots/pilot_1/{name}.yaml')
config['paths']['lexical'] = 'data/processed/mind_large/features/neural_content/stage2_unigram.pkl' if name=='C01' else 'data/processed/mind_large/features/neural_content/stage2_bigram.pkl'
config['device'].update(type='cpu',deterministic=True)
config['classical']['feature_output'] = f'artifacts/neural_content/stage_2/{name}/candidate_features'
path = REPORTS/'configs'/(name+'_actual.yaml')
path.write_text(yaml.safe_dump(config,sort_keys=False))
out = REPORTS/name
out.mkdir(exist_ok=True)
run_stage(name+'_pilot_1',[
    ['python','-u','-m','src.models.neural_content.cli','prepare-lexical','--config',str(path),'--device','cpu','--resume'],
    ['python','-u','-m','src.models.neural_content.cli','classical','--config',str(path),'--variant',name,'--device','cpu','--seed','0','--output',str(out/'validation.json')],
])
result=json.loads((out/'validation.json').read_text())
assert result['counts']['all_labeled']==5000 and result['training_budget']=='pilot_1'
if name=='C07':
    ranker_file=out/'validation.pkl'
    target=PROJECT/'artifacts/neural_content/stage_2/C07/checkpoint/model.pkl'
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.move(ranker_file,target)
    sync_artifacts(target.parent,DRIVE/'classical_artifacts/C07')
sync_artifacts(out,DRIVE/'models'/name)
print(json.dumps({'model':name,'metrics':result['project_metrics'],'official':result['official_mind'],'scope':result['scope'],'fit_identity':result['fit_identity']},indent=2),flush=True)
