import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

ROOT = Path('/content/recsys-hust')
OUT = ROOT / 'reports/neural_content/stage_2'
DRIVE = Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/stage_2')
TOOLS = OUT / 'configs/execution_tools'
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', USE_TF='0', USE_FLAX='0', HF_HOME='/content/hf-cache', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
state = {'status': 'running', 'pid': os.getpid(), 'started_unix': time.time(), 'completed': [], 'failed': [], 'current_stage': None, 'scope': 'Stage 2 only; no Pilot 2 or full training'}

def publish():
    data = json.dumps(state, indent=2) + '\n'
    (OUT / 'background_status.json').write_text(data)
    (DRIVE / 'background_status.json').write_text(data)

try:
    state['current_stage'] = 'recover_benchmark_configs'
    publish()
    subprocess.run([sys.executable, '-u', str(TOOLS / 'recover_benchmark_configs.py')], cwd=ROOT, check=True)
    # Run one experiment at a time; the trained pilots have independent seed-0 initialization.
    for name in ['D_raw', 'S04_run', 'S06_run', 'C01_run', 'C06_run', 'C07_run', 'G_analysis']:
        state['current_stage'] = name
        publish()
        print(f'\nSTART {name}', flush=True)
        code = subprocess.call([sys.executable, '-u', str(TOOLS / (name + '.py'))], cwd=ROOT)
        if code:
            state['failed'].append({'stage': name, 'exit_code': code})
            print(f'FAILED {name}, exit={code}', flush=True)
            publish()
            if name in ['D_raw', 'S04_run', 'S06_run']:
                # Keep the device free after a GPU-stage failure; retain all resumable checkpoints.
                break
        else:
            state['completed'].append(name)
            publish()
    state['current_stage'] = 'report_and_package'
    publish()
    code = subprocess.call([sys.executable, '-u', str(TOOLS / 'H_finalize.py')], cwd=ROOT)
    if code:
        state['failed'].append({'stage': 'report_and_package', 'exit_code': code})
    state['status'] = 'completed' if not state['failed'] and len(state['completed']) == 7 else 'incomplete'
except BaseException:
    state['status'] = 'failed'
    state['traceback'] = traceback.format_exc()
    traceback.print_exc()
finally:
    state['finished_unix'] = time.time()
    state['current_stage'] = None
    publish()
    print(json.dumps(state, indent=2), flush=True)
    shutil.copyfile(OUT / 'execution_log.txt', DRIVE / 'execution_log.txt')
