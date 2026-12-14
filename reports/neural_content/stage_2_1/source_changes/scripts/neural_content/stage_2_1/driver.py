import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path('/content/recsys-hust')
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
from scripts.neural_content.stage_2_1.common import RUNS,write_json
OUT=ROOT/'reports/neural_content/stage_2_1'
DRIVE=Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/stage_2_1')
TOOLS=ROOT/'scripts/neural_content/stage_2_1'
assert json.loads((OUT/'preflight_status.json').read_text())['status']=='verified'
state={'status':'running','pid':os.getpid(),'started_unix':time.time(),'completed':[],'failed':[],'current_stage':None,'scope':'Stage 2.1 only; exactly four new seeds, no seed-0 retraining or extraction'}

def publish(drive=False):
    write_json(OUT/'background_status.json',state)
    if drive:write_json(DRIVE/'background_status.json',state)

try:
    for name,seed in RUNS:
        state.update(current_stage=f'{name}/seed_{seed}',model=name,seed=seed)
        publish(True)
        print('START '+state['current_stage'],flush=True)
        with (OUT/'execution_logs'/f'{name}_seed_{seed}.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(TOOLS/'run_seed.py'),name,str(seed)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                artifact=ROOT/'artifacts/neural_content/stage_2_1'/name/f'seed_{seed}'
                try:
                    path=artifact/'training_state.json'
                    if path.exists():state['training']=json.loads(path.read_text())
                    history=artifact/'validation_history.csv'
                    if history.exists():
                        rows=list(csv.DictReader(history.open()))
                        state['validation']=rows[-1] if rows else None
                    state['checkpoint']={'last_exists':(artifact/'last.pt').exists(),'best_exists':(artifact/'best.pt').exists(),'drive_manifest_exists':(DRIVE/'checkpoints'/name/f'seed_{seed}'/'persistence_manifest.json').exists()}
                    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=3).strip()
                    state['gpu_observation']={'utilization_percent':float(gpu.split(',')[0]),'driver_memory_used_mib':float(gpu.split(',')[1]),'total_memory_mib':float(gpu.split(',')[2])}
                    state['updated_unix']=time.time()
                    publish(int(time.time())%30<10)
                    with (OUT/'execution_logs/monitor_samples.jsonl').open('a') as stream:stream.write(json.dumps(state)+'\n')
                except (OSError,ValueError,subprocess.SubprocessError):
                    pass
                time.sleep(5)
        if child.returncode:raise RuntimeError(state['current_stage']+' exited '+str(child.returncode))
        state['completed'].append(state['current_stage'])
        print('COMPLETED '+state['current_stage'],flush=True)
        publish(True)
    state['current_stage']='waiting_for_analysis_tools'
    publish(True)
    deadline=time.time()+3600
    while not (OUT/'analysis_tools_ready.json').exists():
        if time.time()>deadline:raise TimeoutError('Analysis tools not deployed; all completed training is preserved')
        time.sleep(5)
    for script in ['analyze.py','figures.py','finalize.py']:
        state['current_stage']=script
        publish(True)
        subprocess.run([sys.executable,'-u',str(TOOLS/script)],cwd=ROOT,check=True)
    state.update(status='completed',current_stage=None,finished_unix=time.time())
    publish(True)
    # Package only after publishing the true terminal status.
    subprocess.run([sys.executable,'-u',str(TOOLS/'package.py')],cwd=ROOT,check=True)
except BaseException:
    state['status']='failed'
    state['failed'].append({'stage':state.get('current_stage'),'traceback':traceback.format_exc()})
    state['finished_unix']=time.time()
    publish(True)
    traceback.print_exc()
    raise
finally:
    print(json.dumps(state,indent=2),flush=True)
