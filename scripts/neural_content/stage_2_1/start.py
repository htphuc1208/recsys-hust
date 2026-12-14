"""Called once through Colab CLI; all training then runs in a detached process."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import hashlib

ROOT=Path('/content/recsys-hust')
OUT=ROOT/'reports/neural_content/stage_2_1'
with zipfile.ZipFile('/content/ncb_v2_stage_2_1_source.zip') as z:
    manifest=json.loads(z.read('stage_2_1_deployment.json'))
    for name,checksum in manifest.items():
        target=(ROOT/name).resolve()
        assert ROOT in target.parents
        data=z.read(name)
        assert hashlib.sha256(data).hexdigest()==checksum
        if target.exists():assert target.read_bytes()==data, 'Refuse to overwrite existing Stage 2.1 work: '+name
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
state=OUT/'background_status.json'
if state.exists():
    value=json.loads(state.read_text())
    if value['status']=='running' and Path('/proc/'+str(value['pid'])).exists():
        print('Already running '+state.read_text(),flush=True)
        raise SystemExit(0)
subprocess.run([sys.executable,'-m','pytest','tests/unit/neural_content','tests/integration/test_neural_content_pipeline.py','tests/integration/test_neural_content_pre_gpu.py','-q','-p','no:cacheprovider','--basetemp','/content/stage_2_1_pytest','--junitxml',str(OUT/'stage_2_1_colab_tests.xml')],cwd=ROOT,check=True)
subprocess.run([sys.executable,'-u',str(ROOT/'scripts/neural_content/stage_2_1/prepare.py')],cwd=ROOT,check=True)
(OUT/'execution_logs').mkdir(exist_ok=True)
env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',PYTHONUNBUFFERED='1')
with (OUT/'execution_log.txt').open('a') as log:
    child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/neural_content/stage_2_1/driver.py')],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(3)
assert child.poll() is None
print('STAGE_2_1_BACKGROUND_STARTED pid='+str(child.pid),flush=True)
print(state.read_text(),flush=True)
