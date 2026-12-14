import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path('/content/recsys-hust')
DRIVE = Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2')
BASE = '2e761e6708c42ea8c381a848515ec2dc723ef856'
assert (DRIVE/'stage_2/semantic_cache_verification.json').exists(), 'Completed Stage 2 cache verification missing'
os.environ.update(USE_TF='0', USE_FLAX='0', CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()

def unpack(archive, target):
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for entry in z.infolist():
            assert target.resolve() in (target/entry.filename).resolve().parents
        z.extractall(target)

if not ROOT.exists():
    subprocess.run(['git','clone','--branch','hieu/content-base','https://github.com/htphuc1208/recsys-hust.git',str(ROOT)], check=True)
assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='hieu/content-base'
if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=BASE:
    # This is a fresh replacement runtime, before any training or source overlay.
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()
    subprocess.run(['git','reset','--keep',BASE],cwd=ROOT,check=True)
source = DRIVE/'handover/ncb_v2_pre_gpu_source.zip'
identity = json.loads(source.with_suffix('.manifest.json').read_text())
assert sha(source)==identity['sha256']
unpack(source, ROOT)

# V2 manifest uses the already-applied V1 hashes as its input identities.
for archive_path in [Path('/content/ncb_v2_stage2_source_changes.zip'),Path('/content/ncb_v2_stage2_source_changes_v2.zip')]:
    with zipfile.ZipFile(archive_path) as z:
        changes=json.loads(z.read('stage_2_change_manifest.json'))['files']
        for name, entry in changes.items():
            target=(ROOT/name).resolve()
            assert ROOT in target.parents
            assert (sha(target) if target.exists() else None) in [entry['before'],entry['after']], name
            data=z.read(name)
            assert hashlib.sha256(data).hexdigest()==entry['after']
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
print('Source base and reviewed changes verified',flush=True)

OUT=ROOT/'reports/neural_content/stage_2'
OUT.mkdir(parents=True,exist_ok=True)
for path in (DRIVE/'stage_2').iterdir():
    if path.is_file() and path.suffix in ['.json','.log','.csv']:
        shutil.copyfile(path,OUT/path.name)
(OUT/'configs').mkdir(exist_ok=True)
recovered={}
persistence=json.loads((DRIVE/'first_t4_run/reports/drive_persistence_verification.json').read_text())
for name,target in [('prepared_splits_and_budgets',ROOT/'data/splits/neural_content'),('metadata',ROOT/'data/processed/mind_large/features/neural_content/metadata'),('mappings',ROOT/'data/processed/mind_large/mappings'),('pinned_hf_snapshot',Path('/content/hf-cache/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'))]:
    source=Path(persistence[name]['path'])
    inventory=json.loads((source/'persistence_manifest.json').read_text())['files']
    for entry in inventory:
        destination=(target/entry['path']).resolve()
        assert target.resolve() in destination.parents
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():shutil.copyfile(source/entry['path'],destination)
        assert destination.stat().st_size==entry['file_size'] and sha(destination)==entry['sha256']
    recovered[name]=len(inventory)
    print('Restored and verified',name,len(inventory),'files',flush=True)

verification=json.loads((OUT/'semantic_cache_verification.json').read_text())
semantic=ROOT/'data/processed/mind_large/features/neural_content/semantic/qwen3_0_6b'
for field in ['title','abstract']:
    assert verification[field]['completed_items']==130379
    source=DRIVE/'stage_2/semantic/qwen3_0_6b_full'/field
    target=semantic/field
    target.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/'manifest.json').read_text())
    assert manifest==verification[field]['manifest']
    for filename,expected in manifest['checksums'].items():
        destination=target/filename
        if not destination.exists():shutil.copyfile(source/filename,destination)
        assert sha(destination)==expected
    shutil.copyfile(source/'manifest.json',target/'manifest.json')
    print('Full semantic cache restored and verified:',field,flush=True)

raw=DRIVE/'handover/ncb_v2_required_raw_data.zip'
assert sha(raw)=='b664bddc226d30f2ac05c68e8b7d94a5f7b1977096476f2a8b5c647dc191fd40'
unpack(raw,ROOT)
print('Required raw news/entity metadata restored',flush=True)

# Pin only user-space packages; retain the runtime's CUDA PyTorch installation.
subprocess.run([sys.executable,'-m','pip','install','transformers==4.57.6','sentence-transformers==5.7.0','accelerate>=1,<2','lightgbm==4.6.0','pytest>=7.4','psutil>=5.9'],cwd=ROOT,check=True)
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
from src.models.neural_content.config import load_config
import yaml
config=load_config('configs/experiment/neural_content/semantic/S06.yaml')
config['device'].update(type='cuda',precision='fp16',deterministic=True)
config['feature_store'].pop('required_items',None)
config['semantic_encoder'].update(batch_size=32,max_length=128,normalize_embeddings=True,frozen=True,sync_to_drive=str(DRIVE/'stage_2/semantic/qwen3_0_6b_full'),sync_every_batches=500,execution_report=str(OUT/'semantic_extraction_summary.json'))
config_path=OUT/'configs/full_extraction_actual.yaml'
config_path.write_text(yaml.safe_dump(config,sort_keys=False))
subprocess.run([sys.executable,'-m','src.models.neural_content.cli','verify','--config',str(config_path),'--device','cpu'],check=True)
subprocess.run([sys.executable,'-m','pytest','tests/unit/neural_content','tests/integration/test_neural_content_pipeline.py','tests/integration/test_neural_content_pre_gpu.py','-q','-p','no:cacheprovider','--basetemp','/content/stage2_reconnected_pytest','--junitxml',str(OUT/'stage_2_reconnected_cpu_tests.xml')],check=True)
result={'status':'verified','runtime_reused':False,'source_base_commit':BASE,'prepared_artifacts':recovered,'full_semantic_checksums_verified':True,'semantic_extraction_rerun':False,'new_training_started':False,'timestamp_unix':time.time()}
(OUT/'reconnected_recovery_verification.json').write_text(json.dumps(result,indent=2)+'\n')
shutil.copyfile(OUT/'reconnected_recovery_verification.json',DRIVE/'stage_2/reconnected_recovery_verification.json')
print('RECONNECTED_RUNTIME_READY',flush=True)
