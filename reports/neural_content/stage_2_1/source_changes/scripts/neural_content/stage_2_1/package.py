import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import zipfile

ROOT=Path('/content/recsys-hust')
sys.path.insert(0,str(ROOT))
from scripts.neural_content.stage_2_1.common import sha,write_json
from src.models.neural_content.checkpoint import sync_artifacts

OUT=ROOT/'reports/neural_content/stage_2_1'
ARTIFACT=ROOT/'artifacts/neural_content/stage_2_1'
DRIVE=Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/stage_2_1')
state=json.loads((OUT/'background_status.json').read_text())
assert state['status']=='completed' and not state['failed'] and len(state['completed'])==4
final_state=dict(state,current_stage=None)
write_json(OUT/'background_status.json',dict(state,status='running',current_stage='packaging'))
write_json(DRIVE/'background_status.json',dict(state,status='running',current_stage='packaging'))
snapshot=Path(tempfile.mkdtemp(prefix='handover_snapshot_',dir=ARTIFACT))
for source in OUT.rglob('*'):
    if source.is_file() and not source.name.endswith('.tmp'):
        assert source.suffix.lower() not in ['.pt','.pkl','.safetensors','.npy'], 'Unexpected large artifact in reports'
        destination=snapshot/source.relative_to(OUT)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
write_json(snapshot/'background_status.json',final_state)
summary=json.loads((snapshot/'execution_summary.json').read_text())
summary['status']='completed';summary['final_execution_state']=final_state
write_json(snapshot/'execution_summary.json',summary)
verification=json.loads((snapshot/'verification.json').read_text())
assert verification['status']=='passed' and all(value['status']=='passed' for value in verification['checks'].values())
verification['final_execution_status']='completed'
write_json(snapshot/'verification.json',verification)
required=['configs','execution_logs','S04','S06','paired','figures','multi_seed_metrics.csv','multi_seed_summary.csv','paired_comparisons.csv','aggregate_paired_comparisons.csv','slice_metrics_by_seed.csv','slice_metrics_summary.csv','slice_paired_comparisons.csv','training_curves_all_seeds.csv','training_dynamics_summary.csv','config_diff.json','dataset_identity_verification.json','feature_store_verification.json','repository_status.json','execution_summary.json','verification.json','stage_2_1_summary.md','next_stage_recommendation.md','change_manifest.json']
assert all((snapshot/name).exists() for name in required)
assert len(list((snapshot/'figures').glob('*.png')))>=14
sync_artifacts(snapshot,DRIVE/'reports')
local=ROOT/'artifacts/neural_content/handover/ncb_v2_stage_2_1_results.zip'
temporary=local.with_suffix('.zip.tmp')
with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
    for path in sorted(snapshot.rglob('*')):
        if path.is_file():z.write(path,'reports/neural_content/stage_2_1/'+path.relative_to(snapshot).as_posix())
with zipfile.ZipFile(temporary) as z:
    assert z.testzip() is None
    files=len(z.namelist())
temporary.replace(local)
checksum=sha(local)
handover=DRIVE/'handover';handover.mkdir(exist_ok=True)
target=handover/local.name
if target.exists():assert sha(target)==checksum, 'Refuse to overwrite a different Stage 2.1 handover archive'
else:
    target_tmp=target.with_suffix('.zip.tmp')
    shutil.copyfile(local,target_tmp)
    assert sha(target_tmp)==checksum
    target_tmp.replace(target)
receipt={'filename':local.name,'bytes':local.stat().st_size,'sha256':checksum,'files':files,'crc_verified':True,'drive_copy_sha256_verified':sha(target)==checksum,'required_deliverables_verified':required,'figures':len(list((snapshot/'figures').glob('*.png'))),'final_status':'completed','created_unix':time.time(),'large_checkpoints':'Stored separately under stage_2_1/checkpoints; seed 0 stays under stage_2/checkpoints'}
write_json(local.with_suffix('.manifest.json'),receipt)
shutil.copyfile(local.with_suffix('.manifest.json'),target.with_suffix('.manifest.json'))
for name in ['background_status.json','verification.json','execution_summary.json']:
    shutil.copyfile(snapshot/name,OUT/name)
write_json(DRIVE/'background_status.json',final_state)
write_json(OUT/'archive_receipt.json',receipt)
print(json.dumps(receipt,indent=2),flush=True)
