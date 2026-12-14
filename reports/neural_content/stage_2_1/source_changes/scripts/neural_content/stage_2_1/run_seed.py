import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/content/recsys-hust')
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
from scripts.neural_content.stage_2_1.common import EXPECTED_DATASET,EXPECTED_FEATURES,EXPECTED_PARAMETERS,RUNS,dataset_identity,prediction_identity,sha,write_json
from src.models.neural_content.config import load_config
from src.models.neural_content.checkpoint import load_checkpoint,sync_artifacts
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('model',choices=['S04','S06'])
parser.add_argument('seed',type=int,choices=[1,2])
args=parser.parse_args()
assert (args.model,args.seed) in RUNS
OUT=ROOT/'reports/neural_content/stage_2_1'
DRIVE=Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/stage_2_1')
path=OUT/'configs'/f'{args.model}_seed_{args.seed}.yaml'
config=load_config(path)
assert config['seed']==args.seed
artifact=ROOT/config['paths']['output']
destination=OUT/args.model/f'seed_{args.seed}'
destination.mkdir(parents=True,exist_ok=True)
identity=dataset_identity(config)
reference=json.loads((OUT/'dataset_identity_verification.json').read_text())['stage_2_reference']
assert identity==reference
write_json(destination/'dataset_identity.json',identity)
status_path=destination/'run_status.json'
if status_path.exists() and json.loads(status_path.read_text())['status']=='completed':
    print('Already completed, preserving '+str(destination),flush=True)
    raise SystemExit(0)
resume=(artifact/'last.pt').exists()
state={'status':'running','model':args.model,'seed':args.seed,'reused':False,'resumed':resume,'fresh_initialization':not resume,'started_unix':time.time(),'commands':[],'dataset_manifest_hash':identity['dataset_manifest_hash']}
write_json(status_path,state)
try:
    for command in ['train','evaluate']:
        if command=='evaluate' and (destination/'validation.json').exists():
            assert (destination/'validation.predictions.jsonl').exists()
            continue
        argv=[sys.executable,'-u','-m','src.models.neural_content.cli',command,'--config',str(path),'--device','cuda','--seed',str(args.seed)]
        if command=='train':
            if resume:argv.append('--resume')
            else:assert not any(artifact.glob('*.pt')), 'Fresh run contains checkpoints'
        else:argv+=['--checkpoint',str(artifact/'best.pt'),'--split','validation','--output',str(destination/'validation.json')]
        print('COMMAND '+json.dumps(argv),flush=True)
        start=time.perf_counter()
        code=subprocess.call(argv,cwd=ROOT)
        state['commands'].append({'argv':argv,'exit_code':code,'seconds':time.perf_counter()-start})
        write_json(status_path,state)
        if code:raise RuntimeError('CLI '+command+' failed: '+str(code))
    summary=json.loads((artifact/'training_summary.json').read_text())
    assert summary['seed']==args.seed and summary['dataset_manifest_hash']==EXPECTED_DATASET and summary['feature_store_manifest_hash']==EXPECTED_FEATURES[args.model] and summary['trainable_parameters']==EXPECTED_PARAMETERS[args.model]
    best=load_checkpoint(artifact/'best.pt','cpu')
    assert best['training_config']['seed']==args.seed and best['dataset_manifest_hash']==EXPECTED_DATASET and best['feature_store_manifest_hash']==EXPECTED_FEATURES[args.model]
    assert all(np.isfinite(value.numpy()).all() for value in best['model_state_dict'].values())
    result=json.loads((destination/'validation.json').read_text())
    assert result['counts']['all_labeled']==5000
    assert abs(result['project_metrics']['NDCG@10']-best['best_validation_metric'])<1e-12
    predictions=prediction_identity(destination/'validation.predictions.jsonl')
    assert predictions['alignment_sha256']==json.loads((OUT/'dataset_identity_verification.json').read_text())['seed_0_reuse']['S04']['predictions']['alignment_sha256']
    for filename in ['training_summary.json','training_history.csv','validation_history.csv','benchmark_timings.json','step_progress.csv','training_state.json']:
        shutil.copyfile(artifact/filename,destination/filename)
    for source in artifact.glob('epoch_*_validation.json'):shutil.copyfile(source,destination/source.name)
    metadata={'seed':args.seed,'model':args.model,'best_epoch':best['epoch'],'best_global_step':best['global_step'],'best_validation_metric':best['best_validation_metric'],'dataset_manifest_hash':best['dataset_manifest_hash'],'feature_store_manifest_hash':best['feature_store_manifest_hash'],'parameter_count':EXPECTED_PARAMETERS[args.model],'best_checkpoint_used':True,'best_checkpoint_sha256':sha(artifact/'best.pt'),'last_checkpoint_sha256':sha(artifact/'last.pt'),'drive_checkpoint_path':config['paths']['drive_output'],'checkpoint_files':{p.name:sha(p) for p in artifact.glob('*.pt')},'retained_step_checkpoints':len(list(artifact.glob('step_*.pt'))),'predictions':predictions}
    assert metadata['retained_step_checkpoints']<=3
    write_json(destination/'checkpoint_metadata.json',metadata)
    state.update(status='completed',best_epoch=best['epoch'],ndcg10=result['project_metrics']['NDCG@10'],predictions=predictions)
except BaseException as error:
    state.update(status='failed',error_type=type(error).__name__,error=str(error))
    raise
finally:
    state['finished_unix']=time.time()
    write_json(status_path,state)
    sync_artifacts(destination,DRIVE/'reports'/args.model/f'seed_{args.seed}')
    print(json.dumps(state),flush=True)
