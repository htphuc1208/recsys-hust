import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/content/recsys-hust')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', USE_TF='0', USE_FLAX='0', HF_HUB_OFFLINE='1', HF_HOME='/content/hf-cache', TOKENIZERS_PARALLELISM='false')
from scripts.neural_content.stage_2_1.common import EXPECTED_DATASET, EXPECTED_FEATURES, EXPECTED_PARAMETERS, RUNS, assert_config_diff, dataset_identity, prediction_identity, sha, write_json
import torch
import yaml
import psutil
from src.models.neural_content.cli import build_components
from src.models.neural_content.config import load_config
from src.models.neural_content.checkpoint import load_checkpoint
from src.models.neural_content.utils import configure_device_protocol

OUT = ROOT/'reports/neural_content/stage_2_1'
OLD = ROOT/'reports/neural_content/stage_2'
DRIVE = Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/stage_2_1')
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'configs').mkdir(exist_ok=True)
DRIVE.mkdir(parents=True, exist_ok=True)
assert json.loads((OLD/'background_status.json').read_text())['status']=='completed'
configure_device_protocol({'device': {'deterministic': True}})
assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
environment = {'gpu':torch.cuda.get_device_name(0),'cuda_available':True,'cuda_version':torch.version.cuda,'torch_version':torch.__version__,'vram_mib':torch.cuda.get_device_properties(0).total_memory/2**20,'available_ram_mib':psutil.virtual_memory().available/2**20,'disk_free_gib':shutil.disk_usage(ROOT).free/2**30,'packages':{name:importlib.metadata.version(name) for name in ['numpy','pandas','pyarrow','scikit-learn','transformers','sentence-transformers','lightgbm']},'cublas_workspace_config':os.environ['CUBLAS_WORKSPACE_CONFIG'],'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark}
write_json(OUT/'environment.json', environment)
core = {p.relative_to(ROOT).as_posix():sha(p) for directory in ['src/models/neural_content','src/features','src/evaluation'] for p in (ROOT/directory).rglob('*.py')}
expected = json.loads((OUT/'source_identity_expected.json').read_text())
assert all(core.get(name)==value for name,value in expected.items()), 'Source differs from reviewed local Stage 2 implementation'
write_json(OUT/'source_identity_verified.json', core)
write_json(OUT/'stage_2_inventory_before.json', {p.relative_to(ROOT).as_posix():sha(p) for directory in [OLD,ROOT/'artifacts/neural_content/stage_2'] for p in directory.rglob('*') if p.is_file()})

diffs={}; features={}; reused={}; reference=None
for name in ['S04','S06']:
    base=load_config(OLD/'configs'/f'{name}_actual.yaml')
    identity=dataset_identity(base)
    if reference is None:reference=identity
    assert identity==reference
    resolved,store,model,collator=build_components(base,'cpu')
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count==EXPECTED_PARAMETERS[name]
    assert store.manifest_hash==EXPECTED_FEATURES[name]
    assert list(model.news.groups)==(['title'] if name=='S04' else ['title','abstract'])
    assert model.user.mode=='mean_pooling' and model.user.transformer is None and model.user.queries.shape[0]==1
    assert model.user.recency=='none' and model.user.empty_history=='learned_content_prior'
    assert resolved['model']['ranking']=='cosine_similarity' and not resolved['model']['candidate_history_attention'] and not resolved['lexical']['enabled']
    features[name]={'feature_store_manifest_hash':store.manifest_hash,'trainable_parameters':count,'groups':list(model.news.groups),'semantic':{field:cache.manifest for field,cache in store.semantic.items()},'cache_complete_and_checksums_verified':True,'qwen_loaded_into_gpu':False}
    summary=json.loads((OLD/name/'training_summary.json').read_text())
    assert summary['seed']==0 and summary['dataset_manifest_hash']==EXPECTED_DATASET and summary['feature_store_manifest_hash']==EXPECTED_FEATURES[name] and summary['trainable_parameters']==count
    checkpoint_path=ROOT/base['paths']['output']/'best.pt'
    if not checkpoint_path.exists():checkpoint_path=DRIVE.parent/'stage_2/checkpoints'/name/'best.pt'
    checkpoint=load_checkpoint(checkpoint_path,'cpu')
    assert checkpoint['training_config']['seed']==0 and checkpoint['dataset_manifest_hash']==EXPECTED_DATASET and checkpoint['feature_store_manifest_hash']==EXPECTED_FEATURES[name]
    assert checkpoint['training_config']['model']==resolved['model']
    metrics=json.loads((OLD/name/'validation.json').read_text())
    assert abs(checkpoint['best_validation_metric']-metrics['project_metrics']['NDCG@10'])<1e-12
    destination=OUT/name/'seed_0';destination.mkdir(parents=True,exist_ok=True)
    for p in (OLD/name).iterdir():
        if p.is_file():
            target=destination/p.name
            if target.exists():assert sha(target)==sha(p)
            else:shutil.copyfile(p,target)
    reused[name]={'reused':True,'source':str(OLD/name),'predictions':prediction_identity(destination/'validation.predictions.jsonl'),'checkpoint_path':str(checkpoint_path),'checkpoint_sha256':sha(checkpoint_path),'best_epoch':checkpoint['epoch'],'global_step':checkpoint['global_step'],'dataset_manifest_hash':checkpoint['dataset_manifest_hash'],'feature_store_manifest_hash':checkpoint['feature_store_manifest_hash'],'trainable_parameters':count,'seed':0}
    write_json(destination/'checkpoint_metadata.json',reused[name])
    for seed in [1,2]:
        import copy
        config=copy.deepcopy(base)
        config['seed']=seed
        config['experiment_name']=f'{name}_pilot_1_seed_{seed}_stage_2_1'
        config['paths']['output']=f'artifacts/neural_content/stage_2_1/{name}/seed_{seed}'
        config['paths']['drive_output']=str(DRIVE/'checkpoints'/name/f'seed_{seed}')
        changes=assert_config_diff(base,config)
        path=OUT/'configs'/f'{name}_seed_{seed}.yaml'
        if path.exists():assert yaml.safe_load(path.read_text())==config
        else:path.write_text(yaml.safe_dump(config,sort_keys=False))
        diffs[f'{name}/seed_{seed}']={'changes':changes,'only_allowed_fields_changed':True,'stage_2_actual_config_sha256':sha(OLD/'configs'/f'{name}_actual.yaml')}
    del checkpoint,model,store,collator
assert reused['S04']['predictions']['alignment_sha256']==reused['S06']['predictions']['alignment_sha256']
for name in ['C00','C07','S04_raw']:
    destination=OUT/'baselines'/name;destination.mkdir(parents=True,exist_ok=True)
    for filename in ['validation.json','validation.predictions.jsonl']:
        source=OLD/name/filename;target=destination/filename
        if not target.exists():shutil.copyfile(source,target)
        assert sha(target)==sha(source)
    assert prediction_identity(destination/'validation.predictions.jsonl')['alignment_sha256']==reused['S04']['predictions']['alignment_sha256']
write_json(OUT/'dataset_identity_verification.json',{'stage_2_reference':reference,'sampling_seed':42,'seed_0_reuse':reused,'training_randomness':'Training seed controls initialization, shuffle, negative sampling and dropout; dataset subset stays fixed.'})
write_json(OUT/'feature_store_verification.json',features)
write_json(OUT/'config_diff.json',diffs)
write_json(OUT/'preflight_status.json',{'status':'verified','timestamp_unix':time.time(),'runs_authorized':RUNS,'stage_2_unchanged':True,'no_extraction':True,'no_qwen_gpu_load':True})
print('STAGE_2_1_PREFLIGHT_VERIFIED',flush=True)
