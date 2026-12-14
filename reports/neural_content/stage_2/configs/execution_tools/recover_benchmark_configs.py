"""Recover resolved configurations from the unchanged benchmark worker after VM loss.

No benchmark measurements or model updates are produced by this script.
"""
from pathlib import Path
import json
import os
import sys
os.environ.update(USE_TF='0',USE_FLAX='0')
ROOT=Path('/content/recsys-hust')
OUT=ROOT/'reports/neural_content/stage_2'
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
import yaml
from src.models.neural_content.config import load_config
from src.models.neural_content.cli import build_components

for row in json.loads((OUT/'throughput_benchmark.json').read_text())['measurements']:
    architecture=row['architecture']
    config=load_config('configs/experiment/neural_content/pilots/pilot_1/S04.yaml' if architecture=='S04' else 'configs/experiment/neural_content/base.yaml')
    config['device'].update(precision='fp16',deterministic=True)
    config['experiment_budget'].update(mode='benchmark',max_train_impressions=10000,max_validation_impressions=2000)
    config['model'].update(max_history_length=50,candidate_chunk_size=32)
    if architecture=='full_ncb':config['model']['candidate_history_attention']=True
    config['training'].update(batch_size=row['configured_batch_size'],gradient_accumulation_steps=row['gradient_accumulation'],max_batch_tokens=row['max_batch_tokens'],negative_samples=20)
    resolved,store,model,collator=build_components(config,'cpu')
    path=(ROOT/row['actual_config']).resolve()
    assert OUT in path.parents
    path.write_text(yaml.safe_dump(resolved,sort_keys=False))
    del store,model,collator
(OUT/'configs/benchmark_config_recovery.json').write_text(json.dumps({'status':'reconstructed_from_unchanged_worker_and_saved_measurement_settings','reason':'The original runtime ended after persisting measurements but before persisting resolved YAML files.','benchmark_rerun':False,'cuda_initialized':False,'optimizer_updates':0,'recovered_config_count':len(json.loads((OUT/'throughput_benchmark.json').read_text())['measurements'])},indent=2)+'\n')
print('Recovered benchmark configurations; no experiments rerun',flush=True)
