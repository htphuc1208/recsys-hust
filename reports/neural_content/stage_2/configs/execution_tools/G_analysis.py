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

import csv
import numpy as np
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.utils import file_hash
from src.evaluation.ranking_metrics import ndcg_at_k
from src.evaluation.bootstrap import BootstrapSettings, bootstrap_confidence_intervals
from src.evaluation.item_slices import build_item_popularity_groups, split_relevant_items_by_popularity, split_relevant_items_by_catalog_status

baseline_source = DRIVE.parent / 'first_t4_run/reports'
out = REPORTS / 'C00'
out.mkdir(exist_ok=True)
for source, dest in [('C00_pilot_1_validation.json','validation.json'),('C00_pilot_1_validation.predictions.jsonl','validation.predictions.jsonl')]:
    shutil.copyfile(baseline_source/source, out/dest)
models = ['C00','C01','C06','C07','S04_raw','S04','S06']
paths = {name:REPORTS/name/'validation.predictions.jsonl' for name in models}
paths['S04_raw_no_truncation'] = REPORTS/'S04_raw/no_truncation_validation.predictions.jsonl'
def load(path):
    rows={}
    with path.open() as f:
        for line in f:
            row=json.loads(line)
            row.pop('matching_features',None)
            key=str(row['impression_id'])
            assert key not in rows
            rows[key]=row
    return rows
predictions = {name:load(path) for name,path in paths.items() if path.is_file()}
assert len(predictions['C00'])==5000
assert sum(len(set(r['scores']))==1 for r in predictions['C00'].values())==204
data = {str(row['impression_id']):row for row in ImpressionDataset('data/splits/neural_content/budgets/seed_42/pilot_1/validation')}
assert data.keys()==predictions['C00'].keys()
groups = build_item_popularity_groups(np.load('data/splits/neural_content/train_click_counts.npy'))
keys = list(predictions['C00'])
users = {}; user_codes=[]
slice_indices={}
slice_truths={}
for i,key in enumerate(keys):
    row=data[key]
    base=predictions['C00'][key]
    assert base['candidate_ids']==row['candidate_ids'] and base['labels']==row['labels']
    user_codes.append(users.setdefault(base['user_id'],len(users)))
    length=row['history_length']
    history='empty_history' if length==0 else 'short_history' if length<=5 else 'medium_history' if length<=50 else 'long_history'
    cold='cold_user' if length<=5 or int(row.get('user_idx',-1))==-1 else 'warm_user'
    for name in ['overall',history,cold]:
        slice_indices.setdefault(name,[]).append(i)
    truth={item for item,label in zip(base['candidate_ids'],base['labels']) if label==1}
    seen=row.get('candidate_seen_in_train_mask',[True]*len(base['candidate_ids']))
    item_truth=split_relevant_items_by_catalog_status(base['candidate_ids'],base['labels'],seen)
    mapped={item for item in truth if 0<=item<len(groups.group_codes)}
    item_truth.update(split_relevant_items_by_popularity(mapped,groups.group_codes))
    for name,selected in item_truth.items():
        if selected:
            slice_indices.setdefault(name,[]).append(i)
            slice_truths[(name,i)]=selected
user_codes=np.array(user_codes,dtype=np.int64)
index_sets={name:set(indices) for name,indices in slice_indices.items()}
scores={}; constants={}
for model,rows in predictions.items():
    assert rows.keys()==predictions['C00'].keys()
    scores[model]={name:[] for name in slice_indices}
    const=0
    for i,key in enumerate(keys):
        a,b=predictions['C00'][key],rows[key]
        assert all(a[field]==b[field] for field in ['candidate_ids','labels','user_id'])
        values=np.asarray(b['scores'])
        assert np.isfinite(values).all()
        const+=bool(np.all(values==values[0]))
        ranked=np.asarray(b['candidate_ids'])[np.argsort(-values,kind='stable')].tolist()
        truth={x for x,y in zip(b['candidate_ids'],b['labels']) if y==1}
        for name,indices in slice_indices.items():
            if i in index_sets[name]:
                scores[model][name].append(ndcg_at_k(ranked,slice_truths.get((name,i),truth),10))
    constants[model]={'constant_score_impressions':const,'impressions':5000,'ratio':const/5000}
    scores[model]={name:np.asarray(value) for name,value in scores[model].items()}

pairs=[('C00','C01'),('C00','C06'),('C00','C07'),('C00','S04_raw'),('S04_raw','S04'),('C00','S04'),('S04','S06'),('C00','S06'),('C07','S06'),('C00','S04_raw_no_truncation'),('S04_raw','S04_raw_no_truncation')]
pair_dir=REPORTS/'paired'
pair_dir.mkdir(exist_ok=True)
rows=[]
for baseline,new in pairs:
    if baseline not in predictions or new not in predictions:continue
    destination=pair_dir/(new+'_vs_'+baseline+'.json')
    run_stage('compare_'+new+'_vs_'+baseline,[['python','-u','-m','src.models.neural_content.cli','compare','--device','cpu','--baseline-predictions',str(paths[baseline]),'--new-predictions',str(paths[new]),'--output',str(destination)]])
    result=json.loads(destination.read_text())
    result['alignment_verified']=True
    result['win_tie_loss_tolerance']=1e-12
    result['slices']={}
    for name,indices in slice_indices.items():
        a,b=scores[baseline][name],scores[new][name]
        delta=b-a
        codes=user_codes[np.asarray(indices)]
        ci=bootstrap_confidence_intervals(codes,delta[:,None],['delta_ndcg_at_10'],BootstrapSettings(num_resamples=1000,unit='user',seed=0))['delta_ndcg_at_10']['ci']
        row={'baseline':baseline,'model':new,'slice':name,'impressions':len(indices),'users':len(np.unique(codes)),'baseline_ndcg10':float(a.mean()),'model_ndcg10':float(b.mean()),'absolute_delta':float(delta.mean()),'relative_improvement_percent':float(delta.mean()/a.mean()*100) if a.mean() else None,'ci_lower':ci[0],'ci_upper':ci[1],'ci_positive':ci[0]>0,'wins':int((delta>1e-12).sum()),'ties':int((np.abs(delta)<=1e-12).sum()),'losses':int((delta< -1e-12).sum())}
        result['slices'][name]=row
        rows.append(row)
    destination.write_text(json.dumps(result,indent=2)+'\n')
with (REPORTS/'paired_bootstrap_comparison.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(REPORTS/'constant_score_impressions.json').write_text(json.dumps(constants,indent=2)+'\n')
(REPORTS/'paired_alignment_verification.json').write_text(json.dumps({'identical_impression_candidate_label_user_alignment':True,'impressions':5000,'models':list(predictions),'bootstrap_resamples':1000,'confidence_level':.95,'unit':'user','cold_user_definition':'raw history length <=5 or unknown user_idx, matching project evaluator','history_length_uses_raw_history':True,'seed_variability_estimated':False},indent=2)+'\n')
print(json.dumps({'paired_comparisons':len({(r['baseline'],r['model']) for r in rows}),'slice_rows':len(rows),'constant_scores':constants},indent=2),flush=True)

import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

models=['C00','C01','C06','C07','S04_raw','S04','S06']
rows=[]
for model in models:
    path=REPORTS/model/'validation.json'
    if not path.is_file():
        rows.append({'model':model,'status':'not_completed'})
        continue
    result=json.loads(path.read_text())
    p,o=result['project_metrics'],result['official_mind']
    constant=json.loads((REPORTS/'constant_score_impressions.json').read_text())[model]
    history_path=REPORTS/model/'training_history.csv'
    training=pd.read_csv(history_path) if history_path.is_file() else None
    row={'model':model,'status':'completed','ndcg5':p['NDCG@5'],'ndcg10':p['NDCG@10'],'ndcg20':p['NDCG@20'],'recall10':p['Recall@10'],'mrr10':p['MRR@10'],'official_mrr':o['MRR'],'auc':o['AUC'],'validation_impressions':result['counts']['all_labeled'],'scope':result['scope'],'constant_score_impressions':constant['constant_score_impressions'],'constant_score_ratio':constant['ratio'],'training_seconds':float(training['training_seconds'].sum()) if training is not None else result.get('ranker_training_seconds'),'validation_seconds_all_epochs':float(training['validation_seconds'].sum()) if training is not None else None,'final_inference_evaluation_seconds':result['computational']['inference_seconds'],'best_epoch':json.loads((REPORTS/model/'experiment_status.json').read_text())['best_epoch'] if training is not None else None}
    rows.append(row)
comparison=pd.DataFrame(rows)
comparison.to_csv(REPORTS/'model_comparison.csv',index=False)
figure_dir=REPORTS/'figures';figure_dir.mkdir(exist_ok=True)
fig,ax=plt.subplots(figsize=(9,4.5))
completed=comparison[comparison.status=='completed']
ax.bar(completed['model'],completed['ndcg10'],color=['#64748b' if m.startswith('C') else '#2563eb' for m in completed['model']])
ax.axhline(.35983486630469913,color='#b91c1c',linestyle='--',label='C00 Pilot 1')
ax.set_ylabel('Pilot 1 validation NDCG@10');ax.legend();ax.set_ylim(bottom=0)
fig.tight_layout();fig.savefig(figure_dir/'model_comparison.png',dpi=180);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11,4.2))
for name in ['S04','S06']:
    path=REPORTS/name/'training_history.csv'
    if not path.is_file():continue
    h=pd.read_csv(path)
    h=h.assign(optimizer_steps=h.global_step,validation_ndcg5=h.validation_ndcg_at_5,validation_ndcg10=h.validation_ndcg_at_10,validation_ndcg20=h.validation_ndcg_at_20,validation_recall10=h.validation_recall_at_10,validation_mrr10=h.validation_mrr_at_10)
    fields=['epoch','optimizer_steps','processed_impressions','train_loss','validation_ndcg5','validation_ndcg10','validation_ndcg20','validation_recall10','validation_mrr10','validation_auc','learning_rate','training_seconds','validation_seconds','peak_vram_mib']
    h[fields].to_csv(REPORTS/name/'training_curves.csv',index=False)
    axes[0].plot(h.epoch,h.train_loss,'o-',label=name)
    axes[1].plot(h.epoch,h.validation_ndcg10,'o-',label=name)
axes[0].set(xlabel='Epoch',ylabel='Training listwise loss')
axes[1].set(xlabel='Epoch',ylabel='Pilot 1 validation NDCG@10')
axes[1].axhline(.35983486630469913,color='#b91c1c',linestyle='--',label='C00')
for ax in axes:ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(figure_dir/'training_curves.png',dpi=180);plt.close(fig)
bench=pd.read_csv(REPORTS/'throughput_benchmark.csv')
bench=bench[(bench.status=='completed') & (bench['repeat']==1) & (~bench.reference_extra_features)]
fig,axes=plt.subplots(1,2,figsize=(11,4.2))
for name,part in bench.groupby('architecture'):
    axes[0].plot(part.configured_batch_size,part.training_impressions_per_second,'o-',label=name)
    axes[1].plot(part.configured_batch_size,part.peak_allocated_vram_mib,'o-',label=name)
for ax in axes:
    ax.set_xscale('log',base=2);ax.set_xticks([16,32,64,128,256],[16,32,64,128,256]);ax.set_xlabel('Physical batch size');ax.legend();ax.grid(alpha=.2)
axes[0].set_ylabel('Measured training impressions / second')
axes[1].set_ylabel('Peak allocated VRAM (MiB)')
fig.tight_layout();fig.savefig(figure_dir/'throughput_and_vram.png',dpi=180);plt.close(fig)
paired=pd.read_csv(REPORTS/'paired_bootstrap_comparison.csv')
paired=paired[paired['slice']=='overall'].copy()
fig,ax=plt.subplots(figsize=(9,6))
y=np.arange(len(paired))
ax.hlines(y,paired.ci_lower,paired.ci_upper,color='#64748b')
ax.scatter(paired.absolute_delta,y,color='#2563eb')
ax.axvline(0,color='#b91c1c',linestyle='--')
ax.set_yticks(y,paired.model+' vs '+paired.baseline)
ax.set_xlabel('Paired NDCG@10 delta, 95% user bootstrap CI')
ax.grid(axis='x',alpha=.2)
fig.tight_layout();fig.savefig(figure_dir/'paired_comparisons.png',dpi=180);plt.close(fig)
print(comparison.to_json(orient='records'),flush=True)
