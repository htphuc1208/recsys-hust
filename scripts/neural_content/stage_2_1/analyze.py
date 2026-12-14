import json
import os
from pathlib import Path
import sys

ROOT=Path('/content/recsys-hust')
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
os.environ.update(USE_TF='0',USE_FLAX='0')
import numpy as np
import pandas as pd
from scripts.neural_content.stage_2_1.common import prediction_identity,write_json
from scripts.neural_content.stage_2_1.analysis_utils import statistics,mean_contributions,write_csv
from src.models.neural_content.dataset import ImpressionDataset
from src.models.neural_content.project_metrics import ranking_metrics,ProjectAccumulator
from src.models.neural_content.comparison import compare_predictions
from src.models.neural_content.checkpoint import load_checkpoint
from src.evaluation.bootstrap import BootstrapSettings,bootstrap_confidence_intervals
from src.evaluation.item_slices import build_item_popularity_groups,split_relevant_items_by_popularity,split_relevant_items_by_catalog_status
from src.features.neural_content_budgets import stratum

OUT=ROOT/'reports/neural_content/stage_2_1'
METRICS=['ndcg_at_10','recall_at_10','mrr_at_10']
METRIC_KEYS=['NDCG@10','Recall@10','MRR@10']
paths={name:OUT/'baselines'/name/'validation.predictions.jsonl' for name in ['C00','C07','S04_raw']}
for model in ['S04','S06']:
    for seed in [0,1,2]:paths[f'{model}_seed_{seed}']=OUT/model/f'seed_{seed}'/'validation.predictions.jsonl'

def load(path):
    rows={}
    with path.open() as stream:
        for line in stream:
            row=json.loads(line)
            row.pop('matching_features',None)
            key=str(row['impression_id'])
            assert key not in rows
            rows[key]=row
    assert len(rows)==5000
    return rows

predictions={name:load(path) for name,path in paths.items()}
identities={name:prediction_identity(path) for name,path in paths.items()}
assert len({value['alignment_sha256'] for value in identities.values()})==1
write_json(OUT/'prediction_alignment_verification.json',identities)
keys=list(predictions['C00'])
data={str(row['impression_id']):row for row in ImpressionDataset('data/splits/neural_content/budgets/seed_42/pilot_1/validation')}
assert data.keys()==predictions['C00'].keys()
popularity=build_item_popularity_groups(np.load('data/splits/neural_content/train_click_counts.npy'))
slice_names=ProjectAccumulator().slices+['empty_history','short_history','medium_history','long_history']+[f'candidate_count_c{i}' for i in range(6)]
indices={name:[] for name in slice_names};truths={};users={};codes=[]
for i,key in enumerate(keys):
    row=data[key];base=predictions['C00'][key]
    assert row['candidate_ids']==base['candidate_ids'] and row['labels']==base['labels']
    codes.append(users.setdefault(base['user_id'],len(users)))
    length=row['history_length'];mask=row['candidate_seen_in_train_mask']
    active=['overall','cold_item' if False in mask else 'warm_item','cold_user' if length<=5 or row['user_idx']==-1 else 'warm_user','empty_history' if length==0 else 'short_history' if length<=5 else 'medium_history' if length<=50 else 'long_history','candidate_count_'+stratum(row).split('|')[2]]
    for name in active:indices[name].append(i)
    relevant={item for item,label in zip(base['candidate_ids'],base['labels']) if label==1}
    selected=split_relevant_items_by_catalog_status(base['candidate_ids'],base['labels'],mask)
    mapped={item for item in relevant if 0<=item<len(popularity.group_codes)}
    selected.update(split_relevant_items_by_popularity(mapped,popularity.group_codes))
    for name,items in selected.items():
        if items:indices[name].append(i);truths[(name,i)]=items
codes=np.array(codes,dtype=np.int64)
index_sets={name:set(items) for name,items in indices.items()}
contributions={}
for model,rows in predictions.items():
    values={name:[] for name in slice_names}
    for i,key in enumerate(keys):
        row=rows[key];base=predictions['C00'][key]
        assert all(row[field]==base[field] for field in ['user_id','candidate_ids','labels'])
        scores=np.asarray(row['scores']);assert np.isfinite(scores).all()
        ranked=np.asarray(row['candidate_ids'])[np.argsort(-scores,kind='stable')].tolist()
        relevant={item for item,label in zip(row['candidate_ids'],row['labels']) if label==1}
        overall=ranking_metrics(ranked,relevant)
        for name in slice_names:
            if i in index_sets[name]:
                metric=ranking_metrics(ranked,truths[(name,i)]) if (name,i) in truths else overall
                values[name].append([metric[field] for field in METRIC_KEYS])
    contributions[model]={name:np.asarray(value,dtype=np.float64).reshape(-1,3) for name,value in values.items()}
    result_path=paths[model].with_name('validation.json')
    result=json.loads(result_path.read_text())
    assert abs(contributions[model]['overall'][:,0].mean()-result['project_metrics']['NDCG@10'])<1e-12
    print('Metric contributions verified: '+model,flush=True)
for model in ['S04','S06']:
    contributions[model+'_mean']={name:mean_contributions([contributions[f'{model}_seed_{seed}'][name] for seed in [0,1,2]]) for name in slice_names}
arrays={model+'__'+name:value for model,slices in contributions.items() for name,value in slices.items()}
arrays.update({'user_codes':codes,'impression_ids':np.asarray(keys)})
for name,value in indices.items():arrays['slice_indices__'+name]=np.asarray(value,dtype=np.int64)
np.savez_compressed(OUT/'per_impression_metric_contributions.npz',**arrays)
write_json(OUT/'slice_definitions.json',{'source':'Unchanged Stage 2 ProjectAccumulator, history slices, and existing budget stratum() candidate bins','history':'raw length: empty=0, short=1..5, medium=6..50, long>50','cold_user':'raw history<=5 or unknown user_idx','candidate_count':'Existing Stage 2 budget thresholds [5,20,50,100,200]; c0..c5 from stratum(), not newly tuned thresholds','item_slices':'Full candidate ranking retained; restricted relevant sets from existing helpers','zero_click':'Zero internal-train clicks; may appear in catalog/training candidates','counts':{name:{'impressions':len(value),'users':len(np.unique(codes[value])) if value else 0} for name,value in indices.items()},'empty_slices':'N/A, not a zero-valued metric','columns':METRICS,'mean_performance':'Arithmetic mean of per-impression metric contributions across trained seeds, not mean scores and not a 15000-row sample'})

metric_rows=[];curves=[];dynamics=[]
for model in ['S04','S06']:
    for seed in [0,1,2]:
        directory=OUT/model/f'seed_{seed}'
        if seed:assert json.loads((directory/'run_status.json').read_text())['status']=='completed'
        result=json.loads((directory/'validation.json').read_text());summary=json.loads((directory/'training_summary.json').read_text())
        h=summary['history'];best=max(h,key=lambda row:row['validation_ndcg_at_10']);last=h[-1]
        row={'model':model,'seed':seed,'reused':seed==0,'status':'completed','best_epoch':best['epoch'],'epochs_completed':len(h),'optimizer_steps':last['global_step'],'trainable_parameters':summary['trainable_parameters'],'train_loss_at_best_epoch':best['train_loss'],'final_train_loss':last['train_loss'],'training_seconds':sum(x['training_seconds'] for x in h),'evaluation_seconds':result['computational']['inference_seconds'],'peak_vram_mib':max(x['peak_vram_mib'] for x in h),'skipped_amp_updates':summary['skipped_amp_updates']}
        for field,label in [('ndcg_at_5','NDCG@5'),('ndcg_at_10','NDCG@10'),('ndcg_at_20','NDCG@20'),('recall_at_5','Recall@5'),('recall_at_10','Recall@10'),('recall_at_20','Recall@20'),('mrr_at_10','MRR@10')]:row[field]=result['project_metrics'][label]
        row.update(mrr=result['official_mind']['MRR'],auc=result['official_mind']['AUC'])
        metric_rows.append(row)
        for epoch in h:curves.append(dict(model=model,seed=seed,reused=seed==0,**epoch))
        last_path=ROOT/(f'artifacts/neural_content/stage_2_1/{model}/seed_{seed}/last.pt' if seed else f'artifacts/neural_content/stage_2/{model}_pilot_1/last.pt')
        if not last_path.exists() and not seed:last_path=Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/stage_2/checkpoints')/model/'last.pt'
        last_checkpoint=load_checkpoint(last_path,'cpu')
        bad_epochs=last_checkpoint['early_stopping_state']['bad_epochs']
        dynamics.append({'model':model,'seed':seed,'best_epoch':best['epoch'],'epochs_completed':len(h),'early_stopping_epoch':last['epoch'] if bad_epochs>=2 else None,'last_bad_epochs':bad_epochs,'reached_epoch_budget':len(h)==5,'best_validation_ndcg10':best['validation_ndcg_at_10'],'last_validation_ndcg10':last['validation_ndcg_at_10'],'best_to_last_ndcg_degradation':best['validation_ndcg_at_10']-last['validation_ndcg_at_10'],'train_loss_at_best':best['train_loss'],'final_train_loss':last['train_loss'],'train_loss_decrease_after_best':best['train_loss']-last['train_loss'],'validation_decreased_while_loss_decreased':bool(last['validation_ndcg_at_10']<best['validation_ndcg_at_10'] and last['train_loss']<best['train_loss'])})
        del last_checkpoint
write_csv(OUT/'multi_seed_metrics.csv',metric_rows)
summary_rows=[]
for model in ['S04','S06']:
    for metric in ['ndcg_at_5','ndcg_at_10','ndcg_at_20','recall_at_5','recall_at_10','recall_at_20','mrr_at_10','mrr','auc','training_seconds','peak_vram_mib']:
        summary_rows.append(dict(model=model,metric=metric,**statistics([row[metric] for row in metric_rows if row['model']==model])))
write_csv(OUT/'multi_seed_summary.csv',summary_rows)
write_csv(OUT/'training_curves_all_seeds.csv',curves)
write_csv(OUT/'training_dynamics_summary.csv',dynamics)

slice_rows=[];slice_summary=[]
for model in paths:
    family=model.split('_seed_')[0];seed=int(model.split('_seed_')[1]) if '_seed_' in model else None
    for name in slice_names:
        for j,metric in enumerate(METRICS):
            value=contributions[model][name][:,j]
            slice_rows.append({'model':family,'seed':seed,'slice':name,'metric':metric,'value':float(value.mean()) if len(value) else None,'n_impressions':len(value),'n_users':len(np.unique(codes[indices[name]])) if len(value) else 0,'status':'completed' if len(value) else 'N/A'})
for model in ['S04','S06']:
    for name in slice_names:
        for j,metric in enumerate(METRICS):
            means=[float(contributions[f'{model}_seed_{seed}'][name][:,j].mean()) for seed in [0,1,2]] if indices[name] else []
            slice_summary.append(dict(model=model,slice=name,metric=metric,n_impressions=len(indices[name]),n_users=len(np.unique(codes[indices[name]])) if indices[name] else 0,status='completed' if means else 'N/A',**statistics(means)))
write_csv(OUT/'slice_metrics_by_seed.csv',slice_rows);write_csv(OUT/'slice_metrics_summary.csv',slice_summary)

def paired_row(new,baseline,name,seed):
    a,b=contributions[baseline][name][:,0],contributions[new][name][:,0]
    delta=b-a;idx=indices[name]
    ci=bootstrap_confidence_intervals(codes[idx],delta[:,None],['delta_ndcg_at_10'],BootstrapSettings(num_resamples=1000,unit='user',seed=0))['delta_ndcg_at_10']['ci'] if len(delta) else [None,None]
    return {'model':new.split('_seed_')[0].removesuffix('_mean'),'seed':seed,'baseline':baseline,'slice':name,'metric':'NDCG@10','baseline_value':float(a.mean()) if len(a) else None,'model_value':float(b.mean()) if len(b) else None,'absolute_delta':float(delta.mean()) if len(delta) else None,'relative_delta_pct':float(delta.mean()/a.mean()*100) if len(a) and a.mean() else None,'ci_lower':ci[0],'ci_upper':ci[1],'n_users':len(np.unique(codes[idx])) if idx else 0,'n_impressions':len(idx),'wins':int((delta>1e-12).sum()) if idx else None,'ties':int((np.abs(delta)<=1e-12).sum()) if idx else None,'losses':int((delta< -1e-12).sum()) if idx else None,'status':'completed' if idx else 'N/A'}

pairs=[]
for seed in [0,1,2]:
    pairs += [(f'S04_seed_{seed}',base,seed) for base in ['C00','C07','S04_raw']]
    pairs += [(f'S06_seed_{seed}',base,seed) for base in ['C00','C07',f'S04_seed_{seed}']]
paired=[];slice_pairs=[]
(OUT/'paired').mkdir(exist_ok=True)
for new,baseline,seed in pairs:
    result=compare_predictions(paths[baseline],paths[new])
    row=paired_row(new,baseline,'overall',seed)
    assert abs(row['absolute_delta']-result['absolute_delta'])<1e-12
    assert result['paired_user_ci']['delta_ndcg_at_10']['ci']==[row['ci_lower'],row['ci_upper']]
    write_json(OUT/'paired'/f'{new}_vs_{baseline}.json',result)
    paired.append(row)
    for name in slice_names:slice_pairs.append(paired_row(new,baseline,name,seed))
    print('Paired comparisons completed: '+new+' vs '+baseline,flush=True)
write_csv(OUT/'paired_comparisons.csv',paired)

aggregate=[]
for new,baseline in [('S04_mean','C00'),('S04_mean','C07'),('S06_mean','C00'),('S06_mean','C07'),('S06_mean','S04_mean')]:
    row=paired_row(new,baseline,'overall','mean_of_3')
    differences=[]
    for seed in [0,1,2]:
        model=new.removesuffix('_mean')+f'_seed_{seed}'
        base=baseline.removesuffix('_mean')+f'_seed_{seed}' if baseline.endswith('_mean') else baseline
        differences.append(float((contributions[model]['overall'][:,0]-contributions[base]['overall'][:,0]).mean()))
    stats=statistics(differences)
    row.update(mean_delta=stats['mean'],sample_std_delta=stats['std'],minimum_delta=stats['minimum'],maximum_delta=stats['maximum'],seeds_won=sum(x>1e-12 for x in differences),seeds_tied=sum(abs(x)<=1e-12 for x in differences),seeds_lost=sum(x< -1e-12 for x in differences),n_training_seeds=3,bootstrap_unit='user',uncertainty='User CI conditional on the 3 observed trained models; seed std describes training variability')
    aggregate.append(row)
    for name in slice_names:slice_pairs.append(paired_row(new,baseline,name,'mean_of_3'))
write_csv(OUT/'aggregate_paired_comparisons.csv',aggregate)
write_csv(OUT/'slice_paired_comparisons.csv',slice_pairs)
write_json(OUT/'analysis_verification.json',{'status':'completed','model_seed_results':6,'fresh_training_results':4,'reused_seed_0_results':2,'per_seed_comparisons':len(paired),'aggregate_comparisons':len(aggregate),'all_prediction_alignment_verified':True,'mean_metric_contributions_not_ensembled_scores':True,'validation_users':len(users),'validation_impressions':len(keys),'bootstrap_repetitions':1000,'bootstrap_seed':0,'confidence_level':0.95,'unit':'user','no_rounding_before_seed_statistics':True,'sample_std_ddof':1,'slice_counts':{name:len(value) for name,value in indices.items()}})
print('STAGE_2_1_ANALYSIS_COMPLETED',flush=True)
