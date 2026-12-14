import json
from pathlib import Path
import sys

ROOT=Path('/content/recsys-hust')
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=ROOT/'reports/neural_content/stage_2_1'
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
metrics=pd.read_csv(OUT/'multi_seed_metrics.csv')
summary=pd.read_csv(OUT/'multi_seed_summary.csv')
curves=pd.read_csv(OUT/'training_curves_all_seeds.csv')
paired=pd.read_csv(OUT/'paired_comparisons.csv')
aggregate=pd.read_csv(OUT/'aggregate_paired_comparisons.csv')
slices=pd.read_csv(OUT/'slice_metrics_by_seed.csv')
baselines={name:json.loads((OUT/'baselines'/name/'validation.json').read_text())['project_metrics'] for name in ['C00','C07']}
COLORS={'S04':'#2563eb','S06':'#ea580c'}
plt.rcParams.update({'font.size':10,'axes.titlesize':12,'figure.dpi':120})

def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/name,dpi=220,bbox_inches='tight')
    plt.close(fig)

def per_seed(field,label,filename):
    fig,ax=plt.subplots(figsize=(9,5))
    for i,model in enumerate(['S04','S06']):
        part=metrics[metrics.model==model].sort_values('seed')
        ax.bar(part.seed.to_numpy()+(i-.5)*.32,part[field],width=.3,label=model,color=COLORS[model])
    key={'ndcg_at_10':'NDCG@10','recall_at_10':'Recall@10','mrr_at_10':'MRR@10'}[field]
    for name,color in [('C00','#64748b'),('C07','#7e22ce')]:ax.axhline(baselines[name][key],linestyle='--',color=color,label=name+' reference')
    ax.set(xticks=[0,1,2],xlabel='Training seed (dataset seed fixed at 42)',ylabel=label,title='Pilot 1 internal validation: '+label)
    ax.set_ylim(0,max(metrics[field].max(),max(v[key] for v in baselines.values()))*1.15)
    ax.legend(ncol=2);ax.grid(axis='y',alpha=.2)
    save(fig,filename)

per_seed('ndcg_at_10','NDCG@10','01_ndcg10_by_seed.png')
fig,ax=plt.subplots(figsize=(8,5))
part=summary[summary.metric=='ndcg_at_10'].set_index('model').loc[['S04','S06']]
ax.bar(['S04','S06'],part['mean'],yerr=part['std'],capsize=6,color=[COLORS[m] for m in ['S04','S06']])
for i,model in enumerate(['S04','S06']):ax.text(i,part.loc[model,'mean']+.018,f"{part.loc[model,'mean']:.6f} ± {part.loc[model,'std']:.6f}",ha='center')
for name,color in [('C00','#64748b'),('C07','#7e22ce')]:ax.axhline(baselines[name]['NDCG@10'],linestyle='--',color=color,label=name)
ax.set(ylabel='NDCG@10',ylim=(0,float(part['mean'].max()+.07)),title='Mean ± sample standard deviation across 3 training seeds')
ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'02_ndcg10_mean_std.png')
per_seed('recall_at_10','Recall@10','03_recall10_by_seed.png')
per_seed('mrr_at_10','Project MRR@10 (first-hit, truncated)','04_mrr10_by_seed.png')
for baseline,number in [('C00','05'),('C07','06')]:
    fig,ax=plt.subplots(figsize=(9,5))
    for i,model in enumerate(['S04','S06']):
        part=metrics[metrics.model==model].sort_values('seed')
        ax.bar(part.seed.to_numpy()+(i-.5)*.32,part.ndcg_at_10-baselines[baseline]['NDCG@10'],width=.3,color=COLORS[model],label=model)
    ax.axhline(0,color='black',linewidth=.8)
    ax.set(xticks=[0,1,2],xlabel='Training seed',ylabel='Absolute NDCG@10 delta',title='Pilot 1 NDCG@10 improvement vs '+baseline)
    ax.legend();ax.grid(axis='y',alpha=.2);save(fig,number+'_ndcg10_delta_vs_'+baseline+'.png')
fig,ax=plt.subplots(figsize=(11,10))
rows=pd.concat([paired,aggregate],ignore_index=True)
y=np.arange(len(rows))
labels=[f"{r.model} seed {r.seed} vs {r.baseline}" for r in rows.itertuples()]
ax.hlines(y,rows.ci_lower,rows.ci_upper,color='#64748b')
ax.scatter(rows.absolute_delta,y,color=['#2563eb']*len(paired)+['#ea580c']*len(aggregate))
ax.axvline(0,color='black',linestyle='--')
ax.set_yticks(y,labels);ax.invert_yaxis()
ax.set(xlabel='NDCG@10 delta with 95% paired user-bootstrap CI',title='1000 user-cluster resamples; orange = mean metric contributions across seeds')
ax.grid(axis='x',alpha=.2);save(fig,'07_paired_bootstrap_intervals.png')
for model,number in [('S04','08'),('S06','09')]:
    fig,ax=plt.subplots(figsize=(9,5))
    for seed,part in curves[curves.model==model].groupby('seed'):ax.plot(part.epoch,part.train_loss,'o-',label='seed '+str(seed))
    ax.set(xlabel='Epoch',ylabel='Training listwise loss',title=model+' raw training curves (no smoothing or missing-epoch fill)',xticks=[1,2,3,4,5])
    ax.legend();ax.grid(alpha=.2);save(fig,number+'_'+model+'_training_loss.png')
for model,number in [('S04','10'),('S06','11')]:
    fig,ax=plt.subplots(figsize=(9,5))
    for seed,part in curves[curves.model==model].groupby('seed'):ax.plot(part.epoch,part.validation_ndcg_at_10,'o-',label='seed '+str(seed))
    for name,color in [('C00','#64748b'),('C07','#7e22ce')]:ax.axhline(baselines[name]['NDCG@10'],linestyle='--',color=color,label=name)
    ax.set(xlabel='Epoch',ylabel='Validation NDCG@10',title=model+' validation curves (observed epochs only)',xticks=[1,2,3,4,5])
    ax.legend();ax.grid(alpha=.2);save(fig,number+'_'+model+'_validation_ndcg10.png')
fig,ax=plt.subplots(figsize=(9,5))
part=slices[(slices['slice']=='zero_click_item')&(slices.metric=='ndcg_at_10')]
for i,model in enumerate(['S04','S06']):
    values=part[part.model==model].sort_values('seed')
    ax.bar(values.seed.to_numpy()+(i-.5)*.32,values.value,width=.3,color=COLORS[model],label=model)
for name,color in [('C00','#64748b'),('C07','#7e22ce')]:
    value=part[part.model==name].value.iloc[0]
    if np.isfinite(value):ax.axhline(value,linestyle='--',color=color,label=name)
ax.set(xticks=[0,1,2],xlabel='Training seed',ylabel='Zero-click-item NDCG@10',title='Zero train clicks; items may occur in the catalog/training candidates')
ax.set_ylim(bottom=0);ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'12_zero_click_item_by_seed.png')
for field,label,number in [('best_epoch','Best validation epoch','13'),('training_seconds','Training pipeline time (seconds)','14')]:
    fig,ax=plt.subplots(figsize=(9,5))
    for i,model in enumerate(['S04','S06']):
        part=metrics[metrics.model==model].sort_values('seed')
        ax.bar(part.seed.to_numpy()+(i-.5)*.32,part[field],width=.3,color=COLORS[model],label=model)
    ax.set(xticks=[0,1,2],xlabel='Training seed',ylabel=label,title=label+' by model and training seed')
    ax.set_ylim(bottom=0);ax.legend();ax.grid(axis='y',alpha=.2);save(fig,number+'_'+field+'.png')
print('14 Stage 2.1 figures saved',flush=True)
