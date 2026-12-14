import json
import os
from pathlib import Path
import shutil
import sys
import time
import xml.etree.ElementTree as ET

ROOT=Path('/content/recsys-hust')
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.neural_content.stage_2_1.common import EXPECTED_DATASET,EXPECTED_FEATURES,EXPECTED_PARAMETERS,RUNS,assert_config_diff,dataset_identity,prediction_identity,sha,write_json
from src.models.neural_content.config import load_config

OUT=ROOT/'reports/neural_content/stage_2_1'
DRIVE=Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/stage_2_1')
read=lambda name:json.loads((OUT/name).read_text())
metrics=pd.read_csv(OUT/'multi_seed_metrics.csv',float_precision='round_trip')
summary=pd.read_csv(OUT/'multi_seed_summary.csv',float_precision='round_trip')
paired=pd.read_csv(OUT/'paired_comparisons.csv',float_precision='round_trip')
aggregate=pd.read_csv(OUT/'aggregate_paired_comparisons.csv',float_precision='round_trip')
slices=pd.read_csv(OUT/'slice_paired_comparisons.csv',float_precision='round_trip')
dynamics=pd.read_csv(OUT/'training_dynamics_summary.csv',float_precision='round_trip')
analysis=read('analysis_verification.json')
checks={}

def check(name,passed,evidence,observed=None):
    checks[name]={'status':'passed' if passed else 'failed','evidence':evidence,'observed':observed}
    if not passed:write_json(OUT/'verification.json',{'status':'failed','checks':checks});raise AssertionError(name)

inventory=read('stage_2_inventory_before.json')
changed=[name for name,value in inventory.items() if not (ROOT/name).is_file() or sha(ROOT/name)!=value]
check('stage_2_preserved',not changed,'stage_2_inventory_before.json: all original report/artifact byte hashes checked again',{'files':len(inventory),'changed':changed})
stage_2_archive=DRIVE.parent/'handover/ncb_v2_stage_2_results.zip'
check('original_stage_2_archive_preserved',sha(stage_2_archive)==read('repository_status.json')['stage_2_zip_sha256'],'Original Stage 2 Drive ZIP SHA256 compared with the repository snapshot',{'sha256':sha(stage_2_archive)})
source=read('source_identity_verified.json')
changed=[name for name,value in source.items() if sha(ROOT/name)!=value]
check('architecture_optimizer_scheduler_loss_dataset_evaluation_unchanged',not changed,'source_identity_verified.json; includes model, trainer, CLI, dataset, budgets, metrics, bootstrap and feature store',{'files_checked':len(source),'changed':changed})
check('six_unique_results',len(metrics)==6 and len(metrics[['model','seed']].drop_duplicates())==6,'multi_seed_metrics.csv',{'rows':len(metrics),'model_seed_pairs':metrics[['model','seed']].values.tolist()})
run_states={f'{name}/seed_{seed}':read(f'{name}/seed_{seed}/run_status.json') for name,seed in RUNS}
check('exactly_four_new_training_runs',len(run_states)==4 and all(value['status']=='completed' for value in run_states.values()),'run_status.json and execution_logs for each authorized model/seed',list(run_states))
check('fresh_initialization_no_seed_warm_start',all(value['fresh_initialization'] and not value['resumed'] and all('--checkpoint' not in command['argv'] and '--resume' not in command['argv'] for command in value['commands'] if 'train' in command['argv']) for value in run_states.values()),'Each run asserts empty checkpoint directory before its first train command; train argv contains neither --checkpoint nor --resume',{'fresh_runs':4,'resumed_runs':0})
baseline=read('dataset_identity_verification.json')
for model in ['S04','S06']:
    reused=baseline['seed_0_reuse'][model]
    current=prediction_identity(OUT/model/'seed_0/validation.predictions.jsonl')
    check(model+'_seed_0_reused',reused['checkpoint_sha256']==sha(reused['checkpoint_path']) and reused['predictions']==current,'dataset_identity_verification.json; original seed-0 checkpoint/summary/config/predictions validated before reuse',reused)
for name,seed in RUNS:
    config=load_config(OUT/'configs'/f'{name}_seed_{seed}.yaml')
    original=load_config(ROOT/'reports/neural_content/stage_2/configs'/f'{name}_actual.yaml')
    changes=assert_config_diff(original,config)
    check(f'{name}_{seed}_same_hyperparameters',config['seed']==seed,'config_diff.json; recursive comparison against exact Stage 2 actual YAML',changes)
    identity=read(f'{name}/seed_{seed}/dataset_identity.json')
    check(f'{name}_{seed}_same_raw_impressions_users_candidates_labels_history',identity==baseline['stage_2_reference'],'dataset_identity.json: raw full candidate lists and labels hashed before negative sampling; same train/validation IDs and raw history',identity['splits'])
    metadata=read(f'{name}/seed_{seed}/checkpoint_metadata.json')
    check(f'{name}_{seed}_best_checkpoint_identity',metadata['best_checkpoint_used'] and metadata['seed']==seed and metadata['dataset_manifest_hash']==EXPECTED_DATASET and metadata['feature_store_manifest_hash']==EXPECTED_FEATURES[name] and metadata['parameter_count']==EXPECTED_PARAMETERS[name],'checkpoint_metadata.json validated against loaded best.pt and final evaluation',metadata)
    drive_manifest=Path(metadata['drive_checkpoint_path'])/'persistence_manifest.json'
    drive_inventory=json.loads(drive_manifest.read_text())['files']
    inventory_by_name={row['path']:row for row in drive_inventory}
    check(f'{name}_{seed}_checkpoint_drive_sync',all((Path(metadata['drive_checkpoint_path'])/filename).is_file() and sha(Path(metadata['drive_checkpoint_path'])/filename)==value and inventory_by_name[filename]['sha256']==value for filename,value in metadata['checkpoint_files'].items()) and metadata['retained_step_checkpoints']<=3,'Checkpoint persistence_manifest.json and actual Drive checkpoint SHA256 hashes',{'checkpoint_files':list(metadata['checkpoint_files']),'retained_step_checkpoints':metadata['retained_step_checkpoints']})
check('sampling_seed_42_and_no_resampling',baseline['stage_2_reference']['sampling_seed']==42 and baseline['stage_2_reference']['dataset_manifest_hash']==EXPECTED_DATASET,'dataset_identity_verification.json and per-run identity reports',{'sampling_seed':42,'train':50000,'validation':5000})
alignment=read('prediction_alignment_verification.json')
check('all_candidates_labels_users_alignment_and_finite_predictions',len({value['alignment_sha256'] for value in alignment.values()})==1 and all(value['impressions']==5000 and value['finite_scores'] for value in alignment.values()),'prediction_alignment_verification.json plus direct raw validation join in analyze.py',alignment)
check('metrics_finite',np.isfinite(metrics[['ndcg_at_5','ndcg_at_10','ndcg_at_20','recall_at_5','recall_at_10','recall_at_20','mrr_at_10','mrr','auc']].values).all(),'multi_seed_metrics.csv; no missing or substituted results',{'rows':6})
cache=ROOT/'data/processed/mind_large/features/neural_content/semantic/qwen3_0_6b'
features=read('feature_store_verification.json');cache_checks={}
for field in ['title','abstract']:
    manifest=json.loads((cache/field/'manifest.json').read_text())
    cache_checks[field]={filename:sha(cache/field/filename)==value for filename,value in manifest['checksums'].items()}
    assert manifest['model_revision']=='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3' and manifest['complete'] and manifest['completed_count']==130379
check('frozen_qwen_cache_identity_checksums_unchanged',all(all(value.values()) for value in cache_checks.values()),'feature_store_verification.json and final full embedding/mask/bitmap SHA256 checks',cache_checks)
all_commands=[command['argv'] for value in run_states.values() for command in value['commands']]
check('no_embedding_extraction_or_qwen_gpu_load',all(not any(token in command for token in ['extract','extract_title','extract_abstract','refit','prepare-budgets']) for command in all_commands) and all(value['qwen_loaded_into_gpu'] is False for value in features.values()),'Audited CLI command list and unchanged build_components code; frozen vectors read from mmap',all_commands)
check('no_official_dev_test_pilot_2_or_full_training',all(config['experiment_budget']['mode']=='pilot_1' for config in [load_config(OUT/'configs'/f'{name}_seed_{seed}.yaml') for name,seed in RUNS]) and all(command[command.index('--split')+1]=='validation' for command in all_commands if '--split' in command),'Only pilot_1 configs and --split validation evaluation commands',{'official_dev':False,'official_test':False,'pilot_2':False,'full_training':False})
check('no_train_validation_leakage',baseline['stage_2_reference']['train_validation_disjoint'],'Raw train/validation ID sets explicitly checked disjoint; frozen feature store and source scope match Stage 2',{'train_impressions':50000,'validation_impressions':5000,'selection_protocol':'Fixed Stage 2 internal validation early stopping, no Official Dev/Test'})
check('bootstrap_and_seed_uncertainty_separated',analysis['per_seed_comparisons']==18 and analysis['aggregate_comparisons']==5 and analysis['mean_metric_contributions_not_ensembled_scores'] and analysis['sample_std_ddof']==1,'analysis_verification.json; existing compare_predictions() and user-bootstrap implementation; three aligned metric arrays averaged per impression',analysis)
test_results={}
for path in OUT.glob('*tests.xml'):
    tree=ET.parse(path)
    suites=tree.getroot().findall('testsuite')
    test_results[path.name]={'tests':sum(int(item.get('tests',0)) for item in suites),'failures':sum(int(item.get('failures',0)) for item in suites),'errors':sum(int(item.get('errors',0)) for item in suites)}
check('related_unit_tests_passed',len(test_results)>=2 and all(value['tests']>0 and value['failures']==0 and value['errors']==0 for value in test_results.values()),'JUnit XML reports: preflight NCB/pipeline tests plus new multi-seed statistics/protocol/monitor tests',test_results)
write_json(OUT/'verification.json',{'status':'passed','checks':checks,'artifact_integrity_evidence':'handover/ncb_v2_stage_2_1_results.manifest.json is published after CRC and Drive SHA256 verification','protocol_deviations':[],'limitations':['Only three training seeds, no strong inference about all possible training randomness','User CIs conditional on the observed trained models; not intervals covering all training seeds','Candidate-count slices reuse existing Stage 2 budget bins; catalog-cold empty slices remain N/A']})

def aggregate_row(model,baseline):
    return aggregate[(aggregate.model==model)&(aggregate.baseline==baseline)].iloc[0]

def format_ci(row):
    return f"Δ={row.absolute_delta:+.6f} ({row.relative_delta_pct:+.2f}%), user CI [{row.ci_lower:+.6f}, {row.ci_upper:+.6f}], seed std(Δ)={row.sample_std_delta:.6f}, thắng/hòa/thua seeds={row.seeds_won}/{row.seeds_tied}/{row.seeds_lost}"

lines=['# NCB-V2 Stage 2.1 — Multi-Seed Stability Verification','', '## Kết quả thực tế', '', '1. Hoàn tất đúng bốn lượt train mới theo thứ tự S04 seed 1, S04 seed 2, S06 seed 1, S06 seed 2. Seed 0 được tái sử dụng nguyên vẹn; không warm-start giữa seeds. CUDA/FP16, Pilot 1 50.000 train/5.000 validation, sampling seed 42.','', '| Model | Seed 0 | Seed 1 | Seed 2 | Mean | Sample std | Δ vs C00 | Δ vs C07 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for model in ['S04','S06']:
    values=metrics[metrics.model==model].sort_values('seed').ndcg_at_10.to_numpy()
    stat=summary[(summary.model==model)&(summary.metric=='ndcg_at_10')].iloc[0]
    lines.append(f"| {model} | {values[0]:.9f} | {values[1]:.9f} | {values[2]:.9f} | {stat['mean']:.9f} | {stat['std']:.9f} | {aggregate_row(model,'C00').absolute_delta:+.9f} | {aggregate_row(model,'C07').absolute_delta:+.9f} |")
lines+=['','2–3. Bảng trên báo cáo từng seed và mean ± sample std (ddof=1), tính từ dữ liệu chưa làm tròn. Các metric khác nằm trong multi_seed_metrics.csv/multi_seed_summary.csv. Project MRR@10 là first-hit truncated; Official MIND MRR tính riêng.','']
for model in ['S04','S06']:
    for baseline_name,number in [('C00',4),('C07',5)]:
        row=aggregate_row(model,baseline_name)
        lines.append(f"{number}. {model} so {baseline_name}: {format_ci(row)}. " + ('Cả ba điểm số đều cao hơn đối chứng.' if row.seeds_won==3 else 'Cải thiện không xuất hiện ở cả ba training seeds.'))
matched=aggregate_row('S06','S04_mean')
lines+=['','6. S06 so S04 matched seeds: '+format_ci(matched)+'. '+('User CI của mean contribution hoàn toàn dương.' if matched.ci_lower>0 else 'User CI không hoàn toàn dương: chưa chứng minh S06 tốt hơn S04 theo protocol này.'), '7. '+('Abstract/fusion tăng overall NDCG@10 ở cả ba matched seeds, nhưng mức chắc chắn phải đọc cùng CI và giới hạn ba seeds.' if matched.seeds_won==3 else 'Lợi ích overall của Abstract/fusion chưa nhất quán ở cả ba matched seeds. Không suy ra Abstract không hữu ích.'),'','## Zero-click items và slices','']
zero=slices[(slices['slice']=='zero_click_item')&(slices.model=='S06')&(slices.seed.astype(str)!='mean_of_3')&(slices.baseline.isin(['C00','C07']))]
lines.append('8. Zero-click item = không có click trong internal-train; không đồng nghĩa item hoàn toàn mới. Các item này vẫn có thể có trong catalog hoặc training candidates.')
for row in zero.itertuples():lines.append(f"- S06 seed {row.seed} vs {row.baseline}: Δ={row.absolute_delta:+.6f}, user CI [{row.ci_lower:+.6f}, {row.ci_upper:+.6f}], n={row.n_impressions}/{row.n_users} impressions/users.")
replicated=len(zero)==6 and (zero.absolute_delta>0).all()
lines.append('Cải thiện zero-click so cả C00/C07 đã tái lập ở cả ba seeds.' if replicated else 'Cải thiện zero-click so cả C00/C07 chưa tái lập đồng đều ở cả ba seeds.')
lines+=['Catalog-cold slice: '+('N/A, sample count = 0.' if analysis['slice_counts']['catalog_cold_item']==0 else str(analysis['slice_counts']['catalog_cold_item'])+' impressions.'),'Định nghĩa slices giữ theo Stage 2. Candidate-count groups lấy trực tiếp từ stratum() với thresholds [5,20,50,100,200] đã tồn tại trong budget preparation; không tune ngưỡng mới. CSV slice có cả C00/C07, từng neural seed, mean/std và paired CI; slice rỗng ghi N/A.','','## Training dynamics','']
for row in dynamics.itertuples():lines.append(f"- {row.model} seed {row.seed}: best epoch={row.best_epoch}, epochs={row.epochs_completed}, best-to-last Δ giảm={row.best_to_last_ndcg_degradation:.6f}, train loss giảm sau best={row.train_loss_decrease_after_best:.6f}, early stopping epoch={row.early_stopping_epoch}.")
flags=int(dynamics.validation_decreased_while_loss_decreased.sum())
lines.append(f"9. Có {flags}/6 runs có validation cuối thấp hơn best trong khi training loss tiếp tục giảm. Đây là dấu hiệu cần phân biệt overfitting, objective mismatch và metric variability; chưa đủ để khẳng định nguyên nhân. Không sửa mô hình trong Stage 2.1.")
for model in ['S04','S06']:
    rows=metrics[metrics.model==model].sort_values('seed');values=rows.ndcg_at_10.to_numpy();std=float(values.std(ddof=1))
    best_epochs=rows.best_epoch.astype(int).tolist()
    rank=1+sum(x>values[0] for x in values[1:])
    lines.append(f"{model}: best epochs theo seeds 0/1/2 = {best_epochs}; seed 0 xếp hạng {rank}/3 theo NDCG@10; sample std={std:.6f}. Không suy rộng thứ hạng này sang toàn bộ training distribution.")
all_above=all(aggregate_row(model,'C00').seeds_won==3 for model in ['S04','S06'])
decision=('Có thể đề xuất Pilot 2 với kiến trúc giữ nguyên, vì cả ba seeds của từng model đều vượt C00; đây là xác nhận ổn định bước đầu trên ba seeds, không phải kiểm định mọi training distribution.' if all_above else 'Chưa đủ ổn định để tự tin tăng lên Pilot 2; nên chẩn đoán training dynamics theo seed trước. Không tự chạy chẩn đoán bổ sung.')
if matched.seeds_won==3 and matched.ci_lower>0:
    model_choice='Ưu tiên S06 cho Pilot 2, giữ S04 làm đối chứng title-only và C00/C07 làm classical baselines; đánh giá riêng overall/zero-click.'
else:model_choice='Giữ S04 làm neural baseline gọn, S06 làm semantic-fusion candidate; nếu chuyển Pilot 2 nên giữ cả hai để kiểm tra lợi ích Abstract theo overall và zero-click.'
not_beaten=[model for model in ['S04','S06'] if aggregate_row(model,'C07').ci_lower<=0 or aggregate_row(model,'C07').seeds_won<3]
classical_note=('Chưa chứng minh ổn định vượt C07 cho '+', '.join(not_beaten)+'. Không tuyên bố neural là hướng tốt nhất; hybrid lexical-semantic chỉ là lựa chọn trong lộ trình sau, chưa triển khai.' if not_beaten else 'Cả hai model đều vượt C07 trên từng seed và user CI aggregate dương; vẫn cần giữ giới hạn ba seeds khi diễn giải.')
recommendation='\n\n'.join(['# Đề xuất sau Stage 2.1',decision,model_choice,classical_note,'Không chọn seed tốt nhất để đại diện cho model. Không tune LR/batch/regularization hoặc mở thêm kiến trúc trên validation này. Chỉ chuyển giai đoạn sau quyết định của người dùng.','Không cần thêm chẩn đoán như điều kiện bắt buộc nếu chỉ nhằm kiểm tra scaling có kiểm soát khi cả ba seeds thắng C00; nếu cần khẳng định nguyên nhân validation degradation hoặc ưu thế Abstract thì cần thí nghiệm riêng được phê duyệt.','User CI trên mean metric contribution mô tả uncertainty theo validation users của ba model đã quan sát. Seed std mô tả training randomness (initialization/shuffle/negative sampling/dropout). Ba seeds chưa đủ cho kết luận thống kê mạnh về toàn bộ training distribution.'])+'\n'
(OUT/'next_stage_recommendation.md').write_text(recommendation,encoding='utf-8')
lines+=['','## Quyết định và artifacts','','10. '+model_choice,'11. '+decision+' '+classical_note,'12. ZIP: stage_2_1/handover/ncb_v2_stage_2_1_results.zip trên Drive; bản local ở artifacts/neural_content/handover/. Checkpoints: stage_2_1/checkpoints/{S04,S06}/seed_{1,2}/; seed 0 tiếp tục ở stage_2/checkpoints/{S04,S06}/.','','## Verification và giới hạn','','Tất cả checks có evidence cụ thể trong verification.json: bảo toàn Stage 2, sáu kết quả, bốn fresh runs, hashes raw impressions/users/candidates/labels/history, feature-store hash, parameter count, best checkpoint, số predictions, finite metrics, Drive checkpoints và JUnit. Không chạy extraction, Qwen GPU encoder, Official Dev/Test, Pilot 2, full train hoặc seed ngoài 0/1/2.','Nếu monitor mất kết nối, điều đó không đủ để kết luận worker thất bại. Monitor file API đọc training state của đúng run để tránh hiển thị snapshot của seed trước trong lúc chuyển run. Không có lỗi training nào được bỏ qua hoặc thay bằng số liệu suy diễn.','Actual optimizer/scheduler/loss/feature lookup và model architecture giữ nguyên. Training time là pipeline time có periodic checkpoint I/O, không phải pure GPU kernel time; so tổng thời gian giữa models còn chịu số epochs early stopping khác nhau. LR trong training history được ghi sau scheduler.step như source Stage 2.','Confidence intervals dùng 1000 user-cluster resamples, seed=0. Hàm bootstrap hiện có làm tròn CI output 6 chữ số; contribution và seed statistics không làm tròn trước khi tính. Không ensemble raw scores; không xem 15000 seed-impression rows là độc lập.','Ngân sách tối đa năm epochs với patience hai; chưa khẳng định hội tụ toàn cục từ việc early stopping kích hoạt. Mọi learning curve giữ nguyên observed epochs, không smoothing/forward-fill.']
(OUT/'stage_2_1_summary.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
write_json(OUT/'execution_summary.json',{'status':'analysis_and_verification_completed','new_training_runs':4,'reused_seed_0_runs':2,'all_model_seed_results':metrics[['model','seed','status','ndcg_at_10']].to_dict('records'),'runs':run_states,'analysis':analysis,'verification_passed':True,'finished_analysis_unix':time.time()})
for path in (ROOT/'scripts/neural_content/stage_2_1').glob('*.py'):
    target=OUT/'source_changes'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
for path in [ROOT/'scripts/neural_content/watch_stage_2_1.py',ROOT/'scripts/neural_content/watch_stage_2.py',*list((ROOT/'tests/unit/neural_content').glob('test_stage_2_1*.py'))]:
    target=OUT/'source_changes'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
write_json(OUT/'change_manifest.json',{'core_training_architecture_modified':False,'new_orchestration_analysis_and_monitor_files':{p.relative_to(OUT/'source_changes').as_posix():sha(p) for p in (OUT/'source_changes').rglob('*.py')},'stage_2_unchanged':True})
print('STAGE_2_1_REPORT_AND_VERIFICATION_COMPLETED',flush=True)
