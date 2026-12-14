import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

ROOT = Path('/content/recsys-hust')
OUT = ROOT / 'reports/neural_content/stage_2'
DRIVE = Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/stage_2')
sys.path.insert(0, str(ROOT))
from src.models.neural_content.checkpoint import sync_artifacts

def read(name, default=None):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else default

semantic = read('semantic_extraction_summary.json', {})
verified = read('semantic_cache_verification.json', {})
cache_root = ROOT / 'data/processed/mind_large/features/neural_content/semantic/qwen3_0_6b'
semantic['cache_size_bytes'] = sum(path.stat().st_size for path in cache_root.rglob('*') if path.is_file())
for value in semantic.get('fields', {}).values():
    value['newly_completed_news_per_second'] = value['newly_completed_items'] / value['wall_seconds']
    value['newly_encoded_nonempty_news_per_second'] = value['newly_encoded_nonempty_items'] / value['wall_seconds']
(OUT / 'semantic_extraction_summary.json').write_text(json.dumps(semantic, indent=2) + '\n')
benchmark = read('throughput_benchmark.json', {}).get('measurements', [])
selected = read('selected_training_config.json', {})
models = {}
for name in ['C00', 'C01', 'C06', 'C07', 'S04_raw', 'S04', 'S06']:
    result = read(name + '/validation.json')
    if result:
        models[name] = result
paired_path = OUT / 'paired_bootstrap_comparison.csv'
paired = list(csv.DictReader(paired_path.open())) if paired_path.exists() else []
overall = {(r['model'], r['baseline']): r for r in paired if r['slice'] == 'overall'}
def delta(new, old):
    row = overall.get((new, old))
    if not row:
        return 'Chưa có paired comparison hoàn tất.'
    return (f"Δ={float(row['absolute_delta']):+.6f} ({float(row['relative_improvement_percent']):+.2f}%), "
            f"95% CI [{float(row['ci_lower']):+.6f}, {float(row['ci_upper']):+.6f}], "
            f"{row['users']} users/{row['impressions']} impressions; "
            f"win/tie/loss={row['wins']}/{row['ties']}/{row['losses']}.")
safe = [r for r in benchmark if r['status'] == 'completed' and not r['reference_extra_features']]
fastest = max(safe, key=lambda r: r['training_impressions_per_second']) if safe else None
lines = ['# NCB-V2 — Kết quả Stage 2', '', 'Báo cáo từ execution thực tế. Không đánh giá Official Dev; không chạy Pilot 2/full training.', '']
lines += ['1. Full extraction: ' + ('hoàn tất' if all(verified.get(f, {}).get('completed_items') == 130379 for f in ['title', 'abstract']) else 'chưa xác minh đầy đủ') + '. Title/abstract FP16 [130379,1024]; missing abstract giữ mask/zero.',
          f"2. Extraction wall time: {semantic.get('wall_seconds')} giây, bao gồm các boundary sync trong extraction. Không bao gồm restore, tải model vào GPU và kiểm tra/sync cuối."]
for field, result in semantic.get('fields', {}).items():
    lines.append(f"   {field}: trước={result['previously_completed_items']}, mới hoàn thành={result['newly_completed_items']}, mới encode có text={result['newly_encoded_nonempty_items']}, {result['wall_seconds']:.3f}s, {result['newly_completed_items']/result['wall_seconds']:.2f} completed news/s.")
lines += [f"3. Lượt throughput nhanh nhất: {fastest['architecture']} {fastest['case']} {fastest['training_impressions_per_second']:.2f} impressions/s." if fastest else '3. Benchmark chưa hoàn tất.',
          f"   Pilot chọn {selected.get('case')}, batch {selected.get('batch_size')}, accumulation {selected.get('gradient_accumulation_steps')}; LR giữ 3e-4. B04/B05 tăng effective batch nên không chọn chỉ theo tốc độ. Các cửa sổ chỉ khoảng 2048 impressions; timing và utilization có biến động, chưa chứng minh ổn định nhiều phút.",
          f"4. Actual effective batch: {selected.get('actual_impressions_per_optimizer_update')} impressions/update.",
          '5. VRAM và utilization đo riêng trong throughput_benchmark.csv; allocated/reserved không phải toàn bộ driver memory. Bottleneck còn ở đọc dữ liệu/gather và overhead CPU; thêm VRAM không đảm bảo tăng tốc.']
if safe:
    lines.append(f"   Peak lớn nhất trong các lượt benchmark: allocated={max(r['peak_allocated_vram_mib'] for r in safe):.2f} MiB, reserved={max(r['peak_reserved_vram_mib'] for r in safe):.2f} MiB. Cache trên ổ đĩa={semantic['cache_size_bytes']/2**20:.2f} MiB; extraction peak allocated={semantic.get('peak_allocated_vram_mib')} MiB/reserved={semantic.get('peak_reserved_vram_mib')} MiB.")
for name in ['C01', 'C06', 'C07']:
    lines.append(f"6. {name} so C00: {delta(name, 'C00')}")
lines += ['7. Qwen raw so TF-IDF C00: ' + delta('S04_raw', 'C00'),
          '   Raw no-truncation: ' + delta('S04_raw_no_truncation', 'C00') + ' Raw mặc định H50, C00 không truncate. C00 còn có category/subcategory và weighting khác; so sánh này không cô lập riêng encoder.',
          '8. S04 so raw: ' + delta('S04', 'S04_raw') + ' S04 giữ kiến trúc cấu hình: projection/LayerNorm/dropout và learned empty-history prior; raw dùng zero-score fallback. Không quy toàn bộ chênh lệch cho projection ở cold users.',
          '9. S06 so S04: ' + delta('S06', 'S04') + ' S06 khởi tạo mới seed 0, dùng lại cùng title cache và thêm abstract/fusion.']
if models:
    best = max(models, key=lambda name: models[name]['project_metrics']['NDCG@10'])
    lines.append(f"10. Tốt nhất trong các model đã hoàn tất: {best}, NDCG@10={models[best]['project_metrics']['NDCG@10']:.9f}.")
positive = [f"{new} vs {old}" for (new, old), row in overall.items() if float(row['ci_lower']) > 0]
lines.append('11. CI overall hoàn toàn dương: ' + (', '.join(positive) or 'không có hoặc chưa đủ kết quả') + '. CI chứa 0 không được coi là cải thiện có ý nghĩa thống kê.')
for name in ['S04', 'S06']:
    status = read(name + '/experiment_status.json', {})
    history = OUT / name / 'training_history.csv'
    rows = list(csv.DictReader(history.open())) if history.exists() else []
    lines.append(f"12. {name}: {len(rows)} epochs, best epoch={status.get('best_epoch')}; đường cong lưu trong training_curves.csv/figures. Pilot tối đa 5 epochs và patience 2; một seed chưa chứng minh hội tụ hoặc ổn định qua nhiều lần train.")
lines += ['13. Chỉ cân nhắc Pilot 2 sau khi xem CI, cold/history slices và curves. Nếu neural chưa thắng đối chứng, kiểm tra projection/fallback/lịch học trước khi tăng dữ liệu. Không tự chạy bước tiếp theo.',
          '14. Trạng thái/lỗi kỹ thuật: xem background_status.json và *_execution.json. Khi thất bại, giữ checkpoint và cấu hình để resume; không đổi dataset, không âm thầm giảm batch.',
          '15. Drive: stage_2/semantic/qwen3_0_6b_full; checkpoints/S04 và S06; models/*; classical_artifacts/C07 nếu hoàn tất; reports/; handover/ncb_v2_stage_2_results.zip.',
          '', 'Project MRR@10 là first-hit truncated; Official MIND MRR là metric riêng. Inference timing trong CSV bao gồm pipeline đánh giá/export, không phải GPU kernel latency thuần. User bootstrap 1000 lần/95% CI không đo bất định training seed.', '']
(OUT / 'stage_2_summary.md').write_text('\n\n'.join(lines), encoding='utf-8')

checksums_unchanged = True
cache = ROOT / 'data/processed/mind_large/features/neural_content/semantic/qwen3_0_6b'
for field, value in verified.items():
    for filename, expected in value['manifest']['checksums'].items():
        digest = hashlib.sha256((cache / field / filename).read_bytes()).hexdigest()
        checksums_unchanged &= digest == expected
required_pairs = [('C01','C00'),('C06','C00'),('C07','C00'),('S04_raw','C00'),('S04','S04_raw'),('S04','C00'),('S06','S04'),('S06','C00'),('S06','C07')]
verification = {'models_completed': list(models), 'all_seven_models_completed': len(models) == 7, 'all_nine_required_pairs_completed': all(pair in overall for pair in required_pairs), 'semantic_array_checksums_unchanged_after_experiments': bool(checksums_unchanged), 'full_neural_training_run': False, 'pilot_2_run': False, 'official_dev_evaluated': False, 'training_seed': 0, 'sampling_seed': 42, 'source_base_commit': '2e761e6708c42ea8c381a848515ec2dc723ef856', 'background_state_at_packaging': read('background_status.json')}
(OUT / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
sync_artifacts(OUT, DRIVE / 'reports')
destination = ROOT / 'artifacts/neural_content/handover/ncb_v2_stage_2_results.zip'
destination.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and path.suffix.lower() not in ['.pt', '.pkl', '.npy']:
            archive.write(path, 'reports/neural_content/stage_2/' + str(path.relative_to(OUT)))
with zipfile.ZipFile(destination) as archive:
    assert archive.testzip() is None
digest = hashlib.sha256(destination.read_bytes()).hexdigest()
target = DRIVE.parent / 'handover' / destination.name
shutil.copyfile(destination, target)
assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
manifest = {'filename': destination.name, 'sha256': digest, 'bytes': destination.stat().st_size, 'crc_verified': True, 'drive_copy_verified': True, 'verification': verification}
destination.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
shutil.copyfile(destination.with_suffix('.manifest.json'), target.with_suffix('.manifest.json'))
print(json.dumps(manifest, indent=2), flush=True)
