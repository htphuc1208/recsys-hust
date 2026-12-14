# NCB-V2 — Colab T4 handover

## Trạng thái thực thi 07/12/2026

First T4 run đã hoàn tất, gồm smoke, stress, GPU exact resume và C00 Pilot 1
NDCG@10 = 0.35983486630469913. Báo cáo tại `reports/neural_content/first_t4_run/`.
Stage 2 đã hoàn tất full title/abstract cache [130379,1024] FP16, xác minh checksum
và đồng bộ Drive; extraction thực tế 1784.555 giây. Có 143 CPU tests local và
95 CPU tests Colab đạt; 15 lượt benchmark GPU hoàn tất, chọn B03 batch64/accum1.
Các lượt benchmark không OOM, không AMP skipped updates; GPU score/gradient/dropout
RNG parity đạt. Runtime đầu bị ngắt trước khi train; đã khôi phục, xác minh toàn bộ
cache và prepared data trên T4 mới. **Stage 2 đã hoàn tất**, gồm raw H50/no-truncation,
S04, S06, C01/C06/C07, 9 paired comparisons bắt buộc cùng 2 so sánh bổ sung và ZIP.
S06 đạt NDCG@10 0.3762215985; S04 0.3743539706. C07/S04/S06 đều có CI chênh lệch
so C00 hoàn toàn dương; S06 so S04/C07 có CI chứa 0. Xem báo cáo Stage 2 để biết
slice, training curves và giới hạn của kết quả một seed.

Full cache: `MyDrive/RecSys-HUST/NCB_V2/stage_2/semantic/qwen3_0_6b_full/`.
Benchmark/configs nằm trong runtime cũ và kết quả benchmark/config được đồng bộ
ở `stage_2/` trên Drive. Runner và monitor đã chuẩn bị ở
`artifacts/neural_content/stage_2/tools/`. Job đã chạy tuần tự raw/S04/S06/C01/C06/C07,
paired analysis và đóng gói báo cáo. Kết quả ZIP đã lưu tại
`MyDrive/RecSys-HUST/NCB_V2/handover/ncb_v2_stage_2_results.zip` và
`artifacts/neural_content/handover/ncb_v2_stage_2_results.zip` trên máy local.
Giữ nguyên feature identity khi resume. Không chạy lại script A vốn kiểm tra cache
partial 13159 items.

Xem tiến độ từ PowerShell trong thư mục dự án (job chạy độc lập với chat):

```powershell
& .\artifacts\neural_content\tools\colab-cli\Scripts\python.exe -X utf8 .\scripts\neural_content\watch_stage_2.py --session ncb-t4 --interval 15
```

Monitor đọc file API, không thực thi code trong kernel; tự thử lại khi mất kết nối
và tự dừng khi job kết thúc. Ctrl+C chỉ dừng theo dõi. Bản monitor cũ dùng `colab
exec` có thể báo `RuntimeError: Connection was lost` khi WebSocket rớt; điều này
không dừng worker nền. `status=completed` mới có nghĩa toàn bộ chuỗi đã đạt;
`incomplete`/`failed` cần đọc log và trạng thái từng stage.

Phần dưới là hướng dẫn pre-GPU ban đầu, giữ để tham khảo; những câu “chưa chạy”
trong phần lịch sử không mô tả trạng thái cập nhật ở trên.

## Hướng dẫn pre-GPU ban đầu

Cập nhật 06/12/2026. Source đã kiểm thử CPU; **chưa chạy GPU, tải pretrained
weights, sinh semantic embeddings thật hoặc full training**. Chạy từng lệnh riêng,
đọc kết quả rồi chọn bước tiếp. Không auto-run 69 experiments.

## 1. Source và môi trường

Remote thật: `https://github.com/htphuc1208/recsys-hust.git`, branch
`hieu/content-base`, base commit `2e761e6708c42ea8c381a848515ec2dc723ef856`.
Source mới chưa push. Đưa `ncb_v2_pre_gpu_source.zip` và manifest đi kèm vào
`MyDrive/RecSys-HUST/NCB_V2/handover/`. ZIP không chứa dataset/model weights.

Mount Drive trong Python cell:

```python
from google.colab import drive
drive.mount('/content/drive')
PROJECT_DIR = '/content/recsys-hust'
DRIVE_PROJECT_DIR = '/content/drive/MyDrive/RecSys-HUST/NCB_V2'
DEVICE = 'cuda'
PRECISION = 'fp16'
RUN_FULL_TRAINING = False
RUN_FULL_EXTRACTION = False
```

Chọn Runtime → Change runtime type → T4 GPU. Terminal hoặc cell `%%bash`:

```bash
git clone --branch hieu/content-base https://github.com/htphuc1208/recsys-hust.git /content/recsys-hust
cd /content/recsys-hust
git checkout --detach 2e761e6708c42ea8c381a848515ec2dc723ef856
python - <<'PY'
import hashlib, json, pathlib, zipfile
root = pathlib.Path('/content/drive/MyDrive/RecSys-HUST/NCB_V2/handover')
archive = root/'ncb_v2_pre_gpu_source.zip'
manifest = json.loads(archive.with_suffix('.manifest.json').read_text())
assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest['sha256']
target = pathlib.Path('/content/recsys-hust').resolve()
with zipfile.ZipFile(archive) as z:
    for entry in z.infolist():
        assert target in (target/entry.filename).resolve().parents
    z.extractall(target)
    for entry in z.infolist():
        if entry.filename.endswith('.sh'):
            (target/entry.filename).chmod(0o755)
PY
python -m pip install -e '.[dev,neural-content]' -c configs/colab_ncb_constraints.txt
```

[Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html)
liệt kê runtime 2026.10 với Python 3.13/PyTorch 2.11. Runtime thực tế phải đọc bằng
preflight. Constraints giữ CUDA PyTorch sẵn có nếu thỏa `torch>=2.3` và ghim
Transformers 4.57.6; tránh `uv sync` làm thay bộ CUDA cài sẵn. Máy local đã test
Python 3.14.3/PyTorch 2.12.0+cpu; chưa thực thi Linux/T4. Shell scripts trong ZIP
được chuẩn hóa LF/POSIX mode.

## 2. Dữ liệu và fixed budgets

Dùng MIND đã có, không download lại. Copy một lần vào `/content` để không đọc
mỗi training batch qua Drive. Cần mappings, processed train/dev impressions,
raw news và entity files của train/dev/test; không cần pointwise CF tables.
Ví dụ dữ liệu Drive có layout `NCB_V2/data/` giống repository:

```bash
cd /content/recsys-hust
mkdir -p data/processed/mind_large data/raw/mind_large
rsync -a --ignore-existing /content/drive/MyDrive/RecSys-HUST/NCB_V2/data/processed/mind_large/mappings/ data/processed/mind_large/mappings/
for split in train dev; do
  mkdir -p "data/processed/mind_large/$split/impressions"
  rsync -a --ignore-existing "/content/drive/MyDrive/RecSys-HUST/NCB_V2/data/processed/mind_large/$split/impressions/" "data/processed/mind_large/$split/impressions/"
done
for split in train dev test; do
  mkdir -p "data/raw/mind_large/MINDlarge_$split"
  cp -n "/content/drive/MyDrive/RecSys-HUST/NCB_V2/data/raw/mind_large/MINDlarge_$split/news.tsv" "data/raw/mind_large/MINDlarge_$split/"
  cp -n "/content/drive/MyDrive/RecSys-HUST/NCB_V2/data/raw/mind_large/MINDlarge_$split/entity_embedding.vec" "data/raw/mind_large/MINDlarge_$split/"
done
python -m src.models.neural_content.cli prepare --device cpu --resume
python -m src.models.neural_content.cli prepare-budgets --config configs/experiment/neural_content/budgets/pilot_1.yaml --device cpu --modes tiny real_smoke benchmark pilot_1 pilot_2 --resume
```

Nếu đã chuyển artifacts hợp lệ, resume kiểm tra identity/checksum. Raw behaviors
và processed news chỉ cần thêm khi muốn chạy lại full data audit.

| Budget | Train | Validation |
|---|---:|---:|
| tiny | 128 | 64 |
| real_smoke | 1.000 | 500 |
| benchmark | 10.000 | 2.000 |
| pilot_1 | 50.000 | 5.000 |
| pilot_2 | 200.000 | 20.000 |
| full | 1.801.231 | 431.517 |

Subset dùng proportional strata theo ngày/history/candidates/click count, seed 42;
không islice các dòng đầu. Giữ toàn bộ positives/candidates, chỉ train loader mới
sample negatives. Các experiment so sánh dùng cùng files/checksums. Model seed
khác không đổi subset. Official Dev không dùng chọn mô hình.

## 3. GPU preflight

```bash
python -m src.models.neural_content.cli preflight --device cuda --output reports/neural_content/t4_preflight.json
```

Kiểm tra name/capability/VRAM, CUDA/PyTorch, RAM/disk và dependency versions.
Không có CUDA thì dừng. Dùng FP16; không mặc định BF16 hoặc FlashAttention 2.

## 4. Tiny GPU smoke

```bash
python -m src.models.neural_content.cli gpu-smoke --config configs/experiment/neural_content/tiny_gpu.yaml --device cuda --seed 0 --output artifacts/neural_content/tiny_gpu_pre_gpu_revision
```

Qwen thật encode 256 synthetic news, chuẩn bị 128/64 impressions. Train 20 rows
để giữ đúng 5 updates; validation 64. Kiểm tra finite/checkpoint/memory. Đây không
phải kết quả MIND. Dùng output mới khi chạy lại.

## 5. Semantic extraction benchmark

```bash
python -m src.models.neural_content.cli semantic-benchmark --config configs/experiment/neural_content/readiness/semantic_benchmark.yaml --device cuda --seed 0 --output reports/neural_content/t4_semantic_benchmark.json
```

1.000 articles; batch 16/32/64; length 64/128; title và separate title/abstract.
Báo news/s, tokens/s nếu có, peak VRAM, finite, consistency giữa batch sizes và
estimated full-catalog cost. OOM ghi đúng case; không báo batch 64 thành công
nhờ hạ ngầm xuống 32. Estimate không phải full run.

## 6. T4 real-data smoke

Chuẩn bị danh sách news IDs mà không nạp PLM:

```bash
python - <<'PY'
from src.models.neural_content.config import load_config
from src.models.neural_content.readiness import required_budget_items
required_budget_items(load_config('configs/experiment/neural_content/readiness/real_smoke.yaml'))
PY
```

Subset hiện tại cần **13.159** news IDs cho all candidates và history tối đa 50.
Sau khi xem benchmark và cho phép extraction subset, chạy riêng:

```bash
python -m src.models.neural_content.cli extract --config configs/experiment/neural_content/readiness/real_smoke.yaml --subset-budget --device cuda --resume
python -m src.models.neural_content.cli real-data-smoke --config configs/experiment/neural_content/readiness/real_smoke.yaml --device cuda --seed 0 --output reports/neural_content/t4_real_smoke.json
```

1.000 train/500 validation; D256, 2 Transformer layers, H50, 4 interests, FP16,
20 negatives. Cap 5 optimizer updates nên log processed rows riêng; không tuyên
bố đã train hết 1.000 rows. Validation dùng đủ 500 và all candidates. Partial cache
chỉ được dùng khi explicit required-items được cover.

## 7. T4 stress test

```bash
python -m src.models.neural_content.cli stress-test --config configs/experiment/neural_content/readiness/stress.yaml --device cuda --seed 0 --output reports/neural_content/t4_stress.json
```

Cases: H50/C119/B4/chunk32; H100/C185/B8/chunk16; H150/C300/B16/chunk64.
C119/C185 là Dev P95/P99, C300 là maximum đã thấy. Full news/entity groups,
candidate-to-history attention, forward/backward và full-candidate eval. Ghi
finite/OOM/VRAM/throughput. Ranker chưa train; synthetic impressions dùng real
content, không có NDCG MIND. Không chạy Cartesian sweep.

## 8. Full extraction — chỉ sau khi được phép

```bash
python -m src.models.neural_content.cli extract --config configs/experiment/neural_content/semantic/S06.yaml --device cuda --resume
python -m src.models.neural_content.cli verify --config configs/experiment/neural_content/semantic/S06.yaml
```

FP16 mmap, bitmap, original item_idx. Model/revision/text mode/pooling/normalization/
max length/text hash/preprocessing được kiểm tra, không chỉ dimension. Title đã
xong không encode lại. OOM giảm batch có log, không fallback full CPU. Masking và
reductions FP32 đã test CPU; GPU numerical stability chưa được xác minh.

## 9. C00/C01/C06/C07

```bash
python -m src.models.neural_content.cli prepare-lexical --config configs/experiment/neural_content/classical/C00.yaml --device cpu --resume
python -m src.models.neural_content.cli classical --config configs/experiment/neural_content/pilots/pilot_1/C00.yaml --variant C00 --device cpu --output reports/neural_content/C00_pilot_1_validation.json
python -m src.models.neural_content.cli prepare-lexical --config configs/experiment/neural_content/classical/C01.yaml --device cpu --resume
python -m src.models.neural_content.cli classical --config configs/experiment/neural_content/pilots/pilot_1/C01.yaml --variant C01 --device cpu --output reports/neural_content/C01_pilot_1_validation.json
python -m src.models.neural_content.cli prepare-lexical --device cpu --resume
python -m src.models.neural_content.cli classical --config configs/experiment/neural_content/pilots/pilot_1/C06.yaml --variant C06 --device cpu --output reports/neural_content/C06_pilot_1_validation.json
python -m src.models.neural_content.cli classical --config configs/experiment/neural_content/pilots/pilot_1/C07.yaml --variant C07 --device cpu --output reports/neural_content/C07_pilot_1_validation.json
```

C00 refit đúng exp05 trên internal-train: title .70/category .15/subcategory .15,
mean profile, L2/cosine, np.unique dedup, không truncate, zero fallback, stable sort.
Không dùng checkpoint/feature store đã fit ngày validation. Official Dev **0.39147**
là kết quả cũ; **C00 internal chưa có kết quả MIND**. Output có predictions JSONL để
paired bootstrap. C07 có memmapped features/group per impression nhưng LightGBM
vẫn cần RAM xây dataset; chưa chạy trên dữ liệu thật ở phiên triển khai.

## 10. S04_raw rồi S04 pilot_1

```bash
python -m src.models.neural_content.cli evaluate --config configs/experiment/neural_content/pilots/pilot_1/S04_raw.yaml --split validation --device cuda --output reports/neural_content/S04_raw_pilot_1_validation.json
python -m src.models.neural_content.cli train --config configs/experiment/neural_content/pilots/pilot_1/S04.yaml --device cuda --seed 0
```

Raw Title cosine không cần checkpoint, empty history giữ zero fallback. Projection
variant có học. Thứ tự ưu tiên trong `reports/neural_content/pilot_experiment_matrix.csv`:
C00 → C01 → C06 → C07 → S04_raw → S04 → S06 → N08 → U05 → U09 → R06 → R04.
Có benchmark/pilot_1/pilot_2 configs cho từng mục. Chọn bước tiếp dựa trên validation,
runtime và VRAM; không tự chạy tiếp. Fine-tuning/LoRA, 4B và stacking deferred.

## 11. Progress và exact mid-epoch resume

```bash
tail -n 5 artifacts/neural_content/S04_pilot_1/step_progress.csv
cat artifacts/neural_content/S04_pilot_1/training_state.json
python -m src.models.neural_content.cli train --config configs/experiment/neural_content/pilots/pilot_1/S04.yaml --device cuda --seed 0 --resume --checkpoint artifacts/neural_content/S04_pilot_1/last.pt
```

Log mỗi 100 optimizer attempts; global_step đếm update thật, skipped_amp_updates
riêng. Có processed/total/%, loss/LR/speed/memory. Checkpoint mỗi 1.000 updates sau
accumulation/scaler.update; lưu cursor, shuffle buffer, negative RNG, pending row,
global RNG, optimizer/scheduler/scaler, running statistics và processed count.
CPU đã kiểm chứng bitwise mid-epoch equality; **GPU exactness chưa xác minh**.

Giữ 3 step checkpoints, epoch/best/last riêng. Cần cùng precision/device/math
protocol, dataset và feature identity. Checkpoint v1 sẽ bị từ chối, không load weights
rồi giả làm full resume. Async prefetch tắt để không mất trạng thái hàng đợi.
Dynamic batching giới hạn padded work. Lookup dedup opt-in, không dedup neural
forward nên không đổi dropout semantics; fixture CPU nhỏ thấy chậm hơn nên default off.
Title-only không gather/transfer entities/category.

`benchmark_timings.json` tách reading/gathering/transfer/forward/backward/optimizer/
validation/sync. Bật `benchmark.synchronize_cuda: true` để có GPU wall timing chính
xác; real smoke đã bật. Default async timing không phải CUDA kernel time.

## 12. Export predictions và full validation

```bash
python -m src.models.neural_content.cli evaluate --config configs/experiment/neural_content/pilots/pilot_1/S04.yaml --checkpoint artifacts/neural_content/S04_pilot_1/best.pt --split validation --device cuda --output reports/neural_content/S04_pilot_1_validation.json
python -m src.models.neural_content.cli compare --baseline-predictions reports/neural_content/C00_pilot_1_validation.predictions.jsonl --new-predictions reports/neural_content/S04_pilot_1_validation.predictions.jsonl --output reports/neural_content/S04_vs_C00_pilot_1.json
python -m src.models.neural_content.cli evaluate --config configs/experiment/neural_content/pilots/pilot_1/S04.yaml --checkpoint artifacts/neural_content/S04_pilot_1/best.pt --split validation --full-validation --device cuda --output reports/neural_content/S04_full_internal_validation.json
```

Project/official metrics, AUC, slices/bootstrap dùng cùng scores trong một neural
pass. AUC loại single-class, ties dùng average ranks. Project MRR first-hit vẫn
khác official MRR mean over positives. Subset scope được ghi rõ; không dùng subset
NDCG như full validation. `evaluation.training_validation_budget: benchmark` dùng
fixed 2.000 validation rows khi train; chạy full validation để chọn checkpoint cuối.

Sau khi khóa kiến trúc/epochs, `refit` hỗ trợ full official Train theo fixed epochs.
`evaluate --split dev` yêu cầu `evaluation.configuration_locked: true`; không tuning
lại theo Dev. Training seeds 0/1/2 phải báo mean/std riêng với bootstrap user CI.

## 13. Sync Drive và phục hồi

Đặt `paths.drive_output` trong config cá nhân nếu muốn tự sync tại checkpoint
boundaries. Không ghi từng batch lên Drive. Sync thủ công:

```bash
python -m src.models.neural_content.cli sync --config configs/experiment/neural_content/pilots/pilot_1/S04.yaml --output /content/drive/MyDrive/RecSys-HUST/NCB_V2/checkpoints/S04_pilot_1
python -m scripts.neural_content.verify_artifacts /content/drive/MyDrive/RecSys-HUST/NCB_V2/checkpoints/S04_pilot_1
python - <<'PY'
from src.models.neural_content.checkpoint import sync_artifacts
sync_artifacts('data/processed/mind_large/features/neural_content', '/content/drive/MyDrive/RecSys-HUST/NCB_V2/features')
sync_artifacts('data/splits/neural_content', '/content/drive/MyDrive/RecSys-HUST/NCB_V2/splits')
sync_artifacts('reports/neural_content', '/content/drive/MyDrive/RecSys-HUST/NCB_V2/reports')
PY
```

Sync kiểm tra size/SHA256 và publish inventory cuối; automatic sync prune obsolete
step checkpoints ở thư mục đích được chỉ định. Restore đúng relative paths trong
`/content`, verify rồi resume, không copy lại dataset nếu đã có.

OOM training: chọn batch 8/4, điều chỉnh accumulation/history/chunk trong experiment
mới, chạy readiness lại. Đổi batch giữa chừng không được coi là exact resume.
Prefetch/batch encoder dedup/FlashAttention chưa bật. VRAM, stability và throughput
T4 chỉ có thể chốt sau khi thực thi các lệnh GPU trên.
