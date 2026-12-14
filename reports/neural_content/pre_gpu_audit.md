# NCB-V2 Pre-GPU Audit — 07/12/2026

Tiếp tục pipeline hiện có, không triển khai lại. Branch `hieu/content-base`, HEAD
`2e761e6708c42ea8c381a848515ec2dc723ef856` giữ nguyên. Working tree đã có source
NCB-V2 chưa commit từ task trước; các thay đổi đó được bảo toàn. Không chạy GPU,
download pretrained weights, full extraction, full training hoặc evaluation MIND mới.

## Lỗi đã xác nhận và sửa

| Vấn đề trước sửa | Thay đổi |
|---|---|
| FP16 matmul có thể trả Half, masking -1e9 overflow | Matching matmul/reduction nhạy cảm nằm trong autocast-disabled FP32; masked max all-masked trả zero |
| Zero learned prior với cosine có norm gần zero | Learned prior khởi tạo unit nonzero; normalization/cosine FP32 với eps=1e-4; raw cosine vẫn zero fallback |
| Clip error_if_nonfinite chặn dynamic scaling | Nonfinite AMP gradients được giữ để scaler skip/backoff; chỉ update thật tăng global_step; FP32 nonfinite vẫn fail |
| Norm FP32 có thể overflow dù gradient hữu hạn | Norm fallback FP64 cho trường hợp này, không biến gradient hữu hạn thành zero vì norm=Inf |
| C00 chỉ là reference chưa có fair executor | Scorer exp05/internal fit, không truncate history, prediction export và shared metric protocol |
| islice lấy đầu dataset ở classical fit | Fixed stratified budgets, seeded priority sampling, manifests/checksums |
| Chỉ checkpoint sau epoch | Exact optimizer-boundary serial iterator state, partial-epoch running statistics, retention và Drive pruning |
| Title-only vẫn gather entities/category | Gather theo active groups; semantic FP16 transfer, pinned/non-blocking tùy cấu hình |
| Hai neural passes và sklearn AUC mỗi impression | Một bộ scores, một sort; lightweight tie-aware AUC và project accumulator |
| Store chỉ pin mapping/dimension | Pin full expected semantic identity và independent catalog text hashes, vocabulary/lexical/dataset/config/protocol compatibility |

CPU đã tái hiện lỗi Half masking trước sửa. Tests mới cũng dùng CPU FP16 autocast,
all-masked history/entity, zero vectors và cosine backward. Đây không phải chứng
minh numerical stability trên GPU. AMP skipped-update test dùng CPU GradScaler,
không giả lập kết quả training T4.

## C00 fair baseline

`OriginalContentMatcher` dùng đúng vectorizer của source gốc: max title features
20.000, min_df=2, strip_accents=unicode, English stop words, sublinear TF, FP32;
category/subcategory one-hot handle_unknown=ignore. Fit chỉ trên 97.165 item indices
trong internal train. Mean từng feature → L2 profile → weighted cosine .70/.15/.15.
History dùng np.unique trên valid original indices, không last-K; fallback zero;
candidate order và stable tie-breaking giữ nguyên. Không thay đổi exp05 cũ.

Test so sánh bitwise scores với `ContentBasedRecommender` gốc dùng cùng fitted
matrices, kể cả duplicate/unknown history, history >50 và unknown candidates.
CLI có C00 internal preparation/evaluation, JSONL export và paired comparison.

- Official Dev exp05: **0.39147**, reference cũ.
- C00 internal validation/pilot: **chưa có kết quả MIND**; mới test synthetic.
- Neural pilot/full validation: **chưa có kết quả MIND**.

Không dùng feature store/checkpoint fit cả ngày internal validation cho baseline này.
Lexical artifacts kiểm tra mapping/train-scope/ngram; recency/history runtime được
đặt đúng config và nằm trong checkpoint compatibility.

## Progressive datasets đã chuẩn bị

| Budget | Train | Validation |
|---|---:|---:|
| tiny | 128 | 64 |
| real_smoke | 1.000 | 500 |
| benchmark | 10.000 | 2.000 |
| pilot_1 | 50.000 | 5.000 |
| pilot_2 | 200.000 | 20.000 |
| full | 1.801.231 | 431.517 |

Năm subsets thật đã tạo tại `data/splits/neural_content/budgets/seed_42/`; full dùng
split gốc. Strata: ngày, history bins 0/5/20/50/100, candidate bins 5/20/50/100/200,
positive-count bins 0/1/2. Largest-remainder allocation giữ proportional counts;
priority hash theo seed/impression lấy mẫu reproducible, không lấy prefix.
Giữ nguyên toàn bộ candidate/label rows; training negative sampling diễn ra sau đó.
Validation/test không sample negatives. Temporal split không đổi, không dùng Dev.

Arrow list-length/prefix-sum reductions tạo index nhỏ mà không convert mọi candidate
sang Python hoặc materialize candidate-level data. Subsets dùng chung index scan,
bounded heaps theo quota và Arrow take. Đã kiểm tra resume/checksum và tính đại diện
bằng tests synthetic; manifests của năm budgets thật cũng đã được verify khi resume.
Đổi model seed không đổi sampling seed 42. Tiny subsets không đảm bảo mọi rare stratum
đều có ít nhất một row; điều này được ghi rõ qua per-stratum quotas.

## Checkpoint/recovery và progress

Checkpoint chỉ tại optimizer boundary sau accumulation/scaler.update, không lưu
partial gradients. Lưu raw cursor, epoch, shuffle buffer, negative RNG, pending row
do token-limit look-ahead, batch sampler config, Python/NumPy/Torch/CUDA RNG,
optimizer/scheduler/scaler, early stopping, running loss/components, processed rows,
successful/attempted/skipped updates, data/cache/config và precision/device protocol.
Raw reader skip file/row groups trước cursor, không replay sampling prefix.

CPU test với dropout, negative sampling, shuffle và dynamic batching xác nhận
model/optimizer/scheduler bitwise như uninterrupted run, processed count đúng 64
qua hai epoch. Cursor test đi qua Parquet row-group boundaries, không mất/lặp row.
GPU exactness vẫn chưa được kiểm chứng; checkpoint v1 thiếu protocol sẽ bị từ chối.

Default checkpoint mỗi 1.000 update thật, giữ 3 step files; epoch/best/last riêng.
Drive sync prune obsolete step files trong explicit target, verify size/SHA256 và
publish inventory cuối. Có CPU test retention/restore verification. Logs theo attempts
ghi successful global_step và skipped_amp_updates riêng, cùng processed/total/%,
loss/LR/speed/memory. Validation/extraction/sync có progress. Timing tách reading,
gathering, transfer, forward/backward/optimizer/validation/sync. CUDA synchronized
timing là tùy chọn; async CPU wall timing không được gọi là CUDA kernel time.

## Feature store và CPU benchmark

Title-only không tạo entity/category/subcategory tensors. Chỉ active semantic
fields được load/gather. FP16 mmap có thể giữ Half tới GPU; CPU chuyển FP32 khi cần.
Pin/non-blocking được chuẩn bị cho CUDA, chưa benchmark T4. Lookup dedup chỉ giảm
đọc lặp rồi reconstruct các slot trước model, không share neural dropout masks.
Async prefetch và neural representation dedup chưa bật vì cần queue/RNG semantics
rõ ràng; config prefetch khác zero bị từ chối. Batching giới hạn padded work, chưa
thực hiện global length bucketing.

Synthetic CPU fixture E32/B8, 30 lần sau warmup:

| Gather | Median ms | Tensor bytes |
|---|---:|---:|
| All groups, FP32 | 0,876 | 279.840 |
| Title-only, FP32 | 0,289 | 16.080 |
| Title-only, FP16 + lookup dedup | 0,609 | 8.912 |

Lookup dedup chậm hơn title-only thường trên fixture này nên default **off**;
không kết luận nó nhanh hơn trên T4/E1024. Chi tiết và CPU pipeline phase timings
ở `pre_gpu_cpu_benchmark.json`. Không suy ra VRAM/throughput GPU từ số đo này.

## Evaluation và cache identity

Một neural pass cung cấp project metrics, official MIND metrics, slices, exposure
coverage/Gini, bootstrap và prediction export. Project definitions/no-positive
skip/unknown-user cluster convention được giữ; official MRR vẫn mean over positives.
AUC dùng average ranks cho ties, trả null khi single-class; tests khớp sklearn ở
nhiều candidate counts/multi-positive/ties. Test cùng synthetic rows xác nhận toàn
bộ rounded slices và beyond-accuracy bằng evaluator cũ; B4/16 rows chỉ 4 model calls.
Bootstrap buffers chỉ thu khi bật; history-slice statistics dùng sums/counts.

Fast validation dùng fixed budget, scope được ghi rõ. `--full-validation` đánh giá
internal validation đầy đủ bằng chính checkpoint đã chọn; không lặp inference để
đổi metric. Official Dev vẫn cần khóa config. No-positive rows được thống kê riêng.

Store nhận expected model/revision/mode/pooling/normalization/max length/dimension,
so text hash với catalog metadata độc lập và preprocessing identity cố định; cache
ngược encoder cùng dimension hoặc tự sửa identity_hash vẫn fail. Loaded mmap read-only.
Required-items manifest cho partial cache phải được cover; gather item chưa encode
sẽ fail. Checkpoint pin metadata vocabulary, semantic manifests, lexical SHA/ngram,
split roots, selected budget, architecture/training/precision/device/math protocol.

## T4 readiness và thứ tự ưu tiên

Đã chuẩn bị các command/config thực sự tồn tại: tiny GPU smoke, semantic benchmark
1.000 news (batches16/32/64, lengths64/128, title/separate), real smoke 1.000/500
với D256/layers2/H50/K4/FP16/20 negatives/cap5 updates, và ba stress cases
H50/C119/B4/chunk32; H100/C185/B8/chunk16; H150/C300/B16/chunk64.
Stress có full feature groups/history attention/backward/full candidates, ghi OOM.
Real smoke hiện cần **13.159** News IDs; chỉ danh sách này được tạo, chưa encode.

`pilot_experiment_matrix.csv` chuẩn bị C00→C01→C06→C07→S04_raw→S04→S06→N08→U05→U09
→R06→R04 với benchmark/pilot_1/pilot_2 configs, không tự chạy bước kế tiếp.
Fine-tuning/LoRA, Qwen 4B và neural stacking tiếp tục deferred. CPU mock đã test
benchmark batch consistency và GPU commands từ chối CPU; chưa chạy Qwen thật.

Colab guide đầy đủ: [README_NCB_V2_COLAB.md](../../README_NCB_V2_COLAB.md).
Published runtime/constraints đã review; thực tế CUDA package/hardware phải đọc từ
preflight trên Colab, không được coi là đã test cài đặt Linux. Source ZIP đã kiểm tra
CRC, relative paths, UTF-8 và shell LF/executable bits. Bản giải nén trên Windows
chạy được CLI và CPU smoke; toàn bộ model weights khớp bitwise với smoke gốc.
Chưa thực thi bản giải nén trên Linux hoặc T4.

## Verification, files và giới hạn

Kết quả cuối ở `pre_gpu_verification.json`, `fp16_cpu_test_results.json`,
`checkpoint_resume_verification.json` và JUnit `pre_gpu_tests.xml`.
**122 passed, 0 failed, 0 skipped**: 74 NCB-V2 và 48 baseline regression;
34 tests mới trong task này. Có 3 LightGBM warnings trong lần chạy cuối.
Danh sách file thay đổi so với đầu task: `pre_gpu_changed_files.json`.
Các lỗi missing imports phát hiện khi tích hợp tests mới đã được sửa; không đánh
nhầm là pre-existing failures. Baseline regression source/metrics không bị thay đổi.

Chưa xác minh T4 peak VRAM, FP16 GPU stability, GPU exact resume, Qwen consistency,
full-catalog extraction cost, Linux install hoặc performance. C07 full fit vẫn cần
benchmark RAM. Không có baseline/neural MIND metrics mới; không commit/push và không
ghi đè raw data, old checkpoints hoặc old evaluation results.

Nguồn review: [PyTorch AMP](https://docs.pytorch.org/docs/stable/notes/amp_examples),
[Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html).
