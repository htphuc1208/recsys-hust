# NCB-V2 — First Colab T4 Readiness Run

Ngày 2026-12-07 (Asia/Bangkok). Các readiness stages A–G đã hoàn tất trên Tesla T4. Chưa chạy full extraction hoặc full training.

## Kết quả chính

| Câu hỏi | Kết quả execution |
|---|---|
| T4 chạy được Qwen 0.6B? | Có; pinned revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, FP16, embeddings 1024 chiều. |
| Lỗi FP16? | Không quan sát NaN/Inf trong các case đã chạy; tiny/real smoke đều 0 AMP skipped updates. Không suy rộng thành bảo đảm mọi workload. |
| Tốc độ extraction? | Title/Abstract riêng, length 128, batch 32: 72.51 news/s, 4549 tokens/s. |
| Batch extraction? | 32; giữ Title/Abstract riêng và max length 128; cả 12 cases finite/batch-consistent, 0 OOM. |
| Physical batch training? | Bắt đầu 4: đã chạy 5 optimizer updates thật. Batch 16 là stress lớn nhất đã thử, chưa xác định maximum hoặc ổn định dài hạn. |
| Peak full ranker architecture? | 849.96 MiB allocated ở H150/C300/B16/chunk64. PLM extraction peak được đo riêng; ranker dùng frozen cache. |
| Training throughput? | 16.97 impressions/s ở forward+backward+optimizer; 13.08 khi cộng đọc/gather/transfer. Progress end-to-end 2.42 với sync Drive mỗi step. |
| Chi phí Pilot/Full Train? | Bảng bên dưới chỉ ngoại suy từ 20 impressions/5 updates; không phải dự báo tin cậy hoặc lần chạy thực tế. |
| GPU resume? | Raw tensor bytes và training state khớp tuyệt đối, max parameter difference = 0. Chỉ xác minh deterministic CUDA protocol; chưa xác minh protocol mặc định không deterministic. |
| C00 Pilot NDCG@10? | 0.35983487; 5.000 fixed Pilot 1 Internal Validation impressions, all candidates. |
| Blocker trước full embeddings? | Không thấy blocker kỹ thuật ở các case đã thử. Cần cho phép riêng trước full extraction; độ ổn định phiên dài và chi phí thực tế chưa được xác minh. |
| Thay đổi source? | Không sửa implementation trong src/scripts/configs. Chỉ thêm execution configs, helper kiểm tra resume và reports/logs. |

## Môi trường và dữ liệu

Python 3.13.16; PyTorch 2.14.1+cu130; CUDA 13.0; Transformers 4.57.6. Giữ bộ CUDA PyTorch có sẵn; không cài lại CUDA.

Counts đã đối chiếu: official_train=2,232,748, internal_train=1,801,231, internal_validation=431,517, official_dev=376,471, official_test=2,370,727, catalog=130,379.
Các budget tiny/real_smoke/benchmark/pilot_1/pilot_2 đều qua checksum; selection hashes được đối chiếu với bản pre-GPU local trong data_verification.json. Official Test chỉ được đếm footer, không dùng labels/evaluation.

## Real smoke và bộ nhớ

Chỉ encode 13.159 IDs cho mỗi field. Cache có shape toàn catalog để giữ original item_idx nhưng completion bitmap chưa complete; không phải full extraction.
D256/layers2/H50/K4/FP16/20 negatives/B4/accumulation1: 5 updates thành công, thực tế 20 train impressions; validation đủ 500. Smoke metrics chỉ kiểm tra pipeline, không dùng kết luận chất lượng.

| H | Candidates | Batch | Chunk | Status | Peak allocated MiB |
|---:|---:|---:|---:|---|---:|
| 50 | 119 | 4 | 32 | completed, finite=True | 108.86 |
| 100 | 185 | 8 | 16 | completed, finite=True | 288.20 |
| 150 | 300 | 16 | 64 | completed, finite=True | 849.96 |

Peak là torch.cuda.max_memory_allocated, không phải tổng memory của driver/context. Các stress timings chỉ một lượt và khác workload; không suy ra maximum safe batch từ chúng.

## Ngoại suy thời gian, mỗi epoch

| Budget | Model compute phút | Pipeline không checkpoint phút |
|---|---:|---:|
| pilot_1 | 49.1 | 63.7 |
| pilot_2 | 196.4 | 254.9 |
| full | 1768.9 | 2295.4 |

Only 5 updates / 20 impressions; cold start included. These per-epoch component extrapolations exclude validation, checkpoint writes/sync, additional epochs, drift and interruptions; they are not measured pilot/full runs.
Full-catalog extraction được benchmark ngoại suy khoảng 30.0 phút cho 130.379 news, Title/Abstract riêng, length128/batch32; chưa thực thi. Không chọn length64 chỉ vì nhanh hơn.
Checkpoint sync chiếm 6.74s trong smoke vì sync mỗi step. Production default 1.000 optimizer steps/checkpoint khác protocol overhead này. Validation riêng mất 4.43s cho 500 impressions, gồm metric/bootstrap work.

## C00 fair Pilot baseline

NDCG@5=0.30035987; NDCG@10=0.35983487; NDCG@20=0.40864704; Recall@10=0.59185770; project MRR@10=0.30946746; official MRR=0.28149778; AUC=0.60905202.
Evaluation wall time 22.96s, 5.000 impressions; fit vocabulary đúng full Internal Train, không truncate history, giữ original fallback/tie protocol. Predictions JSONL có đủ 5.000 dòng.
Mốc Official Dev 0.39147 giữ nguyên. Không so trực tiếp để kết luận cải thiện/suy giảm; cũng không so C00 5.000 rows với neural smoke 500 rows như paired quality comparison.

## Phục hồi, lỗi hỗ trợ và giới hạn

GPU resume dùng deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8, TF32 tắt, cuDNN deterministic. So continuous 5 updates với stop2 + new Trainer + resume3; weights, optimizer, scheduler, scaler, RNG, sampler/cursor, counts và loss statistics khớp. Loại các trường wall-clock/throughput/session_start_samples khỏi so sánh training statistics; danh sách chi tiết trong JSON.
Drive persistence có checksums cho checkpoints, partial semantic cache, prepared splits/budgets, mappings, metadata và pinned HF snapshot; không copy authentication tokens. Raw/source ZIP được giữ ở handover. Có thể phục hồi prepared_data vào /content/recsys-hust/data và hf-cache vào /content/hf-cache để tránh chuẩn bị/tải lại.

- Initial 105 MiB single upload failed with Windows connection-aborted error 10053; 14 parts were uploaded, individually hashed, reassembled and SHA-256 verified.
- An earlier CLI WebSocket connection was lost; a later bounded retry succeeded without restarting the runtime.
- An unused project import in the initial data helper failed before preparation; it was removed.
- The standalone GPU resume helper initially could not import src; explicit project sys.path fixed it. Its failed attempt and full child traceback are retained.
- Tiny smoke emitted a torch_dtype deprecation warning and incidental TensorFlow CUDA warnings. All NCB execution used PyTorch CUDA; subsequent subprocesses disabled unused TF/Flax imports.
- README published-runtime examples differ from the actual observed Python 3.13.16 / PyTorch 2.14.1+cu130 runtime; existing CUDA PyTorch was retained.
- Windows CLI opened the Vietnamese finalization script with cp1252; invoking its Python with -X utf8 resolved decoding before any remote finalization code ran.

Chưa chạy full semantic extraction, full training, experiment sweep, C01/C06/C07, fine-tuning/LoRA, Qwen 4B, Hybrid/SASRec/BPR/P3 hoặc full Official Dev evaluation. Không commit/push. CPU suite 122 pass là mốc pre-GPU trước đó, không được báo thành một lần pytest mới.

Các commands/configs đã thực thi nằm trong execution_log.txt và configs/. ZIP kết quả chỉ chứa reports, logs, configs/verification; không chứa raw data, pretrained weights, checkpoints hoặc embeddings.
