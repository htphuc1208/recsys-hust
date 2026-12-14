# Báo cáo triển khai NCB-V2

Đây là bản triển khai ban đầu ngày 06/12/2026. Bản cập nhật pre-GPU mới nằm tại
[pre_gpu_audit.md](pre_gpu_audit.md) và [pre_gpu_verification.json](pre_gpu_verification.json).

Ngày: 06/12/2026. Đây là bàn giao source và chuẩn bị dữ liệu, không phải báo cáo
kết quả huấn luyện MIND. Không có NDCG MIND mới được tuyên bố.

## A. Repository

- Branch: `hieu/content-base`.
- Initial/current HEAD: `2e761e6708c42ea8c381a848515ec2dc723ef856`.
- Initial status: clean. Không commit, push, merge hoặc ghi đè checkpoint cũ.
- Bốn file cũ thay đổi: `.gitignore`, `pyproject.toml`, `uv.lock`,
  `src/models/registry.py`. Registry chỉ thêm hai alias cho adapter độc lập.
- File mới và trạng thái Git chi tiết: `repository_status.json`.
- Audit source: `source_audit.md`; inventory đọc 179 source/config/report/notebook
  hiện có ở `source_inventory.json`. ROADMAP CoG-News vẫn là roadmap; không trộn
  các thành phần CF/graph/P3 vào NCB-V2.

## B. Audit dữ liệu thực tế

| Split | News rows | Impressions | Users | Candidate occurrences | Positive labels |
|---|---:|---:|---:|---:|---:|
| Train | 101.527 | 2.232.748 | 711.222 | 83.507.374 | 3.383.656 |
| Dev | 72.023 | 376.471 | 255.990 | 14.085.557 | 574.845 |
| Test | 120.961 | 2.370.727 | 702.005 | 93.115.001 | Không có nhãn |

Union catalog **130.379 IDs**, thấp hơn mô tả tổng quát “khoảng 160k” của dataset;
báo cáo dùng đúng các file hiện có. Không có lỗi schema/JSON, raw content conflict,
candidate trùng trong một impression hoặc news referenced không có metadata.
Processed category/subcategory/title/abstract khớp raw ở cả ba split. Mapping gốc
liên tục từ 0 và không đổi.

Thiếu abstract: train **5.415**, dev **3.623**, test **6.703**. Không thiếu title,
category hoặc subcategory. Empty title-entity arrays: 26.053 / 18.734 / 30.950;
empty abstract-entity arrays: 25.482 / 18.677 / 30.377.

Có ít nhất một entity được cover bởi embedding: train **89.227/101.527 (87,88%)**,
dev **62.857/72.023 (87,27%)**, test **106.437/120.961 (87,99%)**. Unique entity
IDs theo split: 43.434 / 34.391 / 48.409. Chi tiết confidence/type/source coverage,
embedding norms/dimensions/NaN/Inf/duplicates và relation IDs ở JSON/CSV audit.
Không tìm thấy KG triples, không tạo relation edges.

History mean train/dev/test: **32,98 / 32,62 / 41,60**; p50 **19 / 19 / 25**;
p95 exact **110 / 109 / 137**. Candidate mean **37,40 / 37,41 / 39,28**;
p95 **118 / 119 / 124**. Empty histories **46.065 / 11.270 / 29.108**.
Raw history có duplicate và giao với candidates; giữ thông tin này trong audit,
model chỉ deduplicate theo lần xuất hiện mới nhất, không xóa candidate.

Tất cả phân phối có min/max/mean/population std/p25/p50/p75/p90/p95/p99 bằng
histogram đầy đủ, không reservoir sampling. Vì vậy một số quantile khác báo cáo
EDA cũ dùng xấp xỉ. Test click metrics là null, không coi unlabeled candidates là
negative hoặc suy ra test CTR.

Temporal train 09–13/11/2019: **1.801.231**; validation 14/11: **431.517**;
Dev 15/11 để cuối. Manifests xác nhận disjoint, chronological, zero duplicate
impressions. Internal fit scope gồm **97.165** items và **654.870** users. Không
fit vocabulary/normalization vào Dev/validation labels; history không được update
online. Manifests + arrays fit scope lưu ở `data/splits/neural_content/` (Git ignored).

## C. Kiến trúc và giới hạn thực tế

Đã triển khai frozen semantic caches; train-only metadata vocab; entity TransE,
type/source/confidence/offset/count và masks; shared/separate projections;
weighted/concat/gated/attention fusion; mean/recency/additive/self/multi-interest
user encoders; candidate interest/history attention; chunked matching; dot/cosine/
MLP; semantic title/abstract mean-max, metadata ratios và optional lexical features.
Time context mặc định off. Không có trainable user/news/entity ID embeddings.

Shapes: semantic `[B,L,E]`, candidate `[B,C,E]`, fused news D, interests `[B,K,D]`,
scores `[B,C]`. Base E=1024/D=256/K=4 có **2.355.554 trainable parameters** với
vocab hiện tại (category=20, subcategory=285, type=24, gồm reserved tokens).
CPU smoke E=D=32 có **71.666** parameters. Frozen PLM không được nạp vào ranker;
parameter count của encoder thật sẽ được ghi trong extraction manifest khi chạy.

Listwise đa positive và optional delta-NDCG LambdaRank/diversity có backward.
Trainer FP16 CUDA/FP32 CPU có clipping, accumulation và exact epoch-boundary
resume. Checkpoint optimizer/scheduler/scaler/RNG/config/dataset/cache identity đầy
đủ. Validation dùng all candidates. Inference adapter/export tương thích evaluator
và candidate mapping của project, inference pickle không chứa toàn bộ features.

Metadata và TransE features đã chuẩn bị cho toàn catalog. Pretrained semantic
cache thật chưa có. Entity label semantic 64D, relation GNN, raw-token fine-tuning,
LoRA, contrastive fine-tuning và full neural-stacking executor chưa triển khai.

## D. Experiment framework

Registry/config có C00–C07, S01–S08 và raw variants, N01–N08, U01–U09,
R01–R07, 16 ablations và F01–F05. Chưa chạy full experiments; không điền metrics,
runtime hoặc peak VRAM giả. Core: frozen semantic → news groups → user interest
→ ranking. Các config là điểm bắt đầu độc lập, chọn dần bằng internal validation.

Classical sparse features và grouped LightGBM có implementation; C07 mặc định
giới hạn train 5k/selection 1k impressions, không tự full fit. Neural score/features
export, weighted fusion và provenance guard có; temporal second-stage dataset/
OOF executor cho R07 chưa có. R05 dùng C07. F01 tương đương S06 frozen projection;
F02–F05 deferred, Qwen4B chưa benchmark. Architecture ablations phải train lại.

## E. Verification

Kiểm thử cuối: **88 passed, 0 failed, 0 skipped** gồm **40 NCB-V2** và **48
regression tests** liên quan Content-Based, features, metrics, bootstrap/slices,
registry/train và submission. Không ghi nhận pre-existing failure trong các test
đã chạy; chưa tuyên bố toàn bộ test suite của repository đã chạy.

CPU smoke: 100 news / 10 users / 32 train / 16 validation impressions, history
max 10 / candidates max 8 / semantic dimension 32. Forward/backward/optimizer,
save/load/evaluation/resume thành công; 4 optimizer updates qua hai epoch.
Metrics synthetic nằm trong smoke result, **không dùng làm kết quả MIND**.

Đã kiểm tra padding invariance, permutation equivariance, chunk equivalence,
all-masked history/entities, unknown news/category, multi-positive/all-negative/
all-positive losses, exact checkpoint resumed trajectory, cache interruption/resume,
vocabulary leakage và metric tính tay. CLI train→resume→evaluate→export được kiểm
thử với synthetic Parquet và evaluator hiện có.

LightGBM tiny fit chỉ 32 candidate rows/8 groups/4 trees. Có ba warnings của
LightGBM 4.7 (alias eval_at và deprecated eval_set); không phải test failures.
Package cài riêng `.ncb_deps/`; sandbox Windows hạn chế quyền đọc package cài từ
tiến trình elevated nên lần chạy tổng cuối dùng quyền đọc phù hợp. Không sửa test
để bỏ qua lỗi này; bài LightGBM thật đã pass. Dependencies/lock được cập nhật.

## F. Colab và artifacts

[README_NCB_V2_COLAB.md](../../README_NCB_V2_COLAB.md) chứa trọn thứ tự lệnh
mount/restore/install/preflight/audit/split/tiny/extract/train/resume/evaluate/
refit/export/Drive sync. Notebook T4 đã chuẩn bị, full extraction/training off.
Stage runner có 13 tên stage; stage_11 dừng vì fine-tuning deferred. Mỗi stage
chạy riêng, lưu log, checksum và input/output manifests; không tự chạy stage sau.

Source ZIP tại `artifacts/neural_content/handover/` để mang code chưa push sang
Colab. Dữ liệu raw/processed, split outputs và metadata store vẫn local, Git ignored;
phải chuyển riêng hoặc tạo lại từ dữ liệu đã có. Drive sync có checksum/size,
checkpoint boundaries và verify, không ghi từng batch lên Drive.

## G. Rủi ro và khác biệt còn lại

- Chưa xác minh Qwen/BGE/MiniLM/BERT inference thật, FP16 numerical stability,
  T4 VRAM hoặc throughput. Model card/API đã đọc, revisions đã ghim; code chỉ
  smoke bằng frozen synthetic encoder. T4 4B đặc biệt chưa được đảm bảo.
- GPU tiny dùng 20 trong 128 train rows đã chuẩn bị để giữ đúng 5 updates;
  64 validation/256 news vẫn đầy đủ. GPU resume kiểm tra load state; trajectory
  continued-resume được chứng minh trên CPU, chưa trên GPU.
- Không có mid-epoch exact resume; partial split preparation cần output mới.
- Empty-history metadata prior chỉ có nghĩa học được khi ranking MLP được bật.
- Classical entity cosine hiện dùng title entity mean; separate abstract entity
  TransE pooling có trong neural encoder, không có một classical cosine riêng.
- Fit vocab metadata giữ phạm vi internal train kể cả khi final refit official
  Train, lựa chọn bảo thủ để cache identity không đổi; unseen metadata dùng UNK.
- Existing project metrics là set-based; official metrics row-based. Dataset
  hiện không có duplicate candidates nhưng cần giữ khác biệt này khi đổi dữ liệu.
- Full evaluation hai pass, project adapter score từng impression có thể chậm.
  Beyond-accuracy hiện dùng coverage/Gini và slices từ evaluator; category diversity/
  long-tail exposure chưa có báo cáo bổ sung riêng cho NCB-V2.
- Bootstrap triển khai paired user comparison nhưng chưa chạy so sánh MIND vì
  chưa có predictions của NCB-V2; chưa có 3-seed mean/std hoặc confidence intervals thật.
- Source tests chạy trên Windows CPU/Python 3.14; Colab Linux/T4 chưa được thực thi.

## H. Xác nhận

Chưa chạy GPU/CUDA workload; chưa full neural/LightGBM training; chưa sinh full
semantic embeddings thật; chưa có NDCG NCB-V2 trên MIND; chưa thay đổi baseline
checkpoint/evaluation/raw dữ liệu; chưa commit/push. Xem `verification.json` để
phân biệt implemented/tested/prepared/deferred.

## Nguồn encoder đã kiểm tra

- [MIND](https://msnews.github.io/), [paper](https://aclanthology.org/2020.acl-main.331/),
  [schema](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news).
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): masked mean, normalize.
- [BGE model card](https://huggingface.co/BAAI/bge-large-en-v1.5): CLS, normalize.
- [BERT model card](https://huggingface.co/google-bert/bert-base-uncased): vanilla pretrained BERT;
  masked mean là lựa chọn baseline được ghi rõ trong cache.
- [Qwen 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) và
  [Qwen 4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B): last valid token, normalize.

Exact revision hashes trong `model_revisions.json`; không dùng mutable `main`.
