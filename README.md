# recsys-hust

A modular, reproducible, and production-ready Recommender System framework designed for academic research and production deployment.

## Features

- **Multi-Stage Pipeline**: Decoupled ingestion, feature engineering, candidate generation (retrieval), scoring (ranking), and diversity reranking.
- **Leakage-Free Splitting**: Global temporal and user-level leave-last-k-out splitters to prevent temporal data leakage.
- **Unified Model Abstraction**: Standardized `BaseRecommender` interface supporting baselines, collaborative filtering, sequential architectures (SASRec/GRU4Rec), and two-tower embeddings.
- **Rigorous Offline Evaluation**: Full top-$K$ ranking metrics (NDCG, Recall, HitRate, MRR) and beyond-accuracy metrics (Coverage, Gini inequality, Novelty).
- **Production Serving**: Fast, asynchronous REST API via FastAPI with Pydantic request/response validation and Docker support.

---

## Directory Structure

```text
recsys-hust/
├── configs/                      # Hierarchical YAML experiment configs
├── data/                         # Datasets (raw, interim, processed, splits)
├── src/
│   ├── common/                   # Global logger, seed, and file I/O utilities
│   ├── ingest/                   # Raw data downloaders and parsers
│   ├── features/                 # ID encoders, sparse matrices, sequence builders
│   ├── models/                   # Recommender architectures (baselines, CF, sequential, hybrid)
│   ├── evaluation/               # Ranking & beyond-accuracy metrics engine
│   ├── reranking/                # MMR, DPP diversity, and business constraint filters
│   ├── indexing/                 # FAISS vector indexing for ANN candidate retrieval
│   ├── serving/                  # FastAPI inference service & schemas
│   ├── train.py                  # CLI training entrypoint
│   └── evaluate.py               # CLI evaluation entrypoint
├── notebooks/                    # Exploratory analysis and benchmark plots
├── tests/                        # Unit and integration test suite
├── artifacts/                    # Model weights and FAISS vector index dumps
├── reports/                      # Visualizations and metric tables
├── Dockerfile                    # Containerization image
├── docker-compose.yml            # Deployment stack
├── Makefile                      # CLI shortcuts
└── pyproject.toml                # Project packaging & dependencies
```

---

## Quickstart

### 1. Installation

```bash
# Clone and enter the repository
git clone https://github.com/htphuc1208/recsys-hust.git
cd recsys-hust

# Install dependencies in editable mode
make install-dev
```

### 2. Prepare the MINDlarge data from ZIP files

Dataset files are intentionally not stored in GitHub. Obtain the official
`MINDlarge_train.zip`, `MINDlarge_dev.zip`, and `MINDlarge_test.zip` files, then
place and extract them into the following layout:

```text
data/raw/mind_large/
├── archives/                     # Optional: keep the original ZIP files here
│   ├── MINDlarge_train.zip
│   ├── MINDlarge_dev.zip
│   └── MINDlarge_test.zip
├── MINDlarge_train/
│   ├── behaviors.tsv
│   └── news.tsv
├── MINDlarge_dev/
│   ├── behaviors.tsv
│   └── news.tsv
└── MINDlarge_test/
    ├── behaviors.tsv
    └── news.tsv
```

PowerShell (Windows):

```powershell
New-Item -ItemType Directory -Force data/raw/mind_large/archives | Out-Null
# Copy the downloaded ZIP files into data/raw/mind_large/archives first.

Expand-Archive data/raw/mind_large/archives/MINDlarge_train.zip data/raw/mind_large/MINDlarge_train
Expand-Archive data/raw/mind_large/archives/MINDlarge_dev.zip data/raw/mind_large/MINDlarge_dev
Expand-Archive data/raw/mind_large/archives/MINDlarge_test.zip data/raw/mind_large/MINDlarge_test
```

Linux/macOS:

```bash
mkdir -p data/raw/mind_large/{archives,MINDlarge_train,MINDlarge_dev,MINDlarge_test}
# Copy the downloaded ZIP files into data/raw/mind_large/archives first.

unzip data/raw/mind_large/archives/MINDlarge_train.zip -d data/raw/mind_large/MINDlarge_train
unzip data/raw/mind_large/archives/MINDlarge_dev.zip -d data/raw/mind_large/MINDlarge_dev
unzip data/raw/mind_large/archives/MINDlarge_test.zip -d data/raw/mind_large/MINDlarge_test
```

Each extracted directory may also contain the embedding files supplied by MIND;
the current ingestion step requires `news.tsv` and `behaviors.tsv`. Convert all
available splits to chunked Parquet files with:

```bash
python -m src.ingest.mind --split all
```

MIND covers six weeks (12 October–22 November 2019), but the first four weeks
are represented through each user's click `history`, not as separate training
impressions. The released impression timeline is:

```text
12 Oct–08 Nov: click history used for user modeling
09 Nov–14 Nov: train impressions
15 Nov:        dev impressions (last day of week 5)
16 Nov–22 Nov: test impressions
```

See the [official MIND dataset introduction](https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md)
for the collection and split methodology.

The generated files are written to `data/interim/mind_large/`. If you only have
one ZIP file, extract it into its matching directory and replace `all` with
`train`, `dev`, or `test`. Add `--overwrite` when intentionally rebuilding an
existing output.

### 3. Explore the dataset (EDA)

After ingestion, generate summary tables and charts for every split:

```bash
python -m src.analysis.mind_eda --split all
```

Results are saved in `reports/mind_eda/` as `summary.json`, `summary.csv`, and
PNG charts for dataset size, history/candidate distributions, top news
categories, and impressions over time. For a quick smoke run before analyzing
the full MINDlarge dataset, limit each table to 100,000 rows:

```bash
python -m src.analysis.mind_eda --split all --max-rows 100000
```

When `--max-rows` is used, the JSON report marks the result as sampled. Run the
command without this option for the complete statistics. Use `--output-dir` to
choose another report location.

### 4. Build train-ready features

Convert the interim Parquet files into encoded model inputs:

```bash
python -m src.features.prepare_mind --split all
```

This writes the following leakage-safe outputs to `data/processed/mind_large/`:

```text
data/processed/mind_large/
├── manifest.json
├── mappings/
│   ├── users/                    # user_id -> user_idx, fitted on train only
│   └── items/                    # All catalog IDs, with seen_in_train flags
├── train/
│   ├── news/
│   ├── impressions/              # Encoded histories and ranking candidates
│   ├── positive_interactions/    # Clicks for popularity/CF models
│   └── pointwise/                # Positives plus sampled negatives
├── dev/
│   ├── news/
│   ├── impressions/
│   └── positive_interactions/
└── test/
    ├── news/
    └── impressions/              # No labels in the official MIND test split
```

By default, train pointwise data contains up to four negatives per positive.
Change this with `--negative-ratio`, for example:

```bash
python -m src.features.prepare_mind --negative-ratio 2 --overwrite
```

Users are fitted from train behaviors; a user first observed later receives
index `-1`. News IDs and metadata are not labels, so every available catalog is
indexed and each article gets a distinct `item_idx`. The `seen_in_train` fields
and `*_seen_in_train_mask` lists identify cold-start articles for collaborative
models. An item receives `-1` only if it is referenced by a behavior row but is
missing from every available news catalog. The generated `manifest.json`
reports both unmapped and unseen-in-train rates.

All files under `data/raw/`, `data/interim/`, `data/processed/`, and
`data/splits/`, as well as common archive formats, are ignored by Git. You can
confirm this before committing with `git status`.

### 5. Run Tests

```bash
make test
```

PowerShell (Windows), dùng backend vẽ biểu đồ không cần Tcl/Tk:

```powershell
$env:MPLBACKEND = "Agg"
python -m pytest tests -q
```

### 6. Run Recommendation Serving API

#### 6.1. Chuẩn bị môi trường PowerShell

Chạy tại thư mục gốc dự án. Thay đường dẫn nếu checkout ở vị trí khác:

```powershell
cd D:\RecSys\recsys-hust
.\.venv\Scripts\Activate.ps1
```

Nếu terminal đã hiện `(.venv)` thì môi trường đã được kích hoạt. Khi cài trên
máy mới, tạo môi trường bằng `python -m venv .venv` trước bước kích hoạt. Cài
thư viện phục vụ API và kiểm thử khi cần:

```powershell
python -m pip install -e ".[dev,serving]"
```

#### 6.2. Chuẩn bị serving bundle

API mặc định nạp bundle tại `artifacts/serving/current/`, theo cấu hình
`configs/serving/mind_production.yaml`. Cần đầy đủ manifest, model, mappings,
features và indexes được khai báo trong bundle. Dataset, checkpoint và serving
bundle không được lưu trong Git.

**Nếu máy đã có bundle hợp lệ thì chuyển sang bước 6.3.** Kiểm tra manifest:

```powershell
Test-Path artifacts/serving/current/manifest.json
```

Nếu chưa có bundle, cần checkpoint Hybrid đã huấn luyện, mappings và content
features tương ứng, sau đó chạy:

```powershell
python -m src.indexing.build_bundle `
    --checkpoint artifacts/checkpoints/exp10_mind_hybrid_hybrid.pkl `
    --users-mapping data/processed/mind_large/mappings/users `
    --items-mapping data/processed/mind_large/mappings/items `
    --output-dir artifacts/serving/current `
    --model-version exp10-hybrid
```

Thêm `--overwrite` khi chủ động muốn xây lại bundle đang có. Bundle Hybrid chứa
ranker, popularity fallback và các index collaborative, sequential, content
tương ứng với những nhánh hiện có của model.

#### 6.3. Chạy API và giao diện trực tiếp trên Windows

**Terminal 1:**

```powershell
python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

Giữ terminal này chạy và chờ dòng `Application startup complete.`. Mở:

| Địa chỉ | Chức năng |
|---|---|
| http://127.0.0.1:8000/ | Giao diện web, chọn người đọc mẫu và lấy gợi ý |
| http://127.0.0.1:8000/docs | Swagger để thử API |
| http://127.0.0.1:8000/health | Kiểm tra tiến trình hoạt động |
| http://127.0.0.1:8000/ready | Kiểm tra bundle đã được nạp thành công |

`/ready` cần trả HTTP 200 và phiên bản model trước khi chạy benchmark. Nếu trả
503, xem lỗi nạp bundle trong terminal server. Dừng server bằng **Ctrl+C**.

Với môi trường có Make, các lệnh tương đương là:

```bash
make build-serving-bundle MODEL_VERSION=exp10-hybrid
make serve
```

Makefile mặc định đóng gói checkpoint Hybrid; có thể đổi model bằng biến
`SERVING_CHECKPOINT`. Chỉ chạy bước build khi cần tạo hoặc cập nhật bundle.

#### 6.3.1. Sử dụng giao diện web

Tóm tắt nhanh (PowerShell, tại thư mục gốc dự án):

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
# Chờ "Application startup complete." rồi mở http://127.0.0.1:8000/
```

Ngoài serving bundle (bước 6.2), giao diện cần dữ liệu đã xử lý trong
`data/processed/mind_large/{dev,train}/news` và `.../impressions` để hiển thị
tiêu đề, tóm tắt bài viết và lịch sử của các người đọc mẫu. Thiếu dữ liệu này
thì gợi ý vẫn chạy nhưng bài viết chỉ hiện mã `N...`.

Cách dùng:

1. **Chọn người đọc** ở cột trái. Mỗi hồ sơ là lịch sử đọc thật từ MIND;
   chọn *Người đọc mới* để xem gợi ý cho người chưa có lịch sử (cold start).
   Nút *Tự nhập hồ sơ của bạn* cho phép nhập mã người đọc và/hoặc danh sách mã
   bài đã đọc (`N98178, N88753, ...`).
2. **Xem bảng tin**: mỗi thẻ bài có chuyên mục, thứ hạng và lý do được gợi ý.
   Lọc theo chuyên mục bằng các nút phía trên danh sách; bấm vào thẻ để đọc
   tóm tắt và mở bài gốc.
3. **Thay đổi sở thích**: bấm *Đánh dấu đã đọc* để thêm bài vào lịch sử (hoặc
   bấm `×` ở cột trái để bỏ bớt), rồi bấm *Cập nhật ngay* để thấy gợi ý thay
   đổi. Đổi *Số bài* hoặc công tắc *Ẩn bài đã đọc* sẽ tự lấy lại gợi ý.

Nút *Hướng dẫn* ở góc trên mở lại phần giải thích các bước; *Thông số kỹ thuật*
ở chân trang hiển thị phiên bản model, chiến lược, độ trễ và JSON phản hồi của
lượt gợi ý gần nhất.

Khi chỉnh sửa giao diện (`src/serving/static/`), file được phục vụ trực tiếp
nên chỉ cần tải lại trang bằng **Ctrl+F5**; dùng `make serve-dev` (thêm
`--reload`) nếu sửa cả code Python.

#### 6.4. Chạy HTTP benchmark

**Terminal 2:** mở terminal mới trong khi Terminal 1 vẫn chạy server:

```powershell
cd D:\RecSys\recsys-hust
.\.venv\Scripts\Activate.ps1

Invoke-RestMethod http://127.0.0.1:8000/ready
```

Tạo bộ request từ dữ liệu Dev đã xử lý; bước này cần
`data/processed/mind_large/dev/impressions/`:

```powershell
python -m src.serving.benchmark_payloads
```

Lệnh tạo mặc định 2.000 payload tại
`data/processed/mind_large/benchmark/serving_payloads.jsonl`, gồm user ID và
history thật. Cấu hình benchmark hiện tại đọc file này để chạy cả retrieval và
ranker cho các request có user được mapping.

Để đo thêm RAM/CPU của server chạy trực tiếp trên Windows, lấy PID từ log
**Terminal 1**, ví dụ:

```text
Started server process [12345]
```

Nhập PID thực tế rồi chạy benchmark trong Terminal 2:

```powershell
$servingProcessId = [int](Read-Host "Nhap PID tu dong Started server process")
python -m src.serving.benchmark --config configs/benchmark/serving.yaml --server-pid $servingProcessId
```

PID thay đổi mỗi lần khởi động lại server. Nếu `Get-NetTCPConnection -LocalPort
8000 -State Listen` không tìm thấy listener dù `/ready` trả 200, dùng PID từ log
như trên. Biến PID rỗng sẽ gây lỗi `--server-pid: expected one argument`.

Nếu chỉ cần latency, throughput và fallback, chạy không truyền PID:

```powershell
python -m src.serving.benchmark --config configs/benchmark/serving.yaml
```

Theo `configs/benchmark/serving.yaml`, benchmark chạy concurrency **1, 5, 10, 20**,
mỗi mức **30 giây**, sau bước warmup. Kết quả gồm p50/p95/p99 latency, RPS,
error rate và fallback rate tại **`reports/benchmarks/serving.json`**. Chạy lại
sẽ ghi đè file này. Các trường tài nguyên là `null` khi không truyền PID; số đo
GPU phụ thuộc khả năng đọc `nvidia-smi`.

Với Make, dùng `make benchmark-serving SERVER_PID=<pid>`; target này tự tạo
payloads nếu file chưa tồn tại.

Đánh giá candidate recall trên Dev bằng:

```powershell
python -m src.indexing.evaluate_retrieval --config configs/serving/mind_production.yaml
```

#### 6.5. Chạy bằng Docker

Chạy trực tiếp bằng `.venv` ở bước 6.3 không cần Docker. Nếu muốn chạy container,
mở **Docker Desktop** và chờ engine sẵn sàng. Dừng server Windows bằng Ctrl+C
để giải phóng cổng 8000, rồi chạy tại thư mục gốc dự án:

```powershell
docker compose up --build
```

Docker Compose mount thư mục `artifacts/` trên máy vào container; vẫn cần bundle
đã chuẩn bị ở bước 6.2. Mở http://localhost:8000/ và kiểm tra
http://localhost:8000/ready sau khi container khởi động.

Benchmark HTTP từ Windows vẫn dùng lệnh ở bước 6.4 **không truyền
`--server-pid`**. PID Python trong container không phải PID của tiến trình server
Windows; phần đo tài nguyên bằng `psutil` của benchmark cần chạy trong cùng môi
trường với server.

Dừng container bằng Ctrl+C trong terminal chạy Compose, hoặc:

```powershell
docker compose down
```

## CoG-News roadmap: temporal protocol, audit fixes and new algorithms

Architecture overview (Vietnamese, with references): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Status, numbers and what still needs a GPU: [reports/cog_news_progress.md](reports/cog_news_progress.md).

```bash
# 1. Sub-Train (09-13/11) / Temporal Val (14/11); Dev (15/11) stays the offline test
python -m src.features.temporal_split

# 2. Branches trained on Sub-Train only
python -m src.train --config configs/experiment/temporal/exp04t_mind_bpr_subtrain.yaml
python -m src.train --config configs/experiment/temporal/exp05t_mind_content_subtrain.yaml

# 3. Gates trained on Temporal Val (old hybrid with real training, then CA-Gate)
python -m src.train --config configs/experiment/temporal/exp10t_mind_hybrid_gate.yaml
python -m src.train --config configs/experiment/temporal/exp14t_mind_cagate.yaml

# 4. Paired significance test between any models on identical Dev impressions
python -m src.evaluation.compare_models \
  --model content=artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl \
  --model cagate=artifacts/checkpoints/exp14t_mind_cagate_ca_gate.pkl \
  --reference content --sample-size 50000

# 5. Static P3 vs UA-P3 Pareto (select on Val, report on Dev)
python -m src.reranking.evaluate_uap3 \
  --checkpoint artifacts/checkpoints/exp05t_mind_content_subtrain_content_based.pkl \
  --impressions data/processed/mind_large/temporal/val/impressions \
  --train-interactions data/processed/mind_large/temporal/subtrain/positive_interactions

# 6. CoG-News: CPU pipeline check, then the GPU run
python -m src.models.cog_news.data            # item_first_seen.npy (PP-Rec recency, label-free)
python -m src.models.cog_news.train --config configs/experiment/exp13s_mind_cog_news_cpu.yaml
python -m src.models.cog_news.train --config configs/experiment/exp13_mind_cog_news.yaml
# ... or on a Kaggle T4 (needs KAGGLE_API_TOKEN in .env and the private data dataset):
python scripts/kaggle/push_cognews.py --mode smoke      # ~10 min environment check
python scripts/kaggle/push_cognews.py --mode full       # time-budgeted full run
python scripts/kaggle/push_cognews.py --mode full --download   # outputs -> artifacts/kaggle/full

# 7. Error analysis and the clean source ZIP
python -m src.analysis.error_analysis --checkpoint artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl
python scripts/package_source.py --output dist/recsys-hust-source.zip
```

Serving: requests accept `"diversify": true` (online P3/UA-P3 when the bundle was built with
`--news-paths/--train-interactions`); unknown users that send a history are ranked
(`cold_user: true`, not degraded). `configs/serving/*.yaml` may set `request_deadline_ms`,
`rank_max_inflight` and `reranking.method: ua_p3`.

## Matrix Factorization

Phần Matrix Factorization nằm trong một package riêng:

```text
src/models/matrix_factorization/
├── __init__.py
├── model.py       # Kiến trúc mô hình
├── data.py        # Đọc và xáo trộn pointwise train data
├── train.py       # Huấn luyện, checkpoint, resume, chọn best epoch
└── evaluate.py    # Đánh giá warm-start trên MIND dev
```

Train mới 3 epoch:

```bash
python -m src.models.matrix_factorization.train --epochs 3
```

Chạy tiếp 3 epoch từ một checkpoint:

```bash
python -m src.models.matrix_factorization.train \
  --resume artifacts/checkpoints/matrix_factorization/epoch_003.pt \
  --epochs 3
```

Đánh giá checkpoint tốt nhất trên toàn bộ dev:

```bash
python -m src.models.matrix_factorization.evaluate
```

Checkpoint được tách riêng theo model:

```text
artifacts/checkpoints/matrix_factorization/
├── epoch_001.pt
├── epoch_002.pt
├── epoch_003.pt
├── best.pt
└── history.csv
```

Đánh giá hiện tại là warm-start: bỏ qua user mới và item chưa xuất hiện trong train. Các chỉ số được tính theo từng impression gồm MRR, HitRate@5, HitRate@10, Recall@5, Recall@10, NDCG@5 và NDCG@10. MIND test chính thức không có labels nên không thể tính trực tiếp các chỉ số ranking trên máy.

## BPR

Phần BPR nằm trong một package riêng và dùng trực tiếp pointwise train data đã được sampling khi chuẩn bị MIND:

```text
src/models/bpr/
├── __init__.py
├── model.py       # Kiến trúc BPR-MF
├── data.py        # Gom impression và tạo (user, positive, negative)
├── train.py       # Huấn luyện, checkpoint, resume, chọn best epoch
└── evaluate.py    # Đánh giá warm-start trên MIND dev
```

BPR không sampling thêm negative từ toàn bộ catalog. Trong mỗi impression, các negative đã có trong `train/pointwise` được dùng đúng một lần và được phân đều cho các positive.

Train mới 3 epoch:

```bash
python -m src.models.bpr.train --epochs 3
```

Chạy tiếp 3 epoch từ một checkpoint:

```bash
python -m src.models.bpr.train \
  --resume artifacts/checkpoints/bpr/epoch_003.pt \
  --epochs 3
```

Đánh giá checkpoint tốt nhất trên toàn bộ dev:

```bash
python -m src.models.bpr.evaluate
```

Checkpoint BPR được lưu riêng:

```text
artifacts/checkpoints/bpr/
├── epoch_001.pt
├── epoch_002.pt
├── epoch_003.pt
├── best.pt
└── history.csv
```

BPR dùng cùng cách đánh giá warm-start và cùng các hàm metric với Matrix Factorization: MRR, HitRate@5, HitRate@10, Recall@5, Recall@10, NDCG@5 và NDCG@10. `best.pt` được chọn theo NDCG@10 trên dev.
