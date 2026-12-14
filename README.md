# RecSys HUST — `PLM-MINER + UA-P3 + FAISS Serving` (IT 4613)

Hệ thống gợi ý tin tức **end-to-end**, nhận thức bài lạnh (*cold-start*), tái xếp hạng có trách nhiệm và phục vụ trực tuyến gọn nhẹ trên bộ dữ liệu **Microsoft MIND Large** (`130,379` bài báo · `2.23M` Train · `376K` Dev · `2.37M` Test impressions).

> - **Tài liệu kiến trúc chi tiết & tham khảo:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
> - **Báo cáo đồ án IT4613:** [PDF](reports/IT4613_BaoCao_RecSys_HUST.pdf) · [LaTeX](reports/latex/DoAn.tex)
> - **Kho lưu trữ phiên bản trước (v1 — `CoG-News + CA-Gate`):** [archive/v1_cog_news_cagate/README_ARCHIVE.md](archive/v1_cog_news_cagate/README_ARCHIVE.md)

---

## 1. Tổng quan kiến trúc hiện hành

Kiến trúc trên nhánh `main` được tinh gọn thành một pipeline duy nhất, rõ ràng từ dữ liệu tới phục vụ trực tuyến:

1. **Mô hình chính — `PLM-MINER` v2** ([src/models/plm_miner/](src/models/plm_miner/)):
   - **News Encoder (`BAAI/bge-base-en-v1.5`):** đọc đa trường `[CAT] category / subcategory [TITLE] title [ABS] abstract` (tối đa `96` token), mở khóa fine-tune 2 lớp Transformer trên cùng (cache chính xác 10 lớp dưới đóng băng), gộp bằng *Additive Attention Pooling* và chiếu về vector `256` chiều; lưu thêm trọng số delta `news_encoder_trainable.pt` (~30 MB) để mã hóa bài mới sau triển khai.
   - **User Encoder (`MINER` Multi-Interest + Recency + CAUM):** trích xuất `K = 16` sở thích bằng *Poly-Attention* có *Category-Aware Weighting* và *Recency Embedding* (độ mới lịch sử đọc), kết hợp *Candidate Cross-Attention (CAUM)* đối sánh trực tiếp bài ứng viên với lịch sử đọc, *Disagreement Regularization* (`0.4`), *Content Prior Bias* và huấn luyện bằng **strict impression negatives (`npratio = 4`, tắt in-batch negatives)**.
   - **Huấn luyện GPU và suy luận CPU:** sau khi huấn luyện, bộ mã hóa bài tạo bảng vector `130,379 × 256`. Đánh giá Dev/Test và API dùng bảng vector đã tính sẵn cùng bộ mã hóa sở thích trên CPU (~3.4 ms / 200 ứng viên).
2. **Tái xếp hạng có trách nhiệm — `UA-P3`** ([src/reranking/user_adaptive.py](src/reranking/user_adaptive.py)):
   - Tái xếp hạng greedy trên top-K để cân bằng **Relevance**, **Category Diversity**, **Long-Tail Novelty** và **Category Calibration ($C_{\text{KL}}$)**, tự động điều chỉnh cường độ đa dạng theo *entropy chuẩn hóa* lịch sử đọc có làm mịn Bayesian cho lịch sử ngắn (`entropy_shrinkage = 5.0`), đối chiếu trực tiếp với `Static P3`, `MMR` và `Calibrated-only` (Steck 2018).
3. **Online Serving 2 tầng gọn nhẹ** ([src/indexing/](src/indexing/), [src/serving/](src/serving/)):
   - **Stage 1 (Retrieval):** **1 chỉ mục FAISS chính xác duy nhất** (`IndexIDMap2(IndexFlatIP)` cho trọn `130,379 × 256d` bài kể cả bài lạnh) truy vấn theo **Top-4 Multi-Interest** kết hợp nguồn **Popular fallback**, trộn bằng **RRF** (`k = 60`).
   - **Stage 2 (Ranking):** `PLM-MINER` CPU ranker chấm lại **top-200 ứng viên** (loại bỏ nút thắt 800 → 50), gắn dẫn chứng bài lịch sử khớp mạnh nhất (`matched_history_news_id`), bảo vệ bởi timeout + `BoundedSemaphore` circuit breaker và deadline toàn request (`300 ms`).
   - **Stage 3 (Tùy chọn):** `UA-P3` trực tuyến khi client gửi `"diversify": true`, kèm API FastAPI và Web UI tương tác.

---

## 2. Kết quả thực nghiệm trên Full Dev (`376,471` impressions)

Giao thức hai giai đoạn (**Option B**) dùng **Temporal Val (14/11)** để chọn siêu tham số và bước tối ưu trước khi refit trên **Full Train (09–14/11)** (không nhìn Dev trong suốt quá trình huấn luyện). Số liệu dưới đây đo trực tiếp trên **Full Dev (15/11)** từ `reports/metrics/*_dev.json`:

| Thí nghiệm | Mô hình | Dữ liệu huấn luyện | NDCG@10 | Recall@10 | MRR@10 | AUC | MRR | Catalog-Cold NDCG@10 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `exp00` | Random | — | 0.2872 | 0.5243 | 0.2269 | — | — | — |
| `exp02` | ItemKNN | Full Train (`3.38M` clicks) | 0.2907 | 0.5269 | 0.2314 | — | — | — |
| `exp03` | Matrix Factorization (BCE) | Full Train *(giới hạn `500K` mẫu)* | 0.2929 | 0.5354 | 0.2337 | — | — | — |
| `exp01` | Popularity | Full Train (`3.38M` clicks) | 0.3079 | 0.5557 | 0.2439 | — | — | — |
| `exp05` | ID-SASRec (50K) | Full Train *(giới hạn `50K` mẫu)* | 0.3106 | 0.5555 | 0.2511 | — | — | 0.2617 |
| `exp04` | BPR-MF | Full Train (`16.15M` pointwise) | 0.3572 | 0.6152 | 0.2947 | — | — | 0.2934 |
| `exp05` | Content-Based | Full Train (`b4`, trọng số chọn trên Temporal Val) | 0.39365 | 0.63705 | 0.33915 | — | — | **0.51241** |
| `exp05b` | Content + Popularity | Full Train (`b4` + số lượt nhấp) | 0.39417 | 0.63807 | 0.33949 | — | — | 0.50952 |
| `exp05c` | ID-SASRec (Full) | Full Train (`3.38M` clicks — GPU L40S) | 0.39504 | 0.64928 | 0.33752 | 0.64001 | 0.30422 | 0.27899 |
| `exp06` stage 1 | PLM-MINER v2 (Sub-Train) | Sub-Train (`2.71M` clicks, best step `35,000`) | 0.43117 | 0.68962 | 0.37299 | 0.68366 | 0.33409 | 0.46093 |
| **`exp06` refit** | **PLM-MINER v2 (BGE-base + Recency + CAUM)** | **Full Train (`3.38M` clicks, khóa `43,658` bước)** | **0.44167** | **0.70590** | **0.38136** | **0.69728** | **0.34100** | 0.45832 |

- **Kiểm định thống kê Paired Bootstrap (`20,000` Dev impressions, `1,000` resamples gom cụm theo user — [compare_plm_miner_vs_content.json](reports/metrics/compare_plm_miner_vs_content.json)):** `PLM-MINER v2 Refit` vượt `Content + Pop` (`exp05b`) có ý nghĩa thống kê (`p < 0.001`) ở **Overall** (`+0.04618` NDCG@10 / `+11.64%`, 95% CI `[+0.04226, +0.05019]`; `+0.07001` AUC), **Cold User** (`+0.05004` / `+12.67%`), **Empty History** (`+0.03459` / `+10.90%`, `p = 0.004`) và **Impression có bài lạnh** (`+0.04873` / `+13.65%`). Trên `Warm User`, `PLM-MINER v2 Refit` đạt `AUC = 0.70958`, còn trên `Catalog-Cold Item` vượt `ID-SASRec Full` **`+0.17933`** (`0.45832` vs `0.27899`).
- **Tái xếp hạng có trách nhiệm `UA-P3` (chọn trên Temporal Val [uap3_plm_miner_val.json](reports/reranking/uap3_plm_miner_val.json) → báo cáo trên Dev [uap3_plm_miner_dev.json](reports/reranking/uap3_plm_miner_dev.json)):**
  - `UA-P3 (0.80 / 0.15 / 0.05, cal=0.05)` (cấu hình phục vụ mặc định khi bật `diversify: true`): tăng `Category Diversity@10` từ **`0.8274 → 0.8979`** (`+7.05%`), tăng `Long-Tail@10` từ **`0.5774 → 0.5928`**, giảm sai lệch hiệu chuẩn $C_{\text{KL}}@10$ từ **`1.5721 → 1.2902`** (`-17.9%`) với `NDCG@10 = 0.4315`.
  - Biến thể thuần hiệu chuẩn `Calibrated-only (cal=0.10)` thậm chí **cải thiện đồng thời cả độ chính xác lẫn hiệu chuẩn**: `NDCG@10 = 0.4428 → 0.4443` (`+0.0015`, 95% CI `[+0.0005, +0.0025]`) và $C_{\text{KL}}@10 = 1.5721 → 1.3653$.
- **Truy hồi FAISS & Xác minh Demo trực tuyến ([retrieval_dev.json](reports/metrics/retrieval_dev.json), [demo_verification.json](reports/benchmarks/demo_verification.json)):**
  - Truy hồi lọc chặt theo timestamp trên Dev (`0` bài Test tương lai lọt vào, loại bỏ đúng `26,228` bài Test): độ trễ **`p50 = 41.5 ms`**, **`p95 = 56.8 ms`**, **`p99 = 58.4 ms`**, nguồn `sequential` tìm trúng nhiều hơn `popular` (`158` vs `111`).
  - Xác minh 4 kịch bản demo trực tuyến (`scripts/verify_demo.py`): **4/4 đạt (`ok = true`)**, độ trễ `42–73 ms` (warm & session-cold thích nghi tức thì với `0` bài trùng khi đổi lịch sử), `0.7 ms` (pure cold fallback `COLD_USER`).
- **Biến thể kiểm tra CPU `exp06s`:** dùng `FeatureNewsEncoder` đạt `NDCG@10 = 0.36386` trên mẫu Temporal Val (`2,000` lượt hiển thị, [exp06s_mind_plm_miner_cpu_training.json](reports/metrics/exp06s_mind_plm_miner_cpu_training.json)).

---

## 2.5. Chạy nhanh Demo Web UI & API (dành cho người clone repo — không cần tải MIND 5 GB)

Kho mã nguồn đã tích hợp sẵn checkpoint **`PLM-MINER v2 Refit`** (chia làm 3 phần `<= 45 MiB` tại `artifacts/release/` để phù hợp giới hạn tệp của GitHub) cùng trọng số delta encoder (`28 MB`) và metadata gọn nhẹ của toàn bộ `130,379` bài báo + `10` hồ sơ độc giả mẫu. Chỉ cần **4 lệnh** để chạy ngay Web UI & API hoàn chỉnh trên CPU:

**Linux / macOS:**
```bash
git clone https://github.com/htphuc1208/recsys-hust.git
cd recsys-hust
python -m venv .venv && source .venv/bin/activate
pip install -e ".[serving]"
python scripts/setup_demo.py
python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/htphuc1208/recsys-hust.git
cd recsys-hust
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[serving]"
python scripts/setup_demo.py
python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

Sau khi server khởi động (~5 giây), mở trình duyệt tại **http://127.0.0.1:8000/** (Web UI tương tác) hoặc **http://127.0.0.1:8000/docs** (Swagger API), hoặc chạy kiểm định tự động 4 kịch bản demo:
```bash
python scripts/verify_demo.py --base-url http://127.0.0.1:8000
```

---

## 3. Cấu trúc thư mục

```text
recsys-hust/
├── configs/
│   ├── benchmark/serving.yaml                 # Cấu hình HTTP load benchmark
│   ├── experiment/
│   │   ├── exp00_mind_random.yaml             # Baseline Random
│   │   ├── exp01_mind_popularity.yaml         # Baseline Popularity
│   │   ├── exp02_mind_itemknn.yaml            # Baseline ItemKNN
│   │   ├── exp03_mind_mf.yaml                 # Baseline Matrix Factorization
│   │   ├── exp04_mind_bpr.yaml                # Baseline BPR-MF
│   │   ├── exp05_mind_content.yaml            # Baseline Content-Based (Full Train refit, Val-tuned weights)
│   │   ├── exp05_mind_content_val_tuning.yaml # Stage 1 Content-Based weight sweep trên Temporal Val (b4_subtrain)
│   │   ├── exp05b_mind_content_pop.yaml       # Content-Based + Popularity fallback cho empty history
│   │   ├── exp05_mind_sasrec.yaml             # Baseline ID-SASRec (50K mẫu)
│   │   ├── exp05c_mind_sasrec_full.yaml       # ID-SASRec streaming toàn bộ click (Full Train)
│   │   ├── exp06s_mind_plm_miner_cpu.yaml     # PLM-MINER CPU smoke test (FeatureNewsEncoder + b4_subtrain)
│   │   ├── exp06_mind_plm_miner.yaml          # PLM-MINER v2 GPU Stage 1 (Sub-Train → chọn budget trên Temporal Val)
│   │   ├── exp06_mind_plm_miner_refit.yaml    # PLM-MINER v2 GPU Stage 2 (Refit Full Train khóa budget — Option B)
│   │   ├── exp06a..d_*.yaml                   # SOTA baselines & ablations (MeanPool, NRMS, MINER gốc, RoBERTa v2)
│   │   └── exp07_mind_plm_miner_uap3.yaml     # Tái xếp hạng UA-P3 trên PLM-MINER (Refit)
│   └── serving/mind_production.yaml           # Cấu hình Online Serving (1 FAISS index + Popular + UA-P3)
├── docs/
│   └── ARCHITECTURE.md                        # Thiết kế kỹ thuật chi tiết & tài liệu tham khảo
├── artifacts/
│   └── release/                               # Checkpoint Refit chia nhỏ (<=45 MiB) & metadata demo tự chứa
├── scripts/
│   ├── setup_demo.py                          # Khôi phục checkpoint Refit & dựng FAISS bundle 1 lệnh cho demo
│   ├── gpu/pack_for_gpu.py                    # Đóng gói các thư mục Parquet xử lý sẵn để tải lên GPU
│   ├── gpu/benchmark_gpu_batch.py             # Đo VRAM đỉnh & clicks/s trên batch MIND thật trước khi train
│   ├── gpu/run_cloud_gpu.sh                   # Script train GPU Option B + Full Dev eval + auto-resume 1 lệnh
│   ├── gpu/sync_progress.sh                   # Đồng bộ tiến độ & checkpoint an toàn về máy local qua rsync
│   ├── gpu/handoff_to_gpu.sh                  # Chuyển tiếp tiến độ sang máy GPU mới khi hết budget
│   ├── run_plm_miner_analyses.py              # Chạy trọn bộ phân tích sau train & build serving bundle
│   ├── verify_demo.py                         # Xác minh tự động 4 kịch bản demo API trực tuyến
│   ├── extract_thesis_eda.py                  # Trích xuất thống kê EDA mở rộng cho MIND Large
│   └── package_source.py                      # Đóng gói ZIP mã nguồn sạch (không gồm data/checkpoint)
├── src/
│   ├── ingest/                                # Đọc MIND Large TSV → chunked Parquet
│   ├── features/                              # prepare_mind, temporal_split, news_content, entity_coverage
│   ├── models/
│   │   ├── baselines/                         # Random, Popularity, ItemKNN
│   │   ├── matrix_factorization/              # Pointwise BCE MF
│   │   ├── bpr/                               # Streaming BPR-MF
│   │   ├── content_based/                     # TF-IDF + Category + Subcategory + Weight Sweep
│   │   ├── sequential/                        # Streaming ID-SASRec
│   │   └── plm_miner/                         # PLMNewsEncoder (BGE-base / RoBERTa-base) + MINER/NRMS/Mean + Trainer
│   ├── reranking/                             # Static P3 & UA-P3 (User-Adaptive + Calibration C_KL)
│   ├── evaluation/                            # Metrics (NDCG/AUC/MRR/Cov/Gini), 10 slices, Bootstrap CI
│   ├── analysis/                              # MIND EDA & Error Analysis + Case Studies
│   ├── indexing/                              # FAISS IndexIDMap2(IndexFlatIP), RRF, build_bundle, eval retrieval
│   ├── serving/                               # FastAPI, Circuit Breaker, UA-P3 online, Web UI & Benchmark
│   └── submission/                            # Streaming MIND Test prediction.zip + validation + --resume
├── tests/                                     # Unit & integration test suite
├── reports/latex/                             # Mã nguồn báo cáo IT4613
├── archive/v1_cog_news_cagate/                # Lưu trữ toàn bộ phiên bản v1 (CoG-News + CA-Gate)
├── Dockerfile & docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## 4. Cài đặt môi trường

Yêu cầu **Python ≥ 3.10**.

**Linux / macOS:**
```bash
git clone https://github.com/htphuc1208/recsys-hust.git
cd recsys-hust
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,serving]"
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/htphuc1208/recsys-hust.git
cd recsys-hust
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,serving]"
```

Để huấn luyện các cấu hình dùng BGE-base hoặc RoBERTa-base trên GPU, cài thêm `transformers`, `sentencepiece` và `accelerate`.

---

## 5. Chuẩn bị dữ liệu MIND Large & Giao thức chống rò rỉ

Tải `MINDlarge_train.zip`, `MINDlarge_dev.zip` và `MINDlarge_test.zip` từ [Microsoft MIND](https://msnews.github.io/) rồi giải nén vào `data/raw/mind_large/`.

```text
data/raw/mind_large/
├── MINDlarge_train/{behaviors.tsv, news.tsv, entity_embedding.vec}
├── MINDlarge_dev/{behaviors.tsv, news.tsv}
└── MINDlarge_test/{behaviors.tsv, news.tsv}
```

Chạy các bước chuyển TSV sang Parquet, tách Sub-Train (09–13/11) và Temporal Val (14/11), rồi tạo kho đặc trưng cho hai phạm vi huấn luyện.

```bash
python -m src.ingest.mind --split all
python -m src.features.prepare_mind --split all
python -m src.features.temporal_split             # 1.80M Sub-Train / 431K Temporal Val
python -m src.features.news_content               # b4 cho baseline huấn luyện trên Full Train
python -m src.features.news_content \
  --output-dir data/processed/mind_large/features/b4_subtrain \
  --fit-item-mask data/processed/mind_large/temporal/subtrain_item_mask.npy
python -m src.features.entity_coverage            # (Tùy chọn) Thống kê độ phủ Wikidata entities
python -m src.analysis.mind_eda --split all       # (Tùy chọn) EDA toàn bộ 3 tập Train/Dev/Test
```

---

## 6. Huấn luyện, Đánh giá, Phân tích & Xuất file nộp MIND Test

### 6.1. Huấn luyện các Baseline (tùy chọn để tái lập bảng so sánh)
```bash
make train-baselines                              # Popularity, ItemKNN, MF, BPR
python -m src.train --config configs/experiment/exp05_mind_content.yaml
python -m src.train --config configs/experiment/exp05b_mind_content_pop.yaml
python -m src.train --config configs/experiment/exp05_mind_sasrec.yaml
```

Đánh giá bản đã huấn luyện với `python -m src.evaluate --config <đường-dẫn-YAML>`. Ví dụ `python -m src.evaluate --config configs/experiment/exp05b_mind_content_pop.yaml` ghi kết quả Full Dev của Content + Popularity.

### 6.2. Huấn luyện mô hình chính `PLM-MINER`

**Kiểm thử nhanh pipeline cục bộ trên CPU (không cần GPU):**
```bash
python -m src.models.plm_miner.train --config configs/experiment/exp06s_mind_plm_miner_cpu.yaml
```

Checkpoint `artifacts/checkpoints/exp06s_mind_plm_miner_cpu_plm_miner.pkl` dùng cho demo ở mục 7. Biến thể này có vector 128 chiều, tám vector sở thích và sử dụng kho đặc trưng `b4_subtrain` từ mục 5.

**Huấn luyện đầy đủ trên Cloud GPU — Phương án B (RunPod / Vast.ai — H100 / A100 / RTX 4090):**
```bash
# 1. Trên máy local: đóng gói Parquet Sub-Train, Temporal Val, Full Train và Dev
python scripts/gpu/pack_for_gpu.py --output dist/mind_gpu_bundle.tar

# 2. Trên máy GPU (nên chạy trong tmux): giải nén rồi đo VRAM/throughput trên batch thật
#    Mặc định run_cloud_gpu.sh dùng cấu hình an toàn BATCH_SIZE=32, GRAD_ACCUM=4 (effective=128)
#    kèm --gradient-checkpointing; probe giúp chọn tổ hợp nhanh nhất còn dư >= 4 GB VRAM.
BENCH_ONLY=1 bash scripts/gpu/run_cloud_gpu.sh

# 3. Chạy trọn quy trình Option B (hoặc kiểm tra nhanh 20 bước trước với SMOKE_ONLY=1):
#    smoke cô lập -> Stage 1 Sub-Train + Temporal Val -> Stage 2 Refit Full Train (không nhìn Dev)
#    -> Full Dev eval 376K -> ID-SASRec Full (exp05c) -> đóng gói dist/plm_miner_results.tar.gz.
#    Thêm RUN_ABLATIONS=1 nếu muốn chạy kèm 4 ablation exp06a..exp06d.
BATCH_SIZE=32 GRAD_ACCUM=4 GRADIENT_CHECKPOINTING=1 bash scripts/gpu/run_cloud_gpu.sh
```

> **Lưu ý bộ nhớ:** Cache 10 lớp đóng băng (`prepare_frozen_cache`) chiếm khoảng `17.9 GiB` ở 16-bit. Với `frozen_cache_device: "auto"`, cache nằm trên GPU VRAM khi máy còn trống ≥ `22 GiB` sau cấp phát (như L40S/A100/H100) và tự chuyển sang pinned CPU RAM trên GPU 24 GB (nên chọn instance có ≥ `48 GB` RAM hệ thống).

Hoặc chạy trực tiếp từng giai đoạn trên máy có GPU cục bộ:
```bash
# Giai đoạn 1: Sub-Train (09–13/11) -> chọn best_opt_step trên Temporal Val (14/11)
python -m src.models.plm_miner.train --config configs/experiment/exp06_mind_plm_miner.yaml

# Giai đoạn 2: chạy lại từ cấu hình đã khóa, quy đổi ngân sách theo số lượt nhấp
REFIT_STEPS=$(python -c 'import json; from pathlib import Path; s = json.loads(Path("reports/metrics/exp06_mind_plm_miner_training.json").read_text()); print(max(1, round(s["best_opt_step"] * 3383656 / 2712612)))')
python -m src.models.plm_miner.train --config configs/experiment/exp06_mind_plm_miner_refit.yaml --no-val --max-total-steps "$REFIT_STEPS"
```

### 6.3. Đánh giá Full Dev, UA-P3 & Phân tích sau huấn luyện
```bash
# Đánh giá Full Dev (376,471 impressions, 10 lát cắt khớp 100% mask Full Train + Bootstrap 95% CI)
python -m src.evaluate --config configs/experiment/exp06_mind_plm_miner_refit.yaml
python -m src.evaluate --config configs/experiment/exp07_mind_plm_miner_uap3.yaml

# Chạy trọn gói 5 bước: Paired Bootstrap vs Content+Pop, Error Analysis, UA-P3 Val Selection -> Dev Report,
# Build Serving Bundle (130,379 bài) & Đánh giá Retrieval lọc theo timestamp (0 bài Test tương lai)
python scripts/run_plm_miner_analyses.py --sample-size 20000
# (Thêm --full-dev-compare để so sánh ghép cặp trên toàn bộ 376,471 impressions)
```

### 6.4. Xuất & kiểm định Full MIND Test (`prediction.zip`)
```bash
# Chạy streaming 2,370,727 impressions từ checkpoint Refit Full Train (hỗ trợ --resume nếu bị gián đoạn)
python -m src.submission \
  --config configs/experiment/exp06_mind_plm_miner_refit.yaml \
  --split test --require-raw --resume

# Kiểm định độc lập file đã xuất
python -m src.submission \
  --config configs/experiment/exp06_mind_plm_miner_refit.yaml \
  --split test --require-raw --validate-only
```

---

## 7. Phục vụ trực tuyến (Online Serving), Web UI & Benchmark

### 7.1. Dựng bundle phục vụ

Để trình diễn từ checkpoint CPU trong mục 6.2 trên Linux/macOS, dựng bundle riêng và trỏ Uvicorn đến thư mục đó.

```bash
make build-serving-bundle \
  SERVING_CHECKPOINT=artifacts/checkpoints/exp06s_mind_plm_miner_cpu_plm_miner.pkl \
  SERVING_BUNDLE=artifacts/serving/it4613-cpu MODEL_VERSION=it4613-cpu-smoke

MODEL_BUNDLE_DIR=artifacts/serving/it4613-cpu \
  python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

Với checkpoint refit từ giai đoạn GPU, `make build-serving-bundle` dựng gói mặc định ở `artifacts/serving/current`. Có thể dùng lệnh Python tương đương bên dưới trên Linux/macOS. Trên PowerShell, nhập cùng lệnh trên một dòng hoặc thay các dấu `\` cuối dòng bằng dấu backtick.

```bash
python -m src.indexing.build_bundle \
  --checkpoint artifacts/checkpoints/exp06_mind_plm_miner_refit_plm_miner.pkl \
  --users-mapping data/processed/mind_large/mappings/users \
  --items-mapping data/processed/mind_large/mappings/items \
  --output-dir artifacts/serving/current \
  --model-version v2.1.0-plm-miner-refit \
  --news-paths data/processed/mind_large/train/news data/processed/mind_large/dev/news data/processed/mind_large/test/news \
  --train-interactions data/processed/mind_large/train/positive_interactions \
  --overwrite
```

### 7.2. Chạy API, Giao diện Web & Kiểm thử Demo

Với bundle refit mặc định, khởi động dịch vụ từ gốc repo bằng lệnh sau. Với bundle CPU, dùng lệnh có `MODEL_BUNDLE_DIR` ở mục 7.1.

```bash
python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

Mở [Web UI](http://127.0.0.1:8000/) để chọn hồ sơ mẫu, đổi lịch sử đọc hoặc bật UA-P3. [Swagger](http://127.0.0.1:8000/docs) hiển thị lược đồ API. Trong terminal thứ hai, thử yêu cầu dành cho người dùng mới và chạy trình kiểm chứng bốn kịch bản.

```bash
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"history_news_ids":[],"top_k":3,"diversify":false}'
python scripts/verify_demo.py --base-url http://127.0.0.1:8000
```

`/ready` trả trạng thái và `model_version`. `/recommend` trả thứ tự gợi ý, mã lý do và trạng thái dự phòng. Với lịch sử rỗng và không có `user_id`, API trả `fallback_reason` là `COLD_USER`. [Kết quả demo CPU](reports/benchmarks/it4613_cpu_demo.json)

Để đánh giá truy hồi và tải HTTP với bundle refit mặc định, dùng các lệnh sau.

```bash
python -m src.indexing.evaluate_retrieval --config configs/serving/mind_production.yaml --catalog-filter timestamp --sample-size 2000
python -m src.serving.benchmark_payloads
python -m src.serving.benchmark --config configs/benchmark/serving.yaml --server-pid <SERVER_PID>
```

**Chạy qua Docker:**
```bash
docker compose up --build
```

---

## 8. Kiểm thử tự động & Đóng gói mã nguồn

```bash
# Lint & chạy toàn bộ unit + integration tests
ruff check src tests scripts
MPLBACKEND=Agg pytest tests -q
```

*(Windows PowerShell: đặt `$env:MPLBACKEND = "Agg"` trước khi chạy `python -m pytest tests -q`.)*

Biên dịch báo cáo từ thư mục `reports/latex` bằng `latexmk -pdf DoAn.tex`, với TeX Live có VnTeX, TikZ, Biber và `biblatex-ieee`. Khi đưa lên Overleaf, tải cả thư mục `reports/latex`, chọn `DoAn.tex` làm tài liệu chính và dùng pdfLaTeX.

Đóng ZIP từ gốc bản Git đang chỉnh sửa bằng Bash. Tùy chọn `--include` thêm các tệp được chọn, kể cả khi chưa được Git theo dõi.

```bash
extra=()
for path in reports/latex/*.tex reports/latex/*.bib reports/latex/Chuong/*.tex \
  reports/latex/Hinhve/* reports/IT4613_BaoCao_RecSys_HUST.pdf \
  reports/benchmarks/it4613_cpu_*.json reports/tables/it4613_eda_report.json \
  reports/metrics/exp05b_mind_content_pop_dev.json \
  reports/metrics/exp06s_mind_plm_miner_cpu_training.json \
  reports/content_tuning/exp05_mind_content_val_tuning/fine_val/weight_sweep_summary.json \
  configs/experiment/exp05_mind_content_val_tuning.yaml \
  configs/experiment/exp06[a-d]_*.yaml \
  configs/experiment/exp06_mind_plm_miner_refit.yaml; do
  extra+=(--include "$path")
done
python scripts/package_source.py --output dist/recsys-hust-source.zip "${extra[@]}"
```

---

## 9. Bảng công nghệ & tài nguyên sử dụng

| Nhóm | Gói / Tài nguyên | Mục đích sử dụng |
|---|---|---|
| **Học sâu & NLP** | `torch ≥ 2.1`, `transformers` (`BAAI/bge-base-en-v1.5`, `roberta-base`), `sentencepiece` | Cài đặt `PLM-MINER` v2, SOTA baselines (`NRMS`, `MINER`), `BPR`, `MF`, `ID-SASRec` |
| **Truy hồi Vector** | `faiss-cpu ≥ 1.7.4` | Chỉ mục chính xác `IndexIDMap2(IndexFlatIP)` cho `130,379 × 256d` bài báo |
| **Xử lý dữ liệu & ML** | `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn` | Nạp Parquet, TF-IDF thưa CSR, TruncatedSVD, kiểm định Paired Bootstrap |
| **Serving & UI** | `fastapi`, `uvicorn`, `pydantic v2`, `httpx`, `psutil`, `pyyaml`, `threadpoolctl`, `Docker` | API 2 tầng, Circuit Breaker, `UA-P3` trực tuyến, Web UI, benchmark tải |
| **Kiểm thử & Linting** | `pytest`, `pytest-cov`, `ruff`, `mypy` | Unit/Integration tests và chuẩn hóa chất lượng mã |
| **Dữ liệu** | Microsoft MIND Large (ACL 2020) | Bộ dữ liệu gợi ý tin tức chuẩn nghiên cứu |

---

## 10. Nhóm thực hiện (IT 4613 — HUST)

Nhóm 9, lớp 172918, giảng viên hướng dẫn PGS.TS. Nguyễn Thị Kim Anh.

- **Hoàng Tấn Phúc**, 20235189
- **Nguyễn Quang Kiên**, 20235128
- **Nguyễn Trung Hiếu**, 20235079
