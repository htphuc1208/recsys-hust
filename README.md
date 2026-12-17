# RecSys HUST — `PLM-MINER + UA-P3 + FAISS Serving` (IT 4613)

Hệ thống gợi ý tin tức **end-to-end**, nhận thức bài lạnh (*cold-start*), tái xếp hạng có trách nhiệm và phục vụ trực tuyến gọn nhẹ trên bộ dữ liệu **Microsoft MIND Large** (`130,379` bài báo · `2.23M` Train · `376K` Dev · `2.37M` Test impressions).

> - **Tài liệu kiến trúc chi tiết & tham khảo:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
> - **Báo cáo đồ án IT4613:** [PDF (45 trang)](reports/IT4613_BaoCao_RecSys_HUST.pdf) · [LaTeX (main.tex)](reports/latex/main.tex) · [Gói Overleaf ZIP](dist/he_goi_y___report.zip)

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

| Thí nghiệm | Mô hình | Dữ liệu huấn luyện | NDCG@10 | Recall@10 | MRR@10 | AUC | Bài mới (Catalog-Cold) |
|---|---|---|---:|---:|---:|---:|---:|
| `exp00` | Random | — | 0.2872 | 0.5243 | 0.2269 | — | — |
| `exp02` | ItemKNN | Full Train (`3.38M` clicks) | 0.2907 | 0.5269 | 0.2314 | — | — |
| `exp03` | Matrix Factorization (BCE) | Full Train *(giới hạn `500K` mẫu)* | 0.2929 | 0.5354 | 0.2337 | — | — |
| `exp01` | Popularity | Full Train (`3.38M` clicks) | 0.3079 | 0.5557 | 0.2439 | — | — |
| `exp04` | BPR-MF | Full Train (`16.15M` pointwise) | 0.3572 | 0.6152 | 0.2947 | — | 0.2934 |
| `exp05` | Content-Based | Full Train (`b4`, trọng số chọn trên Temporal Val) | 0.3936 | 0.6371 | 0.3392 | 0.6228 | **0.5124** |
| `exp05b` | Content + Popularity | Full Train (`b4` + số lượt nhấp) | 0.3942 | 0.6381 | 0.3395 | 0.6239 | 0.5095 |
| `exp05c` | ID-SASRec | Full Train (`3.38M` clicks — GPU L40S) | 0.3950 | 0.6493 | 0.3375 | 0.6400 | 0.2790 |
| `exp06` stage 1 | PLM-MINER (giai đoạn 1) | Sub-Train (`2.71M` clicks, best step `35,000`) | 0.4312 | 0.6896 | 0.3730 | 0.6837 | 0.4609 |
| **`exp06` refit** | **PLM-MINER (huấn luyện lại)** | **Full Train (`3.38M` clicks, khóa `43,658` bước)** | **0.4417** | **0.7059** | **0.3814** | **0.6973** | 0.4583 |

- **Thực nghiệm Ablation & đối chiếu công bằng 10 cấu hình dùng chung `BGE-base` đóng băng (Full Train `3.38M` clicks → Full Dev `376,471` impressions — [ablation_10models_frozen_bge.json](reports/benchmarks/ablation_10models_frozen_bge.json)):**
  - `BGE + Mean Pooling` (`0.4295`) < `BGE + CAUM` (`0.4363`) / `BGE + NRMS` (`0.4375`) / `PLM-MINER` bỏ $\mathcal{L}_d$ (`0.4379`) < `PLM-MINER` fine-tune 2 lớp BGE (`0.4417`, `+0.0089` so với mốc đóng băng `0.4328`).
  - Lược bỏ từng thành phần trên mốc `PLM-MINER` đóng băng (`0.4328`): bỏ **Candidate-aware Attention** giảm mạnh nhất (`-0.0032` NDCG@10, `-0.0208` bài mới); bỏ **Content Prior** làm nhóm người dùng mới/ít lịch sử tụt `-0.0124` (`0.4299 → 0.4175`) và AUC giảm `-0.0097`; bỏ **Diversity Loss** khiến 16 vector sở thích suy biến (`cosine` tăng từ `0.1597 → 0.9790`) dù NDCG@10 tăng lên `0.4379` (cho thấy hệ số `0.4` quá nặng khi đóng băng backbone).
- **Xếp hạng lại thích ứng theo người dùng (`UA-P3` — chọn trên Temporal Val [uap3_plm_miner_val.json](reports/reranking/uap3_plm_miner_val.json) → xác nhận trên Full Dev `376,471` lượt [exp07_mind_plm_miner_uap3_dev.json](reports/metrics/exp07_mind_plm_miner_uap3_dev.json) & phân nhóm entropy [uap3_plm_miner_entropy_dev.json](reports/reranking/uap3_plm_miner_entropy_dev.json)):**
  - Trên trọn `376,471` lượt đánh giá, cấu hình mặc định tăng `Category Diversity@10` từ **`0.8285 → 0.8982`** (`+6.98` điểm phần trăm), `Long-Tail@10` từ **`0.5778 → 0.5928`**, giảm $C_{\text{KL}}@10$ từ **`1.5739 → 1.2879`** (`-18.17%`), tăng `NDCG@10` trên bài 0 lượt nhấp (`+0.0021`), với `NDCG@10` toàn tập `0.4298` (`-0.0119`).
  - Phân nhóm theo Shannon entropy $E_u$ trên `20,000` lượt chứng minh độc giả chuyên sâu ($E_u < 1/3$) không bị giảm độ liên quan có ý nghĩa thống kê (`Δ = -0.0029`, `p = 0.118`), còn biến thể `Calibrated-Only (0.10)` nâng đồng thời `NDCG@10` từ `0.4428 → 0.4443` (`p < 0.001`) và giảm $C_{\text{KL}}$ xuống `1.3653`.
- **Truy hồi FAISS, lọc độ mới 24h, Two-Tower (Hybrid InfoNCE) & Chịu tải trực tuyến 256d ([refit_retrieval_freshness.json](reports/benchmarks/refit_retrieval_freshness.json), [two_tower_e2e_refit.json](reports/benchmarks/two_tower_e2e_refit.json), [refit_http.json](reports/benchmarks/refit_http.json), [product_readiness.json](reports/benchmarks/product_readiness.json), [unseen_article_cold_start.json](reports/benchmarks/unseen_article_cold_start.json)):**
  - Lọc cửa sổ độ mới **24 giờ** (giữ `3,686` bài hợp lệ, `0` bài Test tương lai) kéo `Recall@200` của embedding ranker từ **`1.86% → 14.77%`** (`P50 = 3.10 ms`). Khi tách riêng bộ truy hồi **Two-Tower (Hybrid InfoNCE)** kết hợp lọc 24h, `Recall@200` đạt **`32.53%`** (gấp **17.5×**), `Hit@800` đạt **`62.10%`**, và `NDCG@10` toàn luồng sau ranker `PLM-MINER` tăng **9.3×** (`0.0026 → 0.0242`, `E2E Recall@10 = 0.0460`).
  - Chịu tải trực tuyến 256d trên 1 tiến trình CPU: **100% HTTP 200** ở mọi mức `1–20` luồng; phục vụ cá nhân hóa với **0 lượt quá hạn** tới **10 yêu cầu đồng thời** (`P95 = 163.4 ms`, `P99 = 178.2 ms`, `77.4 req/s`), hạ cấp an toàn sang RRF ở 20 luồng (`89.0 req/s`). Mã hóa tin mới ngoài MIND bằng `delta weights` mất `124–128 ms/bài` với `5/5` láng giềng đúng chuyên mục.
- **Tệp nộp tập kiểm thử MIND Large Test (`2,370,727` impressions):** Đã sinh và xác thực 100% hợp lệ (`submission_ready: true`, `0` lỗi) tại `reports/submissions/mind_large/test/exp06_mind_plm_miner_refit/prediction.zip` (sẵn sàng tải lên CodaBench MIND).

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
│   ├── gpu/run_ablation_suite.py              # Ablation 10 cấu hình dùng chung BGE-base đóng băng trên GPU
│   ├── gpu/run_two_tower_retrieval.py         # Huấn luyện Two-Tower Contrastive Retrieval (Hybrid InfoNCE) trên GPU
│   ├── eval_two_tower_e2e.py                  # Đánh giá nối luồng Two-Tower -> PLM-MINER Refit ranker
│   ├── run_plm_miner_analyses.py              # Chạy trọn bộ phân tích sau train & build serving bundle
│   ├── run_refit_benchmarks.py                # Benchmark 256d: phân nhóm entropy, nguồn truy hồi, lọc độ mới & HTTP load
│   ├── verify_demo.py                         # Xác minh tự động 4 kịch bản demo API trực tuyến
│   ├── verify_product_readiness.py            # Kiểm thử ca biên, dữ liệu bẩn và cold-start trên dịch vụ trực tuyến
│   ├── encode_new_article.py                  # Mã hóa bài báo mới ngoài MIND bằng delta weights (29 MB)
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

`/ready` trả trạng thái và `model_version`. `/recommend` trả thứ tự gợi ý, mã lý do và trạng thái dự phòng. Với lịch sử rỗng và không có `user_id`, API trả `fallback_reason` là `COLD_USER`. [Kết quả xác minh demo Refit](reports/benchmarks/demo_verification.json)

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

Biên dịch báo cáo từ thư mục `reports/latex` bằng `latexmk -xelatex main.tex` (khuyến nghị `XeLaTeX` dùng font Unicode `Liberation Serif` + `Latin Modern Math`, đồng thời tương thích đầy đủ `pdfLaTeX` qua nhánh `\ifPDFTeX`) với TeX Live có `biber` và `biblatex-ieee`. Gói sẵn cho Overleaf được đóng tại `dist/he_goi_y___report.zip` (chọn `main.tex` làm tài liệu chính và trình biên dịch `XeLaTeX`).

Đóng ZIP mã nguồn sạch từ gốc bản Git bằng `scripts/package_source.py`:

```bash
python scripts/package_source.py --output dist/recsys-hust-source.zip \
  --include reports/IT4613_BaoCao_RecSys_HUST.pdf \
  --include dist/he_goi_y___report.zip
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
