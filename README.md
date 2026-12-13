# RecSys HUST — `CoG-News + CA-Gate + UA-P3` (IT 4613)

Hệ thống gợi ý tin tức đa tầng, nhận thức bài lạnh và tái xếp hạng có trách nhiệm trên bộ dữ liệu quy mô lớn **Microsoft MIND Large** (`130,379` bài báo · `2.23M` Train · `376K` Dev · `2.37M` Test impressions).

> **Tài liệu chính thức duy nhất** (hợp nhất từ `README.md` cũ và `README_THREE_TASKS.md`).
> - Tổng quan kiến trúc & tài liệu tham khảo: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
> - Nhật ký thực nghiệm & số liệu chi tiết: [reports/cog_news_progress.md](reports/cog_news_progress.md)
> - Báo cáo đồ án cuối kỳ (LaTeX & PDF): `reports/IT4613_BaoCao_RecSys_HUST.pdf` (mã nguồn LaTeX/Overleaf XeLaTeX: `reports/latex/main.tex` & `reports/latex/references.bib`)
> - Slide thuyết trình bảo vệ (15 phút): `reports/IT4613_Presentation_RecSys_HUST.pptx`

---

## 1. Kết quả nổi bật (Full Dev 376,471 impressions & Full Test 2.37M)

Mọi cấu hình đều được **chọn trên Temporal Val (14/11)**; kết quả dưới đây đo sạch trên **Full Dev (15/11)** bằng kiểm định **User-Clustered Paired Bootstrap** (1,000 lần, 95% CI):

| Mô hình | NDCG@10 | Recall@10 | MRR@10 | AUC (MIND) | MRR (MIND) | Catalog-Cold NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Random (`exp00`) | 0.2872 | 0.5243 | 0.2269 | — | — | — |
| Popularity (`exp01`) | 0.3079 | 0.5557 | 0.2439 | — | — | — |
| ID-SASRec (`exp05`, 50K mẫu) | 0.3106 | 0.5555 | 0.2511 | 0.5372 | 0.2364 | 0.2617 |
| BPR-MF (`exp04`) | 0.3572 | 0.6152 | 0.2947 | — | — | 0.2934 |
| Content-Based + Pop Fallback (`exp05b`, mốc cũ) | 0.3920 | 0.6346 | 0.3377 | 0.6222 | 0.3057 | 0.4966 |
| **`CA-Gate + CoG-News` (`exp14t3`, đề xuất chính)** | **0.4073 (+1.54 ✓)** | **0.6606 (+2.60 ✓)** | **0.3515 (+1.38 ✓)** | **0.6469 (+2.47 ✓)** | **0.3148 (+0.91 ✓)** | **0.5513 (+5.48 ✓)** |

* **Full MIND Test Submission:** Đã chạy trọn `2,370,727` impressions (`93,115,001` ứng viên, 86.02% bài mới) bằng `exp14t3`, kiểm định khớp thứ tự gốc `behaviors.tsv` (`submission_ready: true`, `zip_valid: true`, `unknown_candidates: 0`).
* **Online Serving 5 tầng:** Bundle `v1.0.0-cagate-cognews` tích hợp 3 chỉ mục FAISS (CoG-News `130,379 × 256d`, Content `130,379 × 64d`, BPR `19,089 × 65d`), RRF fusion, CA-Gate ranking, UA-P3 opt-in (`"diversify": true`), Circuit Breaker và Web UI.

---

## 2. Cấu trúc thư mục

```text
recsys-hust/
├── configs/
│   ├── benchmark/serving.yaml        # Cấu hình HTTP load benchmark
│   ├── experiment/                   # YAML thí nghiệm (exp00..exp14, temporal/)
│   └── serving/mind_production.yaml  # Cấu hình Online Serving 5 tầng (FAISS + CA-Gate + UA-P3)
├── docs/ARCHITECTURE.md              # Kiến trúc chi tiết & 25 tài liệu tham khảo
├── notebooks/                        # Notebook huấn luyện GPU Kaggle/Colab
├── scripts/                          # Đóng gói ZIP, phân tích CA-Gate, kiểm thử Demo, tạo báo cáo/slide
├── src/
│   ├── ingest/                       # Đọc MIND Large TSV -> chunked Parquet
│   ├── features/                     # prepare_mind, news_content, entity_coverage, temporal_split
│   ├── models/
│   │   ├── baselines/                # Random, Popularity, ItemKNN
│   │   ├── matrix_factorization/     # Pointwise BCE MF
│   │   ├── bpr/                      # BPR-MF
│   │   ├── content_based/            # TF-IDF + Category + Entity + Pop fallback
│   │   ├── sequential/               # Streaming ID-SASRec (observed_item_mask)
│   │   ├── cog_news/                 # DeBERTa-v3 + SpeedyFeed + 2-Layer RGAT + MI-CASRec + PP-Rec
│   │   └── hybrid/                   # CA-Gate (Cold-Aware Reliability Gating) & masked fusion
│   ├── reranking/                    # Static P3 & UA-P3 (User-Adaptive + Calibration C_KL)
│   ├── evaluation/                   # Ranking/Beyond-Accuracy metrics, Bootstrap CI, compare_models
│   ├── analysis/                     # MIND EDA & Error Analysis + Case Studies
│   ├── indexing/                     # FAISS index, Multi-Source RRF, build_bundle, evaluate_retrieval
│   ├── serving/                      # FastAPI service, Circuit Breaker, UA-P3 online, Web UI
│   └── submission/                   # Streaming MIND Test prediction.zip + validation + --resume
├── tests/                            # Unit & integration test suite
├── Dockerfile & docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## 3. Cài đặt môi trường (Linux/macOS & Windows PowerShell)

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

*(Để huấn luyện `CoG-News` trên GPU Kaggle/Colab, cài thêm `transformers` và `sentencepiece`.)*

---

## 4. Chuẩn bị dữ liệu MIND Large & Giao thức chống rò rỉ

Dataset và checkpoint không được lưu trong Git. Tải `MINDlarge_train.zip`, `MINDlarge_dev.zip`, `MINDlarge_test.zip` từ Microsoft MIND và giải nén vào:

```text
data/raw/mind_large/
├── MINDlarge_train/{behaviors.tsv, news.tsv, entity_embedding.vec}
├── MINDlarge_dev/{behaviors.tsv, news.tsv}
└── MINDlarge_test/{behaviors.tsv, news.tsv}
```

**Bước 1 — Chuyển đổi TSV → Parquet, tạo Feature Store & Temporal Split (0% rò rỉ):**

```bash
# Chạy giống nhau trên Linux/macOS và Windows PowerShell
python -m src.ingest.mind --split all
python -m src.features.prepare_mind --split all
python -m src.features.temporal_split             # Sub-Train (09-13/11) / Temporal Val (14/11)
python -m src.features.news_content               # Feature store TF-IDF + Category + Entity
python -m src.features.entity_coverage            # Thống kê độ phủ Wikidata entities
python -m src.models.cog_news.data                # item_first_seen.npy (nhân quả, không nhãn)
```

*(Tùy chọn tối ưu tải feature: `python -m src.features.feature_store_tools convert ...` và `benchmark ...`; khám phá dữ liệu: `python -m src.analysis.mind_eda --split all`.)*

---

## 5. Huấn luyện, Đánh giá, Phân tích & Xuất file nộp MIND Test

### 5.1. Huấn luyện các nhánh nền, CoG-News & CA-Gate
```bash
# 1. Các nhánh nền trên Sub-Train (09–13/11)
python -m src.train --config configs/experiment/temporal/exp04t_mind_bpr_subtrain.yaml
python -m src.train --config configs/experiment/temporal/exp05t_mind_content_subtrain.yaml
python -m src.train --config configs/experiment/exp05b_mind_content_pop.yaml

# 2. CoG-News (CPU pipeline check, sau đó chạy GPU trên Kaggle T4)
python -m src.models.cog_news.train --config configs/experiment/exp13s_mind_cog_news_cpu.yaml
python -m src.models.cog_news.train --config configs/experiment/exp13_mind_cog_news.yaml
# Hoặc đẩy trực tiếp lên Kaggle GPU (cần KAGGLE_API_TOKEN trong .env):
python scripts/kaggle/push_cognews.py --mode full --download

# 3. Huấn luyện CA-Gate (5 nhánh) trên Temporal Val (14/11)
python -m src.train --config configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml
```

### 5.2. Đánh giá đa lát cắt, Paired Bootstrap, UA-P3 & Error Analysis
```bash
# So sánh ghép cặp có kiểm định thống kê trên Full Dev (376,471 impressions)
python -m src.evaluation.compare_models \
  --model content_pop_exp05b=artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl \
  --model cagate_cognews_exp14t3=artifacts/checkpoints/exp14t3_mind_cagate_cognews_ca_gate.pkl \
  --reference content_pop_exp05b \
  --output reports/metrics/compare_fulldev_cagate_cognews_vs_content.json

# Đánh giá Full Dev đầy đủ 10 lát cắt + Beyond-Accuracy (Coverage/Gini)
python -m src.evaluate --config configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml

# Phân tích tổng hợp (Error Analysis + Trọng số CA-Gate theo lát cắt + UA-P3 Pareto trên CA-Gate)
python scripts/run_exp14t3_analyses.py --sample-size 20000

# Tổng hợp báo cáo đa model, xuất bảng/biểu đồ & biên dịch báo cáo LaTeX (Tectonic / XeLaTeX)
python -m src.evaluation.final_report --profile all
python scripts/generate_final_report_assets.py
python scripts/build_latex_report.py
```

### 5.3. Xuất & kiểm định Full MIND Test (`prediction.zip`)
```bash
# Chạy streaming 2,370,727 impressions (hỗ trợ --resume nếu bị ngắt điện/tắt máy)
python -m src.submission \
  --config configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml \
  --split test --require-raw --resume

# Chỉ kiểm định lại file đã xuất
python -m src.submission \
  --config configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml \
  --split test --require-raw --validate-only
```

---

## 6. Phục vụ trực tuyến (Online Serving), Web UI, Benchmark & Demo

### 6.1. Đóng gói Serving Bundle (`CA-Gate + CoG-News + FAISS 130K + UA-P3`)
```bash
# Linux/macOS (Make)
make build-serving-bundle MODEL_VERSION=v1.0.0-cagate-cognews

# Hoặc lệnh Python trực tiếp (chạy được trên cả Windows PowerShell)
python -m src.indexing.build_bundle \
  --checkpoint artifacts/checkpoints/exp14t3_mind_cagate_cognews_ca_gate.pkl \
  --users-mapping data/processed/mind_large/mappings/users \
  --items-mapping data/processed/mind_large/mappings/items \
  --output-dir artifacts/serving/current \
  --model-version v1.0.0-cagate-cognews \
  --news-paths data/processed/mind_large/train/news data/processed/mind_large/dev/news data/processed/mind_large/test/news \
  --train-interactions data/processed/mind_large/train/positive_interactions \
  --overwrite
```

### 6.2. Chạy API, Giao diện Web & Kiểm thử Demo
```bash
# Khởi chạy server
python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
# Mở trình duyệt: http://127.0.0.1:8000/ (Web UI) | http://127.0.0.1:8000/docs (Swagger)

# (Terminal 2) Xác minh tự động 4 kịch bản Demo bảo vệ
python scripts/verify_demo.py --base-url http://127.0.0.1:8000

# Đánh giá truy hồi FAISS 130K & Benchmark tải HTTP (C=1, 5, 10, 20)
python -m src.indexing.evaluate_retrieval --config configs/serving/mind_production.yaml --sample-size 2000
python -m src.serving.benchmark_payloads
python -m src.serving.benchmark --config configs/benchmark/serving.yaml --server-pid <SERVER_PID>
```

**Chạy qua Docker:**
```bash
docker compose up --build
```

---

## 7. Kiểm thử tự động & Đóng gói mã nguồn nộp bài

```bash
# Kiểm tra chất lượng mã & chạy toàn bộ unit + integration tests
ruff check src tests scripts
MPLBACKEND=Agg pytest tests -q

# Đóng gói ZIP mã nguồn sạch (loại bỏ dataset, checkpoint .pkl/.faiss/.parquet, .venv)
python scripts/package_source.py --output dist/recsys-hust-source.zip
```

*(Windows PowerShell: đặt `$env:MPLBACKEND = "Agg"` trước khi chạy `python -m pytest tests -q`.)*

---

## 8. Bảng kê khai các gói phần mềm & tài nguyên sử dụng

| Nhóm | Gói / Tài nguyên | Mục đích sử dụng |
|---|---|---|
| **Học sâu & NLP** | `torch ≥ 2.1`, `transformers` (`microsoft/deberta-v3-base`) | Cài đặt BPR, SASRec, CoG-News (PLM + RGAT + MI-CASRec + PP-Rec) và CA-Gate |
| **Truy hồi Vector** | `faiss-cpu ≥ 1.7.4` | Chỉ mục ANN chính xác (`IndexIDMap2(IndexFlatIP)`) cho 130K bài báo |
| **Xử lý dữ liệu & ML** | `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn` | Nạp Parquet, TF-IDF thưa CSR, TruncatedSVD, thống kê Bootstrap |
| **Serving & UI** | `fastapi`, `uvicorn`, `pydantic v2`, `httpx`, `psutil`, `pyyaml`, `threadpoolctl`, `Docker` | API 5 tầng, Circuit Breaker, Web UI, benchmark tải & đo tài nguyên |
| **Trực quan & Báo cáo** | `matplotlib`, `LaTeX` (`XeLaTeX` / `Tectonic`, `BibTeX`, `TikZ`), `python-pptx` | Vẽ biểu đồ phân tích, biên soạn Báo cáo LaTeX/PDF (Overleaf-ready) & Slide PPTX |
| **Kiểm thử & Linting** | `pytest`, `pytest-cov`, `ruff` | Unit/Integration tests và chuẩn hóa phong cách mã |
| **Dữ liệu** | Microsoft MIND Large (ACL 2020) & Wikidata `entity_embedding.vec` | Tập dữ liệu tin tức & vector thực thể chuẩn nghiên cứu |

---

## 9. Nhóm thực hiện (IT 4613 — HUST)

* **Hoàng Tấn Phúc** — PLM News Encoder (`DeBERTa-v3`), `MI-CASRec`, huấn luyện GPU Kaggle & tối ưu suy luận.
* **Nguyễn Quang Kiên** — Đồ thị dị thể `RGAT`, `CA-Gate` Meta-Ranker, Serving Bundle 5 tầng, Benchmark & Demo.
* **Nguyễn Trung Hiếu** — Giao thức Temporal Split, `UA-P3`, Evaluation Rigor & Bootstrap CI, Error Analysis, Data Minimization & Full Test Submission.
