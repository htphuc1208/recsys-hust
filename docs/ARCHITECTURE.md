# Kiến trúc hệ thống `recsys-hust` — `PLM-MINER + UA-P3 + FAISS Serving`

> Tài liệu này mô tả **kiến trúc mã nguồn hiện hành** trên nhánh `main` (sau khi tinh gọn về một mô hình end-to-end `PLM-MINER` + tái xếp hạng có trách nhiệm `UA-P3` + Serving 1 chỉ mục FAISS).
> Toàn bộ tài liệu và artifacts của phiên bản cũ (`v1: CoG-News + CA-Gate`) được lưu riêng tại [archive/v1_cog_news_cagate/](../archive/v1_cog_news_cagate/README_ARCHIVE.md).

---

## 0. Tóm tắt trong 1 phút

- **Bài toán:** Mỗi lần người dùng mở trang tin (một *impression*), hệ thống nhận lịch sử các bài đã đọc và một danh sách bài ứng viên; mục tiêu là xếp hạng sao cho bài người dùng sẽ click nằm ở vị trí cao nhất trên **Microsoft MIND Large** [1].
- **Thách thức cốt lõi — "Bài lạnh" (*cold-start*):** Tin tức sinh mới liên tục; trên tập Test, **~86% bài ứng viên chưa từng xuất hiện trong tập Train**. Các mô hình lọc cộng tác chỉ học theo ID (`MF`, `BPR`, `ID-SASRec`) gần như không có tín hiệu với bài mới.
- **Giải pháp hiện hành — một mô hình sâu gọn nhẹ + hậu xử lý có trách nhiệm + Serving 2 tầng:**
  1. **`PLM-MINER` v2** ([src/models/plm_miner/](../src/models/plm_miner/)): Fine-tune `BAAI/bge-base-en-v1.5` (`max_tokens = 96`, 2 lớp trên) để hiểu ngữ nghĩa văn bản bài báo (chấm được mọi bài mới; lưu kèm delta weights `news_encoder_trainable.pt` ~30 MB để mã hóa bài mới sau triển khai) kết hợp bộ mã hóa đa sở thích **`MINER`** [2] (`K = 16` *Poly-Attention* + *Category-Aware* + *Recency Embedding* + *CAUM Candidate Cross-Attention* + *Content Prior Bias*, huấn luyện strict `npratio = 4`).
  2. **`UA-P3`** ([src/reranking/user_adaptive.py](../src/reranking/user_adaptive.py)): Tái xếp hạng top-K thích nghi theo độ đa dạng lịch sử đọc của từng người dùng (có làm mịn Bayesian cho lịch sử ngắn), kết hợp hiệu chuẩn phân phối chuyên mục $C_{\text{KL}}$ [6] và tăng cơ hội hiển thị cho bài đuôi dài (*long-tail*), đối chiếu cùng `Static P3`, `MMR` và `Calibrated-only`.
  3. **Online Serving 2 tầng — 1 chỉ mục FAISS** ([src/indexing/](../src/indexing/), [src/serving/](../src/serving/)): Mã hóa trọn `130,379` bài báo thành bảng `news_table` (`130,379 × 256d`) → lập **1 chỉ mục FAISS chính xác** truy vấn **Top-4 Multi-Interest** và chạy `PLM-MINER` chấm **top-200 ứng viên** trên CPU (~3.4 ms) kèm dẫn chứng bài lịch sử khớp mạnh nhất (`matched_history_news_id`).

---

## 1. Bức tranh tổng thể hệ thống

```mermaid
flowchart LR
    subgraph DATA["1 · Dữ liệu & Chống rò rỉ (src/ingest, src/features)"]
        RAW["MIND Large TSV"] --> PARQ["Parquet: news,<br/>impressions, mappings"]
        PARQ --> SPLIT["Temporal Split:<br/>Sub-Train (09-13/11)<br/>Val (14/11) · Dev (15/11)"]
        PARQ --> FEAT["Cache đầu vào:<br/>PLM tokens (.npz)<br/>TF-IDF b4 cho baseline"]
    end

    subgraph TRAIN["2 · Huấn luyện (src/models)"]
        SPLIT --> BASE["Baselines:<br/>Pop · ItemKNN · MF<br/>BPR · Content · SASRec"]
        SPLIT --> PLM["PLM-MINER v2 (Cloud GPU)<br/>BGE-base-en-v1.5 + MINER 16-interest + CAUM"]
        FEAT --> PLM
        PLM --> TABLE[("news_table.npy<br/>130,379 x 256d")]
    end

    subgraph USE["3 · Đánh giá, Hậu xử lý & Phục vụ"]
        TABLE --> EVAL["Đánh giá 10 lát cắt<br/>+ Paired Bootstrap CI<br/>(src/evaluation)"]
        TABLE --> UAP3["Tái xếp hạng UA-P3<br/>(src/reranking)"]
        TABLE --> SUB["MIND Test Submission<br/>prediction.zip<br/>(src/submission)"]
        TABLE --> BUNDLE["Serving Bundle<br/>1 FAISS Index + Popular<br/>(src/indexing)"]
        BUNDLE --> API["FastAPI + Circuit Breaker<br/>+ UA-P3 + Web UI<br/>(src/serving)"]
    end
```

### Bản đồ các module trong mã nguồn

| Thư mục / File | Vai trò chính |
|---|---|
| `src/ingest/mind.py` | Đọc `behaviors.tsv`, `news.tsv` của MIND Large theo lô và ghi Parquet nén `zstd` |
| `src/features/` | `prepare_mind.py` (ánh xạ `user_idx`/`item_idx`, mask `seen_in_train`), `temporal_split.py` (cắt theo thời gian), `news_content.py` (feature store TF-IDF/Category/Entity cho baseline) |
| `src/models/registry.py` | Factory thống nhất mọi mô hình: `random`, `popularity`, `itemknn`, `mf`, `bpr`, `content_based`, `sasrec`, `plm_miner` |
| `src/models/plm_miner/` | Mô hình trung tâm: `inputs.py`, `data.py`, `news_encoder.py`, `user_encoder.py`, `model.py`, `train.py`, `recommender.py` |
| `src/reranking/` | `popularity_diversity.py` (Static P3), `user_adaptive.py` (UA-P3 + Calibration $C_{\text{KL}}$), `pipeline.py`, `evaluate_uap3.py` |
| `src/evaluation/` | `ranking_metrics.py` (NDCG, Recall, HitRate, MRR, AUC/MRR chuẩn MIND), `beyond_accuracy.py` (Coverage, Gini), `item_slices.py`, `bootstrap.py`, `compare_models.py` |
| `src/analysis/` | `mind_eda.py` (thống kê khám phá MIND), `error_analysis.py` (phân tích lỗi & ca điển hình) |
| `src/indexing/` | `faiss_index.py` (`IndexIDMap2(IndexFlatIP)`), `retrievers.py`, `multi_source.py` (RRF), `build_bundle.py`, `evaluate_retrieval.py` |
| `src/serving/` | `app.py` (FastAPI), `resources.py`, `pipeline.py` (2 tầng + Circuit Breaker), `reranking.py`, `benchmark.py`, `static/` (Web UI) |
| `src/submission/` | Sinh và xác thực `prediction.txt` / `prediction.zip` dạng streaming, hỗ trợ `--resume` và đối chiếu `behaviors.tsv` gốc |
| `configs/experiment/` | Mỗi thí nghiệm khai báo trong một file YAML (`exp00`..`exp07`) |
| `scripts/gpu/` | `pack_for_gpu.py` (đóng gói Parquet), `benchmark_gpu_batch.py` (đo VRAM/throughput theo batch thật), `run_cloud_gpu.sh` (train GPU Option B + Full Dev eval + `--resume` tự động), `sync_progress.sh` & `handoff_to_gpu.sh` (đồng bộ và chuyển tiếp tiến độ giữa các máy GPU) |
| `scripts/setup_demo.py` | Khôi phục checkpoint `PLM-MINER v2 Refit` từ `artifacts/release/` (`<=45 MiB/part`) và dựng FAISS serving bundle tự chứa cho demo mà không cần tải dữ liệu MIND gốc |

---

## 2. Dữ liệu MIND Large & Giao thức chống rò rỉ thời gian

### 2.1. Quy mô dữ liệu (`reports/mind_eda/summary.json`)

Toàn bộ danh mục sau khi gộp cả 3 tập có **`130,379` bài báo duy nhất** (`18` chuyên mục chính) và **`711,222` người dùng** trong tập Train:

| Tập | Thời gian (2019) | Số bài báo | Impressions | Tổng ứng viên | Nhãn click | Ghi chú |
|---|---|---:|---:|---:|---|---|
| **Train** | 09/11 – 14/11 | 101,527 | 2,232,748 | 83,507,374 | Có (`3,383,656` click, CTR 4.05%) | Chia tiếp thành Sub-Train & Temporal Val |
| **Dev** | 15/11 | 72,023 | 376,471 | 14,085,557 | Có (`574,845` click, CTR 4.08%) | Dùng làm **tập kiểm thử offline cuối cùng** |
| **Test** | 16/11 – 22/11 | 120,961 | 2,370,727 | 93,115,001 | Không nhãn | ~86% ứng viên là bài mới chưa xuất hiện ở Train |

### 2.2. Giao thức 2 giai đoạn theo thời gian — Phương án B (`src/features/temporal_split.py`)

Để vừa loại bỏ hoàn toàn hiện tượng *optimistic bias* (không bao giờ tinh chỉnh tham số hay chọn checkpoint trên Dev), vừa **đồng nhất 100% tập huấn luyện (`Full Train 09–14/11`) và mặt nạ bài lạnh trên `Full Dev`** giữa mọi mô hình nền và `PLM-MINER`, đồ án áp dụng **Giao thức 2 giai đoạn (Option B)** theo mốc thời gian `2019-11-14 00:00:00` (lưu manifest tại `reports/temporal_split_manifest.json`):

```text
  Giai đoạn 1 — Chọn mô hình & siêu tham số (chống rò rỉ 100%):
    Sub-Train (09–13/11)     ──▶ Temporal Val (14/11)
    1,801,231 impressions        431,517 impressions
    2,712,612 clicks             671,044 clicks
    (Fit TF-IDF b4_subtrain,     (Chọn trọng số Content-Based, UA-P3,
     train PLM-MINER Stage 1)     và best_opt_step của PLM-MINER;
                                  theo dõi cả val_ndcg@10 & val_catalog_cold_ndcg@10)

  Giai đoạn 2 — Refit khóa tham số & Đánh giá cuối (không chạm Dev lúc train):
    Full Train (09–14/11)    ──▶ Full Dev (15/11)          ──▶ Test (16–22/11)
    2,232,748 impressions        376,471 impressions           2,370,727 impressions
    3,383,656 clicks             574,845 clicks                (Nộp prediction.zip)
    (Khóa toàn bộ tham số,       (CHỈ dùng báo cáo cuối,
     refit mọi model trên         khớp 100% mask Full Train)
     cùng Full Train 09–14/11)
```

Quy tắc chống rò rỉ được thực thi trong mã nguồn:
- **Sub-Train** chỉ gồm các bản ghi có `timestamp < 2019-11-14` (`97,165` bài, `654,870` users).
- Trên **Temporal Val**, cả **mặt nạ bài lạnh** (`*_seen_in_train_mask`, `44.33%` impression chứa bài lạnh) lẫn **trạng thái user đã biết** (`is_known_user`, `16.37%` impression là user mới ngày 14/11) đều được tính lại chặt chẽ theo Sub-Train (giữ lại cột `*_full_train_*` để đối chiếu và giữ nguyên `user_idx` cho gom cụm Bootstrap).
- Ở Giai đoạn 1, mọi bộ đặc trưng thống kê (`b4_subtrain` TF-IDF/OneHot, SVD smoke, click counts của `UA-P3`) chỉ fit trên `subtrain_item_mask.npy` / `temporal/subtrain/positive_interactions`, tuyệt đối không nhìn dữ liệu ngày `14/11`.
- Ở Giai đoạn 2 (**Refit** — `exp06_mind_plm_miner_refit.yaml`), mọi siêu tham số và ngân sách bước học (`max_total_steps` quy đổi tương đương theo số epoch tối ưu từ Giai đoạn 1) được khóa cứng với `val_impressions: null` — **Full Dev (`15/11`) không bao giờ bị nhìn trong quá trình train/refit**.
- Khi đánh giá truy hồi toàn catalog (`src/indexing/evaluate_retrieval.py`), chế độ `--catalog-filter timestamp` lọc theo thời điểm xuất hiện sớm nhất của từng bài báo để **tuyệt đối không truy hồi `26,228` bài báo tương lai của tập Test (`16–22/11`)** hay bài xuất hiện muộn hơn trong ngày `15/11`.

---

## 3. Các mô hình nền (Baselines)

Các mô hình nền đều kế thừa `BaseRecommender` ([src/models/base.py](../src/models/base.py)) và đăng ký trong [src/models/registry.py](../src/models/registry.py):

| Mã | Mô hình | Cách hoạt động | Điểm mạnh / Hạn chế trên MIND | Full Dev NDCG@10 | Catalog-Cold NDCG@10 | File nguồn |
|---|---|---|---|---:|---:|---|
| `exp00` | **Random** | Chấm điểm ngẫu nhiên có seed | Mốc sàn kiểm định pipeline | 0.2872 | — | `src/models/baselines/random.py` |
| `exp01` | **Popularity** | Xếp hạng theo tần suất click ở Train | Ổn cho user rỗng lịch sử; mù với bài mới & không cá nhân hóa | 0.3079 | — | `src/models/baselines/popularity.py` |
| `exp02` | **ItemKNN** | Độ tương đồng đồng-click giữa các bài | Thưa mạnh trên tin tức có vòng đời ngắn | 0.2907 | — | `src/models/baselines/itemknn.py` |
| `exp03` | **MF (BCE)** | Phân rã ma trận pointwise loss | Phụ thuộc hoàn toàn vào ID | 0.2929 | — | `src/models/matrix_factorization/` |
| `exp05` | **ID-SASRec (50K)** [5] | Transformer tự chú ý trên chuỗi ID click (50K mẫu) | Bắt được thứ tự đọc; bài chưa thấy ở Train bị mask điểm 0 | 0.3106 | 0.2617 | `src/models/sequential/` |
| `exp05c` | **ID-SASRec (Full)** [5] | Transformer tự chú ý streaming toàn bộ `3.38M` clicks Train (GPU L40S) | Mạnh trên bài ấm (`head_item = 0.4909`); suy sụp mạnh trên bài lạnh (`0.2790`) | 0.3950 | 0.2790 | `src/models/sequential/` |
| `exp04` | **BPR-MF** [4] | Phân rã ma trận học xếp hạng cặp streaming | Tốt trên bài/user ấm; hoàn toàn mù với bài mới | 0.3572 | 0.2934 | `src/models/bpr/` |
| `exp05` | **Content-Based** | Cosine hồ sơ user (trung bình lịch sử) với trọng số chọn trên Temporal Val (`b4_subtrain`): TF-IDF tiêu đề (`0.55`) + tóm tắt (`0.30`) + chuyên mục con (`0.10`) + title entity (`0.05`), refit trên Full Train (`b4`) | Chấm tốt mọi bài mới; nhưng biểu diễn túi từ nông và gộp lịch sử thành 1 vector đơn làm nhoè đa sở thích | 0.3936 | 0.5124 | `src/models/content_based/` |
| `exp05b` | **Content-Based + Pop** | `exp05` + popularity fallback cho user rỗng lịch sử (chọn trên Temporal Val) | Cải thiện user rỗng lịch sử (`+0.0020` Cold-User NDCG@10) | 0.3942 | 0.5095 | `src/models/content_based/` |
| `exp06` refit | **PLM-MINER v2 (Chính)** | `BGE-base-en-v1.5` (fine-tune 2 lớp) + `MINER` 16 sở thích + `Recency` + `CAUM` (Option B Refit Full Train, `43,658` bước trên GPU L40S) | Dẫn đầu tuyệt đối mọi nhóm chính (`AUC = 0.6973`, `Warm User AUC = 0.7096`, `+0.0462` NDCG@10 vs `exp05b`, `p < 0.001`) và vượt `ID-SASRec Full` `+0.1793` trên bài lạnh | **0.4417** | 0.4583 | `src/models/plm_miner/` |

---

## 4. Kiến trúc trung tâm: `PLM-MINER` (`src/models/plm_miner/`)

`PLM-MINER` v2 kết hợp một **Pretrained Language Model News Encoder** (`BAAI/bge-base-en-v1.5` [12] ở cấu hình chính, lấy cảm hứng từ PLM-NR [9]; các ablation `exp06a..d` dùng `roberta-base` [3]) với **MINER Multi-Interest User Encoder** [2] và **CAUM Candidate Cross-Attention** [13] trong một mạng end-to-end duy nhất.

```mermaid
flowchart TB
    TEXT["Văn bản bài báo:<br/>[CAT] category / subcategory [TITLE] title [ABS] abstract"] --> ENC["1 · PLMNewsEncoder (news_encoder.py)<br/>BGE-base-en-v1.5 (fine-tune 2 lớp trên, max_tokens=96)<br/>+ Additive Attention Pooling → Linear(768→256) + LayerNorm"]
    ENC -->|"Huấn luyện: in-batch deduplication<br/>+ cache 10 lớp đóng băng<br/>Suy luận: encode_all() 1 lần"| TABLE[("news_table<br/>130,379 × 256d")]
    TABLE --> HIST["Lịch sử đọc H (≤ 50 bài)<br/>+ category_ids"]
    TABLE --> CAND["Bài ứng viên e_c<br/>+ category_ids"]
    HIST --> POLY["2 · MINERUserEncoder (user_encoder.py)<br/>Recency Embedding + K=16 Poly-Attention (Category-Aware)<br/>+ Target-Aware Aggregation + CAUM Cross-Attention"]
    CAND --> POLY
    CAND --> PRIOR["Content Prior Bias<br/>w_b^T · e_c"]
    POLY --> SUM(("Điểm s(u, c)"))
    PRIOR --> SUM
    POLY -.->|"Huấn luyện"| DIS["Disagreement Loss<br/>λ_dis = 0.4"]
```

### 4.1. News Encoder (`news_encoder.py`, `inputs.py`)

Hai cài đặt dùng chung giao diện:

1. **`PLMNewsEncoder`** (mô hình chính GPU — [exp06_mind_plm_miner.yaml](../configs/experiment/exp06_mind_plm_miner.yaml)):
   - **Đầu vào đa trường:** `build_news_text()` ghép `[CAT] category / subcategory [TITLE] title` và nối `[ABS] abstract` khi bài có tóm tắt (cũng hỗ trợ `title_only` / `title_abstract` cho ablation). Toàn bộ `130,379` bài được tokenize một lần với `max_tokens = 96` (giảm tỷ lệ cắt cụt Abstract từ 46% xuống 33%) và lưu cache tại `data/processed/mind_large/features/plm_miner/`.
   - **Fine-tuning có kiểm soát:** nạp `BAAI/bge-base-en-v1.5` (kiến trúc BERT-base 12 lớp được pretrain chuyên cho dense retrieval & semantic matching; hoặc `roberta-base` trong các ablation `exp06a..d`), đóng băng 10 lớp dưới (`0..9`) và mở khóa **`trainable_layers = 2`** lớp Transformer trên cùng (tương đồng thiết lập PLM-NR / MINER gốc trên MIND Large).
   - **Additive Attention Pooling:** tính trọng số $\alpha_t = \text{softmax}_t(q^\top \tanh(W h_t))$ trên các token hợp lệ (che padding), cộng có trọng số ra vector ngữ nghĩa, rồi chiếu `Dropout(0.1) → Linear(768 → 256) → LayerNorm(256)`.
   - **In-batch Deduplication, Dynamic Trimming & Frozen Lower-Layer Cache:** trong mỗi bước huấn luyện, các ID lịch sử và ứng viên của cả batch được khử trùng bằng `torch.unique(..., return_inverse=True)` và cắt ngắn theo độ dài token thực tế trong batch để mỗi bài chỉ chạy qua Transformer **đúng 1 lần**. `prepare_frozen_cache()` tính trước đầu ra của 10 lớp dưới đóng băng (`0..9`) cho trọn `130,379` bài (~`17.9 GiB` ở 16-bit), tự đặt trên GPU VRAM khi trống ≥ `22 GiB` sau cấp phát hoặc đặt trên **pinned CPU RAM** (`frozen_cache_device = "auto"`, stream theo batch `non_blocking=True`), cộng thêm `cache_input_dropout(0.1)` khi `train()` (chính xác 0-dropout khi `eval()`), giúp tăng tốc train GPU ~4–5×. Mixed precision tự chọn `bfloat16` trên Ampere+ (`sm_80+`) và `float16 + GradScaler` trên GPU cũ hơn, bật TF32. *(Mã nguồn cũng hỗ trợ `NewsMetaFusion`, mặc định tắt `meta_fusion = false` ở mô hình chính).*
   - **Mã hóa bài báo mới sau triển khai:** bên cạnh `news_table.npy`, trainer tự động lưu trọng số delta của 2 lớp trên + pooling (`exp06*_news_encoder_trainable.pt`, ~30 MB fp16) và hỗ trợ `load_trainable_weights()` + `encode_new_articles()` để mã hóa bài mới trực tiếp vào `news_table` và FAISS sau khi triển khai.
2. **`FeatureNewsEncoder`** (smoke test CPU — [exp06s_mind_plm_miner_cpu.yaml](../configs/experiment/exp06s_mind_plm_miner_cpu.yaml)):
   - Mã hóa đặc trưng cố định (TruncatedSVD 128 chiều của TF-IDF tiêu đề + tóm tắt, chỉ fit trên bài đã thấy ở Train) nối với embedding chuyên mục/chuyên mục con → MLP 2 lớp + GELU + LayerNorm. Dùng để kiểm thử đơn vị và xác minh pipeline trên máy không có GPU.

### 4.2. MINER Multi-Interest User Encoder (`user_encoder.py`)

Người đọc tin thường theo dõi nhiều mảng song song (ví dụ *sports*, *finance*, *weather*). Việc lấy trung bình toàn bộ lịch sử thành một vector đơn sẽ làm nhoè các chủ đề. `MINERUserEncoder` khắc phục bằng 4 cơ chế:

1. **Poly-Attention có Category-Aware Weighting** (MINER Eq. 1–2, Eq. 5):
   Sử dụng `K = 16` vector mã sở thích học được $c_k \in \mathbb{R}^{256}$. Với mỗi bài lịch sử $h_j$ và ứng viên $c_n$, trọng số chú ý được cộng thêm độ tương đồng cosine giữa embedding chuyên mục (`category_dim = 64`, hệ số học được $\lambda_{\text{cat}}$):
   $$\alpha_{n,k,j} = \text{softmax}_j\!\left(c_k^\top \tanh(W_p h_j) + \lambda_{\text{cat}} \cos\!\big(b(\text{cat}_j), b(\text{cat}_n)\big)\right)$$
   > **Tối ưu đại số trong code (`_poly_score`):** Thay vì cấp phát tensor 4 chiều `[B, N, K, D]` để tính $\sum_j \alpha_{n,k,j} h_j$ rồi mới nhân vô hướng với $e_{c_n}$, code tách thừa số phép nhân vô hướng `cand_hist = (candidates · history^T) / sqrt(D)` trước rồi mới gom bằng `einsum("bnkl,bnl->bnk", alpha, cand_hist)`. Cách tính này **tương đương đại số tuyệt đối** nhưng giảm ~10× FLOPs và bộ nhớ RAM.
2. **Target-Aware Interest Aggregation (`MINER-weighted`):**
   Với 16 điểm thành phần $s_{n,k} = \frac{1}{\sqrt{D}} u_{n,k}^\top e_{c_n}$, mô hình học phép chiếu truy vấn `W_e` để quyết định ứng viên $c_n$ khớp nhất với sở thích nào:
   $$w_{n,k} = \text{softmax}_k\!\left(\frac{1}{\sqrt{D}} u_{n,k}^\top \text{GELU}(W_e e_{c_n})\right), \qquad s_{\text{poly}}(u, c_n) = \sum_{k=1}^{K} w_{n,k}\, s_{n,k}$$
3. **Disagreement Regularization** (MINER Eq. 3):
   Trên `K = 16` vector sở thích nền `base_interests(H)`, phạt trung bình phần cosine dương giữa mọi cặp sở thích phân biệt $(k \neq j)$:
   $$\mathcal{L}_{\text{dis}} = \frac{1}{K(K-1)} \sum_{k \neq j} \max\!\big(0,\; \cos(\hat{u}_k, \hat{u}_j)\big)$$
   giúp 16 vector tự chuyên môn hóa thay vì sụp về một cụm duy nhất.
4. **Recency Embedding & CAUM Candidate Cross-Attention:**
   - **Recency Embedding:** cộng vector vị trí học được theo khoảng cách từ bài đọc gần nhất (`pos = 1 .. 50`), giúp mô hình ưu tiên tin tức người dùng vừa quan tâm gần đây hơn tin đọc từ nhiều ngày trước.
   - **Candidate Cross-Attention (CAUM):** bên cạnh 16 sở thích nén, bài ứng viên chú ý trực tiếp vào từng bài trong lịch sử đọc (dùng chung `category_bias` và tích vô hướng `cand_hist`), cộng vào điểm cuối qua cổng học được `caum_gate` (khởi tạo `0.5`). Trọng số chú ý này (`candidate_history_weights()`) đồng thời được dùng khi serving để trích bài lịch sử khớp nhất (`matched_history_news_id`). *(Mã nguồn cũng hỗ trợ `history_self_attn`, mặc định tắt `false` ở mô hình chính để giữ kiến trúc gọn).*
5. **Content Prior Bias & Xử lý lịch sử rỗng:**
   Điểm cuối cùng cộng thêm $w_b^\top e_{c_n}$ (`nn.Linear(256, 1, bias=False)`), học sức hút nội tại từ chính vector ngữ nghĩa của bài báo. Khi người dùng không có lịch sử đọc (`has_history == False`), phần `s_poly` được nhân với 0 an toàn (không sinh `NaN`) và xếp hạng vẫn có tín hiệu phân biệt nhờ Content Prior Bias (hoặc fallback về tần suất click nếu tắt content prior).

### 4.3. Huấn luyện end-to-end & Suy luận CPU (`model.py`, `data.py`, `train.py`, `recommender.py`)

- **Tập mẫu (`ClickSampleDataset`):** mỗi click dương trong Sub-Train (`~2.71M` click trên `1.80M` impressions) tạo thành 1 mẫu `(history ≤ 50 bài mới nhất, [pos, neg_1..neg_4], row)`.
- **Hàm mất mát chuẩn MIND (`model.py`, `in_batch_negatives = false`):** tối ưu Cross-Entropy nghiêm ngặt trên đúng `1` bài dương + `4` bài âm thực sự hiển thị trong cùng impression (`npratio = 4`), loại bỏ hoàn toàn *false negatives* (14% cùng chuyên mục, 9.3% trùng bài dương) và *LogQ popularity bias* từng làm mô hình v1 chững sớm:
  $$\mathcal{L} = \mathcal{L}_{\text{CE}}(\text{logits}, y=0) + 0.4 \cdot \mathcal{L}_{\text{dis}}$$
- **Lịch tối ưu & quản lý VRAM GPU (`exp06_mind_plm_miner.yaml`, `scripts/gpu/`):** `AdamW` với learning rate tách biệt (`lr_head = 1e-4`, `lr_plm = 2e-5`), `weight_decay = 0.01`, linear warmup `5%` + cosine decay, gradient clipping `1.0`, `epochs = 2`, `aux_subcat_weight = 0.0` (tắt ở cấu hình chính). File YAML khai báo `batch_size = 128, grad_accum = 1`; khi chạy qua `scripts/gpu/run_cloud_gpu.sh`, mặc định khởi điểm an toàn `BATCH_SIZE = 32, GRAD_ACCUM = 4` (effective `128`) kèm `--gradient-checkpointing`, có công cụ `scripts/gpu/benchmark_gpu_batch.py` (`RUN_BENCH=1` hoặc `BENCH_ONLY=1`) đo VRAM đỉnh và tốc độ `clicks/s` trên batch MIND thật để chọn cấu hình nhanh nhất còn dư ≥ `4 GB` VRAM, cùng bước smoke check cô lập 20 bước (`artifacts/smoke/gpu_check`, `SMOKE_ONLY=1`) trước khi vào Stage 1.
- **Chọn mô hình & Refit (Phương án B):**
  - *Giai đoạn 1 (`exp06_mind_plm_miner.yaml`, Sub-Train → Temporal Val):* cứ mỗi `5,000` bước tối ưu và cuối mỗi epoch, mô hình gọi `encode_all()` ở chế độ `eval()` rồi đo đồng thời `val_ndcg@10`, `val_auc` và **`val_catalog_cold_ndcg@10`** trên 20,000 impression Temporal Val; ghi nhận `best_opt_step`.
  - *Giai đoạn 2 (`exp06_mind_plm_miner_refit.yaml`, Full Train Refit):* khóa toàn bộ siêu tham số và tự động quy đổi `max_total_steps = round(best_opt_step × 3,383,656 / 2,712,612)` tương đương số epoch tối ưu từ Giai đoạn 1, train lại trên `Full Train (09–14/11)` với `--no-val` (`val_impressions: null`, không nhìn Dev) rồi đánh giá trên `Full Dev (15/11)` với mask khớp 100% cùng mọi baseline.
  - *So sánh SOTA & Ablations (`RUN_ABLATIONS=1`):* `exp06a_roberta_mean.yaml` (Mean Pooling), `exp06b_plm_nrms.yaml` (PLM-NR / NRMS [14]), `exp06c_miner_vanilla.yaml` (MINER ACL 2022 gốc) và `exp06d_roberta_miner_v2.yaml` (cô lập đóng góp của `BGE-base-en-v1.5` so với `RoBERTa-base`).
- **Checkpoint gọn nhẹ cho CPU:** file `.pkl` lưu `news_table` (`130,379 × 256`, `float32`, ~133 MB), `user_encoder` (~0.6 MB), `item_category`, `observed_item_mask` (tách biệt rõ khỏi `indexable_item_mask` để FAISS lập chỉ mục trọn `130,379` bài kể cả bài lạnh), và `popular_items_fallback`. Trọng số delta của `PLMNewsEncoder` được lưu tách riêng tại `*_news_encoder_trainable.pt` (~30 MB) để cập nhật bài mới mà không làm chậm suy luận CPU.

---

## 5. Tái xếp hạng có trách nhiệm: `P3` & `UA-P3` (`src/reranking/`)

Xếp hạng thuần theo xác suất click thường tạo hiệu ứng "bong bóng lọc" (lặp đi lặp lại 1–2 chuyên mục) và thiên vị bài phổ biến (*popularity bias*). Hệ thống cung cấp hai bộ tái xếp hạng greedy ở tầng hậu xử lý:

- **Static `P3`** ([popularity_diversity.py](../src/reranking/popularity_diversity.py)): áp dụng một bộ trọng số cố định $(w_{\text{rel}}, w_{\text{div}}, w_{\text{tail}})$ cho mọi người dùng.
- **`UA-P3` — User-Adaptive & Calibrated P3** ([user_adaptive.py](../src/reranking/user_adaptive.py), cấu hình [exp07_mind_plm_miner_uap3.yaml](../configs/experiment/exp07_mind_plm_miner_uap3.yaml)):
  - Tính phân phối chuyên mục $p_u$ từ lịch sử đọc (độ dài hợp lệ $n$) và **entropy chuẩn hóa có làm mịn Bayesian** (`entropy_shrinkage` $m = 5.0$, tiên nghiệm $H_0 = 0.5$ để lịch sử ngắn không bị kéo cực đoan về $0$ hay $1$):
    $$H_{\text{raw}}(u) = \frac{-\sum_c p_u(c) \log p_u(c)}{\log |\mathcal{C}|} \in [0, 1], \qquad H(u) = \frac{n \cdot H_{\text{raw}}(u) + m \cdot 0.5}{n + m}$$
    *(nếu lịch sử rỗng, dùng $H = 0.5$ và tắt hạng mục hiệu chuẩn).*
  - Điều chỉnh trọng số theo đúng tính cách đọc của từng người (người đọc chuyên sâu $H \approx 0$ giữ độ liên quan cao; người thích khám phá $H$ lớn được tăng đa dạng lên tới $2\times$; nếu tổng `div + tail + cal > 1` thì chuẩn hóa lại và kẹp `rel = 0`):
    $$\text{div}(u) = \beta_0 \cdot 2H, \quad \text{tail}(u) = \gamma_0 \cdot (0.5 + H), \quad \text{cal}(u) = \lambda_0, \quad \text{rel}(u) = 1 - \text{div}(u) - \text{tail}(u) - \text{cal}(u)$$
    *(cấu hình chính `exp07` & serving: $\beta_0 = 0.15,\; \gamma_0 = 0.05,\; \lambda_0 = 0.05,\; m = 5.0$).*
  - Ở mỗi bước chọn greedy $t = 1 \dots K$, chấm điểm từng ứng viên còn lại $i$:
    $$\text{score}(i) = \text{rel}(u)\, r_i + \text{div}(u)\, d_i + \text{tail}(u)\, t_i + \text{cal}(u)\, c_i$$
    trong đó:
    - $r_i \in [0, 1]$: điểm relevance chuẩn hóa min-max trong tập ứng viên.
    - $d_i \in \{0, 1\}$: bằng `1` nếu chuyên mục của bài $i$ chưa xuất hiện trong danh sách đã chọn.
    - $t_i = 1 - \frac{\log(1 + \text{clicks}_{\text{train}}(i))}{\log(1 + \max \text{clicks}_{\text{train}})}$: điểm mới lạ đuôi dài (*long-tail novelty*, chỉ tính từ click Train).
    - $c_i$: lợi ích hiệu chuẩn theo Steck [6], bằng chuẩn hóa min-max của $-\text{KL}\!\big(p_u \,\|\, \tilde{q}(S \cup \{i\})\big)$ với phân phối làm mịn $\tilde{q} = (1 - \alpha) q + \alpha p_u$ ($\alpha = 0.01$).

---

## 6. Đánh giá chặt chẽ, Phân tích lỗi & Xuất file nộp MIND Test

### 6.1. Giao thức đánh giá 10 lát cắt & Bootstrap CI (`src/evaluate.py`, `src/evaluation/`)

Mỗi lần chạy `python -m src.evaluate --config <yaml>` tính đồng thời:

- **Chỉ số xếp hạng:** `NDCG@K`, `Recall@K`, `HitRate@K`, `MRR@K` ($K \in \{5, 10, 20\}$), cùng **`AUC`** và **`MRR`** đúng định nghĩa chuẩn bảng xếp hạng MIND [1] (tính trên toàn bộ ứng viên, không cắt top-K).
- **Chỉ số Beyond-Accuracy:** `Catalog Coverage@10`, `Gini Index@10`, `Category Diversity@10`, `Long-Tail Exposure@10` và `Miscalibration C_KL@10`.
- **10 lát cắt đánh giá:**
  - *Cấp độ impression / user:* `overall`, `cold_item` (impression có ít nhất 1 ứng viên chưa thấy ở Train), `warm_item`, `cold_user` (lịch sử ≤ 5 hoặc user chưa thấy), `warm_user`.
  - *Cấp độ bài được click (item slices):* `head_item` (top 20% bài nhiều click nhất ở Train), `long_tail_item` (80% còn lại có click), `zero_click_item` (0 click ở Train), `catalog_cold_item` (bài click chưa từng xuất hiện trong Train), `catalog_warm_item`.
- **Kiểm định thống kê (`bootstrap.py`, `compare_models.py`):** lấy mẫu lại **User-Clustered Paired Bootstrap** (1,000 lần, khoảng tin cậy 95%, p-value hai phía) [10] — mọi impression của cùng một `user_idx` được gom thành 1 cụm (user ẩn danh là cụm đơn) để không đánh giá thấp phương sai do lặp người dùng.

### 6.2. Phân tích lỗi & Nộp bài MIND Test (`src/analysis/`, `src/submission/`)

- **`src/analysis/error_analysis.py`:** phân nhóm nguyên nhân xếp hạng sai (lịch sử rỗng, bài lạnh, lệch chủ đề, độ dài danh sách ứng viên) và trích xuất case study định tính thực tế từ MIND Dev.
- **`src/submission/`:** chạy suy luận streaming trên trọn vẹn `2,370,727` impressions của MIND Test (`93,115,001` ứng viên), ghi định dạng `impression_id [r1,r2,...]` vào `prediction.txt` và nén `prediction.zip`. Hỗ trợ `--resume` khi bị gián đoạn và `--require-raw` để đối chiếu từng dòng với `behaviors.tsv` gốc (đảm bảo khớp thứ tự, đủ số ứng viên, không trùng hạng, 0 ứng viên thiếu).

---

## 7. Đóng gói Bundle, Truy hồi FAISS & Phục vụ trực tuyến

### 7.1. Serving Bundle tự chứa (`src/indexing/build_bundle.py`)

Từ checkpoint `PLM-MINER`, lệnh `make build-serving-bundle` tạo thư mục `artifacts/serving/current/` tự chứa và có kiểm tra toàn vẹn SHA-256 trong `manifest.json`:

```text
artifacts/serving/current/
├── manifest.json                # Phiên bản mô hình, metadata, SHA-256 của từng artifact
├── mappings/
│   ├── users.parquet            # user_id <-> user_idx (711,222 users)
│   └── items.parquet            # news_id <-> item_idx (130,379 items)
├── models/
│   └── ranker.pkl               # PLMMINERRecommender (CPU, chứa news_table + MINERUserEncoder)
├── indexes/
│   ├── sequential.faiss         # 1 chỉ mục FAISS chính xác: IndexIDMap2(IndexFlatIP) 130,379 × 256d
│   └── sequential.meta.json     # Metadata chỉ mục (metric=inner_product, dim=256, num_items=130,379)
├── popularity.npz               # Top bài phổ biến fallback cho pure cold user
└── rerank_metadata.npz          # Chuyên mục bài báo + train click counts cho UA-P3 trực tuyến
```

> Vì `PLMMINERRecommender` cài đặt `item_factors` (`news_table`), `encode_history_multi_interest(num_vectors=4)` (chọn Top-4 vector sở thích nổi bật nhất không trùng lặp để truy vấn batch FAISS và hợp nhất theo điểm max — giải quyết mâu thuẫn trung bình sở thích giữa MINER và Retrieval), và tách biệt rõ **`indexable_item_mask`** khỏi **`observed_item_mask`**, `indexable_item_ids()` trong [src/indexing/branches.py](../src/indexing/branches.py) xây dựng **1 chỉ mục FAISS duy nhất phủ trọn `130,379` bài (bao gồm 100% bài mới 0 click)**. Khi đánh giá truy hồi trên `Dev (15/11)`, [evaluate_retrieval.py](../src/indexing/evaluate_retrieval.py) dùng `faiss.IDSelectorBitmap` lọc theo `first_seen_timestamp <= impression_timestamp` (**0 bài tương lai**) và hỗ trợ `--eval-end-to-end` đo đồng thời `Recall`, `End-to-End NDCG@10` và độ trễ qua nhiều kích thước pool (`50..800`).

### 7.2. Luồng xử lý yêu cầu trực tuyến (`configs/serving/mind_production.yaml`, `src/serving/pipeline.py`)

```mermaid
sequenceDiagram
    participant C as Client / Web UI
    participant API as FastAPI (app.py)
    participant P as RecommendationPipeline
    participant R as MultiSourceRetriever (FAISS + Pop)
    participant K as PLM-MINER CPU Ranker
    participant RR as UA-P3 (tùy chọn)

    C->>API: POST /recommend (user_id, history_news_ids, top_k, diversify?)
    API->>P: run_in_threadpool(recommend)
    P->>R: 2 nguồn song song:<br/>sequential Top-4 Multi-Interest FAISS (limit 600, w=1.0, 100ms)<br/>popular (limit 500, w=0.25, 50ms)
    R-->>P: Trộn bằng RRF (k=60) → ~800 ứng viên
    alt Có user_id hoặc history & còn ngân sách thời gian
        P->>K: Chấm lại top-200 ứng viên (timeout 150ms,<br/>deadline tổng 300ms, max_inflight=16)
        K-->>P: Điểm MINER + matched_history_news_id (lỗi/quá giờ/quá tải → giữ thứ tự RRF)
    else Pure cold user (không user_id lẫn history)
        P-->>P: Fallback COLD_USER (popular)
    end
    opt diversify = true
        P->>RR: Tái xếp hạng UA-P3 trên pool 50 bài
        RR-->>P: Top-K đã đa dạng hóa & hiệu chuẩn
    end
    P-->>API: RecommendationResponse + reason_code + latency_ms
    API-->>C: HTTP 200 JSON
```

### 7.3. Cơ chế đảm bảo hiệu năng & độ tin cậy (`src/serving/`)

- **Kiểm soát luồng CPU (`resources.py`):** tự động giới hạn số thread nội bộ cho OpenBLAS / OpenMP / FAISS / PyTorch (`_limit_intra_op_threads`) để tránh tranh chấp luồng (*oversubscription*) khi phục vụ nhiều request đồng thời.
- **Bộ nhớ đệm truy vấn (`_cache_history_encoding`):** gắn `lru_cache(maxsize=4096)` lên cả `encode_history()` lẫn `encode_history_multi_interest()` giúp tái sử dụng vector truy vấn khi lặp lịch sử đọc.
- **Circuit Breaker & Graceful Degradation (`pipeline.py`):**
  - Ngân sách toàn request (`request_deadline_ms = 300`): thời gian còn lại sau Stage 1 chính là timeout tối đa cho Stage 2 (trần `rank_timeout_ms = 150`).
  - Chống nghẽn hàng đợi bằng `BoundedSemaphore(rank_max_inflight = 16)` không chặn (`blocking=False`): khi quá tải lập tức cắt tải (`RANKER_OVERLOADED`) và trả thứ tự truy hồi RRF thay vì xếp hàng gây đổ dây chuyền.
  - Mọi lỗi truy hồi/xếp hạng/tái xếp hạng đều hạ cấp an toàn về HTTP 200 với cờ `degraded = true` và `fallback_reason` rõ ràng (`COLD_USER`, `RETRIEVER_TIMEOUT`, `RETRIEVER_ERROR`, `RANKER_TIMEOUT`, `RANKER_OVERLOADED`, `RANKER_ERROR`).
- **API Endpoints & Web UI (`app.py`, `static/`):**
  - `GET /`: Giao diện Web đọc tin tương tác (chọn persona có sẵn hoặc tự nhập lịch sử đọc, bật/tắt `UA-P3`, xem lý do gợi ý và thời gian phản hồi).
  - `GET /health` (liveness) & `GET /ready` (readiness kèm `model_version`).
  - `GET /api/personas`: Danh sách hồ sơ người đọc mẫu từ MIND.
  - `POST /recommend`: API gợi ý chuẩn Pydantic v2 (trả `news_id`, `score`, `rank`, `reason_code`, `reason_evidence`, `strategy`, `degraded`, `diversified`, `latency_ms`).
  - `POST /api/recommend-rich`: Trả thêm metadata bài báo (`title`, `category`, `subcategory`, `abstract`, `url`) cho Web UI.
- **Đóng gói Container (`Dockerfile`, `docker-compose.yml`):** multi-stage build `python:3.10-slim` với PyTorch CPU wheel, chạy dưới user không đặc quyền (`uid 10001`), filesystem `read_only: true`, mount `artifacts:ro`, đặt `OMP_NUM_THREADS=1` và tích hợp `HEALTHCHECK` vào `/ready`.

---

## 8. Tài liệu tham khảo

1. **MIND:** F. Wu et al., *MIND: A Large-scale Dataset for News Recommendation*, ACL 2020.
2. **MINER:** J. Li et al., *MINER: Multi-Interest Matching Network for News Recommendation*, Findings of ACL 2022.
3. **RoBERTa:** Y. Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach*, arXiv:1907.11692, 2019.
4. **BPR:** S. Rendle et al., *BPR: Bayesian Personalized Ranking from Implicit Feedback*, UAI 2009.
5. **SASRec:** W.-C. Kang & J. McAuley, *Self-Attentive Sequential Recommendation*, ICDM 2018.
6. **Calibration ($C_{\text{KL}}$):** H. Steck, *Calibrated Recommendations*, RecSys 2018.
7. **RRF:** G. V. Cormack, C. L. A. Clarke & S. Buettcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009.
8. **FAISS:** J. Johnson, M. Douze & H. Jégou, *Billion-scale similarity search with GPUs*, IEEE TBD 2019.
9. **PLM-NR:** C. Wu et al., *Empowering News Recommendation with Pre-trained Language Models*, SIGIR 2021.
10. **Bootstrap:** B. Efron & R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.
11. **NDCG:** K. Järvelin & J. Kekäläinen, *Cumulated Gain-Based Evaluation of IR Techniques*, ACM TOIS 2002.
12. **BGE:** Beijing Academy of Artificial Intelligence, *BAAI/bge-base-en-v1.5 Model Card*, Hugging Face, 2023.
13. **CAUM:** T. Qi et al., *News Recommendation with Candidate-aware User Modeling*, SIGIR 2022.
14. **NRMS:** C. Wu et al., *Neural News Recommendation with Multi-Head Self-Attention*, EMNLP-IJCNLP 2019.
