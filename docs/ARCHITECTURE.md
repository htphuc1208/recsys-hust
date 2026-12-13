# Kiến trúc hệ thống `recsys-hust` — gợi ý tin tức trên MIND Large

> Cập nhật: 07/12/2026, nhánh `feat/cog-news-full`.
> Tài liệu này mô tả **code hiện tại**. Số liệu chi tiết và nhật ký thí nghiệm ở
> [reports/cog_news_progress.md](../reports/cog_news_progress.md); kế hoạch ban đầu ở
> [ROADMAP.md](../ROADMAP.md). Các ký hiệu [1], [2]… trỏ tới mục **Tài liệu tham khảo** ở cuối.

---

## 0. Tóm tắt trong 1 phút

* **Bài toán.** Mỗi lần người dùng mở trang tin (một *impression*), hệ thống hiện một danh sách
  bài ứng viên; ta phải xếp hạng sao cho bài người dùng sẽ click nằm trên cùng. Dữ liệu là
  MIND Large của Microsoft [1].
* **Khó nhất là "bài lạnh".** Trên tập Test, **86% bài ứng viên chưa từng xuất hiện khi train**
  (tin tức mới ra mỗi ngày). Mô hình chỉ dựa vào lịch sử click (BPR, SASRec) gần như "mù" với
  những bài này.
* **Giải pháp chính: `CA-Gate + CoG-News` (exp14t3).**
  1. Nhiều "nhánh" chấm điểm khác nhau: Content (nội dung), BPR (cộng tác), SASRec (chuỗi),
     Popularity (độ phổ biến) và **CoG-News** — mô hình sâu mới (DeBERTa-v3 + đồ thị thực thể +
     bộ mã hoá đa sở thích).
  2. **CA-Gate** là "trọng tài": với từng cặp (người dùng, bài), nó nhìn xem nhánh nào *đáng tin*
     (ví dụ bài 0 click → BPR vô nghĩa) rồi trộn điểm theo trọng số phù hợp.
  3. (Tuỳ chọn) **UA-P3** sắp xếp lại top-K để đa dạng chuyên mục, điều chỉnh theo từng người.
* **Kết quả (Full Dev, 376,471 impressions):** NDCG@10 **0.4073** so với 0.3920 của mô hình tốt
  nhất trước đó (Content + popularity) → **+1.54 điểm, có ý nghĩa thống kê**; bài lạnh +5.48 điểm.
  Chi tiết ở [§7](#7-kết-quả).

---

## 1. Bức tranh tổng thể

```mermaid
flowchart LR
    subgraph DATA["1 · Dữ liệu (src/ingest, src/features)"]
        RAW[MIND Large ZIP] --> PARQ[Parquet: impressions,<br/>news, mappings]
        PARQ --> FEAT[Đặc trưng tin:<br/>TF-IDF, category, entity]
        PARQ --> SPLIT[Chia theo thời gian:<br/>Sub-Train / Val / Dev]
    end

    subgraph TRAIN["2 · Huấn luyện (src/models)"]
        SPLIT --> BR[Các nhánh:<br/>Content · BPR · SASRec · Popularity]
        SPLIT --> COG[CoG-News<br/>GPU Kaggle T4]
        BR --> GATE[CA-Gate<br/>train trên Temporal Val]
        COG --> GATE
    end

    subgraph OUT["3 · Sử dụng"]
        GATE --> EVAL[Đánh giá offline<br/>src/evaluation]
        GATE --> SUB[Nộp bài MIND Test<br/>src/submission]
        BUNDLE[Serving bundle + FAISS<br/>src/indexing] --> API[API FastAPI + Web UI<br/>src/serving]
    end
```

| Thư mục | Vai trò |
|---|---|
| `src/ingest`, `src/features` | Đọc ZIP MIND → Parquet; trích đặc trưng tin; chia tập theo thời gian (`temporal_split.py`) |
| `src/models/*` | Mọi mô hình; đăng ký tên trong `src/models/registry.py` (`content_based`, `bpr`, `sasrec`, `cog_news`, `ca_gate`, …) |
| `src/reranking` | P3 và **UA-P3** (tái xếp hạng đa dạng/công bằng) |
| `src/evaluation` | Chỉ số xếp hạng, bootstrap, **so sánh ghép cặp giữa 2 mô hình** (`compare_models.py`) |
| `src/indexing` | Dựng serving bundle + chỉ mục FAISS [17] cho truy hồi |
| `src/serving` | API 2 tầng (truy hồi → xếp hạng → tái xếp hạng) + giao diện web |
| `src/submission` | Sinh `prediction.zip` đúng định dạng leaderboard MIND |
| `configs/experiment` | Mỗi thí nghiệm = 1 file YAML (`expXX_*.yaml`; bản giao thức thời gian ở `temporal/`) |

---

## 2. Dữ liệu và giao thức đánh giá "không gian lận"

### 2.1. MIND Large

| Tập | Thời gian | Impressions | Ghi chú |
|---|---|---:|---|
| Train | 09–14/11/2019 | ~2.23M | có nhãn click |
| Dev | 15/11 | 376,471 | có nhãn — dùng làm **test offline** |
| Test | 16–22/11 | 2,370,727 | **không có nhãn**, 86% ứng viên là bài mới |

### 2.2. Chia theo thời gian (`src/features/temporal_split.py`)

Lỗi cũ của dự án: chọn siêu tham số trực tiếp trên Dev rồi báo cáo luôn trên Dev → số liệu bị
"thổi phồng". Code hiện tại tách thêm một tập kiểm định *trước* Dev về mặt thời gian:

```
 09/11 ─────────── 13/11 │ 14/11        │ 15/11
 Sub-Train (1.80M imp.)  │ Temporal Val │ Dev (376K)
 train mọi nhánh         │ (431K imp.)  │ CHỈ để báo cáo,
                         │ tune + train │ không chọn gì
                         │ CA-Gate      │
```

Quy tắc chống rò rỉ: Sub-Train chỉ gồm dòng có `timestamp < 14/11`; cờ "bài đã thấy khi
train" của Val được tính lại theo Sub-Train; cạnh co-click của đồ thị chỉ lấy từ Sub-Train.

### 2.3. Cách đo (`src/evaluation`)

* **NDCG@10** [19] — chỉ số chính; thêm Recall@10, MRR@10, và **AUC / MRR đúng định nghĩa
  leaderboard MIND** [1] (MRR trung bình mọi click, không cắt ở 10).
* **Chia nhóm (slice):** người dùng lạnh/ấm (≤ 5 click), không có lịch sử, bài lạnh
  (`catalog_cold`: chưa từng hiện khi train)…
* **So sánh ghép cặp** (`compare_models.py`): hai mô hình chấm *cùng* impressions; lấy mẫu lại
  bootstrap **theo người dùng** 1,000 lần [18][20] → khoảng tin cậy 95% và p-value cho hiệu
  số. Ký hiệu ✓ = khoảng tin cậy không chứa 0 (khác biệt có ý nghĩa).

---

## 3. Các nhánh nền (baseline branches)

| Nhánh | Ý tưởng | Mạnh / yếu | File |
|---|---|---|---|
| **Content** | Hồ sơ người dùng = trung bình vector nội dung các bài đã đọc (TF-IDF tiêu đề 0.35, tóm tắt 0.20, chuyên mục 0.15, chuyên mục con 0.10, entity 0.20); điểm = cosine. Người dùng không có lịch sử → dùng độ phổ biến (`exp05b`) | Chấm được mọi bài, kể cả bài mới / không nắm được hành vi cộng tác | `src/models/content_based/recommender.py` |
| **BPR** [2] | Phân rã ma trận user × item, học bằng xếp hạng cặp | Tốt với người dùng/bài nhiều click / bài mới → không có vector | `src/models/bpr/` |
| **SASRec** [3] | Transformer tự chú ý trên chuỗi click, dự đoán bài kế tiếp | Nắm thứ tự đọc / chỉ biết ID bài đã train. Code mới: train streaming trên toàn bộ click, bài chưa train cho điểm 0 thay vì vector ngẫu nhiên | `src/models/sequential/` |
| **Popularity** | Số click trong tập train | Tốt cho người dùng không lịch sử / mất tác dụng khi ngày test cách xa ngày train | `src/models/hybrid/ca_gate.py` (`PopularityPrior`) |

---

## 4. CoG-News — mô hình sâu mới (`src/models/cog_news/`)

**CoG-News** = *Cold-aware Graph-enhanced multi-interest News recommender*. Ý tưởng: thay vì nhớ
ID bài, hãy **hiểu nội dung** bài (để chấm được bài mới) và **mượn tín hiệu cộng tác** từ bài cũ
sang bài mới qua các thực thể chung (người, địa danh, tổ chức…).

```mermaid
flowchart TB
    T["Văn bản bài:<br/>[CAT] chuyên mục [TITLE] tiêu đề [ABS] tóm tắt"] --> PLM["① News encoder<br/>DeBERTa-v3-base, fine-tune 4 lớp trên<br/>+ attention pooling → vector 256 chiều"]
    PLM --> G["② Đồ thị News–Entity–CoClick<br/>RGAT 2 lớp + gated residual"]
    G --> TABLE[("Bảng vector tin<br/>130,379 × 256")]
    TABLE --> H["Lịch sử đã đọc (≤ 50 bài)"]
    TABLE --> C["Bài ứng viên"]
    H --> U["③ MI-CASRec user encoder<br/>Transformer + 16 'sở thích' (poly attention)<br/>+ target attention + vector user dài hạn"]
    C --> U
    C --> P["④ PP-Rec popularity<br/>nội dung + độ mới của bài"]
    U --> S(("điểm"))
    P --> S
```

### ① News encoder — hiểu nội dung bài (`news_encoder.py`)

* Mô hình ngôn ngữ huấn luyện sẵn **DeBERTa-v3-base** [4] đọc chuỗi
  `[CAT] … [TITLE] … [ABS] …` (tối đa 96 token); chỉ mở khoá **4 lớp trên cùng** để fine-tune,
  phần còn lại đóng băng cho vừa GPU T4. Gộp các token bằng *additive attention pooling* như
  PLM-NR [5], chiếu về 256 chiều.
* **Tăng tốc kiểu SpeedyFeed** [6] (Algorithm 2): ở bước *t*, với xác suất
  `p_t = 1 − e^(−β·t)` (β = 0.002) một bài sẽ lấy vector từ **cache** nếu vector đó chưa quá
  γ = 20 bước tuổi; các bài còn lại được mã hoá lại *có gradient*. Mỗi bước mã hoá tối đa 384 bài
  (ưu tiên ứng viên). Nhờ vậy chạy được trên 1 GPU T4 16 GB.
* Thủ thuật bộ nhớ/tốc độ: gradient checkpointing [21] (`use_reentrant=False`), mixed precision
  fp16 + GradScaler [22] (bf16 chỉ bật trên GPU Ampere trở lên).
* Bản CPU (`FeatureNewsEncoder`) dùng đặc trưng cố định (SVD của TF-IDF + entity) để thử pipeline
  khi không có GPU.

### ② Đồ thị News–Entity–CoClick (`graph_encoder.py`)

* **Nút:** 130,379 bài + 50,925 thực thể Wikidata.
* **Cạnh:** bài ↔ thực thể (thực thể trong tiêu đề/tóm tắt — metadata công khai, không dùng nhãn);
  bài → bài theo **co-click** (hai bài hay được cùng một người đọc gần nhau, xếp theo PMI, top-10
  láng giềng, chỉ lấy từ Sub-Train).
* **RGAT 2 lớp** [10][11] (attention kiểu GATv2 [12], softmax riêng cho từng loại cạnh), viết
  thuần PyTorch bằng `index_add_` — không cần `torch-geometric`.
* **Vì sao 2 lớp?** Bài mới (0 click) không có cạnh co-click, nhưng có thực thể:
  *bài cũ → thực thể (lớp 1) → bài mới (lớp 2)* — tín hiệu cộng tác "chảy" sang bài lạnh.
* **Gated residual:** `e = LayerNorm(e_text + σ(W[e_text ‖ h_gnn]) · h_gnn)` — bài cô lập
  (không thực thể, không click) tự động dùng lại vector văn bản.

### ③ MI-CASRec — hiểu người dùng (`user_encoder.py`)

*Multi-Interest, Candidate-Aware Sequential*. Một người có thể vừa thích thể thao vừa thích tài
chính; trung bình hoá thành 1 vector sẽ làm nhoè cả hai.

1. **Transformer 2 lớp** [16] trên lịch sử + embedding độ gần đây (hai chiều — vì ta chấm ứng viên
   khi đã biết cả lịch sử, khác SASRec).
2. **Poly attention 16 "sở thích"** theo MINER [7]: 16 vector mã học được, mỗi cái gom một nhóm bài
   trong lịch sử; thêm *category-aware weighting* (Eq. 5) để sở thích nào cùng chuyên mục với
   ứng viên được chú ý hơn. Điểm cuối = trộn 16 điểm bằng *target-aware attention* (biến thể tốt
   nhất trong bài báo MINER). Có hàm phạt *disagreement* để các sở thích khác nhau.
3. **Target attention kiểu DIN** [9] với suy giảm theo thời gian: bài đọc gần đây nặng ký hơn.
4. **Vector người dùng dài hạn kiểu LSTUR** [8], có *dropout ID người dùng* 25% khi train để mô
   hình không phụ thuộc vào nó (25.7% người dùng Dev là người lạnh).
5. Lịch sử rỗng không sinh NaN: phần chuỗi bằng 0, chỉ còn vector dài hạn + popularity.

### ④ Độ phổ biến theo thời gian — PP-Rec (`popularity.py`)

Theo PP-Rec [13]: dự đoán "độ hút click" của bài từ **nội dung** và **độ mới**, rồi một cổng
η(u) riêng cho từng người quyết định tin popularity bao nhiêu:
`điểm = (1 − η(u))·điểm_cá_nhân + η(u)·popularity`.
MIND không có giờ đăng bài nên tuổi bài = thời gian từ lần đầu bài xuất hiện trong log impression
(`item_first_seen`, không dùng nhãn, luôn ≤ thời điểm chấm). Bỏ thành phần CTR thời gian thực của
bài báo gốc vì Test không có nhãn.

### Huấn luyện (`train.py`) và suy luận (`recommender.py`)

| Giai đoạn | Làm gì | Cấu hình chính (exp13) |
|---|---|---|
| 1 · text | Fine-tune DeBERTa + MI-CASRec + PP-Rec, end-to-end | batch 64, 4 negative + in-batch negatives [14] (che các click khác của cùng impression), LR head 3e-4 / PLM 2e-5, warmup 5% |
| 2 · graph | Đóng băng bảng vector văn bản, train RGAT + user encoder | 2 lớp, 4 head |
| Chọn mô hình | Giữ giai đoạn nào có NDCG@10 trên Temporal Val (20K) cao hơn | Dev không được đụng tới |
| Xuất bảng | Mã hoá toàn bộ 130K bài **một lần** (chế độ eval) → `news_table` | Đánh giá Dev/Test và serving chạy CPU, không cần GPU/PLM |

Chạy thật trên Kaggle 1× T4, ~10.6 giờ (75% text / 25% graph); hết giờ ở ~21% của một epoch.
Lần chạy v1 (lịch LR cosine theo bước) được chọn theo Val; lần v2 (lịch theo thời gian, warmup
ngắn) hỏng (Val 0.296) và được giữ lại như một ablation.

---

## 5. CA-Gate — trọng tài trộn các nhánh (`src/models/hybrid/ca_gate.py`)

*Cold-Aware, reliability-gated hybrid*. Ý tưởng giống "mixture of experts" [23]: nhiều chuyên gia
(nhánh), một mạng nhỏ quyết định nghe ai — nhưng mạng này được cho biết **vì sao một chuyên gia
có thể sai**.

```mermaid
flowchart LR
    subgraph Nhánh["5 nhánh (đóng băng, train trên Sub-Train)"]
        A[Content] & B[BPR] & C[SASRec] & D[Popularity] & E[CoG-News]
    end
    Nhánh -->|"điểm z-score<br/>chỉ trên ứng viên có tín hiệu"| F
    X["Ngữ cảnh độ tin cậy φ:<br/>• nhánh có tín hiệu không (m_k)<br/>• hạng phần trăm, độ phân tán điểm<br/>• user lạ? có lịch sử? dài bao nhiêu?<br/>• bài 0 click? số click của bài/user<br/>• số ứng viên"] --> F[MLP 64 ẩn<br/>→ softmax có mặt nạ]
    F -->|"trọng số w_k(φ)"| S(("điểm = Σ w_k·(a_k·z_k + b_k)"))
```

* **Mặt nạ cứng:** nhánh không có tín hiệu với ứng viên (ví dụ BPR với bài 0 click) có trọng số
  = 0; các nhánh còn lại được chuẩn hoá lại. Z-score cũng chỉ tính trên ứng viên có tín hiệu
  (`fusion.py`) — sửa lỗi cũ "bơm nhiễu" vào bài lạnh.
* **Hiệu chuẩn affine** `softplus(a_k)·z_k + b_k` cho từng nhánh.
* **Huấn luyện:** listwise softmax nhiều click dương [15] trên 50K impressions của Temporal Val,
  các nhánh đóng băng. 6 epoch, LR 0.002, ~45 phút CPU.
* Cấu hình mô hình chính: [`configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml`](../configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml).

---

## 6. Phục vụ trực tuyến và nộp bài

### 6.1. API 2 tầng (`src/serving`, cấu hình `configs/serving/mind_production.yaml`)

```mermaid
sequenceDiagram
    participant UI as Web UI / client
    participant P as RecommendationPipeline
    participant R as Truy hồi đa nguồn (FAISS)
    participant K as Ranker
    participant RR as UA-P3 (tuỳ chọn)
    UI->>P: user_id, lịch sử, top_k, diversify?
    P->>R: 4 nguồn song song: CF 400 · Seq 300 · Content 300 · Popular 500
    R-->>P: ~800 ứng viên, gộp bằng RRF (k = 60)
    P->>K: chấm lại 100 ứng viên đầu (timeout 100 ms)
    K-->>P: điểm (lỗi/quá giờ → giữ thứ tự truy hồi)
    P->>RR: nếu diversify = true
    RR-->>UI: top-K + lý do gợi ý
```

* **Truy hồi:** mỗi nguồn là một chỉ mục FAISS [17] chính xác; kết quả gộp bằng Reciprocal Rank
  Fusion [24]; thiếu ứng viên thì bù bằng bài phổ biến.
* **Chống quá tải:** hạn chót cả request (`request_deadline_ms: 500`, `rank_timeout_ms: 350`, `rerank_limit: 50` khớp `pool_size` UA-P3); tối đa 16 request xếp hạng đồng thời (`rank_max_inflight`); người dùng lạ nhưng có gửi lịch sử vẫn được xếp hạng (cold start theo phiên).
* **UA-P3** (`src/reranking/user_adaptive.py`): tham lam chọn từng bài theo
  `rel·r + div·d + tail·t + cal·c`. Khác P3 tĩnh: mức đa dạng **tuỳ người** theo entropy chuyên
  mục đã đọc (người đọc tập trung ít bị ép đa dạng, người hay khám phá được nhiều hơn), và có hạng
  *calibration* [25] giữ tỉ lệ chuyên mục của danh sách gần với thói quen người dùng. Mặc định
  **tắt**, bật bằng `"diversify": true` hoặc nút "Đa dạng hoá" trên UI.
* **Serving bundle hiện hành (`v1.0.0-cagate-cognews`):** `src/indexing/build_bundle.py` đã nâng cấp
  đóng gói đầy đủ `CAGateHybrid` (`exp14t3`) kèm 3 chỉ mục FAISS (`sequential` CoG-News 130,379 × 256d,
  `content` SVD 130,379 × 64d, `collaborative` BPR 19,089 × 65d) và `rerank_metadata.npz` cho UA-P3.
  Phép chiếu `_poly_score` của CoG-News được nhân tử hóa đại số + cắt padding lịch sử động, giảm độ trễ
  CPU >12× (149 ms → 12.25 ms, sai số < 2e-6), kết hợp trả đồng thời điểm và `branch_weights` trong 1
  lượt suy luận. Đã xác minh 4/4 kịch bản Demo (`scripts/verify_demo.py`, Warm User 46.7 ms, UA-P3 tăng
  số chuyên mục 4 → 7 trong 65.5 ms) và benchmark tải HTTP (`reports/benchmarks/serving.json`, 0% HTTP 500).

### 6.2. Nộp bài MIND Test (`src/submission`)

`python -m src.submission --config configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml --split test --require-raw`
→ chấm 2,370,727 impressions theo luồng (streaming), xử lý user lạ / ứng viên trùng / NaN, kiểm
tra định dạng rồi đóng gói `prediction.zip`. Toàn bộ Test mất ~7.6 giờ CPU laptop (82–98
impressions/s, RAM đỉnh 3.0 GB). Nếu tiến trình bị ngắt (tắt máy), chạy lại đúng lệnh trên thêm
`--resume`: runner giữ các dòng hợp lệ của `prediction.txt.part` (fsync mỗi 50,000 impressions), bỏ
phần đuôi hỏng rồi chạy tiếp; bước kiểm tra cuối vẫn đọc lại toàn bộ file.

---

## 7. Kết quả

Mọi cấu hình đều **chọn trên Temporal Val**, số dưới đây là **Dev** (chưa dùng để chọn gì).
Δ tính bằng điểm NDCG × 100; ✓ = có ý nghĩa thống kê (95% CI ghép cặp theo người dùng không chứa 0).

### 7.1. Mô hình chính trên toàn bộ Dev (376,471 impressions)

Nguồn: [reports/metrics/compare_fulldev_cagate_cognews_vs_content.md](../reports/metrics/compare_fulldev_cagate_cognews_vs_content.md)

| Chỉ số | Content + pop (tốt nhất cũ) | **CA-Gate + CoG-News** | Δ | 95% CI |
|---|---:|---:|---:|:---:|
| NDCG@10 | 0.3920 | **0.4073** | **+1.54** ✓ | [+1.46, +1.61] |
| Recall@10 | 0.6346 | **0.6606** | +2.60 ✓ | [+2.48, +2.71] |
| MRR@10 | 0.3377 | **0.3515** | +1.38 ✓ | [+1.29, +1.48] |
| AUC | 0.6222 | **0.6469** | +2.47 ✓ | [+2.38, +2.56] |
| MRR (MIND) | 0.3057 | **0.3148** | +0.91 ✓ | [+0.83, +0.99] |

| Nhóm (NDCG@10) | Impressions | Content + pop | CA-Gate + CoG-News | Δ |
|---|---:|---:|---:|---:|
| Người dùng lạnh | 96,685 | 0.3847 | **0.3937** | +0.90 ✓ |
| Người dùng ấm | 279,786 | 0.3945 | **0.4120** | +1.75 ✓ |
| Impression có bài lạnh | 230,384 | 0.3544 | **0.3692** | +1.48 ✓ |
| **Bài lạnh** (catalog-cold) | 46,547 | 0.4966 | **0.5513** | **+5.48** ✓ |
| Bài ấm | 348,829 | 0.3696 | **0.3810** | +1.14 ✓ |
| Không có lịch sử | 11,270 | **0.3080** | 0.2850 | −2.31 ✓ (kém hơn) |

**Đọc kết quả:** thắng có ý nghĩa ở cả 5 chỉ số và 6/7 nhóm, mạnh nhất ở bài lạnh — đúng vấn đề
cốt lõi của MIND. Nhóm duy nhất kém là **người dùng không có lịch sử** (3% Dev, 1.2% Test): với họ
chỉ còn tín hiệu độ phổ biến, mà mọi nhánh đều tính popularity từ click đến 13/11 — sang 15/11 thì
87% bài được click đã là bài mới nên tín hiệu này gần như ngẫu nhiên (AUC 0.503). Ảnh hưởng lên
Test ước tính chỉ ~0.03 điểm NDCG overall.

### 7.2. Từng thành phần đóng góp gì (Dev 20K impressions đầu, cùng mẫu cho mọi mô hình)

| Mô hình | NDCG@10 | Người dùng lạnh | Bài lạnh | Nhận xét |
|---|---:|---:|---:|---|
| Popularity | 0.308 | | | mốc thấp |
| BPR | 0.357 | | | |
| Content + pop (exp05b) | 0.3935 | 0.3879 | 0.4958 | mốc so sánh |
| Hybrid gate cũ, đã sửa (exp10t) | 0.3751 ✓− | 0.3806 | 0.5608 ✓ | gate không biết độ tin cậy → thua ở người ấm |
| CA-Gate, 4 nhánh (exp14t) | 0.3899 ✓− | 0.3900 | 0.5551 ✓ | gate có ngữ cảnh độ tin cậy: thu hẹp khoảng cách |
| CoG-News bản CPU (exp13s3) | 0.3906 | 0.3897 | 0.3688 ✓− | không PLM, ít dữ liệu: yếu ở bài lạnh |
| **CoG-News GPU** (exp13) | 0.3956 | 0.3831 | 0.4731 ✓− | mô hình đơn tốt nhất; PLM + RGAT nâng bài lạnh +10.4 so với bản CPU |
| **CA-Gate + CoG-News** (exp14t3) | **0.4101** ✓ | **0.3996** ✓ | **0.5529** ✓ | hai thế mạnh bù nhau |

Thêm CoG-News vào CA-Gate: **+2.03 điểm** overall [+1.77, +2.31] mà **không mất** thế mạnh bài lạnh
của CA-Gate (−0.22, không có ý nghĩa) → gate học đúng "khi nào tin nhánh nào".

### 7.3. Tái xếp hạng UA-P3 (nền Content, chọn trên Val)

| | Dev NDCG@10 | Dev độ đa dạng@10 | Dev C_KL@10 ↓ |
|---|---:|---:|---:|
| Không tái xếp hạng | **0.3935** | 0.6564 | 1.523 |
| P3 tĩnh 0.70/0.20/0.10 | 0.3854 | 0.7348 | 1.284 |
| **UA-P3** 0.80/0.15/0.05 + cal 0.05 | 0.3877 | 0.7347 | **1.227** |

Ở **cùng mức đa dạng** (~0.735), UA-P3 có NDCG cao hơn P3 tĩnh (+0.23) và lệch chuyên mục ít hơn —
nhưng mọi bộ tái xếp hạng đều phải trả giá NDCG trên Dev, nên UA-P3 để ở chế độ tuỳ chọn.
Nguồn: [reports/reranking/uap3_pareto_dev.md](../reports/reranking/uap3_pareto_dev.md).
Trên chính nền **`CA-Gate + CoG-News (exp14t3)`** ([reports/reranking/uap3_cagate_dev.md](../reports/reranking/uap3_cagate_dev.md),
Dev 20K): `ua_p3_0.80_0.15_0.05_cal0.05` nâng độ đa dạng từ **0.7670 → 0.8679** và giảm lệch
chuyên mục `C_KL@10` từ **1.4667 → 1.1758** (tốt hơn P3 tĩnh `1.3037`) trong khi vẫn giữ
`NDCG@10 = 0.3979` (cao hơn cả Content+pop gốc `0.3935`).

### 7.4. Kết quả âm (giữ lại để báo cáo trung thực)

| Thử nghiệm | Kết quả |
|---|---|
| Content có suy giảm theo thời gian (half-life 3) | −1.20 NDCG@10 trên Val (p < 0.001): sở thích dài hạn chiếm ưu thế → giữ trung bình đều |
| logQ correction cho in-batch negatives [14] | Val 0.3740 < 0.3794 → mặc định tắt |
| Lịch LR theo ngân sách thời gian (CoG-News v2) | Val 0.296 so với 0.383 → giữ lịch theo bước |
| Gate train gấp đôi dữ liệu, 10 epoch | loss Val thấp hơn nhưng Dev kém → gate dễ quá khớp ngày 14/11 |
| Refit 3 nhánh trên đủ 6 ngày (exp14c) | NDCG@10 không khác exp14t3 (−0.15, p = 0.16) → giữ exp14t3 vì được kiểm chứng trọn vẹn trên Val |

### 7.5. Việc còn dở / Hướng phát triển

* **Điểm Test** của exp14t3: `prediction.zip` đã xuất đủ 2,370,727 impressions (`submission_ready:
  true`, ở `reports/submissions/mind_large/test/exp14t3_mind_cagate_cognews/`, git bỏ qua thư mục
  này), nhưng nhãn Test không công khai nên chỉ có điểm khi nộp lên leaderboard MIND.
* **Exposure popularity tươi (không nhãn):** đã khảo sát xong trên toàn bộ 431K Temporal Val
  (`src/features/exposure.py`: `−log1p(E_6h)` đạt AUC 0.5444 > Sub-Train click 0.5332); đang tích
  hợp thành biến thể `exp15t` (`ExposurePrior`) để khắc phục triệt để lát cắt `empty_history`.
* Refit CoG-News trên đủ 6 ngày (cần thêm ~11 giờ GPU) và đánh dấu user chưa có dữ liệu Sub-Train
  là user lạ khi train gate.

---

## 8. Tái lập nhanh

```bash
python -m src.features.temporal_split                                   # chia Sub-Train / Val
python -m src.models.cog_news.train --config configs/experiment/exp13_mind_cog_news.yaml   # GPU
python -m src.train --config configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml # CA-Gate, CPU
python -m src.evaluation.compare_models \
  --model content_pop_exp05b=artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl \
  --model cagate_cognews_exp14t3=artifacts/checkpoints/exp14t3_mind_cagate_cognews_ca_gate.pkl \
  --reference content_pop_exp05b --output reports/metrics/compare_fulldev_cagate_cognews_vs_content.json
pytest tests/unit -q
```

Huấn luyện CoG-News trên Kaggle: `scripts/kaggle/push_cognews.py`, notebook
`notebooks/cog_news_gpu_training.ipynb`.

---

## Tài liệu tham khảo

**Dữ liệu**
1. F. Wu et al. *MIND: A Large-scale Dataset for News Recommendation.* ACL 2020. https://aclanthology.org/2020.acl-main.331/ — mã đánh giá: https://github.com/msnews/MIND

**Nhánh nền**
2. S. Rendle et al. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009. https://arxiv.org/abs/1205.2618
3. W.-C. Kang, J. McAuley. *Self-Attentive Sequential Recommendation (SASRec).* ICDM 2018. https://arxiv.org/abs/1808.09781

**CoG-News**
4. P. He, J. Gao, W. Chen. *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* ICLR 2023. https://arxiv.org/abs/2111.09543
5. C. Wu et al. *Empowering News Recommendation with Pre-trained Language Models (PLM-NR).* SIGIR 2021. https://arxiv.org/abs/2104.07413
6. S. Xiao et al. *Training Large-Scale News Recommenders with Pretrained Language Models in the Loop (SpeedyFeed).* KDD 2022. https://arxiv.org/abs/2102.09268 — mã: https://github.com/microsoft/SpeedyRec
7. J. Li et al. *MINER: Multi-Interest Matching Network for News Recommendation.* Findings of ACL 2022. https://aclanthology.org/2022.findings-acl.29/
8. M. An et al. *Neural News Recommendation with Long- and Short-term User Representations (LSTUR).* ACL 2019. https://aclanthology.org/P19-1033/
9. G. Zhou et al. *Deep Interest Network for Click-Through Rate Prediction (DIN).* KDD 2018. https://arxiv.org/abs/1706.06978
10. M. Schlichtkrull et al. *Modeling Relational Data with Graph Convolutional Networks (R-GCN).* ESWC 2018. https://arxiv.org/abs/1703.06103
11. D. Busbridge et al. *Relational Graph Attention Networks.* arXiv 2019. https://arxiv.org/abs/1904.05811
12. S. Brody, U. Alon, E. Yahav. *How Attentive are Graph Attention Networks? (GATv2).* ICLR 2022. https://arxiv.org/abs/2105.14491
13. T. Qi et al. *PP-Rec: News Recommendation with Personalized User Interest and Time-aware News Popularity.* ACL 2021. https://aclanthology.org/2021.acl-long.424/
14. X. Yi et al. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations (logQ).* RecSys 2019. https://doi.org/10.1145/3298689.3346996
15. Z. Cao et al. *Learning to Rank: From Pairwise Approach to Listwise Approach (ListNet).* ICML 2007. https://doi.org/10.1145/1273496.1273513
16. A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762

**Hạ tầng, đánh giá**
17. J. Johnson, M. Douze, H. Jégou. *Billion-scale Similarity Search with GPUs (FAISS).* IEEE Trans. Big Data 2019. https://arxiv.org/abs/1702.08734
18. B. Efron, R. Tibshirani. *An Introduction to the Bootstrap.* Chapman & Hall, 1993.
19. K. Järvelin, J. Kekäläinen. *Cumulated Gain-based Evaluation of IR Techniques (nDCG).* ACM TOIS 2002. https://doi.org/10.1145/582415.582418
20. T. Sakai. *Evaluating Evaluation Metrics based on the Bootstrap.* SIGIR 2006. https://doi.org/10.1145/1148170.1148261
21. T. Chen et al. *Training Deep Nets with Sublinear Memory Cost (gradient checkpointing).* arXiv 2016. https://arxiv.org/abs/1604.06174
22. P. Micikevicius et al. *Mixed Precision Training.* ICLR 2018. https://arxiv.org/abs/1710.03740
23. R. Jacobs et al. *Adaptive Mixtures of Local Experts.* Neural Computation 1991. https://doi.org/10.1162/neco.1991.3.1.79
24. G. Cormack, C. Clarke, S. Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009. https://doi.org/10.1145/1571941.1572114
25. H. Steck. *Calibrated Recommendations.* RecSys 2018. https://doi.org/10.1145/3240323.3240372
