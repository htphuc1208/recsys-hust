# Khảo sát Dự án `recsys-hust` & Kế hoạch Nâng cấp Thuật toán Full-Power – Chia việc cho 3 Thành viên (IT 4613)

> **Trạng thái Git:** Đã `fetch` và fast-forward `main` lên `834fd40` (`origin/main`), gộp đủ toàn bộ các nhánh (`kien/serving_indexing`, `feature/data-evaluation-pipeline`, `phuc/hybrid-sasrec-ablation`, `mf-bpr`).  
> **Kiểm thử hiện tại:** `169/169` unit + integration tests **PASSED** (`10.44s`), `ruff check src tests` **0 lỗi**.  
> **Định hướng đã chốt:** Quỹ thời gian **3+ tuần**, **tài nguyên GPU thoải mái (Kaggle / Google Colab)** → Thiết kế **kiến trúc SOTA full-power** (không dùng giải pháp lightweight!) làm đóng góp thuật toán chính, giải quyết triệt để khó khăn & edge cases, giữ **Demo chạy hoàn hảo (không tốn công thiết kế lại UI)**, xuất **Full MIND Test `prediction.zip`**, hoàn thiện **Báo cáo PDF + Slide 15 phút + README + ZIP mã nguồn**.

---

## Phần 1. Khảo sát Hiện trạng & Chẩn đoán Gốc rễ (Codebase Audit)

### 1.1. Bức tranh Dữ liệu MIND Large & Bài toán Thực tế Cốt lõi

Số liệu trích trực tiếp từ [manifest.json](data/processed/mind_large/manifest.json) và [summary.json](reports/mind_eda/summary.json):

| Tập dữ liệu | Thời gian | Impressions | Users | Candidates | Tỷ lệ Unknown User | Tỷ lệ Candidate chưa thấy trong Train |
|---|---|---:|---:|---:|---:|---:|
| **Train** | 09/11 – 14/11/2019 (6 ngày) | 2,232,748 | 711,222 | 83,507,374 (16.15M pointwise) | 0.00% | 0.00% |
| **Dev (Offline Test)** | 15/11/2019 (1 ngày) | 376,471 | 255,990 | 14,085,557 | 12.91% (25.68% `cold_user` ≤ 5 click) | 5.37% lượt candidate (**61.20%** impression có bài cold; **12.36%** click vào bài mới) |
| **Test (Unlabeled)** | 16/11 – 22/11/2019 (7 ngày) | 2,370,727 | 702,005 | 93,115,001 | 15.10% | **86.02%** (`80,101,015 / 93,115,001`) |

> [!IMPORTANT]
> **Phát hiện mang tính định hướng cho toàn bộ đồ án:**  
> Trong tổng số `130,379` bài báo của catalog, **86.73% (`113,075` bài) có 0 lượt click trong Train**, và sang tuần Test tiếp theo, **86.02% ứng viên chưa từng tồn tại ở tập Train**. Mọi mô hình dựa trên Item ID thuần túy (MF, BPR, ID-SASRec) đều mù hoàn toàn trên phần lớn bài mới; trong khi các mô hình TF-IDF/Entity trung bình thô không hiểu ngữ nghĩa sâu, không mô hình hóa được đa sở thích và không tận dụng được cấu trúc đồ thị đồng-click + thực thể tri thức.

### 1.2. Tổng hợp Kết quả Thực nghiệm Hiện có (Full Dev: 376,471 impressions)

| Mô hình / Thí nghiệm | NDCG@10 | Recall@10 | MRR@10 | Catalog Cold NDCG@10 | Bootstrap CI | Trạng thái |
|---|---:|---:|---:|---:|---|---|
| `exp00_mind_random` | 0.28717 | 0.52431 | 0.22687 | — | Chưa có | Baseline sàn |
| `exp02_mind_itemknn` | 0.29067 | 0.52694 | 0.23137 | — | Chưa có | Baseline CF cổ điển |
| `exp03_mind_mf` | 0.29286 | 0.53538 | 0.23373 | — | Chưa có | Pointwise BCE MF |
| `exp01_mind_popularity` | 0.30791 | 0.55574 | 0.24394 | — | Chưa có | Baseline phổ biến |
| `exp04_mind_bpr` | 0.35718 | 0.61520 | 0.29466 | 0.29342 | Overall + 10 slices | Đủ CI |
| **`exp05_mind_content`** | **0.39147** | 0.63358 | **0.33733** | **0.49944** | Overall + 10 slices | **Tốt nhất hiện tại** |
| `exp06_mind_content_p3` | 0.38594 | 0.62491 | 0.33281 | 0.51124 | Paired CI (P3) | +7.36% Div, +4.55% Tail |
| `exp07_mind_bpr_p3` | 0.35565 | 0.60814 | 0.29572 | 0.28998 | Paired CI (P3) | +4.23% Div, +15.23% Tail |
| `exp05_mind_sasrec` | **Chưa có JSON** | — | — | — | Chưa có | Mới train 50K mẫu / 3 epoch |
| `exp10_mind_hybrid` | 0.38516 | **0.63537** | 0.32844 | 0.47028 | Chỉ có Overall CI | **Thua Content-Based (-0.63%)** |

### 1.3. Chẩn đoán 7 Lỗ hổng Gốc rễ Trong Codebase Hiện tại

1. **Lỗ hổng #1 (Nghiêm trọng nhất) — `AdaptiveGatingNetwork` CHƯA TỪNG ĐƯỢC HUẤN LUYỆN:**
   - [recommender.py](src/models/hybrid/recommender.py#L132-L158): `AdaptiveGatingHybrid.fit()` không hề có optimizer hay vòng lặp huấn luyện cho `self.gating_network` — đang suy luận bằng trọng số Xavier ngẫu nhiên!
   - [gating.py](src/models/hybrid/gating.py#L64-L108) chỉ nhận vector ID từ SASRec (bằng `0` với cold item/user), mù hoàn toàn trước tín hiệu cold-start; hàm `_standardize_scores()` ([recommender.py](src/models/hybrid/recommender.py#L25-L35)) ép z-score cả khi nhánh CF/SASRec trả toàn `0` cho bài lạnh → bơm nhiễu, kéo `catalog_cold_item` tụt từ `0.49944` xuống `0.47028`.
2. **Lỗ hổng #2 — `SASRec` thuần ID không phù hợp News RecSys & bị underfit nặng:**
   - [exp05_mind_sasrec.yaml](configs/experiment/exp05_mind_sasrec.yaml#L23-L25) chỉ train trên `50,000` mẫu (2.2% tập train) / `3` epoch với `nn.Embedding(num_items, 64)` thuần ID, chưa có Full Dev JSON, và hoàn toàn vô dụng trên 86.02% ứng viên mới của tập Test.
3. **Lỗ hổng #3 — `ContentBasedRecommender` phá hủy thứ tự thời gian & thiếu ngữ nghĩa/đa sở thích:**
   - [recommender.py](src/models/content_based/recommender.py#L184-L215) gọi `np.unique()` xóa sạch thứ tự thời gian và lấy trung bình đều toàn bộ lịch sử 4 tuần; TF-IDF unigram không hiểu ngữ nghĩa; Pure Cold User (`history=[]`) bị trả điểm `0`. Đồng thời nghịch lý ở Task 1 (bổ sung `abstract_entity` tăng coverage lên **87.21%** và tăng `catalog_cold_item` từ `0.49944 → 0.51254` nhưng lại giảm NDCG@10 tổng thể) cho thấy cách gộp trung bình entity quá thô.
4. **Lỗ hổng #4 — Rò rỉ Hyperparameter trên Dev (Validation Bias) & Thiếu Kiểm định Chéo:**
   - [model_card.md](reports/model_card.md#L103) cảnh báo trọng số Content/P3 đang chọn trực tiếp trên Dev mà chưa tách tập Validation nội bộ từ Train (Day 6 `2019-11-14`). [run_ablation.py](src/experiments/run_ablation.py#L23) mới chạy `500` mẫu; bảng tổng hợp Task 2 mới phủ 4 model; chưa có **Paired Bootstrap Significance Test giữa 2 model**.
5. **Lỗ hổng #5 — Edge cases & Sai lệch Kiến trúc ở Tầng Serving:**
   - [pipeline.py](src/serving/pipeline.py#L54): điều kiện `user_idx is not None` khiến **Cold User dù đã có lịch sử đọc (`history_news_ids`) vẫn bị bỏ qua Ranker**!
   - **P3 Re-ranking chưa được nối vào online serving**, lệch so với sơ đồ 5 tầng trong [final_summary.md](reports/final_summary.md#L43-L51).
   - Các nút thắt concurrency/measurement trong [analysis.md](reports/benchmarks/diagnosis/analysis.md) (`RETRIEVER_TIMEOUT`/`RANKER_TIMEOUT` ở C=10/20, thứ tự `_limit_intra_op_threads`, lỗi đo `source_latencies_ms`, thiếu `retrieval_dev.json`, bundle cục bộ đang ở bản cũ `385c9ca`).
6. **Lỗ hổng #6 — Chưa chạy Full MIND Test Submission (`2,370,727` impressions).**
7. **Lỗ hổng #7 — Hồ sơ nộp IT 4613 còn rời rạc** (chưa có Báo cáo PDF cuối kỳ, Slide 15 phút, README hợp nhất; tên Thành viên 3 đang lệch giữa [note.pdf](note.pdf) và [final_summary.md](reports/final_summary.md#L251)).

---

## Phần 2. Đề xuất Đóng góp Thuật toán Chính Full-Power: **`CoG-News`**

Với tài nguyên GPU thoải mái (Kaggle 2×T4 / P100, Colab L4 / A100) và quỹ thời gian 3+ tuần, nhóm **không cần dùng giải pháp rút gọn/lightweight**. Ta đề xuất một **kiến trúc tiệm cận SOTA trên MIND Large** — khai thác triệt để cả **Pretrained Language Model fine-tuned end-to-end**, **Đồ thị Dị thể Tin tức–Thực thể (`torch-geometric` — đã có sẵn trong [pyproject.toml](pyproject.toml#L37)!)**, **Mô hình hóa Đa sở thích (Multi-Interest Poly-Attention + Candidate-Aware Sequential)**, **Cold-Aware Reliability Gating**, và **User-Adaptive Calibrated Re-ranking**.

### Tên hệ phương pháp đề xuất: **`CoG-News`**
*(Cold-Aware Graph-Enhanced Multi-Interest News Recommender with Reliability Gating & Calibrated Re-ranking)*

```mermaid
flowchart TD
    subgraph P1 ["Trụ cột 1: News Representation"]
        PLM["1A. Fine-Tuned DeBERTa/RoBERTa (Phúc): Cat + Title + Abstract"]
        Graph["1B. Co-Click (Train) + Wikidata Entities 87.2%"]
        RGAT["1B. 2-Layer RGAT + Residual Fusion (Kiên)"]
        PLM -- "e_plm (256d)" --> RGAT
        Graph --> RGAT
    end

    subgraph P2 ["Trụ cột 2: MI-CASRec User Encoder (Phúc)"]
        Seq["Causal Transformer (50 bài + Recency)"]
        Attn["Poly-Attention (K=16) + Target Attention"]
        LSTUR["Warm User Residual (ID Dropout 25%)"]
        S_CoG["Điểm S_CoG (InfoNCE)"]
        RGAT -- "e_news (256d)" --> Seq --> Attn
        Attn & LSTUR --> S_CoG
    end

    subgraph Aux ["Nhánh bổ trợ"]
        S_Lex["Lexical TF-IDF (Hiếu)"]
        S_CF["BPR-MF (Observed Mask)"]
        S_Pop["Temporal Popularity"]
    end

    subgraph P3 ["Trụ cột 3: CA-Gate (Kiên)"]
        Ctx["Context: Cold Flags, HistLen, Entropy, Masks"]
        Gate["Gating MLP + Affine Calibration -> S_final"]
        S_CoG & S_Lex & S_CF & S_Pop & Ctx --> Gate
    end

    subgraph P4 ["Trụ cột 4: UA-P3 Re-ranking (Hiếu)"]
        UAP3["User-Adaptive P3 (User Entropy + Calibration C_KL)"]
        Out["Top-K Recommendations + Explanations"]
        Gate --> UAP3 --> Out
    end
```

### Phân tích Chiều sâu 4 Trụ cột Thuật toán

#### Trụ cột 1A — **End-to-End Fine-Tuned PLM News Encoder (`DeBERTa-v3-base` hoặc `RoBERTa-base`)**
*Thay thế hoàn toàn TF-IDF tĩnh và frozen embeddings lightweight.*
- **Đầu vào có cấu trúc đa trường:** `"[CAT] {category} / {subcategory} [TITLE] {title} [ABS] {abstract}"` (max length `96–128` tokens — đủ trọn vẹn trung bình 66 ký tự title + 216 ký tự abstract của MIND).
- **Kiến trúc News Encoder:** `microsoft/deberta-v3-base` (184M tham số, Disentangled Attention cực mạnh cho ngữ nghĩa tin tức — hoặc `roberta-base` 125M làm đối chứng) → **Learnable Additive Attention Pooling** trên toàn bộ token outputs → Projection + LayerNorm về không gian `d = 256`.
- **Chiến lược huấn luyện Full-Power trên 2.23M impressions (Kaggle 2×T4 / Colab L4-A100):**
  - Unfreeze **4–6 transformer layers cuối** với differential learning rate (`lr_plm = 2e-5`, `lr_head = 3e-4`), `bf16/fp16` Mixed Precision + Gradient Checkpointing.
  - **Kỹ thuật In-Batch News Deduplication + SpeedyRec Cache-Refresh:** Trong mỗi mini-batch impression, hàng chục bài tin nóng bị lặp lại nhiều lần giữa các user → chỉ forward PLM **đúng 1 lần trên tập `unique_news_in_batch`** (tăng tốc 4×–6× mà toán học **giống hệt 100%** full end-to-end backpropagation!).
  - **Tách biệt Train vs Online Serving (Lợi thế kỹ thuật tuyệt đối):** Sau khi fine-tune xong trên GPU, chạy 1 lượt duy nhất toàn bộ `130,379` bài báo để xuất bảng `E_plm` (`130,379 × 256`, ~130 MB). Toàn bộ quá trình đánh giá Full Dev (`376K`), Full Test (`2.37M`) và Online Serving API chạy trực tiếp trên vector đã fine-tune → **chất lượng của DeBERTa-v3 nhưng độ trễ serving < 20ms trên CPU!**

#### Trụ cột 1B — **Heterogeneous News–Entity–CoClick Graph Attention (`RGAT`, dùng `torch-geometric`)**
*Giải quyết trực tiếp nghịch lý Entity ở Task 1 và bài toán 86.02% Cold-Start Item trên MIND Test (lấy cảm hứng từ GLORY, CIKM 2023).*
- **Động lực khoa học:** Ở Task 1, việc cộng trung bình thô `abstract_entity` vào TF-IDF làm tăng `catalog_cold_item` (`0.49944 → 0.51254`) nhưng lại giảm NDCG@10 tổng thể (`0.39147 → 0.38646`). Lý do: thực thể Wikidata không nên chỉ làm vector tĩnh cộng tuyến tính, mà là **cầu nối đồ thị** truyền tín hiệu cộng tác từ các bài Train ấm sang **86% bài báo mới trên Test** (vốn có độ phủ entity **87.21%** khi kết hợp Title + Abstract entities!).
- **Cấu trúc Đồ thị Dị thể (100% Leakage-Free):**
  - **2 loại nút:** `News` (`130,379` nút, khởi tạo từ `E_plm` đã fine-tune) và `Wikidata Entity` (khởi tạo từ `entity_embedding.vec` 100-d chiếu lên 256-d).
  - **2 loại cạnh:**
    1. *Global News Co-Click Edges (`News → News`)*: **CHỈ trích xuất từ chuỗi lịch sử & click tập Train** (lọc top-K láng giềng theo PMI / tần suất đồng xuất hiện).
    2. *Entity Membership Edges (`News ↔ Entity`)*: nối mọi bài báo (Train, Dev, Test — chỉ dùng metadata công khai, không dùng nhãn!) tới các thực thể trong `title_entities` và `abstract_entities`.
  - **2-Layer Relational GAT (`RGAT` / `HeteroConv(GATv2Conv)`):**
    - Tầng 1: Tổng hợp tín hiệu cộng tác từ các bài báo ấm → cập nhật biểu diễn các nút Entity.
    - Tầng 2: Các bài báo mới (cold item, bậc Co-Click = 0) vẫn nhận được tín hiệu cộng tác tinh chỉnh từ các nút Entity kề nó → dung hợp với `E_plm` qua **Gated Residual**:
      $$e_i^{\text{final}} = \text{LayerNorm}\!\big(e_i^{\text{PLM}} + \sigma(W_g[e_i^{\text{PLM}} \| h_i^{\text{GNN}}]) \odot h_i^{\text{GNN}}\big)$$

#### Trụ cột 2 — **`MI-CASRec`: Poly-Attention Multi-Interest + Candidate-Aware Sequential User Encoder**
*Kết hợp sức mạnh của MINER (ACL 2022), SASRec (ICDM 2018), DIN (KDD 2018) và LSTUR (ACL 2019).*
1. **Content-Aware Causal Transformer (`L = 50`, `d = 256`, `3 layers`, `8 heads`)** trên chuỗi `[e_{h_1}^{\text{final}}, ..., e_{h_L}^{\text{final}}]` + Positional/Recency Embeddings → chuỗi trạng thái ẩn $[u_1, \dots, u_L]$.
2. **Hai góc nhìn khớp sở thích song song (Dual-Granularity Matching):**
   - **Poly-Attention Multi-Interest ($K = 16$ vector sở thích $m_1, \dots, m_K$)** kèm **Disagreement Regularization Loss** $\mathcal{L}_{\text{dis}} = \frac{1}{K(K-1)} \sum_{a \ne b} \max(0, \cos(m_a, m_b))$ để ép mỗi vector sở thích học 1 khía cạnh độc lập (Thể thao, Tài chính, Thời sự, Công nghệ...) và tổng hợp điểm qua Category/Target-Weighted Aggregation hoặc $\text{LogSumExp}$.
   - **Fine-Grained Candidate-Aware Target Attention** với **Recency Decay Bias**:
     $$\alpha_t(c) = \text{Softmax}_t\!\left(\frac{(W_Q e_c)^\top (W_K u_t)}{\sqrt{d}} - \gamma \cdot \log(1 + L - t)\right), \quad u_{\text{cand}}(c) = \sum_{t=1}^{L} \alpha_t(c)\, u_t$$
   - **Long-Term User Residual (kiểu LSTUR)** kết hợp **User-ID Dropout (25%)** khi train để khai thác dấu ấn dài hạn của warm user nhưng vẫn không bao giờ sụp đổ khi gặp **25.7% cold user**!
3. **Hàm mất mát kết hợp (Multi-Positive InfoNCE + In-Batch Negatives + Disagreement Reg):**
   - Tận dụng toàn bộ $K_{\text{neg}} = 4$ in-impression hard negatives (đúng phân phối hiển thị MIND) **+ In-Batch Negatives** + xử lý **nhiều bài click dương trong cùng 1 impression** (trung bình `1.52` clicks/impression).
   - **Kỳ vọng thực nghiệm:** Trên MIND Large Full Dev (`376,471` impressions), kiến trúc full-power `DeBERTa-v3 + News-Entity RGAT + MI-CASRec` nhắm mục tiêu **NDCG@10 = `0.455 – 0.485+`**, **MRR@10 ≥ `0.40`** (vượt Content-Based `0.39147` từ **+6.5 đến +9+ điểm phần trăm**!).

#### Trụ cột 3 — **`CA-Gate`: Cold-Aware Uncertainty & Reliability-Gated Hybrid Meta-Ranker**
*Khắc phục triệt để 3 lỗi nghiêm trọng của `AdaptiveGatingHybrid` cũ (chưa train, mù cold-start, z-score bơm nhiễu).*
- **Tách Temporal Validation sạch (0% Leakage):** Train các model nền trên **Sub-Train (Day 1–5: 09–13/11)**, dùng **Temporal Val (Day 6: 14/11, ~431K impressions)** để tune hyperparameter & huấn luyện `CA-Gate`, giữ **Dev (Day 7: 15/11, 376,471 impressions)** làm Offline Test hoàn toàn sạch! (Sau khi chốt cấu hình tốt nhất, có thể báo cáo cả bản sạch Day 1–5 → Day 7 và bản retrain Full 6 ngày trên cùng hyperparameter).
- **Dung hợp 4 nhánh bổ trợ thực sự khác biệt:** (1) `CoG-News` (Deep PLM + RGAT + Multi-Interest Seq), (2) `Recency-Weighted Lexical Content` (khớp từ khóa/tên riêng sắc bén), (3) `BPR-MF` (hành vi đám đông cho warm items), (4) `Popularity / Freshness Prior` (cứu cánh tối ưu cho Pure Cold User `empty history`).
- **Đầu vào Ngữ cảnh Độ tin cậy & Bất định $\phi(u, i, \mathcal{C})$:**
  - Cờ cold/warm user & item, $\log(1+\text{user\_clicks})$, $\log(1+\text{item\_clicks})$, $\log(1+|\text{history}|)$, `has_empty_history`, `has_entity_emb`, độ phủ đồ thị (item degree trong RGAT), **độ bất định / entropy & margin của điểm từng nhánh**, và **Branch Availability Mask $m_k(u,i)$**.
- **Safe Masked Calibration + Hard Masking + Huấn luyện Listwise InfoNCE / LambdaLoss:**
  - Ép $\text{logit}_k = -\infty \Rightarrow w_k = 0$ khi nhánh $k$ không có tín hiệu (`BPR` gặp cold item/user; `CoG-News`/`Lexical` gặp `empty_history`).
  - Chuẩn hóa bền vững có học hệ số hiệu chuẩn $\tilde{s}_k = a_k \cdot \text{RobustNorm}(s_k) + b_k$.
  - **Khả năng giải thích (Interpretability):** Trực quan hóa phân bố trọng số $(w_{\text{CoG}}, w_{\text{Lex}}, w_{\text{CF}}, w_{\text{Pop}})$ trên từng lát cắt (`Warm-Warm`, `Catalog-Cold-Item`, `Cold-User-Has-History`, `Pure-Cold-Empty-History`) để chứng minh cơ chế chuyển mạch thích ứng!

#### Trụ cột 4 — **`UA-P3`: User-Adaptive & Calibrated Responsible Re-ranking**
*Khắc phục hạn chế của P3 tĩnh (phạt đều cả user chuyên sâu) và khép kín kiến trúc 5 tầng Online Serving.*
- Tính **Normalized Category Entropy** của lịch sử đọc $H_{\text{norm}}(u) \in [0, 1]$ và phân bố chuyên mục mục tiêu $p_u(c)$.
- Điều chỉnh trọng số thích ứng $(\alpha(u), \beta(u), \gamma(u))$ kết hợp phạt **Category Miscalibration ($C_{KL}$, Steck — RecSys 2018)** + **Long-Tail Exposure**: user đọc chuyên sâu được bảo toàn độ liên quan; user đọc đa dạng được mở rộng chuyên mục và bài ngách mà không làm lệch gu thực tế.
- Chứng minh **đường biên Pareto (`UA-P3` thống trị `Static P3`)** bằng **Paired Bootstrap CI** trên 376,471 Dev impressions, và đấu nối trực tiếp vào [pipeline.py](src/serving/pipeline.py).

---

## Phần 3. Phân công Công việc Chuyên sâu cho 3 Thành viên

Cả 3 thành viên đều gánh **mảng thuật toán lõi + xử lý edge cases + thực nghiệm chuẩn hóa + phần báo cáo & thuyết trình ngang nhau** (không tốn nguồn lực vào redesign Web UI vì giao diện sẵn có ở [src/serving/static/](src/serving/static/) đã đầy đủ cho demo).

```mermaid
flowchart LR
    subgraph W1 ["Tuần 1: Dữ liệu sạch & Xây dựng 4 Trụ cột Thuật toán"]
        P1["Phúc: End-to-End Fine-Tuned DeBERTa-v3 + Khung MI-CASRec + Full ID-SASRec"]
        K1["Kiên: Heterogeneous News-Entity RGAT (PyG) + Thiết kế CA-Gate + Fix Edge Cases Serving"]
        H1["Hiếu: Temporal Val Day 6 + Recency-Content + Thiết kế UA-P3 & Paired Bootstrap"]
    end
    subgraph W2 ["Tuần 2: Huấn luyện Full-Power, Dung hợp & Ablation Quy mô lớn"]
        P2["Phúc: Train Joint CoG-News (PLM+RGAT+MI-CASRec) trên Kaggle/Colab + Ablation Lớn"]
        K2["Kiên: Train CA-Gate trên Day 6 + Export Serving Bundle (FAISS 130K) + Benchmark"]
        H2["Hiếu: Chạy UA-P3 Pareto + Full Dev 10-Slice & Paired Significance Test toàn bộ Model"]
    end
    subgraph W3 ["Tuần 3: Full Test 2.37M, Error Analysis, Demo Hoàn hảo & Viết Báo cáo"]
        P3["Phúc: Phân tích hành vi Multi-Interest + Viết phần Đặt vấn đề & Thuật toán PLM/MI-CASRec"]
        K3["Kiên: Nối UA-P3 Serving + Chốt 4 Kịch bản Demo 3p + Viết phần GNN, CA-Gate & Serving/Edge Cases"]
        H3["Hiếu: Chạy Full Test 2.37M prediction.zip + Error Analysis + Viết phần Đánh giá, UA-P3 & Tài nguyên"]
    end
    subgraph W4 ["Tuần 4: Tổng duyệt Báo cáo PDF, Slide 15 phút, README & Source ZIP"]
        ALL["Cả 3: Ghép & Review Báo cáo PDF + Slide 15p + Diễn tập 3 người + README + ZIP mã nguồn"]
    end
    W1 --> W2 --> W3 --> W4
```

---

### Thành viên 1: Hoàng Tấn Phúc — *End-to-End PLM News Encoder (`DeBERTa-v3`), `MI-CASRec` Multi-Interest & Deep Ablation*

| Hạng mục | Nhiệm vụ kỹ thuật & Thuật toán cụ thể | Khó khăn & Edge cases phải xử lý | Đầu ra nghiệm thu (Artifacts) |
|---|---|---|---|
| **1.1. Fine-Tuned PLM News Encoder** | Xây dựng `src/models/cog_news/news_encoder.py`: tích hợp **`microsoft/deberta-v3-base`** (và đối chứng `roberta-base`) với đầu vào đa trường `Category + Subcategory + Title + Abstract`, Token Attention Pooling, unfreeze 4–6 tầng cuối, mixed precision `bf16/fp16`, gradient checkpointing, và **In-Batch News Deduplication** để train nhanh trên Kaggle/Colab GPU. | Bài thiếu `abstract` (5.3%), chuỗi quá dài/rỗng, tràn VRAM GPU (dùng deduplication + grad accumulation + grad checkpointing), xuất ma trận `E_plm` (`130,379 × 256`) đúng thứ tự `item_idx` để CPU/Serving không phải chạy lại PLM. | `src/models/cog_news/news_encoder.py`, notebook train Kaggle/Colab, `E_plm.npy` + checkpoint. |
| **1.2. `MI-CASRec` User Encoder & Joint Training** | Xây dựng `src/models/cog_news/user_encoder.py` + `recommender.py` kế thừa `BaseRecommender`: Causal Transformer (`L=50, d=256`) + **Poly-Attention Multi-Interest ($K=16$, Disagreement Loss)** + **Candidate-Aware Target Attention (Recency Bias)** + **LSTUR User Residual (User-ID Dropout 25%)** + **Multi-Positive InfoNCE + In-Batch Negatives**. Nhận thêm `E_gnn` từ Kiên để huấn luyện trọn bộ `CoG-News` trên Sub-Train (Day 1–5) chọn best epoch trên Temporal Val (Day 6). | `empty_history` (ngăn `NaN` trong `MultiheadAttention` khi toàn bộ mask là padding), history dài tới 1,021 bài (cắt giữ 50 bài gần nhất), multi-positive impressions (trung bình 1.52 clicks), tương thích hoàn toàn `BaseRecommender.predict()`. | `src/models/cog_news/`, checkpoint `exp13_mind_cog_news.pkl`, `reports/metrics/exp13_mind_cog_news_dev.json` (**mục tiêu NDCG@10 ≥ 0.455**). |
| **1.3. Chốt Baseline `ID-SASRec`** | Nâng cấp dataloader streaming cho [SASRecRecommender](src/models/sequential/recommender.py) (bỏ `df.iterrows()`, tăng mẫu train) và chạy Full Dev `exp05_mind_sasrec_dev.json` để làm mốc đối chứng công bằng với `CoG-News`. | Minh chứng rõ bằng số liệu Full Dev vì sao ID-SASRec sụp đổ ở `catalog_cold_item` trong khi `CoG-News` vượt trội. | `reports/metrics/exp05_mind_sasrec_dev.json`. |
| **1.4. Deep Ablation Study quy mô lớn** | Nâng cấp [run_ablation.py](src/experiments/run_ablation.py) chạy trên **≥ 50,000 impressions hoặc Full Dev** bóc tách đầy đủ từng yếu tố: *(i) ID-only vs Frozen PLM vs End-to-End Fine-tuned PLM*; *(ii) Không GNN vs Có News-Entity RGAT*; *(iii) Mean-Pool vs Poly-Attention vs Candidate-Attention vs Dual*; *(iv) BPR Pairwise vs Multi-Positive InfoNCE + In-Batch Neg*. | Giữ cố định seed, tập đánh giá và protocol giữa mọi biến thể; ghi rõ thời gian train & VRAM để thảo luận chi phí–hiệu năng. | `reports/metrics/ablation_cog_news.json`, bảng & biểu đồ đóng góp từng thành phần. |
| **1.5. Báo cáo & Thuyết trình** | Viết **Mục 1 (Bài toán thực tế & đặc thù 86% cold-start MIND Large)** + **Mục 2.1–2.2 (PLM News Encoder & `MI-CASRec`)** + **Khó khăn & Giải pháp Modeling (OOM/SpeedyRec dedup, Attention NaN, Cold-item collapse)**. Trình bày **5 phút đầu**. | Công thức, kiến trúc và bảng số liệu khớp 100% với code. | Bản thảo PDF phần 1 + ~6 slides thuyết trình. |

---

### Thành viên 2: Nguyễn Quang Kiên — *Heterogeneous News–Entity `RGAT`, `CA-Gate` Meta-Ranker, Serving Edge Cases & Demo Hoàn hảo*

| Hạng mục | Nhiệm vụ kỹ thuật & Thuật toán cụ thể | Khó khăn & Edge cases phải xử lý | Đầu ra nghiệm thu (Artifacts) |
|---|---|---|---|
| **2.1. Heterogeneous News–Entity–CoClick `RGAT`** | Xây dựng `src/models/cog_news/graph_encoder.py` bằng **`torch-geometric`**: dựng đồ thị dị thể gồm `130,379` nút News + các nút Wikidata Entity (kết hợp cả `title_entities` & `abstract_entities`, 87.21% coverage) + cạnh **Global Co-Click (Train-only, trọng số PMI)** + cạnh **News↔Entity**. Huấn luyện **2-Layer Relational GAT + Gated Residual Fusion** truyền tín hiệu cộng tác từ bài ấm sang **86% bài lạnh trên Test**. | Chống rò rỉ dữ liệu tuyệt đối (0% cạnh co-click từ Dev/Test); xử lý bài báo cô lập (12.8% không có entity và 0 click → Gated Residual tự động trả về `E_plm` thuần); tối ưu RAM/GPU với `NeighborLoader` hoặc sparse message passing cho 130K nút. | `src/models/cog_news/graph_encoder.py`, ma trận `E_news_final.npy`, kết quả đối chứng **có/không RGAT trên `catalog_cold_item`**. |
| **2.2. Thuật toán mới `CA-Gate` (Cold-Aware Uncertainty Gating)** | Thiết kế lại [gating.py](src/models/hybrid/gating.py) & [recommender.py](src/models/hybrid/recommender.py): xây `ColdAwareGatingNetwork` nhận ngữ cảnh $\phi(u,i,\mathcal{C})$ (cold flags, `log1p(clicks)`, `history_len`, GNN degree, branch score entropy/margin, availability masks), **Safe Masked Calibration** + **Hard Branch Masking** + **huấn luyện thật bằng Listwise InfoNCE trên Temporal Val Day 6** (dung hợp `CoG-News`, `Recency-Lexical`, `BPR`, `Popularity Prior`). | Dứt điểm lỗi gating random & z-score bơm nhiễu; nhánh mù nhận trọng số đúng `0.0`; Pure Cold User (`empty_history`) tự chuyển sang Popularity Prior; trực quan hóa biểu đồ **Gate Weights theo từng lát cắt** (chứng minh interpretability). | `src/models/hybrid/` nâng cấp, `exp14_mind_cagate.pkl`, `reports/metrics/exp14_mind_cagate_dev.json`, `reports/figures/cagate_weights_by_slice.png`. |
| **2.3. Tối ưu Retrieval, Sửa Edge Cases Serving & Nối `UA-P3`** | 1. Sửa bug [pipeline.py](src/serving/pipeline.py#L54): cho phép **Cold User có lịch sử (`history_news_ids`) vẫn chạy Ranker**!<br>2. Nối **`UA-P3`** (từ Hiếu) vào `pipeline.py` (bật/tắt qua request/config) để hệ thống khớp 100% kiến trúc 5 tầng.<br>3. Nâng cấp [build_bundle.py](src/indexing/build_bundle.py) build **FAISS Semantic+GNN Index** trên toàn bộ `130,379` bài từ `E_news_final` (thay cho ID-index nhỏ bé).<br>4. Khắc phục nút thắt trong [analysis.md](reports/benchmarks/diagnosis/analysis.md): thứ tự `_limit_intra_op_threads`, sửa `source_latencies_ms`, giảm cấp phát object Python ở hot-path, deadline tổng toàn request; chạy lại `evaluate_retrieval` & `benchmark-serving`. | Tránh timeout dây chuyền khi tải đồng thời cao; `future.cancel()` không dừng task đang chạy; tương thích pickle chéo Windows/Linux/Colab GPU → CPU serving; đảm bảo zero HTTP 500 dưới mọi tải. | Serving bundle `artifacts/serving/current/` mới (`CA-Gate + UA-P3 + FAISS 130K`), `reports/metrics/retrieval_dev.json`, `reports/benchmarks/serving.json` bản tối ưu. |
| **2.4. Demo Hoàn hảo (Không sa đà làm UI)** | Tận dụng nguyên Web UI sẵn có tại [src/serving/static/](src/serving/static/) (chỉ thêm tối đa 1 nút gạt `UA-P3` + hiển thị trọng số `CA-Gate` trong panel *Thông số kỹ thuật*). Viết script `scripts/verify_demo.py` kiểm thử tự động & chốt **4 kịch bản demo 2.5–3 phút**: (1) Warm User đa sở thích, (2) Cold User click bài → gợi ý chuyển ngay theo ngữ cảnh mới, (3) Bật/tắt `UA-P3` phá Filter Bubble, (4) Circuit Breaker Fallback + Provenance Explainability. | Không bao giờ crash, không phụ thuộc Internet khi bảo vệ, chạy mượt cả local lẫn Docker. | `scripts/verify_demo.py` + Kịch bản Demo 3 phút. |
| **2.5. Báo cáo & Thuyết trình** | Viết **Mục 2.3 (News–Entity `RGAT` & `CA-Gate`)** + **Mục 3 (Hệ thống Multi-Stage Serving, Chức năng & Cách dùng)** + **Khó khăn & Edge Cases Hệ thống (86% cold graph, GIL/Concurrency, Cold-user serving, Circuit Breaker)**. Trình bày **5 phút giữa** (gồm Demo live ~2.5 phút). | Demo chứng minh trực quan chính các thuật toán vừa thuyết trình (Gate đổi trọng số, `UA-P3` đổi đa dạng). | Bản thảo PDF phần 2 + ~5 slides + Demo chạy hoàn hảo. |

---

### Thành viên 3: Hiếu — *Temporal Validation Sạch, `Recency-Content`, `UA-P3` Calibrated Re-ranking, Đánh giá Thống kê, Error Analysis & Full Test 2.37M*

| Hạng mục | Nhiệm vụ kỹ thuật & Thuật toán cụ thể | Khó khăn & Edge cases phải xử lý | Đầu ra nghiệm thu (Artifacts) |
|---|---|---|---|
| **3.1. Temporal Validation Split Sạch & `Recency-Content`** | 1. Xây script tách **Sub-Train (Day 1–5: 09–13/11)** và **Temporal Val (Day 6: 14/11)** dùng chung cho Phúc & Kiên để huấn luyện `CA-Gate` và chọn siêu tham số **không chạm vào Dev**, xử lý dứt điểm Validation Bias đã nêu ở [model_card.md](reports/model_card.md#L103).<br>2. Nâng cấp [ContentBasedRecommender](src/models/content_based/recommender.py#L184-L215): thêm **`recency_decay`** (suy giảm hàm mũ theo thứ tự click thay cho `np.unique` trung bình đều) + fallback Popularity cho Pure Cold User. | Bảo toàn tương thích ngược với `exp05_mind_content` và toàn bộ 169 unit test; xử lý đúng bài lặp trong history (giữ vị trí đọc gần nhất); so sánh định lượng `Flat Content` vs `Recency-Content`. | Script tách Temporal Val, `exp12b_mind_recency_content_dev.json`, unit tests mới. |
| **3.2. Thuật toán mới `UA-P3` (User-Adaptive & Calibrated Re-ranking)** | Xây dựng `src/reranking/user_adaptive.py`:<br>1. Tính **User Category Entropy $H_{\text{norm}}(u)$** và trọng số thích ứng $(\alpha(u), \beta(u), \gamma(u))$ + thành phần **Category Calibration ($C_{KL}$, Steck 2018)**.<br>2. Bổ sung metric `category_miscalibration_kl@K` vào [beyond_accuracy.py](src/evaluation/beyond_accuracy.py).<br>3. Quét & vẽ **đường biên Pareto (`Static P3` vs `UA-P3`)** đặt trên `CA-Gate` với Paired Bootstrap CI trên Full Dev. | User có history rỗng ($H_{\text{norm}}$ mặc định cân bằng); ứng viên thiếu category hoặc trùng item ID; bảo toàn đủ 100% tập ứng viên để tương thích Submission Pipeline và Online Serving. | `src/reranking/user_adaptive.py`, `exp15_mind_cagate_uap3_dev.json`, biểu đồ **Pareto Frontier (`Static P3` vs `UA-P3`)**. |
| **3.3. Nâng cấp Evaluation Rigor & Tổng hợp Toàn bộ ~11 Model** | 1. Bổ sung **Paired Bootstrap Significance Test giữa 2 mô hình bất kỳ** (`CA-Gate` vs `Content-Based`, `CoG-News` vs `Content-Based`, `CA-Gate` vs `CoG-News`) trên cùng `376,471` Dev impressions vào `src/evaluation/`.<br>2. Chạy đồng bộ Full Dev (10 slices + user-clustered 95% Bootstrap CI) cho toàn bộ mô hình còn thiếu (`Random`, `Pop`, `ItemKNN`, `MF`, `ID-SASRec`, `Recency-Content`, `CoG-News`, `CA-Gate`, `CA-Gate + UA-P3`).<br>3. Cập nhật [final_report.py](src/evaluation/final_report.py) tự động sinh toàn bộ bảng CSV & biểu đồ PNG sắc nét cho Báo cáo PDF. | Tách bạch độc lập CI vs Paired CI; xử lý cluster user `user_idx = -1` đúng chuẩn; không nội suy CI; đảm bảo cùng mẫu `376,471` impressions cho mọi hàng trong bảng chính. | Bộ bảng & biểu đồ chuẩn hóa trong `reports/tables/final_report/` và `reports/figures/final_report/`. |
| **3.4. Phân tích Lỗi (Error Analysis) & Tổng hợp Đạo đức AI** | Viết `src/analysis/error_analysis.py` mổ xẻ các impression mà `CA-Gate` dự đoán kém (`NDCG@10 = 0`): định lượng tỷ lệ do *Empty History*, *Topic Shift đột ngột*, *Tin nóng thiếu Entity/Abstract*, *Clickbait / Hiệu ứng độ phổ biến*, kèm **3–5 Case Studies bài báo thực tế** từ MIND Dev. Kết hợp kết quả **Data Minimization (GDPR)** để tạo phần Tranh luận có chiều sâu học thuật. | Tránh nhận xét cảm tính; mọi luận điểm đều có số liệu thống kê & ví dụ bài báo cụ thể chứng minh. | `src/analysis/error_analysis.py`, `reports/tables/error_analysis.csv` + bộ Case Studies. |
| **3.5. Full MIND Large Test Submission (`2,370,727` impressions)** | Chạy [src/submission](src/submission/__main__.py) trên toàn bộ **2,370,727 Test impressions** (`93.12M` candidates — 86% bài mới!) bằng mô hình tốt nhất (`CA-Gate`), kiểm định toàn phần (`--require-raw --validate-only`), xuất `prediction.zip` và lưu `submission_manifest.json` (`submission_ready=true`). | Quản lý RAM & tốc độ streaming suy luận cho 2.37M impressions (có thể chạy trên Kaggle/Colab GPU cực nhanh với `E_news_final` precomputed!); xử lý toàn bộ edge cases (`unknown_user`, `duplicate_candidates`, `tie-breaking`, `NaN/Inf`). | `reports/submissions/mind_large/test/exp14_mind_cagate/prediction.zip` + `submission_manifest.json` (`submission_ready=true`). |
| **3.6. Báo cáo & Thuyết trình** | Viết **Mục 2.4 (`UA-P3`)** + **Mục 4 (Bảng kê khai chi tiết, chính xác toàn bộ mã nguồn, gói phần mềm, dữ liệu, pretrained weights & bài báo kế thừa)** + **Mục 5 (Thực nghiệm, Kiểm định thống kê, Error Analysis, Data Minimization)** + **Mục 6 (Kết luận & Hướng phát triển)**. Trình bày **5 phút cuối**. | Kê khai trung thực & chính xác 100% tài nguyên kế thừa (MIND, `DeBERTa-v3`, `PyTorch Geometric`, `FAISS`, `FastAPI`, các bài báo BPR/SASRec/MINER/GLORY/Steck Calibration...) theo đúng yêu cầu bắt buộc slide 9–10 IT 4613. | Bản thảo PDF phần 3 + ~6 slides thuyết trình. |

---

## Phần 4. Công việc Chung Tuần 4 & Checklist Nghiệm thu IT 4613

| Sản phẩm nộp bắt buộc IT 4613 | Tiêu chuẩn hoàn thiện | Phụ trách |
|---|---|---|
| **1. Tài liệu Báo cáo Đồ án (PDF)** | Đủ 6 mục bắt buộc (Giới thiệu bài toán → Chi tiết phương pháp `CoG-News` → Chức năng & cách dùng hệ thống → Kê khai tài nguyên/mã nguồn kế thừa → Khó khăn, edge cases & giải pháp → Tranh luận, khám phá, kết luận & hướng phát triển). Thống nhất tên chính xác Thành viên 3 (*Nguyễn Trung Hiếu* hay *Nguyễn Thế Hiếu*) + MSSV + email. | Cả 3 ghép & review chéo |
| **2. Slide & Bài trình bày (~15 phút)** | 16–18 slides, chia đều **5p Phúc – 5p Kiên (gồm Demo live 2.5p) – 5p Hiếu**, khớp 100% số liệu báo cáo PDF, nhắc rõ các thư viện/pretrained model kế thừa ngay trên slide. | Cả 3 cùng trình bày |
| **3. README chuẩn hóa duy nhất** | Hợp nhất [README.md](README.md) và [README_THREE_TASKS.md](README_THREE_TASKS.md) thành 1 `README.md` rõ ràng, đầy đủ lệnh cài đặt, chuẩn bị dữ liệu, train/eval/serve/submission/test cho cả Linux & Windows + bảng các gói phần mềm. | Hiếu + Kiên |
| **4. File nén Source Code (ZIP)** | Tạo script đóng gói ZIP sạch (chỉ chứa `src/`, `configs/`, `tests/`, `notebooks/`, `scripts/`, `reports/` gọn nhẹ, `Dockerfile`, `Makefile`, `pyproject.toml`, `README.md`; loại bỏ `data/`, `artifacts/*.pkl` quá nặng, `.venv/`, cache) kèm hướng dẫn tải checkpoint/dataset. | Kiên (cả 3 kiểm thử chạy lại trên máy sạch) |
| **5. Minh chứng Full Test Submission** | `prediction.zip` + `submission_manifest.json` đạt `submission_ready=true`, `original_order_verified=true`, `zip_valid=true` cho đủ `2,370,727` impressions. | Hiếu |

---

## Phần 5. Các Quyết định Nhỏ Để Bắt Tay Vào Code Ngay

1. **Chọn PLM Backbone chính:** Dùng **`microsoft/deberta-v3-base`** (mạnh nhất cho phân loại & khớp ngữ nghĩa tin tức trên MIND, ~184M params) hay **`roberta-base`** (nhanh hơn ~30%, ~125M params) — hoặc chạy `deberta-v3-base` làm mô hình chính và `roberta-base` làm đối chứng trong Ablation?
2. **Định dạng soạn Báo cáo PDF:** Nhóm sẽ soạn bằng **LaTeX (Overleaf)** hay **Markdown / Word xuất PDF**?
3. **Hạng mục muốn bắt đầu triển khai code ngay bây giờ:** Chọn phần bạn muốn tôi code trước cho Tuần 1 (ví dụ: **Temporal Val Day 6 split**, **`DeBERTa-v3 + MI-CASRec` + notebook Kaggle/Colab**, **Heterogeneous News-Entity `RGAT` (`torch-geometric`)**, **`CA-Gate`**, hay **`UA-P3` + fix Serving edge cases**)?
