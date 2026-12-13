# Tiến độ triển khai ROADMAP (nhánh `feat/cog-news-full`) — 08/12/2026

Máy local: 8 CPU, 7.6 GB RAM, **không GPU**. Mọi thứ chạy được trên CPU đã được code,
kiểm thử và chạy thật trên MIND Large; các bước cần GPU được đóng gói sẵn (config + notebook).

## 1. Giao thức thực nghiệm mới (sửa lỗ hổng #4 — validation bias)

`python -m src.features.temporal_split` → `data/processed/mind_large/temporal/`
(manifest: [reports/temporal_split_manifest.json](temporal_split_manifest.json)).

| Tập | Ngày | Impressions | Ghi chú |
|---|---|---:|---|
| Sub-Train | 09–13/11 | 1,801,231 | train mọi nhánh |
| Temporal Val | 14/11 | 431,517 | tune siêu tham số, train gate; 5.68% candidate chưa thấy ở Sub-Train (Dev: 5.37%) |
| Dev | 15/11 | 376,471 | **offline test, không dùng để chọn gì** |

`*_seen_in_train_mask` của Val được tính lại theo Sub-Train (mask gốc giữ ở
`*_seen_in_full_train_mask`), nên slice `catalog_cold_item` trên Val có nghĩa đúng.

## 2. Lỗ hổng cũ đã sửa

| # | Lỗ hổng | Sửa | File | Test |
|---|---|---|---|---|
| 1 | Gate chưa từng train; z-score bơm nhiễu vào bài lạnh | z-score chỉ trên candidate mà nhánh có tín hiệu + chuẩn hoá lại trọng số theo từng candidate; gate chưa train → static weights (không còn Xavier ngẫu nhiên); `fit_gate()` train listwise softmax trên Temporal Val | `src/models/hybrid/{fusion,recommender,gating}.py` | `test_hybrid_fusion_fix.py` |
| 2 | SASRec chỉ train 50K mẫu bằng `df.iterrows()`; item chưa train có embedding ngẫu nhiên | `fit_from_path()` streaming, vector hoá, negative cùng impression, shuffle buffer; `observed_item_mask` → item chưa train điểm 0 | `src/models/sequential/recommender.py` | `test_sasrec.py` |
| 3 | Content dùng `np.unique` (mất thứ tự), user rỗng điểm 0 | tuỳ chọn `recency_half_life`/`max_history` (giữ thứ tự, lặp lấy lần gần nhất); fallback popularity | `src/models/content_based/recommender.py` | `test_recency_content.py` |
| 4 | Tune trên Dev, ablation 500 mẫu, thiếu kiểm định giữa 2 model | Temporal split; `compare_models` (paired bootstrap theo user, p-value, cờ significant theo slice); ablation dùng chung checkpoint, mặc định 50K | `src/features/temporal_split.py`, `src/evaluation/compare_models.py`, `src/experiments/run_ablation.py` | `test_temporal_split.py`, `test_compare_models.py` |
| 5 | Cold user có history bị bỏ qua Ranker; P3 chưa nối serving; timeout không phải deadline; task mồ côi | Ranker chạy với `user_idx=-1` khi có history; P3/UA-P3 online (`diversify` trong request + nút gạt UI); `request_deadline_ms`; admission control `rank_max_inflight` (semaphore nhả khi task *thật sự* xong); import FAISS trước `threadpool_limits`; bundle mang `rerank_metadata.npz` | `src/serving/*`, `src/indexing/build_bundle.py` | `test_serving_edge_cases.py` |

### Kết quả kiểm chứng (đều chọn trên Temporal Val, báo cáo trên Dev)

**Recency-Content (Val, 20K impressions, paired bootstrap)** — kết quả âm, được giữ để báo cáo:
decay mạnh làm giảm có ý nghĩa (hl=3: −1.20 điểm NDCG@10, p<0.001), hl=40 ≈ flat
(+0.03, p=0.52). History của MIND là lịch sử *trước* cửa sổ log → sở thích dài hạn chiếm ưu thế.
Mặc định giữ nguyên trung bình đều. Chi tiết: [content_tuning/recency_sweep_val.md](content_tuning/recency_sweep_val.md).

**Popularity fallback cho user không có history (Val, 40K)**: +2.57 NDCG@10 trên slice
`empty_history` (p=0.008), +0.07 overall (p=0.004) → cấu hình mới `exp05b_mind_content_pop`.

**Dev 20K impressions** ([metrics/compare_dev20k_audit_fixes.md](metrics/compare_dev20k_audit_fixes.md)):

| Model | Overall | Cold user | Empty history | Catalog-cold item |
|---|---:|---:|---:|---:|
| Content exp05 (ref) | 0.3928 | 0.3851 | 0.2913 | 0.4971 |
| Content + pop fallback (exp05b) | **0.3935** ✓ | **0.3879** ✓ | **0.3173** ✓ | 0.4958 |
| Hybrid masked, static weights | 0.3641 | 0.3735 | 0.2904 | 0.5578 ✓ |
| Hybrid, gate train trên Val, không rò rỉ (exp10t) | 0.3751 | 0.3806 | 0.2900 | **0.5608** ✓ |

So với code cũ trên 5K Dev đầu tiên: catalog-cold 0.4905 → 0.5672 (masked) / 0.5775 (gate).
Gate cũ sau khi sửa vẫn thua Content ở warm user vì input của nó (vector ID SASRec) không
mang thông tin độ tin cậy → động lực cho CA-Gate.

Lưu ý rò rỉ đã phát hiện và loại bỏ: khi train gate trên Day 6 với BPR train trên *toàn bộ*
6 ngày, `cf signal rate = 1.0` (BPR đã thấy chính các click đó). Với BPR Sub-Train
(`exp04t`, 14 phút CPU) tỉ lệ này là 0.82.

## 3. Thuật toán mới

| Thành phần | File | Trạng thái |
|---|---|---|
| UA-P3 (entropy-adaptive + calibration C_KL) | `src/reranking/user_adaptive.py`, `src/reranking/evaluate_uap3.py` | code + test; Pareto trên Val: xem §4 |
| CA-Gate (context độ tin cậy, hard masking, affine calibration, listwise) | `src/models/hybrid/ca_gate.py` | code + test; train trên Val (`exp14t`); Dev: xem §4 |
| CoG-News: PLM news encoder (in-batch dedup + SpeedyFeed cache, Algorithm 2) | `src/models/cog_news/news_encoder.py`, `model.py` | code + test; đang train trên Kaggle (§6) |
| CoG-News: News–Entity–CoClick RGAT (thuần PyTorch, không cần `torch-geometric`) | `src/models/cog_news/graph_encoder.py` | code + test (cold item nhận tín hiệu qua entity) |
| CoG-News: MI-CASRec (MINER poly-attention K=16 + target-aware aggregation + category-aware weighting, target attention + recency decay, LSTUR residual + user-ID dropout) | `src/models/cog_news/user_encoder.py` | code + test (history rỗng không NaN) |
| CoG-News: PP-Rec time-aware popularity + gate cá nhân hoá (cho bài lạnh) | `src/models/cog_news/popularity.py`, `data.py` (`item_first_seen`) | code + test |
| Train 2 giai đoạn, chọn epoch trên Val, export news table cho CPU | `src/models/cog_news/train.py`, `recommender.py` | end-to-end test trên dữ liệu tổng hợp |

## 4. Kết quả CA-Gate / UA-P3

**CA-Gate trên Dev 20K** ([metrics/compare_dev20k_cagate.md](metrics/compare_dev20k_cagate.md)),
nhánh Content/BPR/SASRec/Popularity, gate train trên Temporal Val (50K impressions):

| Model | Overall | Cold user | Warm user | Empty history | Catalog-cold item |
|---|---:|---:|---:|---:|---:|
| Content + pop (exp05b, ref) | **0.3935** | 0.3879 | **0.3954** | **0.3173** | 0.4958 |
| Hybrid gate cũ đã sửa (exp10t) | 0.3751 ✓− | 0.3806 | 0.3732 ✓− | 0.2900 ✓− | **0.5608** ✓+ |
| CA-Gate, nhánh Sub-Train (exp14t) | 0.3899 ✓− | 0.3900 | 0.3898 ✓− | 0.2999 | 0.5551 ✓+ |
| **CA-Gate, nhánh retrain full 6 ngày, gate giữ nguyên (exp14)** | 0.3924 (p=0.41) | **0.3970** ✓+ | 0.3908 ✓− | 0.3259 | **0.5788** ✓+ |

CA-Gate thu hẹp khoảng cách overall từ −1.85 xuống −0.36 điểm (nhánh Sub-Train), và khi
retrain các nhánh trên đủ 6 ngày train với cùng cấu hình (gate giữ nguyên từ Temporal Val)
thì **hoà Content về overall (−0.11, không có ý nghĩa thống kê)** trong khi vượt rõ ở cold
user (+0.92) và bài lạnh (+8.3 điểm) — đúng kịch bản MIND Test (86% candidate là bài mới).
Chi tiết: [metrics/compare_dev20k_cagate_full.md](metrics/compare_dev20k_cagate_full.md).
Hệ số hiệu chuẩn học được (softplus a_k): Content 0.87, CF 0.62, SASRec 1.04, Popularity 0.90.

Độ nhạy (không dùng để chọn model): gate train gấp đôi dữ liệu Val, 10 epoch (`exp14t2` →
`exp14b`) có loss Val thấp hơn nhưng trên Dev kém exp14: overall 0.3909, catalog-cold 0.5434,
cold user 0.3991 ([metrics/compare_dev20k_cagate_long.md](metrics/compare_dev20k_cagate_long.md))
→ gate dễ quá khớp phân phối Day 6; exp14 (cấu hình định trước) được giữ.
✓+/✓− = khác biệt có ý nghĩa (95% CI ghép cặp theo user không chứa 0).

**UA-P3 vs Static P3** (mô hình nền Content; chọn trên Val, báo cáo trên Dev;
[reranking/uap3_pareto_val.md](reranking/uap3_pareto_val.md),
[reranking/uap3_pareto_dev.md](reranking/uap3_pareto_dev.md)):

| | Val NDCG@10 | Val Div@10 | Dev NDCG@10 | Dev Div@10 | Dev C_KL@10 ↓ |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.3614 | 0.6052 | **0.3935** | 0.6564 | 1.523 |
| Static P3 0.80/0.15/0.05 | 0.3627 | 0.6566 | 0.3881 | 0.7034 | 1.357 |
| Static P3 0.70/0.20/0.10 | 0.3629 | 0.6936 | 0.3854 | 0.7348 | 1.284 |
| **UA-P3 0.80/0.15/0.05 + cal 0.05** (chọn trên Val) | **0.3634** ✓+ | 0.6938 | 0.3877 ✓− | 0.7347 | **1.227** |

* Trên Val, toàn bộ biên Pareto là UA-P3 và cấu hình được chọn còn tăng NDCG có ý nghĩa.
* Trên Dev, mọi reranker đều trả giá NDCG (cấu hình chọn: −0.58 điểm), nhưng ở **cùng mức
  đa dạng (0.735)** UA-P3 hơn Static P3 +0.23 điểm NDCG và giảm C_KL 0.057 → UA-P3 thống trị
  Static P3. Do Val và Dev cho dấu khác nhau ở cột NDCG, UA-P3 được để **opt-in**
  (`reranking.default_on: false`, nút gạt "Đa dạng hóa" trên UI).

### CoG-News — kiểm tra pipeline trên MIND thật bằng CPU (không phải mô hình báo cáo)

`configs/experiment/exp13s_mind_cog_news_cpu.yaml`: encoder đặc trưng cố định (SVD TF-IDF +
entity), dim 128, 60K impression Sub-Train, 400 bước × batch 128 mỗi epoch, 39 phút, RAM đỉnh 5.1 GB.

| Giai đoạn | Val NDCG@10 (5K impressions) | Ghi chú |
|---|---:|---|
| Text, epoch 1 | 0.3527 | |
| Text, epoch 2 | **0.3725** | |
| RGAT, 60 bước | 0.3554 | 25 s/bước trên CPU (full-graph 181K nút) → cần GPU |

Dev 20K (giai đoạn text, [metrics/compare_dev20k_cognews_cpu.md](metrics/compare_dev20k_cognews_cpu.md)):
overall **0.3797** so với Content+pop 0.3935 (−1.38 ✓−), cold user 0.3843 (không khác có ý
nghĩa), catalog-cold 0.3973 (−9.9 ✓−). Chỉ với ~51K mẫu (≈1.5% số click train) và không có
PLM, kiến trúc đã vượt BPR (0.357), Popularity (0.308) và hybrid gate cũ (0.375); điểm yếu
rõ là bài lạnh — encoder đặc trưng cố định + ít dữ liệu học lệch về bài ấm, đúng phần PLM
fine-tune và RGAT trên GPU cần giải quyết.

Đồ thị thật: 50,925 entity, 321,217 cạnh membership, 99,582 cạnh co-click (chỉ từ Sub-Train),
115,300/130,379 bài có entity. Trainer giờ chỉ giữ giai đoạn RGAT nếu nó thắng giai đoạn text
trên Val (lần chạy này sẽ giữ giai đoạn text).

## 4b. Rà soát CoG-News theo paper & repo gốc (06/12/2026)

Đối chiếu từng thành phần với bài báo / kho mã gốc trước khi tốn GPU. Mọi lỗi đã sửa đều
có test hồi quy ([tests/unit/test_cog_news_review_fixes.py](../tests/unit/test_cog_news_review_fixes.py)).

| Thành phần | Nguồn đối chiếu | Phát hiện | Xử lý |
|---|---|---|---|
| Cache tin (SpeedyRec) | SpeedyFeed (Xiao et al. 2021) Algorithm 2 + Appendix C; repo `microsoft/SpeedyRec` (`--beta_for_cache 0.002`, `--max_step_in_cache 20`) | Bản cũ lấy lịch sử từ bảng khởi tạo bằng head **chưa train**, chỉ làm mới mỗi epoch; tin lịch sử không bao giờ có gradient → user encoder học khớp ứng viên (head hiện tại) với lịch sử (head cũ / ngẫu nhiên) | Cài đúng Algorithm 2: tra cache với xác suất p_t = 1 − e^(−βt), hết hạn sau γ = 20 bước, tin không có trong cache (lịch sử lẫn ứng viên) được encode **có gradient**. Thêm ngân sách 384 tin/bước (ưu tiên ứng viên) và làm mới cache dự phòng ở bước 250/750/1500 rồi mỗi 3000 bước để vừa 1 GPU T4 |
| Gộp điểm đa sở thích | MINER (Li et al., Findings ACL 2022) §3.3 | Bản cũ là softmax trên chính điểm khớp ≈ MINER-max (biến thể yếu nhất trong paper) | Target-aware attention đúng MINER-weighted: w = softmax(eₖᵀ·gelu(W_e h_c)) |
| Category-aware attention weighting | MINER Eq. 5 | Chưa có | Bias λ·cos(b_j, b_c) trong poly attention (embedding chuyên mục học được thay GloVe cố định) |
| Disagreement | MINER Eq. 3 (β = 0.8) | Khác paper (ReLU, bỏ đường chéo) nhưng đúng công thức ROADMAP | Giữ, ghi chú sai khác trong docstring |
| Export bảng tin | — | `export_table` chạy ở train mode sau mỗi stage ⇒ bảng tin cuối có dropout (ảnh hưởng cả số Dev 0.3797 của bản CPU) | Luôn export ở eval mode |
| Gradient checkpointing | HF transformers (reentrant mặc định trước v5) | Ablation RoBERTa (exp13a): layer trainable nhận **0/16** gradient (tái hiện trên transformers 4.44); DeBERTa thoát nhờ `rel_embeddings` trainable | `use_reentrant=False` |
| AMP | — | `torch.cuda.is_bf16_supported()` báo True trên T4 (bf16 giả lập, chậm) | bf16 chỉ khi compute capability ≥ 8, còn lại fp16 + GradScaler |
| Lấy mẫu negative | — | Các worker DataLoader dùng chung trạng thái RNG numpy | Seed lại theo worker |
| In-batch negatives | Yi et al., RecSys 2019 (logQ) | Click khác của *cùng impression* bị coi là negative; negative lấy theo độ phổ biến click | Mask click cùng impression; logQ correction là tuỳ chọn `in_batch_logq` (chọn theo thử nghiệm bên dưới) |
| PMI cạnh co-click | — | Mẫu số là tổng lượt xuất hiện thay vì số chuỗi ⇒ PMI lệch +log(độ dài trung bình), ngưỡng PMI > 0 vô nghĩa | PMI mức chuỗi |
| Metric | `msnews/MIND/evaluate.py` | Không có AUC; `MRR@10` (lần trúng đầu) ≠ MRR của MIND (trung bình mọi click, không cắt) | Thêm `AUC`, `MRR` đúng định nghĩa leaderboard vào `compare_models` và `src.evaluate` |
| Tín hiệu cho bài lạnh | PP-Rec (Qi et al., ACL 2021) | CoG-News không có tín hiệu thời gian / độ phổ biến nào | Popularity theo nội dung + độ mới (tuổi tính từ lần đầu xuất hiện trong log — không dùng nhãn, luôn ≤ thời điểm impression) + gate η(u). Bỏ thành phần CTR thời gian thực vì Test không có nhãn |

**Kiểm chứng trên CPU sau rà soát** (cùng pipeline encoder đặc trưng cố định, dim 128, 40K
impression Sub-Train, 2 × 300 bước, không user residual; chọn trên Temporal Val, Dev chỉ để báo cáo):

| Biến thể (Val 5K, epoch 2) | Val NDCG@10 |
|---|---:|
| Đầy đủ: MINER-weighted + category-aware + PP-Rec có recency (A, `exp13s3`) | **0.3794** |
| A + logQ correction (B) | 0.3740 |
| PP-Rec không recency (C) | 0.3724 |
| Bỏ PP-Rec (D) | 0.3687 |

Val 20K theo slice ([metrics/compare_val20k_cognews_popularity_ablation.md](metrics/compare_val20k_cognews_popularity_ablation.md)):
A 0.3699 overall > C 0.3658 > D 0.3621 > Content Sub-Train 0.3586 (mọi khác biệt có ý nghĩa);
nhưng ở bài lạnh C hơn A +1.1 điểm (✓): tuổi tin bị nhiễu *survivorship* — tin còn được hiển thị
sau nhiều ngày thường là tin phổ biến, nên recency làm model nghiêng về tin cũ. Theo tiêu chí định
trước (overall Val) A được chọn cho bản GPU; CA-Gate có đặc trưng "bài 0 click" để dựa vào nhánh
Content ở bài lạnh. logQ (kiểu căn giữa theo batch) kém hơn → mặc định tắt (kết quả âm).

Dev 20K ([metrics/compare_dev20k_cognews_reviewfix.md](metrics/compare_dev20k_cognews_reviewfix.md)), NDCG@10:

| Model | Overall | Warm user | Empty history | Catalog-cold | AUC (MIND) | MRR (MIND) |
|---|---:|---:|---:|---:|---:|---:|
| Content + pop (exp05b, ref) | 0.3935 | 0.3954 | 0.3173 | **0.4958** | 0.6244 | 0.3067 |
| CoG-News CPU trước rà soát (exp13s2) | 0.3797 ✓− | 0.3781 ✓− | 0.2886 ✓− | 0.3973 ✓− | 0.6179 | 0.2934 |
| CoG-News CPU sau rà soát (exp13s3) | **0.3906** (p = 0.11) | 0.3909 ✓− | **0.3215** | 0.3688 ✓− | 0.6187 | 0.3012 |

Sau rà soát, bản CPU (ít dữ liệu hơn exp13s2) tăng +1.1 điểm overall và hoà Content về mặt thống
kê; bài ấm (catalog-warm) vượt Content +1.1 điểm (✓). Bài lạnh vẫn là việc của PLM fine-tune + RGAT
trên GPU và của CA-Gate.

**Lỗi chỉ xuất hiện trên GPU** (bắt bằng kernel smoke 10 phút trên Kaggle T4 + tái hiện bằng CPU
autocast trước khi chạy full; có test hồi quy `test_forward_backward_under_autocast_*`).
Smoke cuối (`ainemermaid/cognews-smoke-v2`) chạy trọn hai stage trên T4: `ok: true`, 30 bước text
~3.0 s/bước (encode 384 tin/bước có gradient), làm mới cache toàn bộ 130K tin ~176 s, stage graph
~0.7 s/bước, checkpoint 871 MB (phần lớn là embedding 750K user). Kiểm tra thêm trên toàn bộ
Sub-Train (smoke không phủ): 1.80M impressions, 2.71M mẫu click (42,384 bước/epoch ở batch 64),
đào cạnh co-click 67 s → 262,592 cạnh, RAM đỉnh 2.5 GB.

| Lỗi | Hậu quả nếu chạy full | Sửa |
|---|---|---|
| Mask target attention bằng `finfo(float32).min` trên logits fp16 | tràn số → crash ngay bước đầu (hoặc NaN với user lịch sử rỗng) | mask theo dtype của chính tensor |
| RGAT dưới autocast: chiếu fp16 + message fp32 trong `index_add` | crash khi vào stage 2 | message passing chạy fp32 (tắt autocast cục bộ) |
| `microsoft/deberta-v3-base` lưu fp16, transformers v5 giữ nguyên dtype | GradScaler từ chối gradient fp16 → crash bước đầu | ép backbone về fp32 (trọng số chủ), AMP chỉ cho phép tính |
| Bộ ghi log của kernel thiếu `isatty()` | crash khi tải model (tqdm) | uỷ quyền thuộc tính cho stream gốc |
| Cấu hình smoke kế thừa `eval_reserve_minutes: 15` | smoke bỏ qua mọi bước train | override trong chế độ smoke |
| Lịch LR cosine tính theo 24K bước dự kiến, T4 chỉ chạy ~3 s/bước → dừng ở ~9K bước khi LR còn ~74% đỉnh | *giả thuyết*: chưa anneal → thiệt | đã thử lịch theo ngân sách thời gian (`lr_schedule: time`) trên Kaggle → **kém hẳn** (xem §4c); giữ lịch theo bước làm mặc định |

Khớp paper, không phải sửa: poly attention c_kᵀ tanh(W h_j) (MINER Eq. 1–2), attention pooling
của news encoder (PLM-NR; SpeedyFeed Eq. 11–13), attention kiểu GATv2 + softmax theo từng quan hệ
(RGAT), nDCG@k khớp script MIND, C_KL của UA-P3 (Steck 2018: KL(p‖q̃), q̃ = (1−α)q + αp,
α = 0.01), user-ID masking kiểu LSTUR. Sai khác có chủ đích: Transformer lịch sử hai chiều
(chấm ứng viên khi đã biết toàn bộ lịch sử, không dự đoán từng click kế tiếp như SASRec).

## 4c. CoG-News full trên Kaggle T4 (06/12/2026)

Hai lần chạy cùng code/dữ liệu/seed, chỉ khác lịch LR; mỗi lần ~10.6 h trên 1× T4, ngân sách
10.8 h (text 75% / graph 25%), Sub-Train 1.80M impressions (2.71M mẫu click, batch 64), Val =
20K impressions đầu của Temporal Val. Cả hai dừng stage text vì hết giờ ở ~9K/42K bước một epoch
(≈21% số click), stage graph chạy ~11.4–11.6K bước.

| Lần chạy | Lịch LR | Warmup | Train CE (bước 5K→cuối) | Val text | Val graph | Chọn |
|---|---|---:|---:|---:|---:|---|
| `cognews-train` (v1) | cosine theo 24K bước, cắt ở ~74% LR đỉnh | 1,200 bước | 3.04 → 2.95 | 0.3830 | **0.3846** (epoch 1) | ✓ graph |
| `cognews-train-v2` | theo ngân sách thời gian, LR → 0 | ~400 bước | 3.25 → 3.17 | 0.2960 | 0.3441 | |

* v2 là một lần fine-tune hỏng: loss train cao hơn v1 ~0.2 nats từ khoảng bước 1K (khi LR đã
  ở đỉnh sớm gấp 3 lần), không có NaN/overflow trong log; stage graph train lại user encoder trên
  bảng tin của v2 cũng chỉ lên 0.344 → chính biểu diễn tin đã kém. Nguyên nhân khả dĩ nhất là
  warmup ngắn (DeBERTa nhạy với điều này); với 1 lần chạy mỗi bên chưa loại trừ được yếu tố seed.
* Chọn theo Val (đúng giao thức): **v1, giai đoạn graph** là mô hình CoG-News chính thức; so với
  bản CPU (Val 0.3699) và Content (Val 0.3614) trên cùng 20K Val.
* `lr_schedule` mặc định trở về `steps` (tái lập đúng v1); `time` giữ lại như ablation có ghi chú.

**Dev 20K** (mô hình chọn = v1 graph; cùng 20K impressions và bootstrap ghép cặp theo user như
các bảng trên; [metrics/compare_dev20k_cognews_gpu.md](metrics/compare_dev20k_cognews_gpu.md)):

| Model (dữ liệu train) | NDCG@10 | Recall@10 | AUC | MRR (MIND) | Cold user | Warm user | Empty hist. | Catalog-cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Content + pop exp05b (6 ngày, ref) | 0.3935 | 0.6373 | 0.6244 | **0.3067** | 0.3879 | 0.3954 | 0.3173 | 0.4958 |
| CA-Gate exp14 (nhánh 6 ngày) | 0.3924 | 0.6496 ✓+ | **0.6349** ✓+ | 0.3010 ✓− | **0.3970** ✓+ | 0.3908 ✓− | **0.3259** | **0.5788** ✓+ |
| CoG-News CPU exp13s3 (Sub-Train) | 0.3906 | 0.6408 | 0.6187 ✓− | 0.3012 ✓− | 0.3897 | 0.3909 ✓− | 0.3215 | 0.3688 ✓− |
| **CoG-News GPU exp13 (Sub-Train, v1)** | **0.3956** | **0.6549** ✓+ | 0.6269 | 0.3021 ✓− | 0.3831 | **0.3998** | 0.2932 | 0.4731 ✓− |

* CoG-News GPU là mô hình đơn có NDCG@10 và Recall@10 overall cao nhất dù chỉ train trên 5 ngày
  Sub-Train (~21% một epoch), nhưng NDCG@10 hơn Content+pop chưa có ý nghĩa (+0.21, p=0.30);
  MRR kiểu MIND thấp hơn có ý nghĩa (−0.46) → tốt ở việc đưa bài được click vào top-10, chưa tốt
  ở vị trí số 1.
* So với bản CPU, PLM fine-tune + RGAT nâng **catalog-cold +10.4 điểm** (0.3688 → 0.4731) và
  warm user +0.89 — đúng điểm yếu mà bản CPU để lại; nhưng bài lạnh vẫn kém Content+pop (−2.3)
  và kém xa CA-Gate (−10.6), user lạnh/không lịch sử cũng chưa hơn.
* Hai thế mạnh bù nhau (CoG-News: user ấm + bài ấm/vừa; CA-Gate: user lạnh + bài lạnh) → bước
  tiếp theo là CA-Gate có nhánh CoG-News (exp14t3).

**CA-Gate + nhánh CoG-News** (exp14t3: các nhánh Content/BPR/SASRec Sub-Train như exp14t + CoG-News
v1; gate train lại trên Temporal Val 50K impressions, 45 phút CPU, RAM đỉnh 3.5 GB; Dev chưa đụng tới;
[metrics/compare_dev20k_cagate_cognews.md](metrics/compare_dev20k_cagate_cognews.md)):

| Slice | CA-Gate exp14t (ref) | + CoG-News exp14t3 | Δ | 95% CI |
|---|---:|---:|---:|:---:|
| overall | 0.3899 | **0.4101** | **+2.03** ✓ | [+1.77, +2.31] |
| cold user | 0.3900 | 0.3996 | +0.96 ✓ | [+0.34, +1.50] |
| warm user | 0.3898 | 0.4137 | +2.39 ✓ | [+2.09, +2.71] |
| empty history | 0.2999 | 0.2955 | −0.45 | [−2.78, +2.04] |
| impression có bài lạnh | 0.3483 | 0.3709 | +2.26 ✓ | [+1.89, +2.58] |
| catalog-cold | 0.5551 | 0.5529 | −0.22 | [−1.12, +0.72] |
| catalog-warm | 0.3611 | 0.3837 | +2.26 ✓ | [+1.97, +2.54] |

Thêm CoG-News vào CA-Gate tăng +2.0 điểm overall mà **không mất** thế mạnh bài lạnh của CA-Gate
(0.553, khác biệt không có ý nghĩa) — gate học được khi nào tin nhánh nào. Đây là mô hình tốt
nhất từ trước tới nay trên Dev 20K dù mọi nhánh chỉ train trên 5 ngày Sub-Train.

So trực tiếp với Content+pop (cùng 20K impressions, bootstrap ghép cặp;
[metrics/compare_dev20k_cagate_cognews_vs_content.md](metrics/compare_dev20k_cagate_cognews_vs_content.md)):
overall **+1.66** ✓ [+1.34, +1.97], cold user +1.17 ✓, warm user +1.83 ✓, impression có bài lạnh
+1.51 ✓, catalog-cold **+5.71** ✓, catalog-warm +1.25 ✓; chỉ nhóm không có lịch sử (547
impressions) thấp hơn −2.19 nhưng không có ý nghĩa. Đây là lần đầu một mô hình của dự án vượt
Content+pop có ý nghĩa ở overall và mọi nhóm, trừ nhóm không có lịch sử (chênh âm; không có ý nghĩa
trên 20K nhưng **có ý nghĩa trên Full Dev**, xem mục Full Dev cuối §4c).

**exp14c** — dựng như exp14 từ exp14t: giữ gate của exp14t3, thay Content/BPR/SASRec bằng bản
train đủ 6 ngày (CoG-News vẫn Sub-Train vì refit cần thêm ~11 h GPU);
[metrics/compare_dev20k_cagate_cognews_full.md](metrics/compare_dev20k_cagate_cognews_full.md).
Bảng tổng hợp Dev 20K (cùng mẫu, Δ so với Content+pop; ✓ = 95% CI ghép cặp theo user không chứa 0):

| Model | NDCG@10 | Recall@10 | AUC | MRR (MIND) | Cold user | Warm user | Empty hist. | Catalog-cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Content + pop exp05b (ref) | 0.3935 | 0.6373 | 0.6244 | 0.3067 | 0.3879 | 0.3954 | 0.3173 | 0.4958 |
| CA-Gate exp14 | 0.3924 | 0.6496 ✓ | 0.6349 ✓ | 0.3010 ✓− | 0.3970 ✓ | 0.3908 ✓− | **0.3259** | **0.5788** ✓ |
| CoG-News GPU exp13 | 0.3956 | 0.6549 ✓ | 0.6269 | 0.3021 ✓− | 0.3831 | 0.3998 | 0.2932 | 0.4731 ✓− |
| **CA-Gate + CoG-News exp14t3** | **0.4101** ✓ | 0.6677 ✓ | 0.6479 ✓ | **0.3155** ✓ | 0.3996 ✓ | **0.4137** ✓ | 0.2955 | 0.5529 ✓ |
| **CA-Gate + CoG-News exp14c** | 0.4086 ✓ | **0.6718** ✓ | **0.6557** ✓ | 0.3121 ✓ | **0.4022** ✓ | 0.4107 ✓ | 0.3147 | 0.5413 ✓ |

Refit 3 nhánh trên 6 ngày (exp14t3 → exp14c) cho kết quả lẫn lộn: AUC, Recall, user lạnh, không
lịch sử tăng; NDCG@10 overall, MRR, user ấm, bài lạnh giảm nhẹ — khác với exp14t → exp14 (tăng
rõ), có lẽ vì gate học trên điểm của các nhánh Sub-Train nay phải trộn nhánh 6 ngày với CoG-News
vẫn 5 ngày (phân phối điểm lệch nhau).

Kiểm định ghép cặp exp14c − exp14t3 ([metrics/compare_dev20k_cagate_cognews_refit.md](metrics/compare_dev20k_cagate_cognews_refit.md)):
NDCG@10 overall −0.15 [−0.35, +0.07] (p=0.16, **không khác**); AUC +0.78 ✓; MRR −0.34 ✓−;
warm user −0.29 ✓−; catalog-cold −1.16 ✓−; cold user +0.26 và không lịch sử +1.92 không có ý nghĩa.

**Chọn exp14t3 làm mô hình chính** (quyết định theo giao thức, không theo số Dev): đây là cấu hình
duy nhất được kiểm chứng trọn vẹn trên Temporal Val (gate học đúng trên điểm của chính các nhánh
nó dùng); exp14c không thể đánh giá trên Val (3 nhánh đã thấy ngày Val) và chỉ refit một phần
nên không thoả quy tắc "refit mọi nhánh" của exp14. Trên chỉ số chính hai bản không khác nhau có
ý nghĩa, nên lựa chọn này không phải nhặt theo Dev. Bản nhất quán hoàn toàn (refit cả CoG-News trên
6 ngày rồi dựng như exp14) cần thêm một lần GPU ~11 h — quota Kaggle tuần này còn ~7.5 h (làm mới 12/12).

### Full Dev — 376,471 impressions (07/12/2026)

exp14t3 so với Content+pop exp05b trên **toàn bộ** Dev, bootstrap ghép cặp theo user (1,000 lần,
95%, seed 42); 1 h 31 phút CPU, RAM đỉnh 3.2 GB;
[metrics/compare_fulldev_cagate_cognews_vs_content.md](metrics/compare_fulldev_cagate_cognews_vs_content.md)
(đủ 5 chỉ số × 7 nhóm trong file `.json` cùng tên).

| Chỉ số | Content+pop exp05b (ref) | CA-Gate + CoG-News exp14t3 | Δ | 95% CI |
|---|---:|---:|---:|:---:|
| NDCG@10 | 0.3920 | **0.4073** | **+1.54** ✓ | [+1.46, +1.61] |
| Recall@10 | 0.6346 | **0.6606** | +2.60 ✓ | [+2.48, +2.71] |
| MRR@10 | 0.3377 | **0.3515** | +1.38 ✓ | [+1.29, +1.48] |
| AUC | 0.6222 | **0.6469** | +2.47 ✓ | [+2.38, +2.56] |
| MRR (MIND) | 0.3057 | **0.3148** | +0.91 ✓ | [+0.83, +0.99] |

| Nhóm (NDCG@10) | Impressions | Content+pop | exp14t3 | Δ | 95% CI | Δ AUC |
|---|---:|---:|---:|---:|:---:|---:|
| overall | 376,471 | 0.3920 | **0.4073** | +1.54 ✓ | [+1.46, +1.61] | +2.47 ✓ |
| cold user | 96,685 | 0.3847 | **0.3937** | +0.90 ✓ | [+0.75, +1.05] | +1.92 ✓ |
| warm user | 279,786 | 0.3945 | **0.4120** | +1.75 ✓ | [+1.67, +1.84] | +2.66 ✓ |
| empty history | 11,270 | **0.3080** | 0.2850 | −2.31 ✓− | [−2.91, −1.76] | −3.37 ✓− |
| impression có bài lạnh | 230,384 | 0.3544 | **0.3692** | +1.48 ✓ | [+1.39, +1.57] | +2.60 ✓ |
| catalog-cold | 46,547 | 0.4966 | **0.5513** | +5.48 ✓ | [+5.23, +5.71] | +2.58 ✓ |
| catalog-warm | 348,829 | 0.3696 | **0.3810** | +1.14 ✓ | [+1.07, +1.21] | +2.49 ✓ |

* Ước lượng từ Dev 20K đứng vững: overall +1.54 nằm trong CI của Dev 20K (+1.66 [+1.34, +1.97]);
  cả 5 chỉ số và 6/7 nhóm hơn Content+pop có ý nghĩa, lớn nhất ở catalog-cold (+5.48).
* Nhóm **không có lịch sử** (11,270 impressions, 3.0% Dev) giờ **thấp hơn có ý nghĩa**: −2.31
  NDCG@10, AUC 0.503 so với 0.537 (gần như ngẫu nhiên). Ở Dev 20K nhóm này chỉ có 547 impressions
  nên chưa thấy.
* Chưa chạy trên Full Dev: coverage@10 / Gini@10 (beyond-accuracy của `src.evaluate`).

**Vì sao nhóm không lịch sử kém** (chẩn đoán để giải thích con số trên, không chọn gì trên Dev).
Với user không có lịch sử, tín hiệu duy nhất là độ phổ biến của bài. Mọi tín hiệu đó trong
exp14t3 đều tính từ click Sub-Train (đến 13/11):

| Tập (impressions không lịch sử) | Ứng viên có 0 click Sub-Train | Bài được click có 0 click Sub-Train | Nhánh popularity (AUC) | exp14t3 (AUC) | Content+pop exp05b (AUC) |
|---|---:|---:|---:|---:|---:|
| Temporal Val 14/11, phần gate chưa học (10,022; AUC đo trên 3,000 đầu) | 37.9% | 35.9% | 0.541 | **0.5975** | (đã thấy ngày 14/11) |
| Dev 15/11 (11,270) | 82.6% | 87.1% | 0.497 | 0.503 | **0.537** |

* Trên Dev, mọi nhánh Sub-Train của exp14t3 đều gần như ngẫu nhiên với nhóm này (AUC
  0.49–0.51, kể cả nhánh popularity và PP-Rec của CoG-News), ở cả ba nhóm user: đã có click
  Sub-Train (7,857 impressions), user lạ `user_idx = -1` (2,200), có id nhưng 0 click Sub-Train
  (1,213). Content+pop exp05b train đến 14/11 nên còn thấy click của bài ngày 14/11 → AUC
  0.531–0.538 ở cả ba nhóm.
* Trên Val, popularity Sub-Train còn tín hiệu và 80% user nhóm này đã có click Sub-Train, nên
  exp14t3 là tốt nhất cho nhóm này (NDCG@10 0.328, sát nhất là nhánh CF 0.327). Gate học
  "không lịch sử → tin popularity" (trọng số 0.38 trên Val, 0.53–0.73 trên Dev). Quy tắc đó
  đúng khi cách Sub-Train 1 ngày, sai khi cách 2 ngày.
* Không phải do user encoder CoG-News: tắt vector user chung (residual) làm exp14t3 trên Val
  **giảm** −0.43 NDCG@10 ✓ [−0.73, −0.10]. Giả thuyết ban đầu này bị bác bỏ. Cổng PP-Rec
  η ≈ 0.54, gần như hằng số với mọi user.
* Lỗ hổng giao thức phụ: Val không bao giờ có `user_idx = -1` (mapping user lấy từ cả 6 ngày
  train), trong khi 19.5% nhóm này trên Dev là user lạ. Khi train gate nên đánh dấu user chưa có
  dữ liệu Sub-Train là user lạ.

**Ảnh hưởng lên Test.** Nhóm không lịch sử chỉ chiếm 1.23% Test (29,108 / 2,370,727) → nếu chênh như
Dev, chỉ mất ~0.03 điểm NDCG@10 overall. Bài học chung thì lớn hơn: Test (16–22/11) cách Sub-Train
3–9 ngày và 86% bài là bài lạnh, nên với phần lớn ứng viên, popularity theo click train không còn
tín hiệu với mọi mô hình. Hướng sửa: một tín hiệu popularity "tươi", không cần nhãn, tính nhân quả
từ log impression (giống `item_first_seen`), thêm làm nhánh hoặc feature của gate và chọn trên Val.

### Full Test — 2,370,727 impressions (08/12/2026)

File nộp của exp14t3: `reports/submissions/mind_large/test/exp14t3_mind_cagate_cognews/prediction.zip`
(107.6 MB; `prediction.txt` bên trong 291.3 MB, sha256 `f74b1629…cec45ef4c`), kèm
`submission_manifest.json`. Git bỏ qua thư mục này.

* Bước kiểm tra cuối của runner đọc lại toàn bộ file: đủ 2,370,727 impressions và 93,115,001 ứng
  viên, đúng thứ tự impression và số ứng viên so với `behaviors.tsv` gốc, zip hợp lệ →
  `submission_ready: true`; không có ứng viên lạ (`unknown_candidates: 0`).
* Chưa có điểm: nhãn Test không công khai, muốn có điểm phải nộp lên leaderboard MIND. Số gần nhất
  để tham khảo là Full Dev ở trên, nhưng Test còn cách Sub-Train xa hơn Dev (đoạn "Ảnh hưởng lên
  Test").
* Tổng ~7.6 h CPU lúc máy thức (82–98 impressions/s), RAM đỉnh 3.0 GB, khớp ước tính 6–10 h.
* Bị ngắt một lần và chạy tiếp được:
  - Lượt đầu bắt đầu 15:30 07/12. Máy suspend 17:51 → 20:15 (tiến trình chỉ dừng tạm), rồi bị tắt
    nguồn lúc 20:18. Lúc đó trên đĩa có 849,290 dòng nguyên vẹn; tắt không sạch để lại 670 byte NUL ở
    cuối `prediction.txt.part`, và runner khi ấy chưa có cách chạy tiếp.
  - Đã thêm `--resume`. Runner giữ các dòng hợp lệ của `prediction.txt.part` (dừng ở dòng cụt hoặc
    có NUL), cắt phần đuôi hỏng, so từng dòng giữ lại với input (impression id, số ứng viên) rồi
    chạy tiếp. File được fsync mỗi 50,000 impressions, nên mất điện chỉ mất tối đa 50K dòng. Có unit
    test cho đuôi NUL, file đã đủ dòng, file không khớp input, và trường hợp không dùng `--resume`.
  - Lượt tiếp chạy 20:32 07/12 → 09:49 08/12: giữ 849,290 dòng, tính 1,521,437 dòng còn lại. Máy
    lại suspend 23:56 → 08:04 nhưng tiến trình chạy tiếp bình thường sau đó.
* Mối nối giữa hai lượt: 849,290 dòng đầu của file nộp trùng từng byte với file của lượt đầu. Chạy
  lại impressions 849,001–849,600 (290 dòng của lượt đầu, 310 dòng của lượt tiếp) bằng một tiến
  trình mới cũng cho kết quả trùng từng byte → mô hình tất định, file ghép từ hai lượt giống hệt chạy
  một mạch.

## 4d. Popularity "tươi" từ lượt hiển thị (12/12/2026)

Mục tiêu: thay popularity theo click Sub-Train (cũ dần, xem §4c Full Dev) bằng một tín hiệu không
dùng nhãn, tính nhân quả từ log impression, nên tươi như nhau trên Val, Dev và Test.

**Tín hiệu.** `src/features/exposure.py` đếm số lần mỗi bài được hiển thị làm ứng viên trong các
impression **trước** khung 10 phút chứa impression đang xét, giảm dần theo chu kỳ bán rã h:
E_h(i, t) = Σ 2^(−(t − cuối khung)/h). Chỉ đọc log impression (train, Dev, Test), không đọc nhãn, và
một impression không bao giờ đếm chính nó. Dựng một lần cho mọi split: 2 phút 43 giây CPU, RAM 2 GB,
3.72 triệu cặp (bài, khung 10 phút); 6 unit test so với cách tính vét cạn.

**Từng tín hiệu riêng lẻ trên toàn bộ Temporal Val** (431,517 impressions; AUC kiểu MIND; NDCG@10
phá hoà ngẫu nhiên; mọi lựa chọn ở đây làm trên Val):

| Tín hiệu (không dùng nhãn, trừ dòng cuối) | AUC | AUC không lịch sử | NDCG@10 | NDCG@10 không lịch sử |
|---|---:|---:|---:|---:|
| log1p(click Sub-Train) — nhánh popularity của exp14t3 | 0.5332 | 0.5392 | 0.2847 | 0.2895 |
| + lượt hiển thị, h = 6 h | 0.4556 | 0.4576 | 0.2395 | 0.2426 |
| **− lượt hiển thị, h = 6 h** (chọn) | **0.5444** | **0.5424** | **0.2948** | **0.2932** |
| − lượt hiển thị, h = 1 / 3 / 24 h / không giảm | 0.5411 / 0.5438 / 0.5431 / 0.5417 | 0.5395 / 0.5423 / 0.5401 / 0.5384 | 0.2930 / 0.2936 / 0.2941 / 0.2929 | 0.2928 / 0.2929 / 0.2922 / 0.2911 |
| Độ mới (−tuổi bài theo `item_first_seen`) | 0.5401 | 0.5324 | 0.2780 | 0.2753 |
| − lượt hiển thị h = 6 h + độ mới (cộng z-score) | 0.5465 | 0.5410 | 0.2931 | 0.2917 |
| Tham chiếu **dùng nhãn**: CTR tươi, h = 6 h | 0.6525 | 0.6464 | 0.3628 | 0.3552 |

* Ngược với kỳ vọng "hiển thị nhiều = phổ biến": bài càng được hiển thị nhiều càng **ít** được click
  trong một impression (AUC 0.456 < 0.5). Cách hiểu khả dĩ: MSN hiển thị tin lớn cho mọi người, còn
  tin ngách chỉ cho người được nhắm tới, nên bài ít lượt hiển thị có tỉ lệ click cao hơn. Gate chỉ
  trộn các nhánh với trọng số dương (softplus · z), nên nhánh mới chấm **−log1p(E_6h)**
  (`ExposurePrior` trong `src/models/hybrid/ca_gate.py`).
* Tín hiệu mới hơn popularity theo click Sub-Train ngay trên Val (+1.1 điểm AUC, +1.0 NDCG@10), nơi
  click Sub-Train mới cũ 1 ngày; theo cách dựng, nó không cũ đi trên Dev/Test. Ghép thêm độ mới
  không giúp NDCG@10, và CoG-News đã có độ mới (PP-Rec), nên chỉ thêm một nhánh.
* CTR tươi (cần nhãn của chính giai đoạn đó) mạnh hơn hẳn, ngang mô hình đầy đủ, nhưng Test không có
  nhãn nên đây chỉ là trần tham khảo. Cột lịch sử cũng không thay được nhãn: lịch sử của mỗi user cố
  định trong cả split (0 lần thay đổi trên 3.3 triệu impression lặp lại của cùng user).

## 4e. Nâng cấp Serving Bundle v1.0, Phân tích Chuyên sâu & Hồ sơ IT 4613 (12–13/12/2026)

* **Tối ưu suy luận CPU CoG-News (>12× nhanh hơn, sai số < 2e-6):** Nhân tử hóa tích vô hướng
  `cand_hist`/`query_hist` trong `_poly_score` (tránh cấp phát tensor 4D `[B,N,K,D]`) + cắt
  padding lịch sử động theo độ dài thực tế; trả đồng thời `score` và `branch_weights` trong 1 lượt
  `explain` trên `RecommendationPipeline`. Độ trễ `cog_news` 100 ứng viên (1 thread) giảm từ
  149.2 ms → **12.25 ms** (`encode_history` 41.1 ms → **6.09 ms**); có test hồi quy
  `test_factored_poly_score_matches_materialized_interests`.
* **Serving Bundle `v1.0.0-cagate-cognews` (`artifacts/serving/current/`):** Đóng gói trực tiếp
  `exp14t3_mind_cagate_cognews_ca_gate.pkl` kèm 3 chỉ mục FAISS (`sequential` CoG-News 130,379 × 256d,
  `content` SVD 130,379 × 64d, `collaborative` BPR 19,089 × 65d) và `rerank_metadata.npz` (UA-P3);
  có integration test `test_cagate_cognews_bundle_serves_explains_and_diversifies`.
* **Đánh giá truy hồi 130K (`reports/metrics/retrieval_dev.json`, 2,000 Dev impressions):**
  `Recall@500 = 2.73%`, `Recall@800 = 4.50%`, `HitRate@800 = 6.80%`; `sequential` (CoG-News) dẫn
  đầu số lượt trúng dương (**56** lượt > collaborative 53 > content 40 > popular 29); `popularity_fill_rate = 5.8%`.
* **Xác minh 4 kịch bản Demo live (`scripts/verify_demo.py` → `reports/benchmarks/demo_verification.json` — 4/4 PASSED):**
  Warm User (`46.7 ms`, đủ `branch_weights` & provenance), Session Cold User (`71.9–105.5 ms`, thích
  nghi ngay khi đổi lịch sử), bật `UA-P3` (`65.5 ms`, số chuyên mục Top-10 tăng **4 → 7**), Pure
  Cold User (`2.3 ms`, `COLD_USER` fallback, HTTP 200).
* **HTTP Load Benchmark (`reports/benchmarks/serving.json`):** 0% lỗi HTTP trên 1,914 requests
  (C=1: p50 129.3 ms, fallback 3.4%; C=5: 14.0 RPS; C=20: 26.7 RPS với Circuit Breaker & Admission Control).
* **Phân tích chuyên sâu `exp14t3` (Dev 20K cùng mẫu, `scripts/run_exp14t3_analyses.py`):**
  - *Trọng số CA-Gate (`reports/tables/cagate_weights_by_slice.csv`, `reports/figures/cagate_weights_by_slice.png`):*
    `overall`: CoG-News 38.9%, SASRec 21.2%, Pop 20.4%, Content 15.1%, BPR 4.3%; trên `catalog_cold_item`
    BPR = **0.0%**, SASRec = **0.0%** (Hard Masking), CoG-News vọt lên **56.3%**; trên `empty_history`
    SASRec = **0.0%**, Popularity tăng lên **49.4%**.
  - *Error Analysis (`reports/tables/error_analysis_exp14t3.{csv,json,md}`):* tỷ lệ lỗi 25.36%;
    nguyên nhân có lift cao nhất: `many_candidates` (3.04×), `topic_shift` (2.27×), `empty_history`
    (1.79×), `no_entity_click` (1.26×); `cold_click` có lift **0.45×** (ít lỗi hơn >2× so với bài ấm),
    kèm 6 Case Studies tiêu đề thực tế từ MIND Dev.
  - *UA-P3 trên nền CA-Gate (`reports/reranking/uap3_cagate_dev.{json,md,png}`):* `ua_p3_0.80_0.15_0.05_cal0.05`
    nâng `Diversity@10` 0.7670 → **0.8679**, giảm `C_KL@10` 1.4667 → **1.1758** (tốt hơn P3 tĩnh 1.3037)
    và giữ `NDCG@10 = 0.3979` (> Content+pop gốc 0.3935).
* **Full Dev 376K cho `ID-SASRec` (`reports/metrics/exp05_mind_sasrec_dev.json`):** `NDCG@10 = 0.3106`
  (CI `[0.3096, 0.3117]`), `Recall@10 = 0.5555`, `MRR@10 = 0.2511`, `AUC = 0.5372`, `MRR = 0.2364`,
  `catalog_cold_item = 0.2617` (sụp đổ dưới mức Random `0.2872` trên bài mới, trong khi `head_item = 0.4203`),
  `Coverage@10 = 0.0284`, `Gini@10 = 0.9989`.
* **Hồ sơ nộp đồ án IT 4613:** Tổng hợp bảng/biểu đồ tiếng Việt (`reports/tables/final_report/`,
  `reports/figures/final_report/`), Báo cáo **LaTeX** chuẩn ĐHBK Hà Nội (`reports/latex/main.tex`,
  `reports/latex/references.bib`, tương thích Overleaf XeLaTeX & Tectonic qua `scripts/build_latex_report.py`,
  biên dịch thành `reports/IT4613_BaoCao_RecSys_HUST.pdf` — 25 trang A4),
  Slide bảo vệ 18 trang (`reports/IT4613_Presentation_RecSys_HUST.pptx`) và gói mã nguồn sạch
  (`dist/recsys-hust-source.zip`).

## 5. Cần tài nguyên (điểm dừng)

| Việc | Vì sao cần | Lệnh / file |
|---|---|---|
| Train CoG-News full-power (DeBERTa-v3) | **Đã xong** trên Kaggle T4 (§4c): mô hình chọn = `ainemermaid/cognews-train` (v1, graph); v2 (`cognews-train-v2`) là ablation lịch LR | `python scripts/kaggle/push_cognews.py --download --kernel cognews-train`, `configs/experiment/exp13_mind_cog_news.yaml` |
| CA-Gate + nhánh CoG-News (temporal) | **Đã xong** (§4c, exp14t3) | `configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml` |
| ID-SASRec trên toàn bộ click | ~1.6 h/epoch CPU | `configs/experiment/exp05c_mind_sasrec_full.yaml`, `temporal/exp05t_mind_sasrec_subtrain.yaml` |
| CA-Gate có nhánh CoG-News, nhánh 6 ngày (exp14c) | CPU; CoG-News 6 ngày cần thêm một lần GPU ~11 h | `configs/experiment/exp14c_mind_cagate_cognews.yaml` (cách dựng ở đầu file) |
| Full Dev 376K cho mô hình chính (CA-Gate + CoG-News exp14t3) | **Đã xong** (§4c, 1 h 31 phút CPU): so ghép cặp với Content+pop, 5 chỉ số × 7 nhóm. Coverage/Gini (`src.evaluate`, ~1.5 h nữa) chưa chạy | `python -m src.evaluation.compare_models --model content_pop_exp05b=artifacts/checkpoints/exp05b_mind_content_pop_content_based.pkl --model cagate_cognews_exp14t3=artifacts/checkpoints/exp14t3_mind_cagate_cognews_ca_gate.pkl --reference content_pop_exp05b --output reports/metrics/compare_fulldev_cagate_cognews_vs_content.json` |
| Full Test 2.37M (`prediction.zip`) | **Đã xong** (§4c, mục Full Test): `submission_ready: true`, ~7.6 h CPU (ước tính trước đó 6–10 h); bị tắt máy giữa chừng một lần, chạy tiếp bằng `--resume` | `python -m src.submission --config configs/experiment/temporal/exp14t3_mind_cagate_cognews.yaml --split test --require-raw` (thêm `--resume` nếu bị ngắt); recency PP-Rec dùng `item_first_seen` quét cả log Test (nhân quả, không nhãn) |

Phần lớn số trong file này là trên 20K impressions Dev đầu tiên (cùng mẫu cho mọi model, CI
bootstrap ghép cặp theo user), đủ để chọn hướng. Bảng chính của báo cáo cuối (exp14t3 so với
Content+pop) đã có trên Full Dev 376,471 impressions (§4c, mục Full Dev). Các model khác vẫn
chỉ có số Dev 20K. File nộp Test của exp14t3 đã xuất đủ (§4c, mục Full Test); chưa có điểm Test vì
nhãn Test không công khai.
