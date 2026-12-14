# NCB-V2 — Neural Content-Based News Recommendation

NCB-V2 là pipeline content-only độc lập. Source, audit đầy đủ, temporal split,
metadata store và kiểm thử CPU đã có. **Chưa có kết quả NDCG trên MIND của
NCB-V2.** Mục tiêu 0.45–0.48 chỉ là mục tiêu nghiên cứu.

Baseline exp05 giữ nguyên TF-IDF title/category/subcategory 0.70/0.15/0.15,
mean pooling và cosine. Baseline mất thứ tự history qua `np.unique`, chưa có
semantic projection, multi-interest hay học ranking theo impression.

## Kiến trúc đã triển khai

```text
frozen title/abstract embeddings + category/subcategory + linked entities
    -> task projection / entity pooling -> masked adaptive fusion
    -> ordered history + relative recency + optional bidirectional Transformer
    -> K content interests -> candidate-aware interest/history attention
    -> neural + semantic/metadata matches + optional sparse lexical matches
    -> dot / cosine / MLP -> candidate-aligned scores
```

Không có trainable User ID, News ID hoặc Wikidata ID embedding; không dùng
CF, BPR, SASRec, Hybrid hoặc P3 score. Entity table là frozen TransE lookup.
User ID chỉ dùng cho grouping/evaluation. Original `item_idx` vẫn bắt đầu từ 0;
unknown=-1 và padding được phân biệt bằng mask.

| Input | Biểu diễn và mask |
|---|---|
| Title, Abstract | Frozen encoder riêng hoặc joint; thiếu text có mask, không sinh abstract |
| Category, Subcategory | Train-scope vocab, PAD=0/UNK=1, embedding 32/64 rồi project |
| Title/Abstract entities | Frozen vector 100D, type 16D, source 8D, confidence/offset/count và missing masks |
| Entity label | Có parse và lưu label; semantic label embedding chưa triển khai |
| History | Giữ thứ tự raw, duplicate giữ lần gần nhất; giới hạn last-K |
| Time | Optional hour/day cyclic context; mặc định tắt, không dùng publication time |
| Candidate position, URL, IDs | Không đưa vào feature dự đoán |

Semantic label 64D của entity và relation GNN chưa được dùng. Không có KG triples
trong dữ liệu đã kiểm tra; relation vectors không đủ để tạo ground-truth edges.

Fusion hỗ trợ weighted sum, concatenation, sigmoid gate và attention, chỉ dùng
feature groups hợp lệ. Entity pooling hỗ trợ mean, confidence và additive attention.
All-masked history/entity có kết quả hữu hạn. Empty history dùng learned content
prior, candidate metadata prior qua ranking head, hoặc zero score theo config.
`metadata_prior` với dot/cosine có zero fallback; MLP mới học được prior theo metadata.

History pooling hỗ trợ mean, recency-weighted, additive, self-attention và
multi-interest. Relative position tính theo valid history, không theo padded width.
K=1/2/4/8/16 được cấu hình tự do. Diversity penalty bỏ qua history ngắn hơn K.
Candidate matching có mean/max/softmax/learnable attention và optional attention
trực tiếp vào history. Chunking không tạo tensor `[B,C,L,D]`.

Shapes: frozen `[B,L,E]`/`[B,C,E]` → news `[B,L,D]`/`[B,C,D]` → interests
`[B,K,D]` → scores `[B,C]`. E=1024 cho Qwen 0.6B, D=256 mặc định.
Cấu hình base với vocab thực tế có **2.355.554 trainable parameters**; encoder PLM
không được nạp trong trainer. Smoke D=32 có **71.666** parameters. Số frozen PLM
parameters được ghi khi extraction thực sự chạy, không gộp vào ranker size.

## Audit và chống leakage

Catalog union thực tế: **130.379** News IDs; train/dev/test news lần lượt
101.527 / 72.023 / 120.961. Metadata raw và processed khớp ở các trường text và
category. Không có News ID thiếu metadata, content conflict hay lỗi schema/JSON.
Tất cả thống kê chi tiết ở `reports/neural_content/data_audit/`.

Train gốc có 2.232.748 impressions, 09–14/11/2019. Split mới:

- Internal train: 09–13/11, **1.801.231** impressions.
- Internal validation: 14/11, **431.517** impressions.
- Official Dev: 15/11, **376.471**, chỉ đánh giá cuối sau khi khóa config.
- Official Test: **2.370.727**, không có labels, không dùng để tính ranking metrics.

Split manifests/checksums ở `data/splits/neural_content/`; original mappings không
đổi. TF-IDF/BM25/vocab/normalization chỉ fit từ 97.165 bài được tham chiếu trong
internal train. Cache frozen được phép dùng text Dev/Test; không dùng nhãn của chúng.
History là lịch sử được cung cấp, không tự append click sau từng impression và
không suy diễn timestamp click. Tài liệu chính thức xác nhận history theo thời gian:
[MIND introduction](https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md).

## Training và evaluation

`ImpressionDataset` đọc Parquet theo batch; `DynamicBatchSampler` giới hạn padded
work. Collator bảo toàn ID/label, có history/candidate/positive masks. Training
giữ tất cả positive và sample 4/10/20/all negatives trong cùng impression, seed+epoch
quyết định sampling. Validation luôn dùng toàn bộ candidates.

Multi-positive listwise CE là loss mặc định. Optional LambdaRank dùng predicted
ranks (detach), IDCG và delta NDCG@10; optional diversity loss điều chỉnh theo
history đủ dài. All-negative rows cho zero contribution listwise, không NaN.

Trainer dùng AdamW, cosine scheduler, gradient accumulation/clipping và FP16 AMP
trên CUDA T4; CPU dùng FP32. Checkpoint atomic lưu model/optimizer/scheduler/scaler,
RNG, epoch, global step, early stopping, seed/epoch sampler, config và hashes.
**Resume chính xác tại optimizer boundary** với cursor, shuffle buffer, sampling RNG,
pending row và global RNG. Mid-epoch equality đã kiểm thử CPU; GPU chưa xác minh.
Metadata/split preparation bị
ngắt trước manifest hoàn chỉnh cần output mới; không tự xóa dữ liệu.

`NeuralContentRecommender` đăng ký dưới `neural_content` và `ncb_v2`; nhận đúng
`history_item_idxs` của evaluator/submission hiện tại. Export inference pickle nhỏ
chỉ chứa weights/config/reference tới features; full training checkpoint là `.pt`.
Tái sử dụng `src.evaluate.evaluate_impressions` cho các cold/warm/popularity slices,
coverage, Gini và bootstrap. Không thay đổi project metrics.

Project MRR@K dùng positive đầu tiên; official MIND MRR lấy mean reciprocal ranks
của mọi positive. Báo cáo tách hai namespace. AUC chỉ dùng impression có cả hai
classes. Project bỏ no-positive rows theo giao thức cũ; báo cáo mới thống kê chúng
và official extension cho zero. Tie-breaking stable, không dùng candidate position
làm feature. History slices dùng độ dài raw, không phải chiều dài sau truncate.

Evaluation export giữ candidate IDs/labels/scores và neural matching features.
`compare` kiểm tra cùng impressions, user, candidate và labels trước khi bootstrap
paired theo user (1.000 lần, CI 95%). Mean/std của training seeds 0/1/2 cần báo cáo
riêng; không suy ra từ bootstrap CI.

## Thí nghiệm và trạng thái

`reports/neural_content/experiment_registry.csv` chứa config và dependency cho
C00–C07, S01–S08 (mỗi encoder thêm raw variant), N01–N08, U01–U09, R01–R07,
16 ablations và F01–F05. Chưa có full experiment nào completed.

Core: S04/S06 → N01–N08 → U01–U09 → R01/R02/R04. Đánh giá từng bước trên
internal validation, không chạy Cartesian sweep. Các config N/U/R là điểm khởi
đầu độc lập; không tự kế thừa một kết quả được cho là tốt nhất chưa có thực nghiệm.
Ablation retrain riêng; group bị bỏ cũng bị chặn ở direct matching và lexical features.
Full ablation bật lexical/time/diversity để so sánh các lần bỏ chúng.

Classical C01–C06 có recency/TF-IDF ngram/BM25/mean-max/entity matching. C00 refit
đúng phương pháp exp05 trên internal-train scope, không truncate history, có prediction
export. C07 có LightGBM group per impression, được smoke trên CPU nhỏ. Base mặc định
pilot_1: 50.000 train/5.000 validation. Feature rows dùng memmap; LightGBM vẫn cần RAM.

R05 dùng executor C07; R07 stacking chưa có executor hoàn chỉnh. Có grouped ranker,
score fusion và export; ranker chỉ chấp nhận neural provenance temporal holdout/OOF.
F02–F05 **deferred**: chưa có raw-token trainer/LoRA/contrastive executor; F01 đã
có qua frozen projection S06. Qwen 4B là extension chưa benchmark T4.

## Source và kiểm tra

- `src/analysis/mind_neural_content_audit.py`: streaming audit, exact histogram quantiles.
- `src/features/{neural_content_splits,semantic_embeddings,entity_features,lexical_matching}.py`.
- `src/models/neural_content/`: feature store, dataset/collator, encoders/fusion,
  matcher/ranker/losses, trainer/checkpoint, adapter, CLI, evaluation/comparison.
- `scripts/neural_content/`: config generation, explicit stage runner, persistence
  verification, source packaging và Colab setup.

Semantic cache: FP16 mmap, per-field identity (revision/mapping/text/preprocessing/
dimension/max length), completion bitmap sau khi flush vectors, checksums khi hoàn
thành, controlled OOM batch reduction. Không tự fallback CPU khi CUDA không có.
MiniLM/BERT dùng masked mean, BGE dùng CLS, Qwen dùng last valid token; BERT mean
chỉ là baseline, không được coi là sentence encoder đã tối ưu semantic similarity.
Model cards/revisions ghi tại `reports/neural_content/model_revisions.json` và
`reports/neural_content/implementation_report.md`.

```bash
python -m pytest tests/unit/neural_content tests/integration/test_neural_content_pipeline.py -q
python -m src.models.neural_content.cli smoke --device cpu --output artifacts/neural_content/my_cpu_smoke
```

Hướng dẫn Colab: [README_NCB_V2_COLAB.md](README_NCB_V2_COLAB.md).
Chi tiết trạng thái: [implementation_report.md](reports/neural_content/implementation_report.md)
và [verification.json](reports/neural_content/verification.json).

Bản pre-GPU mới: [pre_gpu_audit.md](reports/neural_content/pre_gpu_audit.md),
[pre_gpu_verification.json](reports/neural_content/pre_gpu_verification.json). Có fixed budgets,
mid-epoch recovery, active gathering và readiness commands; chưa có GPU/MIND experiment mới.
