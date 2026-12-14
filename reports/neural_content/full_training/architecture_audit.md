# Audit kiến trúc NCB-V2

NCB-Full dùng Title và Abstract Qwen3-Embedding-0.6B riêng biệt (1024 chiều, frozen cache đã hoàn chỉnh), projection Linear → LayerNorm → dropout về 256 chiều. Category 32 chiều và subcategory 64 chiều được project về 256; entity dùng MIND train vectors frozen, type/source/metadata và masked attention. Sáu nhóm được masked adaptive attention fusion. Metadata groups được LayerNorm/dropout trong cấu hình Full. Unknown category/subcategory (index 1) không tham gia fusion.

User encoder: history tối đa 50, learnable recency positions, Transformer 2 layers/4 heads/FFN512, 4 interest queries thật. Candidate-aware interest matching và candidate-to-history attention đều bật. Không embedding trainable theo user/news/Wikidata ID. Empty history dùng content prior; padding không được dự đoán như candidate thật.

Lexical features có schema 25 chiều riêng với neural groups; H01 vẫn dùng đủ Title/Abstract/category/subcategory/entity lexical dù news encoder chỉ có hai semantic branches. TF-IDF/BM25 statistics và normalization được fit riêng trên train scope. Cache candidate positions chỉ dùng tra hàng sau negative sampling, không đưa vào score như feature. Train click counts chỉ phục vụ metrics/slices, không vào model.

MLP nhận [user, candidate, product, abs difference, interest/history statistics, semantic similarities, metadata matches, lexical features]. Loss Full = listwise 1 + LambdaRank 1 + diversity 0.01; H01 không có diversity; S04/S06 listwise. LambdaRank được vector hóa theo batch; unit tests so sánh loss và gradient với implementation tham chiếu. Inactive modules và common logit bias được freeze bằng opt-in, giữ compatibility construction cho Stage 2/2.1.

Kiểm chứng numeric: gradient_audit.json/csv, gpu_resume_verification.json, gpu_batch_benchmark.json/csv, trainable_parameter_counts.json và JUnit thực tế. Không coi cấu hình bật flag là đủ bằng chứng; completion verification kiểm các artifact này. Không tải lại Qwen hoặc thay embeddings. Cache lexical chia khối có checksum và checkpoint commit; LightGBM dùng native Sequence thay vì ma trận dense toàn bộ RAM.

Checkpoint ứng viên: best trên fixed monitoring 10.000 và epoch cuối, loại trùng; đánh giá full 431.517 trước model lock. Monitoring và full validation được ghi scope tách biệt. Seed coverage và quyết định chọn model ghi trong multi_seed_plan.json và locked_configuration.json.
