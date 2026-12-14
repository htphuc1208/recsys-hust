# NCB-V2 Stage 2.1 — Multi-Seed Stability Verification



## Kết quả thực tế



1. Hoàn tất đúng bốn lượt train mới theo thứ tự S04 seed 1, S04 seed 2, S06 seed 1, S06 seed 2. Seed 0 được tái sử dụng nguyên vẹn; không warm-start giữa seeds. CUDA/FP16, Pilot 1 50.000 train/5.000 validation, sampling seed 42.



| Model | Seed 0 | Seed 1 | Seed 2 | Mean | Sample std | Δ vs C00 | Δ vs C07 |

|---|---:|---:|---:|---:|---:|---:|---:|

| S04 | 0.374353971 | 0.372064805 | 0.371622197 | 0.372680324 | 0.001466218 | +0.012845458 | +0.002802672 |

| S06 | 0.376221598 | 0.372075717 | 0.375644350 | 0.374647222 | 0.002245614 | +0.014812356 | +0.004769570 |



2–3. Bảng trên báo cáo từng seed và mean ± sample std (ddof=1), tính từ dữ liệu chưa làm tròn. Các metric khác nằm trong multi_seed_metrics.csv/multi_seed_summary.csv. Project MRR@10 là first-hit truncated; Official MIND MRR tính riêng.



4. S04 so C00: Δ=+0.012845 (+3.57%), user CI [+0.004494, +0.021863], seed std(Δ)=0.001466, thắng/hòa/thua seeds=3/0/0. Cả ba điểm số đều cao hơn đối chứng.

5. S04 so C07: Δ=+0.002803 (+0.76%), user CI [-0.005373, +0.011767], seed std(Δ)=0.001466, thắng/hòa/thua seeds=3/0/0. Cả ba điểm số đều cao hơn đối chứng.

4. S06 so C00: Δ=+0.014812 (+4.12%), user CI [+0.006651, +0.023133], seed std(Δ)=0.002246, thắng/hòa/thua seeds=3/0/0. Cả ba điểm số đều cao hơn đối chứng.

5. S06 so C07: Δ=+0.004770 (+1.29%), user CI [-0.003777, +0.012548], seed std(Δ)=0.002246, thắng/hòa/thua seeds=3/0/0. Cả ba điểm số đều cao hơn đối chứng.



6. S06 so S04 matched seeds: Δ=+0.001967 (+0.53%), user CI [-0.001300, +0.005079], seed std(Δ)=0.002007, thắng/hòa/thua seeds=3/0/0. User CI không hoàn toàn dương: chưa chứng minh S06 tốt hơn S04 theo protocol này.

7. Abstract/fusion tăng overall NDCG@10 ở cả ba matched seeds, nhưng mức chắc chắn phải đọc cùng CI và giới hạn ba seeds.



## Zero-click items và slices



8. Zero-click item = không có click trong internal-train; không đồng nghĩa item hoàn toàn mới. Các item này vẫn có thể có trong catalog hoặc training candidates.

- S06 seed 0 vs C00: Δ=+0.045093, user CI [+0.032861, +0.058019], n=2227/2222 impressions/users.

- S06 seed 0 vs C07: Δ=+0.036786, user CI [+0.024148, +0.050286], n=2227/2222 impressions/users.

- S06 seed 1 vs C00: Δ=+0.040394, user CI [+0.027465, +0.054333], n=2227/2222 impressions/users.

- S06 seed 1 vs C07: Δ=+0.032087, user CI [+0.019452, +0.045126], n=2227/2222 impressions/users.

- S06 seed 2 vs C00: Δ=+0.045427, user CI [+0.032794, +0.059244], n=2227/2222 impressions/users.

- S06 seed 2 vs C07: Δ=+0.037120, user CI [+0.024945, +0.050764], n=2227/2222 impressions/users.

Cải thiện zero-click so cả C00/C07 đã tái lập ở cả ba seeds.

Catalog-cold slice: N/A, sample count = 0.

Định nghĩa slices giữ theo Stage 2. Candidate-count groups lấy trực tiếp từ stratum() với thresholds [5,20,50,100,200] đã tồn tại trong budget preparation; không tune ngưỡng mới. CSV slice có cả C00/C07, từng neural seed, mean/std và paired CI; slice rỗng ghi N/A.



## Training dynamics



- S04 seed 0: best epoch=1, epochs=3, best-to-last Δ giảm=0.005158, train loss giảm sau best=0.042183, early stopping epoch=3.

- S04 seed 1: best epoch=2, epochs=4, best-to-last Δ giảm=0.003351, train loss giảm sau best=0.020381, early stopping epoch=4.

- S04 seed 2: best epoch=1, epochs=3, best-to-last Δ giảm=0.002679, train loss giảm sau best=0.041625, early stopping epoch=3.

- S06 seed 0: best epoch=2, epochs=4, best-to-last Δ giảm=0.003582, train loss giảm sau best=0.027238, early stopping epoch=4.

- S06 seed 1: best epoch=2, epochs=4, best-to-last Δ giảm=0.004225, train loss giảm sau best=0.026691, early stopping epoch=4.

- S06 seed 2: best epoch=2, epochs=4, best-to-last Δ giảm=0.002649, train loss giảm sau best=0.028104, early stopping epoch=4.

9. Có 6/6 runs có validation cuối thấp hơn best trong khi training loss tiếp tục giảm. Đây là dấu hiệu cần phân biệt overfitting, objective mismatch và metric variability; chưa đủ để khẳng định nguyên nhân. Không sửa mô hình trong Stage 2.1.

S04: best epochs theo seeds 0/1/2 = [1, 2, 1]; seed 0 xếp hạng 1/3 theo NDCG@10; sample std=0.001466. Không suy rộng thứ hạng này sang toàn bộ training distribution.

S06: best epochs theo seeds 0/1/2 = [2, 2, 2]; seed 0 xếp hạng 1/3 theo NDCG@10; sample std=0.002246. Không suy rộng thứ hạng này sang toàn bộ training distribution.



## Quyết định và artifacts



10. Giữ S04 làm neural baseline gọn, S06 làm semantic-fusion candidate; nếu chuyển Pilot 2 nên giữ cả hai để kiểm tra lợi ích Abstract theo overall và zero-click.

11. Có thể đề xuất Pilot 2 với kiến trúc giữ nguyên, vì cả ba seeds của từng model đều vượt C00; đây là xác nhận ổn định bước đầu trên ba seeds, không phải kiểm định mọi training distribution. Chưa chứng minh ổn định vượt C07 cho S04, S06. Không tuyên bố neural là hướng tốt nhất; hybrid lexical-semantic chỉ là lựa chọn trong lộ trình sau, chưa triển khai.

12. ZIP: stage_2_1/handover/ncb_v2_stage_2_1_results.zip trên Drive; bản local ở artifacts/neural_content/handover/. Checkpoints: stage_2_1/checkpoints/{S04,S06}/seed_{1,2}/; seed 0 tiếp tục ở stage_2/checkpoints/{S04,S06}/.



## Verification và giới hạn



Tất cả checks có evidence cụ thể trong verification.json: bảo toàn Stage 2, sáu kết quả, bốn fresh runs, hashes raw impressions/users/candidates/labels/history, feature-store hash, parameter count, best checkpoint, số predictions, finite metrics, Drive checkpoints và JUnit. Không chạy extraction, Qwen GPU encoder, Official Dev/Test, Pilot 2, full train hoặc seed ngoài 0/1/2.

Nếu monitor mất kết nối, điều đó không đủ để kết luận worker thất bại. Monitor file API đọc training state của đúng run để tránh hiển thị snapshot của seed trước trong lúc chuyển run. Không có lỗi training nào được bỏ qua hoặc thay bằng số liệu suy diễn.

Actual optimizer/scheduler/loss/feature lookup và model architecture giữ nguyên. Training time là pipeline time có periodic checkpoint I/O, không phải pure GPU kernel time; so tổng thời gian giữa models còn chịu số epochs early stopping khác nhau. LR trong training history được ghi sau scheduler.step như source Stage 2.

Confidence intervals dùng 1000 user-cluster resamples, seed=0. Hàm bootstrap hiện có làm tròn CI output 6 chữ số; contribution và seed statistics không làm tròn trước khi tính. Không ensemble raw scores; không xem 15000 seed-impression rows là độc lập.

Ngân sách tối đa năm epochs với patience hai; chưa khẳng định hội tụ toàn cục từ việc early stopping kích hoạt. Mọi learning curve giữ nguyên observed epochs, không smoothing/forward-fill.
