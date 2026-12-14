# NCB-V2 — Kết quả Stage 2



Báo cáo từ execution thực tế. Không đánh giá Official Dev; không chạy Pilot 2/full training.



1. Full extraction: hoàn tất. Title/abstract FP16 [130379,1024]; missing abstract giữ mask/zero.

2. Extraction wall time: 1784.5549152110007 giây, bao gồm các boundary sync trong extraction. Không bao gồm restore, tải model vào GPU và kiểm tra/sync cuối.

   title: trước=13159, mới hoàn thành=117220, mới encode có text=117220, 419.830s, 279.21 completed news/s.

   abstract: trước=13159, mới hoàn thành=117220, mới encode có text=110502, 1356.740s, 86.40 completed news/s.

3. Lượt throughput nhanh nhất: S04 B05 1800.42 impressions/s.

   Pilot chọn B03, batch 64, accumulation 1; LR giữ 3e-4. B04/B05 tăng effective batch nên không chọn chỉ theo tốc độ. Các cửa sổ chỉ khoảng 2048 impressions; timing và utilization có biến động, chưa chứng minh ổn định nhiều phút.

4. Benchmark đo đúng 64 impressions/update. Trong mỗi epoch Pilot 1 có 781 batch đầy đủ và batch cuối 16 impressions: 50.000/782 = 63,9386 impressions/update tính cả batch cuối. Không đổi LR theo batch scaling.

5. VRAM và utilization đo riêng trong throughput_benchmark.csv; allocated/reserved không phải toàn bộ driver memory. Bottleneck còn ở đọc dữ liệu/gather và overhead CPU; thêm VRAM không đảm bảo tăng tốc.

   Peak lớn nhất trong các lượt benchmark: allocated=2410.43 MiB, reserved=2936.00 MiB. Cache trên ổ đĩa=509.79 MiB; extraction peak allocated=1753.49365234375 MiB/reserved=2008.0 MiB.

6. C01 so C00: Δ=-0.011638 (-3.23%), 95% CI [-0.016452, -0.007121], 4971 users/5000 impressions; win/tie/loss=975/2786/1239.

6. C06 so C00: Δ=+0.000451 (+0.13%), 95% CI [-0.004554, +0.004989], 4971 users/5000 impressions; win/tie/loss=1103/2665/1232.

6. C07 so C00: Δ=+0.010043 (+2.79%), 95% CI [+0.004448, +0.015617], 4971 users/5000 impressions; win/tie/loss=1440/2254/1306.

7. Qwen raw so TF-IDF C00: Δ=-0.035671 (-9.91%), 95% CI [-0.044578, -0.027058], 4971 users/5000 impressions; win/tie/loss=1447/1675/1878.

   Raw no-truncation: Δ=-0.034467 (-9.58%), 95% CI [-0.043221, -0.026009], 4971 users/5000 impressions; win/tie/loss=1450/1666/1884. Raw mặc định H50, C00 không truncate. C00 còn có category/subcategory và weighting khác; so sánh này không cô lập riêng encoder.

8. S04 so raw: Δ=+0.050190 (+15.48%), 95% CI [+0.041758, +0.059770], 4971 users/5000 impressions; win/tie/loss=2020/1600/1380. S04 giữ kiến trúc cấu hình: projection/LayerNorm/dropout và learned empty-history prior; raw dùng zero-score fallback. Không quy toàn bộ chênh lệch cho projection ở cold users.

9. S06 so S04: Δ=+0.001868 (+0.50%), 95% CI [-0.003139, +0.006981], 4971 users/5000 impressions; win/tie/loss=1281/2435/1284. S06 khởi tạo mới seed 0, dùng lại cùng title cache và thêm abstract/fusion.

10. Tốt nhất trong các model đã hoàn tất: S06, NDCG@10=0.376221598.

11. CI overall hoàn toàn dương: C07 vs C00, S04 vs S04_raw, S04 vs C00, S06 vs C00, S04_raw_no_truncation vs S04_raw. CI chứa 0 không được coi là cải thiện có ý nghĩa thống kê.

12. S04: 3 epochs, best epoch=1; đường cong lưu trong training_curves.csv/figures. Pilot tối đa 5 epochs và patience 2; một seed chưa chứng minh hội tụ hoặc ổn định qua nhiều lần train.

12. S06: 4 epochs, best epoch=2; đường cong lưu trong training_curves.csv/figures. Pilot tối đa 5 epochs và patience 2; một seed chưa chứng minh hội tụ hoặc ổn định qua nhiều lần train.

13. S04/S06 đã thắng C00 với CI dương, nhưng S06 chưa chứng minh tốt hơn S04 hoặc C07. Nên giữ S04 làm đối chứng neural gọn và kiểm tra độ ổn định bằng thêm training seeds trên Pilot 1 trước khi quyết định Pilot 2; chưa có bằng chứng cần mở thêm kiến trúc. Train loss còn giảm trong khi validation qua đỉnh và early stopping đã kích hoạt sau hai epoch không cải thiện. Không kết luận hội tụ toàn cục từ một seed. Không tự chạy bước tiếp theo.

14. Toàn bộ stage đã hoàn tất, failed=[]; không còn blocker execution. Lệnh monitor cũ dùng `colab exec` từng lượt có thể báo `RuntimeError: Connection was lost` ở WebSocket khởi tạo kernel, độc lập với worker nền. Đã bổ sung monitor đọc file API, tự thử lại và dừng ở trạng thái kết thúc; ba kiểm thử regression và chạy thử với job thật đều đạt. Trạng thái `background_state_at_packaging` trong verification là ảnh chụp lịch sử; `final_background_status` và background_status.json xác nhận completed.

15. Drive đã lưu: stage_2/semantic/qwen3_0_6b_full; checkpoints/S04 và S06 (best/last, epoch và tối đa ba step checkpoints); models/*; classical_artifacts/C07; reports/; handover/ncb_v2_stage_2_results.zip. ZIP cũng đã tải và xác minh trên máy local, gồm cả sửa monitor và trạng thái cuối; không chứa dataset, embeddings, pretrained weights hoặc checkpoint lớn.



Project MRR@10 là first-hit truncated; Official MIND MRR là metric riêng. Inference timing trong CSV bao gồm pipeline đánh giá/export, không phải GPU kernel latency thuần. User bootstrap 1000 lần/95% CI không đo bất định training seed.

