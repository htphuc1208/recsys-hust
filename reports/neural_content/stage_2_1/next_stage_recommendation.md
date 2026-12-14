# Đề xuất sau Stage 2.1

Có thể đề xuất Pilot 2 với kiến trúc giữ nguyên, vì cả ba seeds của từng model đều vượt C00; đây là xác nhận ổn định bước đầu trên ba seeds, không phải kiểm định mọi training distribution.

Giữ S04 làm neural baseline gọn, S06 làm semantic-fusion candidate; nếu chuyển Pilot 2 nên giữ cả hai để kiểm tra lợi ích Abstract theo overall và zero-click.

Chưa chứng minh ổn định vượt C07 cho S04, S06. Không tuyên bố neural là hướng tốt nhất; hybrid lexical-semantic chỉ là lựa chọn trong lộ trình sau, chưa triển khai.

Không chọn seed tốt nhất để đại diện cho model. Không tune LR/batch/regularization hoặc mở thêm kiến trúc trên validation này. Chỉ chuyển giai đoạn sau quyết định của người dùng.

Không cần thêm chẩn đoán như điều kiện bắt buộc nếu chỉ nhằm kiểm tra scaling có kiểm soát khi cả ba seeds thắng C00; nếu cần khẳng định nguyên nhân validation degradation hoặc ưu thế Abstract thì cần thí nghiệm riêng được phê duyệt.

User CI trên mean metric contribution mô tả uncertainty theo validation users của ba model đã quan sát. Seed std mô tả training randomness (initialization/shuffle/negative sampling/dropout). Ba seeds chưa đủ cho kết luận thống kê mạnh về toàn bộ training distribution.
