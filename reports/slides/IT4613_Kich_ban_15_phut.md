# Kịch bản bảo vệ IT4613

20 slide chính trong 14 phút, gồm khoảng 30 giây demo. Dành 1 phút cho chuyển người nói và thao tác. Slide 21–25 dùng khi hỏi đáp.

## 01 · Gợi ý tin tức cá nhân hóa trên Microsoft MIND Large

**Hoàng Tấn Phúc · 00:00–00:15**

Thưa cô và các bạn, nhóm nghiên cứu khả năng xếp hạng tin mới trên MIND Large. Chúng em sẽ dùng một lượt hiển thị thật để nối phần mô hình với phần phân tích lỗi.

## 02 · Bài mới xuất hiện trong bao nhiêu lượt đọc?

**Nguyễn Trung Hiếu · 00:15–00:50**

Trong 376.471 lượt hiển thị, có 46.547 lượt mà độc giả thực sự nhấp một bài chưa xuất hiện trong danh mục Train. Vì vậy đánh giá tổng thể có thể che đi một khó khăn riêng của hệ gợi ý tin tức. Chúng em đo cả hai mức.

## 03 · Ba câu hỏi nghiên cứu

**Hoàng Tấn Phúc · 00:50–01:24**

Mỗi lượt cung cấp lịch sử H và danh sách ứng viên C. Mô hình trả một điểm cho từng bài. Chúng em đánh giá tín hiệu văn bản, thử vai trò của nhiều vector sở thích, rồi đo sự đánh đổi khi can thiệp vào danh sách đầu bảng.

## 04 · Mỗi đối chứng khai thác tín hiệu nào?

**Hoàng Tấn Phúc · 01:24–02:00**

Random xác lập mốc ngẫu nhiên. Popularity, các mô hình cộng tác và SASRec khai thác lịch sử tương tác theo các cách khác nhau. Content-Based so sánh các đặc trưng nội dung với lịch sử đọc. MINER còn học trọng số từ nhãn nhấp. Bảng mô tả thông tin dùng để chấm điểm. Giả thuyết là biểu diễn nội dung hữu ích khi mã bài chưa được quan sát.

## 05 · MIND Large qua một lượt hiển thị

**Nguyễn Trung Hiếu · 02:00–02:43**

Train có 711.222 người đọc. Biểu đồ mô tả độ dài lịch sử trên toàn Dev. Ở lượt 23241, người đọc đã xem năm bài trước khi thấy 38 ứng viên. Duy nhất bài về ưu đãi Costco được nhấp. Chúng ta sẽ gặp lại lượt này ở phần attention và phân tích lỗi.

## 06 · Giao thức đánh giá theo thời gian

**Nguyễn Trung Hiếu · 02:43–03:20**

Chúng em fit các thống kê văn bản và huấn luyện ban đầu trên ngày 9 đến 13. Ngày 14 dùng chọn cấu hình. Sau khi khóa siêu tham số, nhóm huấn luyện lại trên ngày 9 đến 14 rồi đánh giá ở ngày 15. Đối với mô hình đầy đủ, đây là giao thức dự kiến của lần chạy GPU.

## 07 · Điểm dự đoán xác định thứ tự xếp hạng

**Nguyễn Trung Hiếu · 03:20–03:58**

Ví dụ có ba ứng viên. Mô hình xếp theo điểm dự đoán, nên ứng viên được nhấp đứng thứ hai. Khi đó DCG là một chia log cơ số hai của ba. IDCG bằng một. Tương tự, khi tính trên MIND, nhãn thật chỉ tham gia sau khi danh sách đã có thứ tự.

## 08 · RoBERTa biến chuỗi token thành vector bài báo

**Hoàng Tấn Phúc · 03:58–04:42**

Chuỗi đầu vào ghép chuyên mục, tiêu đề và tóm tắt. RoBERTa trả một vector 768 chiều cho mỗi token. Attention pooling học trọng số trên các token hợp lệ. Phép chiếu affine và LayerNorm tạo vector bài 256 chiều để dùng lại trong cả lịch sử và ứng viên. Bốn lớp trên được tinh chỉnh để giới hạn chi phí huấn luyện.

## 09 · Ứng viên tham gia vào attention trên lịch sử

**Hoàng Tấn Phúc · 04:42–05:35**

Mỗi hàng là một vector sở thích học được. Mỗi cột là một bài đã đọc. Chuyên mục ứng viên tác động trực tiếp vào logits trước softmax theo lịch sử. Hàng đầu dồn khoảng 45 phần trăm vào bài lịch sử thứ ba. Ta quan sát phân bố trọng số trong một lượt cụ thể. Muốn gán ý nghĩa chủ đề cho từng hàng cần phân tích nhiều lượt.

## 10 · Ghép sở thích với ứng viên và lấy mẫu âm

**Hoàng Tấn Phúc · 05:35–06:28**

Mỗi ứng viên có các trọng số beta riêng qua softmax theo sở thích. Điểm cuối cộng thêm tiên nghiệm của bài. Trong huấn luyện, bốn bài âm đến từ cùng lượt hiển thị. Bài dương của các dòng khác trong batch có thể làm ứng viên âm bổ sung. Mặt nạ che bài dương trùng và các dòng chung lượt trước khi tính cross-entropy. Số hạng disagreement giảm tương đồng giữa các vector sở thích.

## 11 · UA-P3 điều chỉnh trọng số theo entropy

**Hoàng Tấn Phúc · 06:28–07:11**

Tại mỗi bước, nhóm xét điểm liên quan, phần thưởng cho chuyên mục mới, độ hiếm theo lượt nhấp Train và hiệu chuẩn phân bố chuyên mục. Đồ thị là phép tính từ trọng số của cấu hình báo cáo. Trục ngang là entropy chuẩn hóa. Đường hiệu chuẩn cố định ở 0,05 khi có hồ sơ. Hiệu quả của quy tắc phải đo bằng so sánh trên dữ liệu.

## 12 · Kết quả xếp hạng trên toàn bộ Full Dev

**Nguyễn Trung Hiếu · 07:11–07:50**

Các đối chứng được đánh giá trên cùng các ứng viên. Content-Based cao hơn BPR khoảng 0,03647 điểm. Dự phòng bằng Popularity thêm 0,00052 trên tổng thể. Đó là mức chênh nhỏ. SASRec được huấn luyện với giới hạn 50 nghìn mẫu, nên kết quả chỉ mô tả cấu hình cụ thể này.

## 13 · Lợi thế của nội dung lớn hơn ở bài lạnh

**Nguyễn Trung Hiếu · 07:50–08:40**

Chúng em giữ nguyên toàn bộ ứng viên và thay tập bài nhấp đích theo lát cắt. Ở nhóm bài quen, Content-Based cao hơn BPR-MF 0,01744. Ở nhóm lạnh, chênh lệch lên tới 0,21899. Tín hiệu văn bản là một cơ chế giải thích hợp lý. Kích thước tập ứng viên, số bài nhấp và sự phân bố chuyên mục cũng có thể khác nhau giữa hai nhóm.

## 14 · Đối chứng đa sở thích trên checkpoint CPU

**Nguyễn Trung Hiếu · 08:40–09:24**

Hai biến thể dùng mã hóa đặc trưng 128 chiều và cùng ngân sách 400 bước. So sánh này thay bộ mã hóa người đọc và bỏ phạt disagreement ở biến thể trung bình. Trên mẫu Dev, khoảng tin cậy tổng thể nằm dưới 0. Riêng ở nhóm lạnh, khoảng tin cậy cắt 0. Kết quả đặt nghi vấn về lợi ích tổng thể của đa sở thích trên cấu hình CPU.

## 15 · Đánh đổi giữa độ liên quan và đa dạng

**Nguyễn Trung Hiếu · 09:24–10:09**

Với cùng bộ chấm điểm CPU, UA-P3 tăng tỷ lệ cặp bài khác chuyên mục và giảm KL giữa phân bố danh sách với lịch sử đọc. Giá phải trả là giảm khoảng 0,00809 NDCG. Đây là đối chiếu trên một mẫu Dev và một cấu hình cụ thể. Cần khóa cấu hình bằng Val trước khi đánh giá mô hình đầy đủ.

## 16 · Một lượt đọc mà MINER bỏ lỡ

**Hoàng Tấn Phúc · 10:09–10:53**

Trở lại lượt 23241. Bài về thể thao đứng đầu, còn bài duy nhất được nhấp đứng thứ 12. Vì vậy NDCG tại 10 bằng 0. Năm bài trong lịch sử có chuyên mục news, health, sports và music. Người dùng vừa chọn một bài lifestyle. Đây là ví dụ về một ý định có ít dấu hiệu chuyên mục trong lịch sử. Một ca lỗi chỉ cho ta một giả thuyết để kiểm tra rộng hơn.

## 17 · Từ mã hóa ngoại tuyến đến phục vụ trực tuyến

**Nguyễn Quang Kiên · 10:53–11:31**

Bảng vector, ánh xạ mã bài và chỉ mục FAISS được dựng ngoại tuyến. Khi phục vụ, lịch sử tạo truy vấn. Một nguồn phổ biến bổ sung ứng viên, RRF hợp nhất hai danh sách theo thứ hạng. Bộ chấm điểm chi tiết chỉ xử lý nhóm đầu. Số bài đầu vào ranker là tham số thực nghiệm ở slide sau.

## 18 · Truy hồi giới hạn chất lượng đầu cuối

**Nguyễn Quang Kiên · 11:31–12:16**

Tập ứng viên của phép đo này được hệ thống tự tìm trong danh mục. Khi tăng độ sâu lên 500 bài, Recall đạt khoảng 3,33 phần trăm. NDCG đầu cuối cao nhất trong bốn cấu hình đã thử ở mức 100 ứng viên. Sự khác biệt nhỏ này chưa có khoảng tin cậy. Thông lượng HTTP và tỷ lệ dự phòng dưới tải nằm ở phụ lục.

## 19 · Trình diễn một phiên đọc

**Nguyễn Quang Kiên · 12:16–13:19**

Chọn hồ sơ Minh Tuấn, yêu cầu mười bài và mở mã lý do của bài đầu tiên. Sau đó chuyển sang người đọc mới để quan sát danh sách phổ biến. Khi bật UA-P3, kịch bản v1 giữ nguyên thứ tự và chỉ có một chuyên mục. Trong v2 thứ tự đổi, số chuyên mục vẫn là một. Hiệu quả đa dạng hóa trên nhiều lượt được đo riêng ở slide 15. Dành khoảng ba mươi giây cho thao tác.

## 20 · Kết luận và phạm vi suy luận

**Hoàng Tấn Phúc · 13:19–14:00**

Kết quả mạnh nhất là tín hiệu nội dung có lợi thế lớn hơn ở nhóm bài lạnh. Bằng chứng CPU chưa cho thấy nhiều sở thích cải thiện tổng thể. UA-P3 đổi một phần NDCG lấy đa dạng và hiệu chuẩn. Ưu tiên tiếp theo là kiểm tra các kết luận này trên RoBERTa Full Dev và tăng khả năng truy hồi bài được nhấp. Nhóm xin cảm ơn cô và các bạn.

## 21 · Kiểm tra ghép cặp trên mẫu ngẫu nhiên từ Dev

**Phụ lục hỏi đáp**

Lấy đều 4.000 dòng không hoàn lại từ các tệp parquet Dev đã sắp theo tên, với NumPy default_rng(42). Chạy lại hai checkpoint BPR-MF và Content-Based của repo. Lấy mẫu lại theo cụm người đọc 1.000 lần, seed 42. Khoảng dưới đây áp dụng cho chênh lệch đo lại trên mẫu này. Hai điểm tổng thể của lần đo lại khác bảng Full Dev lưu trong báo cáo, đặc biệt ở BPR. Muốn gán khoảng cho chính điểm Full Dev đã công bố cần đối chiếu phiên bản checkpoint, thứ tự phá hòa và điểm từng lượt gốc.

## 22 · Kết quả đầy đủ của tám mô hình đối chứng

**Phụ lục hỏi đáp**

Các checkpoint có ngân sách huấn luyện khác nhau. MF giới hạn 500 nghìn mẫu. ID-SASRec giới hạn 50 nghìn mẫu. BPR-MF dùng dữ liệu cặp. Content-Based dùng trọng số được chọn trên Temporal Val. MRR@10 là nghịch đảo hạng của bài nhấp đầu tiên trong top-10, sau đó lấy trung bình.

## 23 · Thông lượng HTTP và chi phí dự phòng

**Phụ lục hỏi đáp**

Mỗi mức tải chạy tám giây, dùng 2.000 payload Dev. Mức tải 20 ghi nhận 722 phản hồi HTTP thành công, trong đó 99,45% dùng phương án dự phòng. Có 390 ranker timeout, 309 ranker quá tải, 14 retriever timeout và 5 yêu cầu cold user. Vì thế RPS tăng ở tải 20 cùng lúc đường cá nhân hóa suy giảm.

## 24 · Phạm vi các cấu hình được trình bày

**Phụ lục hỏi đáp**

RoBERTa trong luận giải là cấu hình của bản PDF môn học. Nhánh phát triển của repo có các cấu hình dùng backbone khác. Không chuyển kết quả CPU sang các backbone đó. Lần chạy CPU trong PDF ghi 0,36386 trên Temporal Val. Lần chạy CPU v2 ghi 0,36851 trên cùng quy mô Val, và là checkpoint dùng cho heatmap và các bảng mẫu Dev v2.

## 25 · Tài liệu và phần mềm sử dụng

**Phụ lục hỏi đáp**

Nhóm dùng dữ liệu MIND Large và RoBERTa-base có sẵn. Nhóm hiện thực hóa tiền xử lý theo thời gian, ghép các bộ mã hóa, tích hợp UA-P3, truy hồi, phục vụ và đánh giá. Các bài báo và địa chỉ truy cập được liệt kê trên slide.
