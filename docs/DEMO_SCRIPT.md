# Kịch bản Demo Bảo vệ Đồ án IT4613 (PGS.TS. Nguyễn Thị Kim Anh)

> **Cấu hình đang lắp trên bản demo (mạnh nhất hiện có):**
> - **Ranker:** `PLM-MINER` (huấn luyện lại trên toàn bộ 3,38 triệu lượt nhấp, vector 256 chiều, fine-tune 2 lớp cuối `BAAI/bge-base-en-v1.5` + `MINER` 16 sở thích + Recency + Category Bias $\lambda_{\mathrm{cm}} = 0{,}4167$ + Candidate-Aware Attention $g = 0{,}3361$ + Content Prior) — đạt **NDCG@10 = 0,4417**, **AUC = 0,6973**, **Bài mới = 0,4583**.
> - **Retrieval:** Chỉ mục FAISS chính xác `IndexIDMap2(IndexFlatIP)` phủ trọn **130.379 bài báo** (gồm **113.075 bài 0 lượt nhấp**), truy vấn **Top-4 Multi-Interest** + trộn **RRF** với nhánh phổ biến, chấm lại 200 ứng viên trên CPU (~16–24 ms), bảo vệ bằng ngân sách tổng 300 ms & giới hạn 16 tác vụ đồng thời.
> - **Post-Ranking (3 chế độ trực tiếp trên Web UI & API):**
>   1. **Tắt** (`rerank_mode="off"`): `PLM-MINER` gốc (**NDCG@10 = 0,4417**).
>   2. **Hiệu chuẩn — Mặc định UI** (`rerank_mode="calibrated"`, `Calibrated-Only cal=0,10`): **cấu hình đạt NDCG@10 cao nhất toàn đồ án (`0,4443`, $p < 0{,}001$)** đồng thời giảm sai lệch phân bố chủ đề $C_{\mathrm{KL}}$ thêm `−13,2%`.
>   3. **Đa dạng** (`rerank_mode="ua_p3"`, User-Adaptive): tăng đa dạng chuyên mục **`+6,98` đpt**, giảm $C_{\mathrm{KL}}$ **`−18,17%`**, tăng bài 0 lượt nhấp **`+0,0021`**, đồng thời bảo vệ độc giả chuyên sâu ($p = 0{,}118$).
> - **Cold-start bài báo ngoài MIND trực tuyến:** Tải lười tệp `delta weights` **29 MB** (`artifacts/release/exp06_refit_news_encoder_trainable.pt`) qua nút **`⚡ Thử bài mới`** trên giao diện hoặc `POST /api/encode-article` (~135–168 ms/bài trên CPU).

---

## 0. Chuẩn bị trước giờ bảo vệ (2 phút — làm trước khi chiếu màn hình)

Mở terminal tại thư mục gốc `recsys-hust` và chạy 2 lệnh:

```bash
# 1. Khởi động máy chủ API + Web UI (đảm bảo đã chạy setup_demo.py trước đó)
.venv/bin/python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

Mở sẵn **2 tab trên trình duyệt** (Chrome/Edge, zoom 100%):
- **Tab 1 — Web UI:** `http://127.0.0.1:8000/` (đóng hộp thoại "Hướng dẫn" lần đầu để màn hình sạch sẽ).
- **Tab 2 — Swagger API:** `http://127.0.0.1:8000/docs`.

*(Mẹo làm nóng trước khi vào bài: bấm nút **`⚡ Thử bài mới`** → **`⚡ Mã hóa & Chấm điểm ngay`** 1 lần rồi đóng hộp thoại. Nhờ đó trọng số BGE-base đã nằm sẵn trên RAM — khi demo trước cô chỉ mất **~135–168 ms** thay vì đợi 3 giây nạp lần đầu!)*

*(Tùy chọn kiểm tra sức khỏe 1 lệnh ở terminal phụ trước khi lên thuyết trình:)*
```bash
.venv/bin/python scripts/verify_demo.py --base-url http://127.0.0.1:8000
```

---

## 1. Kịch bản Demo 5 phần (7–9 phút, bám sát 4 câu hỏi nghiên cứu & góc nhìn sản phẩm)

### Phần 1 — Khách mới & Cá nhân hóa tức thời trong phiên (1,5 phút)
**Mục tiêu:** Chứng minh hệ thống xử lý cold-start người dùng mượt mà (< 1 ms) và thích nghi ngay trong phiên mà không cần đăng nhập hay huấn luyện lại.

1. Ở cột trái, chọn **`❄️ Người đọc mới`** (`NEW_USER_COLD`, 0 bài đã đọc).
2. **Chỉ cho cô thấy 3 điểm trên màn hình:**
   - Thanh thông báo nêu rõ hệ thống chưa biết sở thích nên tự kích hoạt luồng dự phòng phổ biến (`COLD_USER`).
   - Bài #1 gắn đúng nhãn **`🔥 Đọc nhiều nhất`** (không gắn nhầm "Hợp nhất với bạn").
   - Bấm **`Thông số kỹ thuật`** (góc dưới phải) → chỉ vào `Thời gian trong pipeline: ~0,5–1 ms` và `fallback_reason: COLD_USER`. Đóng hộp thoại.
3. Trên danh sách phổ biến, bấm **`＋ Đánh dấu đã đọc`** ở **2–3 bài thuộc cùng một chủ đề** (ví dụ Thời sự hoặc Thể thao) → bấm **`Cập nhật ngay`**.
4. **Điểm nhấn:** Bảng tin lập tức đổi sang gợi ý cá nhân hóa trong ~20 ms, các bài vừa đọc tự động biến mất (`Ẩn bài đã đọc` đang bật), xuất hiện nhãn **`🆕 Cold-start (0 nhấp)`** và dòng **`↳ Khớp bài đã đọc: "..."`** (bằng chứng nhánh Candidate-Aware Attention đang chạy sống).

> **Lời dẫn gọn:** *"Với người dùng mới hoàn toàn, hệ thống hạ cấp an toàn về danh sách phổ biến dưới 1 ms. Ngay khi họ đọc vài bài đầu tiên trong phiên, PLM-MINER tự mã hóa lịch sử phiên trên CPU và cá nhân hóa tức thời dưới 25 ms mà không cần train lại."*

---

### Phần 2 — Kiểm chứng "Đa sở thích" (Multi-Interest) & Giải thích CAUM (1,5 phút)
**Mục tiêu:** Chứng minh kiến trúc 16 sở thích + CAUM không làm nhòa sở thích phụ khi người dùng đọc nhiều chủ đề đối lập.

1. Bấm nút **`＋ Tự nhập hồ sơ của bạn`** (dưới danh sách hồ sơ).
2. Bấm 1 chạm vào preset **`⚡ Trộn Thể thao + Tài chính (6 bài)`** (3 bài Thể thao xen kẽ 3 bài Tài chính).
3. **Chỉ cho cô thấy 3 điểm:**
   - Phần tiêu đề hiển thị cả 2 chip chủ đề **Thể thao** và **Tài chính** kèm chỉ số entropy $E_u$.
   - Top-10 xuất hiện **cả hai mảng chủ đề** (không bị cuốn sạch về 1 mảng) — ví dụ bài #1 Tài chính về *Social Security* hiển thị dòng **`↳ Khớp bài đã đọc: "The 1 reason you shouldn't hesitate to claim Social Security..."`** (chứng minh nhánh Candidate-Aware Attention đối sánh trực tiếp bài ứng viên với đúng bài lịch sử liên quan).
   - Các huy hiệu **`🆕 Cold-start (0 nhấp)`** ngay trên top-10 chứng minh bài báo chưa từng có lượt nhấp trong tập huấn luyện vẫn được FAISS truy hồi và PLM-MINER chấm điểm cao hoàn toàn dựa trên ngữ nghĩa BGE-base.

> **Lời dẫn gọn:** *"Nếu gộp lịch sử thành 1 vector trung bình, hai chủ đề Thể thao và Tài chính dễ bị pha loãng. Ở đây tầng truy hồi lấy Top-4 vector sở thích nổi bật nhất truy vấn FAISS, sau đó nhánh Candidate-Aware Attention đối sánh từng ứng viên với từng bài đã đọc và trả luôn bằng chứng bài lịch sử khớp mạnh nhất."*

---

### Phần 3 — So sánh 3 chế độ Xếp hạng lại & Tính "Thích ứng" theo $E_u$ (2 phút)
**Mục tiêu:** Chứng minh trực quan sự khác biệt giữa **Tắt (`0,4417`)**, **Hiệu chuẩn (`0,4443` — mạnh nhất)** và **Đa dạng thích ứng (`UA-P3`)** trên 3 kiểu độc giả có $E_u$ khác nhau.

1. **Độc giả chuyên sâu #1 — Chọn `⚽ Phạm Đức Anh` (`U375076`, 24/24 bài Thể thao):**
   - Chỉ vào chip **`Eᵤ = 0,00 · Đọc chuyên sâu`** (và `9/10` bài gợi ý là bài 0 lượt nhấp).
   - Bấm lần lượt **`Tắt` → `Hiệu chuẩn` → `Đa dạng`**.
   - **Điểm nhấn:** Dù bật **`Đa dạng`**, bảng tin vẫn giữ **10/10 Thể thao** (`0` vị trí bị ép đổi) vì trọng số đa dạng tỷ lệ thuận với entropy $E_u = 0$. Khớp chặt với kết quả Bảng 6.7 trên 20.000 lượt ($p = 0{,}118$, không làm giảm độ liên quan của độc giả chuyên sâu).
2. **Độc giả chuyên sâu #2 — Chọn `📈 Đặng Thu Hà` (`U655197`, 56/57 bài Tài chính, `Eᵤ = 0,03`):**
   - Bấm **`Tắt`** → chỉ có **6 Tài chính + 4 Thời sự**.
   - Bấm **`Hiệu chuẩn`** → lập tức kéo lên **8 Tài chính + 2 Thời sự** (kèm nhãn **`🎯 Hiệu chuẩn phân bố chuyên mục (từ #...)`**).
   - **Điểm nhấn:** Đây chính là lý do cấu hình **`Hiệu chuẩn (Calibrated-Only)`** đạt **NDCG@10 = 0,4443** ($p < 0{,}001$) — vừa bám sát gu đọc thật (giảm $C_{\mathrm{KL}}$), vừa tăng độ chính xác xếp hạng.
3. **Độc giả đọc rộng — Chọn `🍕 Lê Mai Phương` (`U107107`, 82 bài / 13 chuyên mục, `Eᵤ = 0,73 · Đọc rộng`):**
   - Bấm **`Tắt`** → thanh lọc chuyên mục trên bảng tin có **4 chuyên mục** (5 Thời sự, 2 Tài chính, 2 Du lịch, 1 Truyền hình).
   - Bấm **`Đa dạng`** → thanh lọc lập tức mở rộng lên **6 chuyên mục**, kéo thêm **Thể thao** (từ hạng `#26 → #6`) và **Video** (từ hạng `#32 → #7`) kèm nhãn rõ ràng **`🌈 Mở rộng chuyên mục theo hồ sơ đọc (từ #26)`**.
   - Mở **`Thông số kỹ thuật`** → chỉ cho cô thấy trọng số thích ứng thay đổi theo $E_u$ (`Div` tăng mạnh ở độc giả đọc rộng so với độc giả chuyên sâu).

> **Lời dẫn gọn:** *"Điểm khác biệt của phương pháp nhóm là chữ thích ứng theo người dùng qua Shannon entropy $E_u$: cùng một công thức nhưng không can thiệp thô bạo vào độc giả chuyên sâu như Phạm Đức Anh ($E_u = 0$), trong khi tự động mở rộng từ 4 lên 6 chuyên mục cho độc giả đọc rộng như Lê Mai Phương ($E_u = 0,73$)."*

---

### Phần 4 — Thử bài báo hoàn toàn mới ngoài MIND trực tiếp (1,5 phút)
**Mục tiêu:** Trả lời triệt để câu hỏi thực tế của tòa soạn: *"Phóng viên vừa đăng 1 tin nóng hoàn toàn mới ngoài MIND thì hệ thống xử lý ra sao?"*

1. Bấm nút **`⚡ Thử bài mới`** trên thanh tiêu đề.
2. Bấm **`📈 Mẫu Tài chính (Fed lãi suất)`** → bấm **`⚡ Mã hóa & Chấm điểm ngay`**.
   - **Chỉ 3 kết quả tức thời (~135–168 ms):**
     - Dùng tệp `delta weights` chỉ **29 MB** (2 lớp tinh chỉnh cuối của BGE-base) chiếu về đúng không gian 256 chiều.
     - **Top-5 bài gần nhất trong 130.379 bài:** **5/5 đều là bài Tài chính về lãi suất Fed** (cosine lên tới **`0,793`**).
     - **So sánh điểm PLM-MINER:** Đặng Thu Hà (Tài chính) chấm **`+1,3019`** (lọt hạng `#135 / 200`), trong khi Phạm Đức Anh (Thể thao) chấm **`−0,7530`** (chênh `+2,05` logit).
3. Bấm **`🏈 Mẫu Thể thao (NFL Overtime)`** → bấm **`⚡ Mã hóa & Chấm điểm ngay`** *(hoặc mời cô đọc bất kỳ tiêu đề tiếng Anh nào để gõ trực tiếp!)*.
   - **Điểm nhấn đảo chiều ngoạn mục:** **5/5 láng giềng là bài NFL**, điểm đảo ngược hoàn toàn: Phạm Đức Anh (Thể thao) vọt lên **`+2,8497`**, còn Đặng Thu Hà (Tài chính) tụt xuống **`−0,4086`** (chênh `+3,26` logit), và hồ sơ trộn Thể thao + Tài chính chấm dương mạnh cho **cả hai bài** (`+0,85` và `+2,10`)!

> **Lời dẫn gọn:** *"Khi triển khai ở tòa soạn, dịch vụ không cần lưu cả mô hình lớn hay huấn luyện lại; chỉ cần tệp delta weights 29 MB để mã hóa bài mới trong ~135 ms trên CPU, đẩy vector 256 chiều vào chỉ mục FAISS là bài báo vừa đăng đã có thể gợi ý ngay lập tức."*

---

### Phần 5 — Kiểm tra API, Hợp đồng dữ liệu & Ca biên trên Swagger `/docs` (1,5 phút)
**Mục tiêu:** Chứng minh dịch vụ đạt chuẩn kỹ thuật phần mềm (Pydantic validation, không sập `HTTP 500`, có giám sát `/ready`).

Chuyển sang **Tab 2 (`http://127.0.0.1:8000/docs`)**:
1. Gọi **`GET /ready`** → trả `HTTP 200`, `status: "ready"`, `model_version: "v2.1.0-plm-miner-refit"`.
2. Mở **`POST /recommend`** → bấm *Try it out* và chạy nhanh 3 ca biên (không có ca nào gây `HTTP 500`):
   - **Ca 1 — Dữ liệu bẩn (ID không tồn tại):**
     ```json
     {"user_id": null, "history_news_ids": ["INVALID_NEWS_999"], "top_k": 5}
     ```
     → Trả **`HTTP 200`**, tự lọc ID rác và hạ cấp an toàn về `COLD_USER` (~1 ms).
   - **Ca 2 — Nới ngưỡng ứng viên động (`top_k = 250 > rerank_limit = 200`):**
     ```json
     {"user_id": "U375076", "history_news_ids": ["N36512", "N102846"], "top_k": 250, "rerank_mode": "calibrated"}
     ```
     → Trả **`HTTP 200`**, đủ **250 bài**, không bị cắt cụt ở 200 (~39 ms).
   - **Ca 3 — Tham số sai hợp đồng (`top_k = 0` hoặc `-1`):**
     ```json
     {"history_news_ids": [], "top_k": 0}
     ```
     → Pydantic chặn gọn bằng **`HTTP 422 Unprocessable Entity`**, không bao giờ văng lỗi server `500`.

---

## 2. Bảng trả lời nhanh 6 câu hỏi khó cô dễ hỏi khi bảo vệ

| Câu hỏi dễ bị hỏi | Trả lời ngắn gọn, trúng số liệu báo cáo |
| :--- | :--- |
| **1. Làm sao biết cải thiện đến từ kiến trúc chứ không phải chỉ nhờ BGE-base?** | Nhóm đã chạy **ablation kiểm soát 10 cấu hình trên cùng BGE-base đóng băng** (Bảng 6.5, trọn 376.471 lượt): `BGE + Mean Pooling` đạt `0,4295`; thêm attention tăng lên `0,4328–0,4379` (riêng nhánh **Candidate-aware** đóng góp lớn nhất `+0,0032` tổng thể / `+0,0208` bài mới, **Content Prior** bảo vệ người dùng mới `+0,0124`); và fine-tune 2 lớp BGE đóng góp thêm **`+0,0089`** lên **`0,4417`**. |
| **2. Vì sao tắt Diversity Loss ($\mathcal{L}_d=0$) trên bản đóng băng lại cho NDCG@10 cao hơn (`0,4379` vs `0,4328`)?** | Thực nghiệm cho thấy hai mặt rất rõ: tắt $\mathcal{L}_d$ làm cosine giữa 16 vector sở thích vọt từ **`0,1597` lên `0,9790`** (sụp đổ hoàn toàn về 1 hướng, mất tác dụng truy hồi đa sở thích), nhưng mức phạt `0,4` theo bài báo MINER gốc lại hơi chặt khi backbone đóng băng. Hướng tối ưu rõ ràng là giảm trọng số $\mathcal{L}_d$ về `0,05–0,10` khi fine-tune. |
| **3. Tại sao `Recall@200` toàn kho ban đầu chỉ `1,86%`?** | Hai nguyên nhân định lượng rõ ở Chương 6: **(i)** kho vẫn giữ >100.000 bài cũ trong khi 73,86% lượt nhấp rơi vào bài <24 giờ → chỉ cần **lọc cửa sổ 24 giờ** kéo `Recall@200` lên **`14,77%`** (`P50 = 3,10 ms`); **(ii)** ranking loss (1 dương / 4 âm trong lượt hiển thị) lệch pha với truy hồi toàn kho → huấn luyện riêng **Two-Tower (Hybrid InfoNCE)** + lọc 24h đẩy `Recall@200` lên **`32,53%`** (gấp **17,5×**), `Hit@800 = 62,10%` và `NDCG@10` toàn luồng tăng **9,3×** (`0,0242`). |
| **4. Tại sao `NDCG@10` toàn luồng sau Two-Tower vẫn là `0,0242` chứ không cao như `0,4417`?** | Do **exposure bias** và **position bias** của nhật ký ngoại tuyến MSN: trong 3.686 bài mới cùng ngày, nhiều bài rất hợp gu người đọc nhưng MSN chưa từng hiển thị ở lượt đó nên dữ liệu ngoại tuyến vẫn gán nhãn `0`. Vì vậy đánh giá toàn kho thực sự cần A/B testing trực tuyến. |
| **5. Traffic tăng đột biến thì API có treo trang chủ không?** | Hệ thống có **3 lớp bảo vệ**: ngân sách tổng **300 ms**, giới hạn **16 tác vụ xếp hạng đồng thời** (`BoundedSemaphore`) và hạ cấp tự động về thứ tự RRF. Thử tải thực tế (Bảng 6.15): 1 tiến trình CPU phục vụ mượt **10 yêu cầu đồng thời** với **0 lượt quá hạn** (`P95 = 163,4 ms`, `77,4 req/s`); ở **20 luồng** vẫn giữ **100% HTTP 200** (`89 req/s`) nhờ cắt tải sang RRF. |
| **6. Tại sao tới 71% bài gợi ý trên demo là bài 0 lượt nhấp?** | Vì trong 130.379 bài hợp nhất của MIND Large có tới **86,73%** bài (gồm toàn bộ 26.228 bài tập Test) có 0 lượt nhấp ở tập huấn luyện; tỷ lệ 71% chứng minh bài mới không bị "chết đói". Khi vận hành ở tòa soạn thật, kết hợp **lọc độ mới 24h** và tăng nhẹ trọng số tin nóng theo giờ sẽ cân bằng giữa tin nóng và bài mới. |
