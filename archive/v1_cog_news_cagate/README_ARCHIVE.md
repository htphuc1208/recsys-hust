# Kho lưu trữ Phiên bản 1 (`CoG-News + CA-Gate`)

Thư mục này lưu trữ toàn bộ tài liệu, báo cáo/slide, script sinh báo cáo, số liệu thực nghiệm và artifacts của **phiên bản kiến trúc v1** (trước commit `7dae270` ngày 13/12/2026), gồm:

- Kiến trúc cũ: `CoG-News` (`DeBERTa-v3` + `2-Layer RGAT` + `MI-CASRec` + `PP-Rec`) + `CA-Gate` (Meta-Ranker 5 nhánh) + `Data Minimization` + Serving 3 chỉ mục FAISS.
- Báo cáo/Slide v1: `reports/IT4613_BaoCao_RecSys_HUST.pdf`, `reports/IT4613_Presentation_RecSys_HUST*.pptx`, mã nguồn `reports/latex/`.
- Tài liệu cũ: `README.md`, `docs/ARCHITECTURE.md`, `ROADMAP.md`, `reports/cog_news_progress.md`, `reports/final_summary.md`, `reports/model_card.md`, `reports/datasheet.md`.
- Artifacts nặng (`artifacts/`, `reports/submissions/`) được giữ cục bộ trên máy và tự động bỏ qua trong `.gitignore`.

Kiến trúc hiện hành của dự án trên nhánh `main` là **`PLM-MINER + UA-P3 + 1-index FAISS`** — xem [README.md](../../README.md) và [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md).
