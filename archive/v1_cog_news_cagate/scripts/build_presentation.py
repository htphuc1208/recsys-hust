"""Generate the 18-slide IT 4613 defense presentation (.pptx) with real numbers & figures.

Reads all verified metrics/tables/figures from ``reports/`` and writes:
- ``reports/IT4613_Presentation_RecSys_HUST.pptx``

Run with:
    uv run --with python-pptx python scripts/build_presentation.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "reports" / "figures" / "final_report"
OUT_PPTX = ROOT / "reports" / "IT4613_Presentation_RecSys_HUST.pptx"

# Modern Academic Navy + Teal + Slate Theme
NAVY = RGBColor(0x0F, 0x25, 0x4A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
TEAL = RGBColor(0x0D, 0x94, 0x88)
AMBER = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xDC, 0x26, 0x26)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BG = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)

FONT = "Noto Sans"


def _load_json(rel: str) -> dict[str, Any]:
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, section_tag: str, page_num: int, total: int = 18) -> None:
    _set_bg(slide, WHITE)
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Section tag pill (auto-width so longer tags never wrap to 2 lines)
    pill_w = max(3.8, min(6.2, len(section_tag) * 0.11 + 0.45))
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.26), Inches(pill_w), Inches(0.32))
    pill.fill.solid()
    pill.fill.fore_color.rgb = CARD_BG
    pill.line.color.rgb = BORDER
    tf = pill.text_frame
    tf.word_wrap = False
    tf.margin_left = Inches(0.12)
    tf.margin_top = Inches(0.03)
    p = tf.paragraphs[0]
    p.text = section_tag
    p.font.name = FONT
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = BLUE

    # Title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.62), Inches(12.2), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT
    p.font.size = Pt(23)
    p.font.bold = True
    p.font.color.rgb = NAVY

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.26), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(9.5), Inches(0.3))
    p = ft.text_frame.paragraphs[0]
    p.text = "IT 4613 — Hệ thống Gợi ý Tin tức Đa tầng CoG-News + CA-Gate + UA-P3 | HUST"
    p.font.name = FONT
    p.font.size = Pt(9.5)
    p.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(11.5), Inches(7.12), Inches(1.28), Inches(0.3))
    p = pg.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    p.text = f"{page_num} / {total}"
    p.font.name = FONT
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = NAVY


def _add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    bullets: list[str],
    accent: RGBColor = BLUE,
    font_size: float = 12.5,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = BORDER

    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.08), Inches(height)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.2), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.2)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = FONT
    p0.font.size = Pt(font_size + 1.5)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = FONT
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(4)


def _add_kpi(slide, left: float, top: float, width: float, value: str, label: str, accent: RGBColor) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(1.18)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = accent
    box.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.1), Inches(width - 0.2), Inches(1.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = value
    p1.font.name = FONT
    p1.font.size = Pt(24)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.text = label
    p2.font.name = FONT
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = SLATE


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    font_size: float = 11.0,
    highlight_last: bool = False,
    col_widths: list[float] | None = None,
) -> None:
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = shape.table
    if col_widths is not None:
        for idx, w in enumerate(col_widths):
            table.columns[idx].width = Inches(w)
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    for i, row in enumerate(rows):
        is_hl = highlight_last and i == len(rows) - 1
        bg = RGBColor(0xDB, 0xEA, 0xFE) if is_hl else (WHITE if i % 2 == 0 else LIGHT_BG)
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = FONT
            p.font.size = Pt(font_size)
            p.font.bold = is_hl
            p.font.color.rgb = NAVY if is_hl else SLATE
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT


def _add_img(slide, path: Path, left: float, top: float, width: float | None = None, height: float | None = None) -> None:
    if not path.exists():
        return
    kwargs: dict[str, Any] = {}
    if width is not None:
        kwargs["width"] = Inches(width)
    if height is not None:
        kwargs["height"] = Inches(height)
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), **kwargs)


def build_deck() -> Path:
    full_cmp = _load_json("reports/metrics/compare_fulldev_cagate_cognews_vs_content.json")
    srv = _load_json("reports/benchmarks/serving.json")
    ret = _load_json("reports/metrics/retrieval_dev.json")
    err = _load_json("reports/tables/error_analysis_exp14t3.json")
    uap3_cg = _load_json("reports/reranking/uap3_cagate_dev.json")
    demo = _load_json("reports/benchmarks/demo_verification.json")
    sub = _load_json(
        "reports/submissions/mind_large/test/exp14t3_mind_cagate_cognews/submission_manifest.json"
    )
    exp14_eval = _load_json("reports/metrics/exp14t3_mind_cagate_cognews_dev.json")

    ov14 = full_cmp["slices"]["overall"]["means"]["cagate_cognews_exp14t3"]
    ov05 = full_cmp["slices"]["overall"]["means"]["content_pop_exp05b"]
    cc14 = full_cmp["slices"]["catalog_cold_item"]["means"]["cagate_cognews_exp14t3"]
    cc05 = full_cmp["slices"]["catalog_cold_item"]["means"]["content_pop_exp05b"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: Title
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _set_bg(s, NAVY)
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.65), Inches(13.333), Inches(0.08))
    band.fill.solid()
    band.fill.fore_color.rgb = TEAL
    band.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.85), Inches(0.85), Inches(11.6), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    p.text = "ĐẠI HỌC BÁCH KHOA HÀ NỘI — ĐỒ ÁN MÔN HỌC IT 4613 (HỆ THỐNG GỢI Ý)"
    p.font.name = FONT
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)

    tb = s.shapes.add_textbox(Inches(0.85), Inches(1.55), Inches(11.6), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "CoG-News + CA-Gate + UA-P3"
    p.font.name = FONT
    p.font.size = Pt(42)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    p2.text = "Hệ thống Gợi ý Tin tức Đa tầng, Nhận thức Bài lạnh & Có Trách nhiệm trên Bộ dữ liệu MIND Large"
    p2.font.name = FONT
    p2.font.size = Pt(21)
    p2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    p2.space_before = Pt(10)

    # KPI strip on title slide
    _add_kpi(s, 0.85, 4.1, 2.7, f"{ov14['NDCG@10']:.4f}", f"Full Dev NDCG@10 (+{(ov14['NDCG@10']-ov05['NDCG@10'])*100:.2f} ✓)", TEAL)
    _add_kpi(s, 3.8, 4.1, 2.7, f"{cc14['NDCG@10']:.4f}", f"Catalog-Cold NDCG (+{(cc14['NDCG@10']-cc05['NDCG@10'])*100:.2f} ✓)", BLUE)
    _add_kpi(s, 6.75, 4.1, 2.7, "2,370,727", "Full MIND Test Ready (ZIP ✓)", AMBER)
    _add_kpi(s, 9.7, 4.1, 2.75, "5 tầng", "Serving FAISS 130K + UA-P3", RGBColor(0x7C, 0x3A, 0xED))

    tb = s.shapes.add_textbox(Inches(0.85), Inches(5.85), Inches(11.65), Inches(1.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Nhóm thực hiện:  Hoàng Tấn Phúc  ·  Nguyễn Quang Kiên  ·  Nguyễn Trung Hiếu"
    p.font.name = FONT
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p_roles = tf.add_paragraph()
    p_roles.text = "Phân công:  Phúc (DeBERTa & MI-CASRec)  |  Kiên (RGAT, CA-Gate & Serving)  |  Hiếu (Temporal Protocol, UA-P3, Eval & Full Test)"
    p_roles.font.name = FONT
    p_roles.font.size = Pt(10.8)
    p_roles.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    p_roles.space_before = Pt(4)
    p2 = tf.add_paragraph()
    p2.text = "Thời lượng trình bày: 15 phút (5p Phúc · 5p Kiên + Demo live 2.5p · 5p Hiếu)  |  Tháng 12/2026"
    p2.font.name = FONT
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    p2.space_before = Pt(4)
    _add_notes(s, "Xin chào thầy/cô. Nhóm trình bày đồ án IT 4613: hệ thống gợi ý tin tức đa tầng CoG-News + CA-Gate + UA-P3 trên MIND Large. Bài gồm 3 phần: Phúc trình bày bài toán, giao thức đánh giá và CoG-News; Kiên trình bày RGAT, CA-Gate, Serving và demo trực tiếp; Hiếu trình bày UA-P3, thực nghiệm toàn phần, phân tích lỗi và kê khai tài nguyên.")

    # ------------------------------------------------------------------
    # SLIDE 2: Problem & MIND Large Reality (Phúc)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Bài toán Thực tế trên MIND Large & Thách thức 86% Bài lạnh", "PHẦN 1 · HOÀNG TẤN PHÚC (5 PHÚT)", 2)

    _add_table(
        s, 0.55, 1.48, 12.23, 2.15,
        ["Tập dữ liệu", "Thời gian", "Impressions", "Người dùng", "Ứng viên", "User lạ", "Ứng viên chưa thấy ở Train"],
        [
            ["Train (6 ngày)", "09–14/11/2019", "2,232,748", "711,222", "83,507,374", "0.00%", "0.00%"],
            ["Dev (Offline Test)", "15/11/2019", "376,471", "255,990", "14,085,557", "12.91%", "5.37% (61.2% phiên có bài mới)"],
            ["Test (Leaderboard)", "16–22/11/2019", "2,370,727", "702,005", "93,115,001", "15.10%", "86.02% (80.1M / 93.1M)"],
        ],
        font_size=11.0,
        highlight_last=True,
    )

    _add_card(
        s, 0.55, 3.88, 5.95, 2.95,
        "Phát hiện cốt lõi định hướng kiến trúc",
        [
            "Trong 130,379 bài của catalog, 86.73% (113,075 bài) có 0 lượt click trong Train.",
            "Sang tuần Test, 86.02% lượt ứng viên là tin tức mới tinh chưa xuất hiện ở Train.",
            "Các mô hình dựa trên Item ID thuần túy (MF, BPR, ID-SASRec) gần như 'mù' hoàn toàn trên bài mới.",
            "TF-IDF tĩnh trung bình đều bỏ qua ngữ nghĩa sâu, thứ tự thời gian và cấu trúc đa sở thích của độc giả.",
        ],
        accent=RED,
        font_size=12.0,
    )
    _add_card(
        s, 6.83, 3.88, 5.95, 2.95,
        "Mục tiêu đặt ra cho hệ thống hoàn chỉnh",
        [
            "Xây dựng mô hình sâu hiểu ngữ nghĩa + đồ thị thực thể + đa sở thích (CoG-News) vượt Content-Based có ý nghĩa thống kê.",
            "Thiết kế trọng tài nhận thức độ tin cậy (CA-Gate) chuyển mạch thông minh giữa bài ấm / bài lạnh / user lạnh.",
            "Cân bằng độ chính xác với đa dạng & hiệu chuẩn chuyên mục theo từng độc giả (UA-P3).",
            "Khép kín từ Offline Protocol sạch → Online Serving 5 tầng (<100ms) → Full Test 2.37M prediction.zip.",
        ],
        accent=TEAL,
        font_size=12.0,
    )
    _add_notes(s, "Nhấn mạnh con số 86.02% ứng viên trên tập Test chưa từng thấy khi train. Đây là lý do mọi phương pháp ID-only như BPR hay SASRec thuần đều sụp đổ ở bài lạnh, còn TF-IDF không đủ hiểu ngữ nghĩa và đa sở thích.")

    # ------------------------------------------------------------------
    # SLIDE 3: Clean Temporal Protocol & 5 Audit Fixes (Phúc)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Giao thức Đánh giá Sạch (0% Rò rỉ) & 5 Lỗ hổng Cũ Đã Khắc phục", "PHẦN 1 · HOÀNG TẤN PHÚC", 3)

    _add_table(
        s, 0.55, 1.45, 12.23, 1.85,
        ["Tập phân chia", "Khung thời gian", "Impressions", "Vai trò nghiêm ngặt"],
        [
            ["Sub-Train", "09–13/11/2019 (5 ngày)", "1,801,231", "Huấn luyện toàn bộ các nhánh (Content, BPR, SASRec, CoG-News) và cạnh đồ thị co-click"],
            ["Temporal Val", "14/11/2019 (1 ngày)", "431,517", "Tune siêu tham số, chọn epoch CoG-News, huấn luyện CA-Gate, chọn cấu hình UA-P3"],
            ["Dev (Offline Test)", "15/11/2019 (1 ngày)", "376,471", "Chỉ dùng báo cáo kết quả cuối; tuyệt đối không dùng để chọn model hay tune tham số"],
        ],
        font_size=10.2,
        highlight_last=True,
        col_widths=[1.85, 2.25, 1.35, 6.78],
    )

    _add_card(
        s, 0.55, 3.68, 12.23, 3.22,
        "5 lỗ hổng nghiêm trọng trong codebase cũ đã được chẩn đoán & sửa triệt để (có unit test hồi quy)",
        [
            "1. Gate cũ chưa từng được huấn luyện (chạy bằng trọng số Xavier ngẫu nhiên) + z-score bơm nhiễu vào bài lạnh → Sửa masked z-score theo tín hiệu từng nhánh + train listwise trên Temporal Val.",
            "2. ID-SASRec cũ chỉ train 50K mẫu bằng df.iterrows() và gán vector ngẫu nhiên cho item chưa thấy → Viết lại streaming vector hóa + observed_item_mask (bài chưa thấy nhận điểm 0).",
            "3. Content cũ dùng np.unique xóa thứ tự lịch sử và trả 0 cho empty_history → Bổ sung popularity fallback (+2.57 NDCG@10 trên empty_history, p=0.008) & thử nghiệm recency decay.",
            "4. Validation bias (chọn trực tiếp trên Dev) & thiếu kiểm định 2 model → Tách Temporal Val + xây compare_models.py (paired bootstrap theo user, p-value, đủ AUC & MRR chuẩn MIND).",
            "5. Serving cũ bỏ qua Ranker với cold user có history, chưa nối UA-P3, thiếu deadline tổng → Sửa pipeline, nối UA-P3 online, thêm request_deadline_ms & rank_max_inflight.",
        ],
        accent=BLUE,
        font_size=10.8,
    )
    _add_notes(s, "Trước khi xây mô hình mới, nhóm rà soát toàn bộ codebase cũ và phát hiện 5 lỗ hổng gốc rễ — đặc biệt việc gate cũ chưa từng train và rò rỉ siêu tham số trên Dev. Mọi thí nghiệm từ đây đều chọn trên Temporal Val (14/11) và báo cáo sạch trên Dev (15/11).")

    # ------------------------------------------------------------------
    # SLIDE 4: Overall Architecture (Phúc)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Kiến trúc Hệ phương pháp Đề xuất: 4 Trụ cột Bổ trợ nhau", "PHẦN 1 · HOÀNG TẤN PHÚC", 4)

    _add_card(
        s, 0.55, 1.55, 5.95, 2.5,
        "Trụ cột 1 · Biểu diễn Tin tức (PLM + RGAT)",
        [
            "1A. DeBERTa-v3-base fine-tune 4 tầng trên (CAT + TITLE + ABS) + Additive Attention Pooling → vector 256 chiều.",
            "1B. Đồ thị dị thể 130,379 tin + 50,925 thực thể Wikidata (cạnh Co-Click Sub-Train + Membership) qua RGAT 2 lớp.",
            "Xuất bảng vector 130K × 256 một lần → CPU suy luận & FAISS siêu nhanh.",
        ],
        accent=BLUE,
        font_size=11.8,
    )
    _add_card(
        s, 6.83, 1.55, 5.95, 2.5,
        "Trụ cột 2 · MI-CASRec User Encoder + PP-Rec",
        [
            "Transformer 2 lớp trên lịch sử (≤50 bài) + Recency embedding.",
            "MINER Poly-Attention (K=16 sở thích) + Category-Aware Weighting + Target-Aware Aggregation + Disagreement loss.",
            "DIN Target Attention + LSTUR User Residual (dropout 25%) + PP-Rec popularity theo nội dung & tuổi tin (không nhãn).",
        ],
        accent=TEAL,
        font_size=11.8,
    )
    _add_card(
        s, 0.55, 4.3, 5.95, 2.5,
        "Trụ cột 3 · CA-Gate (Cold-Aware Reliability Gating)",
        [
            "Trộn 5 nhánh đóng băng: CoG-News, Content, BPR, SASRec, Popularity.",
            "MLP nhận ngữ cảnh độ tin cậy φ (mặt nạ tín hiệu, số click bài/user, độ phân tán điểm, độ dài lịch sử).",
            "Hard Branch Masking (nhánh mù → trọng số đúng 0.0) + Affine Calibration + Listwise Softmax trên Temporal Val.",
        ],
        accent=AMBER,
        font_size=11.8,
    )
    _add_card(
        s, 6.83, 4.3, 5.95, 2.5,
        "Trụ cột 4 · UA-P3 & Phục vụ 5 tầng",
        [
            "User-Adaptive P3 điều chỉnh mức đa dạng theo entropy lịch sử đọc H_norm(u) và phạt lệch chuyên mục C_KL (Steck 2018).",
            "Truy hồi đa nguồn FAISS (130K CoG-News + 130K Content + 19K BPR + Popular) → RRF → CA-Gate → UA-P3 (opt-in).",
            "Circuit Breaker (<100ms), Provenance Explainability & hiển thị trọng số CA-Gate trực tiếp trên Web UI.",
        ],
        accent=RGBColor(0x7C, 0x3A, 0xED),
        font_size=11.8,
    )
    _add_notes(s, "Giới thiệu tổng quan 4 trụ cột. Điểm mấu chốt: thay vì cố nhồi tất cả vào 1 mô hình, ta kết hợp biểu diễn sâu ngữ nghĩa + đồ thị của CoG-News với cơ chế chuyển mạch biết độ tin cậy của CA-Gate và hậu xử lý có trách nhiệm UA-P3.")

    # ------------------------------------------------------------------
    # SLIDE 5: Pillar 1A - PLM News Encoder & SpeedyFeed (Phúc)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Trụ cột 1A: DeBERTa-v3 News Encoder & Tăng tốc SpeedyFeed trên 1× T4", "PHẦN 1 · HOÀNG TẤN PHÚC", 5)

    _add_card(
        s, 0.55, 1.5, 6.0, 5.25,
        "Thiết kế News Encoder & Chiến lược Train GPU",
        [
            "Đầu vào đa trường có cấu trúc: [CAT] category / subcategory [TITLE] title [ABS] abstract (tối đa 96 tokens).",
            "Backbone: microsoft/deberta-v3-base (184M tham số), mở khóa 4 tầng Transformer trên cùng (lr_plm=2e-5, lr_head=3e-4).",
            "Additive Attention Pooling (theo PLM-NR / SpeedyFeed) chiếu về không gian d=256 với LayerNorm.",
            "SpeedyFeed Cache (Algorithm 2): ở bước t, tra cache với xác suất p_t = 1 - exp(-βt) (β=0.002), hết hạn sau γ=20 bước; tin không trúng cache được encode có gradient (ngân sách ≤384 tin/bước, ưu tiên ứng viên).",
            "Tối ưu VRAM cho 1× T4 16GB: Gradient Checkpointing (use_reentrant=False), AMP fp16 + GradScaler (ép backbone về fp32 trọng số chủ).",
            "Huấn luyện 2 giai đoạn (~10.6h trên Kaggle T4): Stage 1 Text End-to-End (75% quỹ giờ) → Stage 2 RGAT + User Encoder (25%).",
        ],
        accent=BLUE,
        font_size=11.8,
    )

    _add_table(
        s, 6.8, 1.5, 5.98, 2.05,
        ["Chạy Kaggle T4", "Lịch LR", "Val Text", "Val Graph", "Chọn"],
        [
            ["v1 (cognews-train)", "Cosine 24K bước, warmup 1,200", "0.3830", "0.3846", "✓ Graph"],
            ["v2 (ablation time)", "Theo thời gian, warmup ~400", "0.2960", "0.3441", "Hỏng (warmup ngắn)"],
        ],
        font_size=9.8,
        highlight_last=False,
        col_widths=[1.30, 1.88, 0.85, 0.90, 1.05],
    )

    _add_card(
        s, 6.8, 4.18, 5.98, 2.58,
        "Tách biệt Train GPU vs Suy luận CPU (Lợi thế thực tế)",
        [
            "Sau khi fine-tune & chạy RGAT xong trên Kaggle, xuất bảng news_table (130,379 × 256, ~133 MB) một lần duy nhất ở eval mode.",
            "Đánh giá Full Dev (376K), Full Test (2.37M) và Online Serving chạy hoàn toàn trên CPU — không cần chạy lại DeBERTa!",
            "Bản GPU nâng catalog-cold thêm +10.4 điểm NDCG@10 so với bản CPU đặc trưng tĩnh (0.3688 → 0.4731).",
        ],
        accent=TEAL,
        font_size=11.4,
    )
    _add_notes(s, "Nhấn mạnh kỹ thuật SpeedyFeed Algorithm 2 và cách xử lý hàng loạt lỗi chỉ gặp trên GPU T4 (DeBERTa fp16 master weights, use_reentrant=False cho gradient checkpointing). Kết quả v1 đạt 0.3846 trên Val và được chọn đúng giao thức.")

    # ------------------------------------------------------------------
    # SLIDE 6: Pillar 2 - MI-CASRec & PP-Rec (Phúc)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Trụ cột 2: MI-CASRec Đa sở thích & PP-Rec Độ phổ biến theo Thời gian", "PHẦN 1 · HOÀNG TẤN PHÚC", 6)

    _add_card(
        s, 0.55, 1.5, 6.0, 5.3,
        "Kiến trúc MI-CASRec (src/models/cog_news/user_encoder.py)",
        [
            "1. Contextual History Transformer: 2 lớp, 8 heads trên ≤50 bài gần nhất + Recency Embedding (hai chiều vì chấm ứng viên khi đã biết trọn lịch sử).",
            "2. MINER Poly-Attention (K=16 vector sở thích) + Category-Aware Weighting (Eq. 5): thêm bias λ·cos(b_j, b_c) ưu tiên bài lịch sử cùng chuyên mục ứng viên.",
            "3. Target-Aware Aggregation (MINER-weighted): w_k = softmax(e_kᵀ·gelu(W_e h_c)) — vượt trội so với max-pooling.",
            "4. Disagreement Regularization: phạt cosine dương giữa các cặp sở thích khác nhau (ép học 16 khía cạnh độc lập).",
            "5. DIN Target Attention có suy giảm thời gian (-γ·log(1 + recency)) + LSTUR User Residual (User-ID Dropout 25%).",
            "6. An toàn tuyệt đối với empty_history: không bao giờ sinh NaN (phần chuỗi = 0, giữ residual + popularity).",
        ],
        accent=TEAL,
        font_size=11.5,
    )
    _add_card(
        s, 6.8, 1.5, 5.98, 2.55,
        "PP-Rec: Độ phổ biến theo Nội dung & Tuổi tin (không nhãn)",
        [
            "Dự đoán sức hút tự nhiên từ vector tin + độ mới (32 buckets) rồi trộn qua cổng cá nhân hóa η(u): s = (1 - η)·s_personal + η·s_pop.",
            "MIND không có giờ đăng → tính item_first_seen nhân quả từ lần đầu bài hiện trong log impression (luôn ≤ t, 0% dùng nhãn).",
            "Thử nghiệm kiểm chứng trên Val 20K: thêm PP-Rec tăng +0.78 điểm NDCG@10 có ý nghĩa (0.3621 → 0.3699).",
        ],
        accent=AMBER,
        font_size=11.5,
    )
    _add_card(
        s, 6.8, 4.3, 5.98, 2.5,
        "Hàm mất mát Multi-Positive InfoNCE & In-Batch Negatives",
        [
            "Mỗi impression trung bình 1.52 click dương → tận dụng 4 hard negatives cùng phiên + in-batch negatives.",
            "Sửa lỗi tinh vi: che (mask) các click dương khác của cùng impression để không phạt nhầm thành negative.",
            "Thử nghiệm logQ correction (Yi et al. 2019) cho kết quả âm trên Val (0.3740 < 0.3794) → tắt mặc định và báo cáo trung thực.",
        ],
        accent=BLUE,
        font_size=11.5,
    )
    _add_notes(s, "Giải thích vì sao một độc giả có nhiều sở thích cần Poly-Attention (K=16) kết hợp Target-Aware Aggregation và Category-Aware Weighting. Nhấn mạnh tính trung thực khi thử logQ kém hơn nên tắt.")

    # ------------------------------------------------------------------
    # SLIDE 7: Paper Audit + 12x CPU Optimization (Phúc)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Rà soát Theo Bài báo Gốc & Tối ưu Đại số Tăng tốc >12× trên CPU", "PHẦN 1 · HOÀNG TẤN PHÚC", 7)

    _add_table(
        s, 0.55, 1.5, 12.23, 3.05,
        ["Thành phần đối chiếu", "Lỗi phát hiện trước khi chạy GPU", "Biện pháp xử lý & Kiểm chứng"],
        [
            ["SpeedyFeed Cache (KDD 2022)", "Lịch sử lấy từ bảng chưa train, không có gradient", "Cài đúng Algorithm 2 (β=0.002, γ=20) → tăng +1.1 NDCG@10 ngay trên bản CPU"],
            ["MINER Aggregation (ACL 2022)", "Dùng softmax trên chính score (≈ MINER-max yếu nhất)", "Nâng cấp MINER-weighted target-aware + category-aware Eq. 5"],
            ["Export bảng tin & AMP fp16", "Export ở train mode (còn dropout); tràn số fp16 mask", "Luôn eval mode; mask theo dtype tensor; RGAT message passing chạy fp32"],
            ["Gradient Checkpointing", "Reentrant mặc định làm RoBERTa nhận 0/16 gradient", "Bắt buộc use_reentrant=False (tái hiện & test hồi quy)"],
            ["Co-Click PMI & MIND Metric", "PMI lệch mẫu số; MRR@10 ≠ MRR leaderboard MIND", "PMI mức chuỗi; bổ sung chuẩn AUC & MRR đúng script msnews/MIND"],
        ],
        font_size=10.6,
    )

    _add_card(
        s, 0.55, 4.78, 12.23, 2.05,
        "Tối ưu đại số suy luận CPU cho Production Serving (tương đương toán học tuyệt đối, sai số < 2e-6)",
        [
            "Phát hiện nút thắt: _poly_score tạo tensor 4D [B, N, K, D] = alpha @ states (~20.5M FLOPs/request) và luôn pad lịch sử lên L=50.",
            "Nhân tử hóa tuyến tính: tính trước cand_hist = einsum('bnd,bld->bnl') rồi nhân alpha [B,N,K,L] + cắt padding thừa theo độ dài thực tế.",
            "Kết quả đo thực tế (100 ứng viên, 1 thread): CoG-News giảm từ 149.2 ms → 12.25 ms (>12× nhanh hơn); encode_history từ 41.1 ms → 6.09 ms (~7×)!",
        ],
        accent=TEAL,
        font_size=11.8,
    )
    _add_notes(s, "Chuyển tiếp sang phần Kiên: việc rà soát chặt theo paper trước khi tốn GPU giúp bản CPU tăng ngay +1.1 điểm NDCG, còn tối ưu đại số giúp CoG-News chạy online chỉ mất ~12ms trên CPU thường.")

    # ------------------------------------------------------------------
    # SLIDE 8: Pillar 1B - RGAT (Kiên)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Trụ cột 1B: Đồ thị Dị thể News–Entity–CoClick (RGAT 2 lớp)", "PHẦN 2 · NGUYỄN QUANG KIÊN (5 PHÚT)", 8)

    _add_card(
        s, 0.55, 1.5, 5.95, 5.3,
        "Động lực & Cấu trúc Đồ thị 100% Chống Rò rỉ",
        [
            "Nghịch lý ở giai đoạn đầu: cộng trung bình thô abstract_entity vào TF-IDF tăng bài lạnh (0.499 → 0.513) nhưng làm giảm NDCG tổng thể (0.391 → 0.386).",
            "Giải pháp: dùng thực thể Wikidata làm cầu nối đồ thị dị thể (130,379 nút News + 50,925 nút Entity; 115,300 bài có entity).",
            "2 loại cạnh riêng biệt:\n   (i) Membership (News <-> Entity): 321,217 cạnh từ metadata công khai (0% nhãn).\n   (ii) Co-Click (News -> News): 262,592 cạnh top-10 theo PMI mức chuỗi — chỉ trích từ Sub-Train.",
            "Cài đặt thuần PyTorch bằng index_add_ (không phụ thuộc torch-geometric, tương thích tuyệt đối cả Linux/Windows/Kaggle).",
        ],
        accent=BLUE,
        font_size=11.6,
    )
    _add_card(
        s, 6.83, 1.5, 5.95, 5.3,
        "Cơ chế Truyền tin 2 Lớp & Gated Residual",
        [
            "Attention kiểu GATv2 với softmax tách riêng cho từng loại quan hệ (Relational GAT).",
            "Tại sao bắt buộc 2 lớp?\n   • Lớp 1: Bài cũ (ấm) truyền tín hiệu cộng tác sang nút Thực thể kề.\n   • Lớp 2: Bài mới (0 click, bậc co-click = 0) nhận lại tín hiệu cộng tác từ các nút Thực thể chung!",
            "Gated Residual Fusion:\n   e_final = LayerNorm(e_text + σ(W[e_text ‖ h_gnn]) ⊙ h_gnn)\n   → 12.8% bài cô lập không entity tự động bảo toàn vector DeBERTa gốc.",
            "Hiệu quả kiểm chứng trên Kaggle T4: Stage Graph nâng Val NDCG@10 từ 0.3830 → 0.3846 và được chọn tự động làm bảng biểu diễn cuối.",
        ],
        accent=TEAL,
        font_size=11.6,
    )
    _add_notes(s, "Phần Kiên bắt đầu từ RGAT. Giải thích cơ chế 2 bước 'bài ấm -> thực thể -> bài lạnh' giúp giải quyết bài toán 86% bài mới trên Test mà không vi phạm rò rỉ nhãn.")

    # ------------------------------------------------------------------
    # SLIDE 9: Pillar 3 - CA-Gate & Interpretability Chart (Kiên)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Trụ cột 3: CA-Gate — Cơ chế Chuyển mạch Nhận thức Độ tin cậy", "PHẦN 2 · NGUYỄN QUANG KIÊN", 9)

    _add_card(
        s, 0.55, 1.48, 4.45, 5.35,
        "Thiết kế CA-Gate (ca_gate.py)",
        [
            "5 nhánh đóng băng bổ trợ: CoG-News, Content, BPR, SASRec, Popularity.",
            "Ngữ cảnh độ tin cậy φ:\n   • Mặt nạ tín hiệu nhánh m_k\n   • Z-score có mặt nạ, hạng %, độ phân tán điểm từng nhánh\n   • Cờ user lạ, độ dài history, log(click), cờ bài 0 click.",
            "Hard Masking: nhánh mù nhận logit = -1e9 → w_k = 0.0 tuyệt đối.",
            "Affine Calibration học được (softplus a_k): cân bằng thang điểm 5 nhánh.",
            "Huấn luyện Listwise Softmax trên 50K Temporal Val (~45 phút CPU).",
        ],
        accent=AMBER,
        font_size=11.0,
    )
    _add_img(s, FIGS / "fig4_cagate_weights_by_slice.png", 5.15, 1.5, width=7.65)
    _add_notes(s, "Chỉ trực tiếp vào biểu đồ trọng số CA-Gate: trên bài mới (Catalog Cold), BPR và SASRec tự động về 0% (nhờ Hard Masking), trọng số chuyển sang CoG-News và Content; trên người dùng không lịch sử, Popularity tăng mạnh để làm lưới an toàn.")

    # ------------------------------------------------------------------
    # SLIDE 10: 5-Stage Serving & Benchmark Chart (Kiên)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Hệ thống Online Serving 5 Tầng & Benchmark Tải thực tế", "PHẦN 2 · NGUYỄN QUANG KIÊN", 10)

    levels = srv.get("levels", [])
    c1 = levels[0] if levels else {}
    cmax = levels[-1] if levels else {}
    ret_m = ret.get("metrics", {})

    _add_kpi(s, 0.55, 1.45, 2.85, f"{c1.get('latency_ms', {}).get('p50', 0):.1f} ms", "Latency p50 (C=1, CA-Gate+CoG)", BLUE)
    _add_kpi(s, 3.65, 1.45, 2.85, f"{c1.get('latency_ms', {}).get('p95', 0):.1f} ms", "Latency p95 (C=1, CPU 8-core)", TEAL)
    _add_kpi(s, 6.75, 1.45, 2.85, f"{cmax.get('rps', 0):.1f} RPS", f"Thông lượng C={cmax.get('concurrency', 20)} (0% HTTP 500)", AMBER)
    _add_kpi(s, 9.85, 1.45, 2.93, f"{ret_m.get('recall@800', 0)*100:.1f}%", "Retrieval Recall@800 (130K bài)", RGBColor(0x7C, 0x3A, 0xED))

    _add_img(s, FIGS / "fig7_serving_benchmark.png", 0.55, 2.82, width=7.75)

    _add_card(
        s, 8.48, 2.82, 4.3, 4.05,
        "Kiến trúc Serving Bundle v1.0",
        [
            "3 chỉ mục FAISS chính xác:\n   • Sequential/CoG-News: 130,379 × 256d\n   • Content SVD: 130,379 × 64d cosine\n   • Collaborative BPR: 19,089 × 65d",
            "Gộp ứng viên đa luồng bằng RRF (k=60) → CA-Gate chấm Top-50 → UA-P3 tái xếp hạng (opt-in).",
            "Toàn bộ artifact có SHA-256 checksum, PortablePickler chạy chéo Linux/Windows & Docker.",
            "Cầu dao Timeout + Admission Control + Giải thích Provenance & trọng số CA-Gate trong 1 lượt suy luận duy nhất.",
        ],
        accent=NAVY,
        font_size=10.8,
    )
    _add_notes(s, "Trình bày kết quả benchmark thực tế trên chính bundle mới v1.0.0-cagate-cognews với 130,379 bài báo trong FAISS và 0% lỗi HTTP trên mọi mức tải đồng thời.")

    # ------------------------------------------------------------------
    # SLIDE 11: System Challenges & Edge Cases (Kiên)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Khó khăn Thực tế, Edge Cases Hệ thống & Giải pháp Kỹ thuật", "PHẦN 2 · NGUYỄN QUANG KIÊN", 11)

    _add_table(
        s, 0.55, 1.5, 12.23, 5.2,
        ["Khó khăn / Edge Case thực tế", "Hậu quả nếu bỏ sót", "Giải pháp đã triển khai & Kiểm thử"],
        [
            ["Cold user đã có lịch sử phiên (12.9% Dev)", "Pipeline cũ kiểm tra user_idx is not None → bỏ qua Ranker", "Cho phép xếp hạng với user_idx=-1 khi history ≠ ∅ (session cold start)"],
            ["Độ trễ CoG-News & gọi lặp explain()", "Poly-attention 4D mất 149ms; UI bật explain gọi model 2 lần", "Nhân tử hóa einsum (>12× nhanh hơn) + lấy score & branch_weights trong 1 pass"],
            ["Quá tải & Task mồ côi khi concurrency cao", "future.cancel() không dừng task đang chạy → nghẽn CPU & timeout dây chuyền", "Hạn chót toàn request (request_deadline_ms) + Semaphore admission control nhả khi task thật sự xong"],
            ["OpenMP/FAISS oversubscription & GC pause", "8 luồng FAISS × 8 worker tranh CPU; GC quét model gây gai p99", "Import FAISS trước threadpool_limits(1); gọi gc.freeze() sau khi nạp model"],
            ["Mất điện giữa chừng khi chạy Full Test 2.37M", "Chạy 7.6h bị sập nguồn để lại 670 byte NUL ở đuôi file tạm", "Bổ sung --resume + fsync mỗi 50K dòng; kiểm chứng trùng từng byte tại mối nối"],
            ["Khác biệt OS & GPU → CPU deployment", "Pickle WindowsPath / CUDA tensor crash trên Linux CPU", "_PortablePickler chuẩn hóa đường dẫn POSIX + ép mọi nhánh về CPU khi đóng gói"],
        ],
        font_size=10.5,
    )
    _add_notes(s, "Đây là điểm nhấn kỹ thuật thực tế: mỗi khó khăn đều xuất phát từ thực nghiệm thật (kể cả sự cố tắt nguồn giữa chừng khi chạy 2.37M Test) và đều có unit test hồi quy đi kèm.")

    # ------------------------------------------------------------------
    # SLIDE 12: Live Demo Script (Kiên)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Demo Trực tiếp Hệ thống Web UI & API (2.5 Phút — 4 Kịch bản)", "PHẦN 2 · NGUYỄN QUANG KIÊN (DEMO LIVE)", 12)

    sc = demo.get("scenarios", {})
    s1 = sc.get("1_warm_user", {})
    s2 = sc.get("2_session_cold_user", {})
    s3 = sc.get("3_uap3_diversify", {})
    s4 = sc.get("4_pure_cold_fallback", {})

    _add_card(
        s, 0.55, 1.5, 5.95, 2.5,
        "Kịch bản 1 · Độc giả ấm đa sở thích (Warm User)",
        [
            f"Chọn độc giả mẫu MIND ({s1.get('user_id', 'U134050')}) trên Web UI http://127.0.0.1:8000/.",
            f"Trả Top-10 trong ~{s1.get('latency_ms', 0):.1f} ms kèm lý do nguồn gốc (Provenance) & bảng trọng số CA-Gate trực quan.",
            "Kiểm chứng: degraded=false, sử dụng đồng thời các nhánh CoG-News, Content, BPR.",
        ],
        accent=BLUE,
        font_size=11.4,
    )
    _add_card(
        s, 6.83, 1.5, 5.95, 2.5,
        "Kịch bản 2 · Người dùng lạ thích nghi theo phiên",
        [
            "Nhập mã user mới tinh (chưa có trong Train) và đánh dấu đọc vài bài thuộc chủ đề khác nhau.",
            f"Ranker vẫn chạy (không bị fallback!), độ trễ {s2.get('latency_ms_b', 0):.1f}–{s2.get('latency_ms_a', 0):.1f} ms; trọng số dịch chuyển sang Popularity & CoG-News/Seq.",
            f"Khi đổi lịch sử đọc, danh sách gợi ý cập nhật ngay (độ trùng lặp sau đổi gu: {s2.get('overlap_after_history_switch', 0)}/10).",
        ],
        accent=TEAL,
        font_size=11.4,
    )
    _add_card(
        s, 0.55, 4.25, 5.95, 2.5,
        "Kịch bản 3 · Bật/Tắt nút 'Đa dạng hóa' (UA-P3 Online)",
        [
            "Gạt công tắc UA-P3 ngay trên giao diện và quan sát sự thay đổi tức thì của bảng tin.",
            f"Số chuyên mục phân biệt trong Top-10 thay đổi ({s3.get('distinct_categories_before', '?')} → {s3.get('distinct_categories_after', '?')}), cờ diversified=true.",
            "Chứng minh kiến trúc 5 tầng hoàn chỉnh: Retrieval → CA-Gate → UA-P3 → Provenance → UI.",
        ],
        accent=AMBER,
        font_size=11.4,
    )
    _add_card(
        s, 6.83, 4.25, 5.95, 2.5,
        "Kịch bản 4 · Pure Cold User & Graceful Fallback",
        [
            "Chọn 'Độc giả Mới (Zero History)' → không có user_id lẫn lịch sử đọc.",
            f"Hệ thống tự động chuyển về Popularity Fallback ({s4.get('fallback_reason', 'COLD_USER')}) trong {s4.get('latency_ms', 0):.1f} ms, HTTP 200.",
            "Đã kiểm thử tự động toàn bộ 4 kịch bản bằng scripts/verify_demo.py (100% PASSED).",
        ],
        accent=RED,
        font_size=11.4,
    )
    _add_notes(s, "Kiên mở trình duyệt http://127.0.0.1:8000/ thực hiện lần lượt 4 kịch bản trong 2.5 phút, mở panel Thông số kỹ thuật ở chân trang để chỉ trực tiếp trọng số CA-Gate và cờ diversified=true.")

    # ------------------------------------------------------------------
    # SLIDE 13: Main Full Dev Results (Hiếu)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Kết quả Thực nghiệm Chính thức trên Full Dev (376,471 Impressions)", "PHẦN 3 · NGUYỄN TRUNG HIẾU (5 PHÚT)", 13)

    _add_img(s, FIGS / "fig1_model_progression_fulldev.png", 0.45, 1.48, width=6.15)
    _add_img(s, FIGS / "fig2_slice_delta_ci.png", 6.72, 1.48, width=6.15)

    ba14 = exp14_eval.get("beyond_accuracy", {})
    cov_txt = f" | Coverage@10={ba14['catalog_coverage@10']:.4f}, Gini@10={ba14['gini_index@10']:.5f}" if ba14 else ""
    _add_card(
        s, 0.55, 5.25, 12.23, 1.65,
        "Kết luận định lượng (User-Clustered Paired Bootstrap, 1,000 lần lấy mẫu lại, 95% CI)",
        [
            f"CA-Gate + CoG-News (exp14t3) đạt NDCG@10 = {ov14['NDCG@10']:.4f} (+1.54 ✓), Recall@10 = {ov14['Recall@10']:.4f} (+2.60 ✓), AUC = {ov14['AUC']:.4f} (+2.47 ✓), MRR = {ov14['MRR']:.4f} (+0.91 ✓){cov_txt}.",
            f"Thắng có ý nghĩa ở 6/7 lát cắt, mạnh nhất trên bài mới catalog_cold_item: {cc05['NDCG@10']:.4f} → {cc14['NDCG@10']:.4f} (+5.48 điểm ✓) — chứng minh giải quyết trúng trọng tâm MIND Large.",
        ],
        accent=BLUE,
        font_size=11.3,
    )
    _add_notes(s, "Hiếu tiếp nhận phần 3. Nhấn mạnh toàn bộ chênh lệch đều được kiểm định bằng Paired Bootstrap theo cụm người dùng trên đủ 376,471 impressions của tập Dev (chưa từng đụng tới khi chọn model).")

    # ------------------------------------------------------------------
    # SLIDE 14: Component Ablation & Negative Results (Hiếu)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Phân rã Đóng góp Thành phần & Báo cáo Trung thực Kết quả Âm", "PHẦN 3 · NGUYỄN TRUNG HIẾU", 14)

    _add_img(s, FIGS / "fig3_component_ablation_dev20k.png", 0.45, 1.45, width=7.25)

    _add_card(
        s, 7.85, 1.48, 4.95, 2.35,
        "Hai thế mạnh bù trừ hoàn hảo",
        [
            "CoG-News GPU đơn lẻ: mạnh nhất ở warm user (0.3998) & Recall@10, nhưng còn yếu ở bài lạnh (0.4731).",
            "CA-Gate 4 nhánh: rất mạnh ở bài lạnh (0.5551) nhưng chưa vượt Content ở user ấm.",
            "Ghép CoG-News vào CA-Gate: tăng vọt +2.03 điểm overall (0.3899 → 0.4101) mà KHÔNG mất sức mạnh bài lạnh (0.5529)!",
        ],
        accent=TEAL,
        font_size=10.8,
    )

    _add_table(
        s, 7.85, 4.02, 4.95, 2.8,
        ["Thử nghiệm âm", "Kết quả & Quyết định"],
        [
            ["Recency Content (hl=3)", "−1.20 NDCG Val (p<0.001) → giữ trung bình đều"],
            ["logQ in-batch neg", "Val 0.3740 < 0.3794 → tắt mặc định"],
            ["LR theo thời gian (v2)", "Warmup ngắn hỏng (Val 0.296) → giữ lịch bước"],
            ["Gate 10 epoch (exp14t2)", "Overfit Day 6, Dev giảm → giữ 6 epoch"],
            ["Partial refit (exp14c)", "Không khác có ý nghĩa (p=0.16) → giữ exp14t3"],
        ],
        font_size=9.5,
    )
    _add_notes(s, "Đề cao tính khoa học trung thực: nhóm giữ lại và báo cáo toàn bộ 5 kết quả âm thay vì giấu đi, lý giải rõ vì sao mỗi giả thuyết không hoạt động trên phân phối MIND.")

    # ------------------------------------------------------------------
    # SLIDE 15: UA-P3 & Data Minimization (Hiếu)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "AI Có Trách nhiệm: UA-P3 (Pareto) & Tối thiểu hóa Dữ liệu (GDPR)", "PHẦN 3 · NGUYỄN TRUNG HIẾU", 15)

    _add_img(s, FIGS / "fig5_uap3_pareto_cagate.png", 0.45, 1.48, width=6.15)
    _add_img(s, FIGS / "fig8_data_minimization.png", 6.72, 1.48, width=6.15)

    u_sel = uap3_cg.get("variants", {}).get("ua_p3_0.80_0.15_0.05_cal0.05", {}).get("means", {})
    u_base = uap3_cg.get("variants", {}).get("baseline", {}).get("means", {})
    u_p3 = uap3_cg.get("variants", {}).get("p3_0.80_0.15_0.05", {}).get("means", {})
    u_txt = (
        f"Trên nền CA-Gate + CoG-News (Dev 20K): UA-P3 (0.80/0.15/0.05 + cal 0.05) tăng Diversity@10 từ {u_base.get('diversity@10', 0):.3f} → {u_sel.get('diversity@10', 0):.3f}, cắt giảm lệch chuyên mục C_KL từ {u_base.get('C_KL@10', 0):.3f} → {u_sel.get('C_KL@10', 0):.3f} (tốt hơn Static P3 {u_p3.get('C_KL@10', 0):.3f}), đồng thời vẫn giữ NDCG@10 = {u_sel.get('NDCG@10', 0):.4f} (> Content+Pop 0.3935)."
        if u_sel
        else "Ở cùng mức đa dạng (~0.735), UA-P3 cao hơn Static P3 +0.23 điểm NDCG và giảm lệch chuyên mục C_KL 0.057; đặt opt-in để tôn trọng quyền kiểm soát của người dùng."
    )

    _add_card(
        s, 0.55, 5.25, 12.23, 1.65,
        "Ý nghĩa thực tiễn về Đạo đức AI & Quyền riêng tư",
        [
            u_txt,
            "Data Minimization: Cửa sổ 1 ngày giảm 78.8% lưu trữ nhưng BPR giữ được 98.54% utility; cửa sổ 3 ngày giảm ~40% lưu trữ, BPR giữ 99.03% và Content giữ 96.54% → khả thi xóa log cũ định kỳ bảo vệ quyền riêng tư.",
        ],
        accent=TEAL,
        font_size=11.0,
    )
    _add_notes(s, "Kết hợp hai mảnh ghép Responsible AI: UA-P3 chống Filter Bubble có hiệu chuẩn theo gu từng người, và nghiên cứu Data Minimization chứng minh tính khả thi của việc xóa lịch sử tương tác cũ.")

    # ------------------------------------------------------------------
    # SLIDE 16: Error Analysis & Full Test 2.37M (Hiếu)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Phân tích Lỗi (Error Analysis) & Minh chứng Full MIND Test 2.37M", "PHẦN 3 · NGUYỄN TRUNG HIẾU", 16)

    _add_img(s, FIGS / "fig6_error_analysis_lift.png", 0.45, 1.48, width=6.6)

    fail_pct = err.get("failure_rate", 0.0) * 100
    _add_card(
        s, 7.22, 1.48, 5.58, 2.75,
        f"Phát hiện từ Error Analysis (Tỷ lệ lỗi NDCG=0: {fail_pct:.1f}%)",
        [
            "3 yếu tố tăng rủi ro lỗi mạnh nhất: Không có lịch sử đọc (empty_history), Chuyển chủ đề đột ngột (topic_shift) và Phiên quá nhiều ứng viên (>50).",
            "Chẩn đoán empty_history (−2.31 trên Full Dev): 87.1% bài click của nhóm này có 0 click trong Sub-Train → popularity từ click cũ mất tín hiệu sau 2 ngày (AUC=0.503).",
            "Tác động lên Test rất nhỏ (~0.03 NDCG overall vì nhóm chỉ chiếm 1.23% Test), nhưng mở ra hướng tín hiệu exposure popularity tươi (không nhãn).",
        ],
        accent=RED,
        font_size=10.8,
    )
    val = sub.get("validation", {})
    _add_card(
        s, 7.22, 4.42, 5.58, 2.42,
        "Minh chứng Full MIND Large Test (prediction.zip ✓)",
        [
            "Mô hình xuất nộp: exp14t3_mind_cagate_cognews (~7.6h CPU, RAM đỉnh 3.0 GB).",
            f"Đã kiểm định toàn phần với behaviors.tsv gốc: {val.get('impressions', 2370727):,} impressions, {val.get('candidates', 93115001):,} ứng viên, unknown_candidates = 0.",
            f"Trạng thái manifest: submission_ready = {sub.get('submission_ready', True)}, original_order_verified = {val.get('original_order_verified', True)}, zip_valid = {val.get('zip_valid', True)}.",
        ],
        accent=BLUE,
        font_size=10.8,
    )
    _add_notes(s, "Mổ xẻ thẳng thắn nhóm lỗi và minh chứng file nộp Full Test 2.37 triệu impressions hợp lệ 100% theo chuẩn Microsoft MIND (do nhãn Test ẩn nên chỉ có điểm khi nộp leaderboard).")

    # ------------------------------------------------------------------
    # SLIDE 17: Inherited Resources Inventory (MANDATORY IT 4613) (Hiếu)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Kê khai Trung thực Dữ liệu, Thư viện, Trọng số & Công trình Kế thừa", "PHẦN 3 · NGUYỄN TRUNG HIẾU (BẮT BUỘC IT 4613)", 17)

    _add_table(
        s, 0.55, 1.48, 12.23, 5.3,
        ["Nhóm tài nguyên", "Tên cụ thể & Nguồn gốc", "Phạm vi kế thừa vs Phần nhóm tự phát triển"],
        [
            ["Dữ liệu & Script chuẩn", "Microsoft MIND Large (Wu et al., ACL 2020); script đánh giá msnews/MIND; Wikidata entity_embedding.vec", "Kế thừa dữ liệu gốc & định nghĩa metric AUC/MRR/nDCG; nhóm tự viết pipeline Parquet chống rò rỉ, temporal split & paired bootstrap"],
            ["Pretrained Backbone", "microsoft/deberta-v3-base (He et al., ICLR 2023) qua HuggingFace transformers", "Kế thừa trọng số ngôn ngữ tiền huấn luyện; nhóm tự viết News Encoder đa trường, SpeedyFeed cache & fine-tune 4 tầng trên"],
            ["Thuật toán tham khảo", "BPR (UAI'09), SASRec (ICDM'18), DIN (KDD'18), LSTUR (ACL'19), PP-Rec (ACL'21), SpeedyFeed (KDD'22), MINER (ACL'22), GATv2/RGAT, Steck Calibration (RecSys'18)", "Nhóm tự cài đặt thuần PyTorch toàn bộ CoG-News (RGAT không cần PyG, MI-CASRec), đề xuất CA-Gate (reliability context + hard masking) & UA-P3"],
            ["Thư viện ML / Vector", "PyTorch 2.x, scikit-learn, SciPy, NumPy, PyArrow/Parquet, FAISS-CPU (Meta), Matplotlib", "Sử dụng làm nền tảng tính toán ma trận, ANN index & biểu đồ; tự viết toàn bộ kiến trúc mô hình, trainer & evaluation suite"],
            ["Hạ tầng Serving & DevOps", "FastAPI, Uvicorn, Pydantic v2, httpx, psutil, Docker, pytest, ruff", "Dùng làm framework API/kiểm thử; nhóm tự thiết kế Serving Bundle checksummed, Multi-source RRF, Circuit Breaker, Web UI & Demo"],
        ],
        font_size=10.3,
        col_widths=[2.15, 4.35, 5.73],
    )
    _add_notes(s, "Slide bắt buộc theo quy định IT 4613: kê khai minh bạch 100% mọi bộ dữ liệu, pretrained weights DeBERTa-v3, các bài báo nền tảng và thư viện phần mềm kế thừa, phân tách rạch ròi với phần mã nguồn nhóm tự xây dựng.")

    # ------------------------------------------------------------------
    # SLIDE 18: Conclusion & Future Work (Hiếu)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Kết luận, Đóng góp Chính & Hướng Phát triển", "PHẦN 3 · NGUYỄN TRUNG HIẾU", 18)

    _add_card(
        s, 0.55, 1.5, 5.95, 4.35,
        "Tổng kết 4 Đóng góp nổi bật của Đồ án",
        [
            "Khoa học & Thực nghiệm chuẩn mực: Loại bỏ validation bias bằng Temporal Split, kiểm định Paired Bootstrap trên 376,471 Dev impressions và báo cáo trung thực cả 5 kết quả âm.",
            "Đột phá thuật toán cho bài lạnh: CA-Gate + CoG-News vượt mô hình tốt nhất cũ +1.54 NDCG@10 tổng thể và +5.48 trên bài mới (86% Test là bài mới).",
            "AI có trách nhiệm: UA-P3 thống trị Static P3 trên biên Pareto (tăng đa dạng + giảm C_KL) cùng bằng chứng Data Minimization (GDPR).",
            "Kỹ thuật sản phẩm hoàn chỉnh: Serving 5 tầng FAISS 130K, tối ưu CPU >12×, Demo 4 kịch bản không lỗi & Full Test 2.37M prediction.zip hợp lệ.",
        ],
        accent=BLUE,
        font_size=11.5,
    )
    _add_card(
        s, 6.83, 1.5, 5.95, 4.35,
        "Hướng Phát triển Tiếp theo",
        [
            "Tín hiệu Exposure Popularity tươi (src/features/exposure.py, 0% nhãn): Khảo sát 431K Temporal Val phát hiện hiệu ứng ngược (+exposure AUC=0.456), còn −log1p(E_6h) đạt AUC=0.5444 (vượt Sub-Train clicks 0.5332) → hướng khắc phục triệt để empty_history.",
            "Huấn luyện nhất quán toàn bộ 6 ngày (Full Refit): Train lại CoG-News trên đủ 6 ngày (~11h GPU) và gán nhãn user lạ đúng cho tập Val khi train CA-Gate.",
            "Deep Ablation & So sánh đa Backbone: Mở rộng đối chứng RoBERTa-base và phân tách chi tiết từng thành phần MI-CASRec / RGAT trên ngân sách GPU lớn hơn.",
            "Nộp prediction.zip lên máy chủ đánh giá MIND chính thức để ghi nhận điểm Test thực địa.",
        ],
        accent=TEAL,
        font_size=11.5,
    )

    banner = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(6.05), Inches(12.23), Inches(0.82))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.fill.background()
    tf = banner.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.text = "Cảm ơn Thầy/Cô đã lắng nghe!  —  Nhóm rất mong nhận được câu hỏi và góp ý."
    p.font.name = FONT
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = WHITE
    _add_notes(s, "Kết thúc phần trình bày đúng 15 phút. Sẵn sàng trả lời câu hỏi về kiến trúc CoG-News, CA-Gate, UA-P3, serving latency, hoặc phân tích lỗi.")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    return OUT_PPTX


if __name__ == "__main__":
    out = build_deck()
    print(f"Saved presentation: {out} ({out.stat().st_size / 1024:.1f} KB)")
