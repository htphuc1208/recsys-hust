"""Build the 18-slide (14 Main + 4 Backup) Stanford/MIT Assertion-Evidence English deck on the HUST template.

Uses ``hust_powerpoint_template_part01.pptx`` directly for official HUST branding & slide masters,
inserts 300-DPI publication figures from ``reports/figures/presentation_en/``, enforces strict
60-30-10 visual discipline (White #FFFFFF + Charcoal #1A1A1A + HUST Crimson Red #CD1628) and a
strict >= 14 pt typography floor across all text elements.

Output:
    ``reports/IT4613_Presentation_RecSys_HUST_EN.pptx``

Run with:
    uv run --with python-pptx --with pillow python scripts/build_presentation_stanford.py
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "hust_powerpoint_template_part01.pptx"
FIGS = ROOT / "reports" / "figures" / "presentation_en"
OUT_PPTX = ROOT / "reports" / "IT4613_Presentation_RecSys_HUST_EN.pptx"

# Strict 60-30-10 HUST Academic Palette
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_BG = RGBColor(0xF8, 0xF9, 0xFA)
TEXT_DARK = RGBColor(0x1A, 0x1A, 0x1A)
SLATE = RGBColor(0x4A, 0x55, 0x68)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BORDER = RGBColor(0xE2, 0xE8, 0xF0)
BORDER_DARK = RGBColor(0xCB, 0xD5, 0xE1)
HUST_RED = RGBColor(0xCD, 0x16, 0x28)
HUST_DEEP = RGBColor(0xBA, 0x1F, 0x24)
HUST_TINT = RGBColor(0xFD, 0xEC, 0xEE)

FONT = "Noto Sans"


def _load_json(rel: str) -> dict[str, Any]:
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _extract_hust_logo() -> bytes:
    with zipfile.ZipFile(TEMPLATE) as z:
        return z.read("ppt/media/image13.png")


def _clear_template_slides(prs: Presentation) -> None:
    """Remove all sample slides from the HUST template while preserving masters & layouts."""
    sld_id_lst = prs.slides._sldIdLst
    for sld_id in list(sld_id_lst):
        r_id = sld_id.rId
        prs.part.drop_rel(r_id)
        sld_id_lst.remove(sld_id)


def _new_clean_slide(prs: Presentation, layout_idx: int):
    """Add a slide from a HUST template layout and strip unused empty placeholders."""
    slide = prs.slides.add_slide(prs.slide_layouts[layout_idx])
    for ph in list(slide.placeholders):
        el = ph._element
        el.getparent().remove(el)
    return slide


def _set_cell_margins(cell, left: float = 0.08, right: float = 0.08, top: float = 0.04, bottom: float = 0.04) -> None:
    cell.margin_left = Inches(left)
    cell.margin_right = Inches(right)
    cell.margin_top = Inches(top)
    cell.margin_bottom = Inches(bottom)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE


def _set_cell_border(cell, bottom_hex: str = "E2E8F0", bottom_pt: float = 0.75, top_hex: str | None = None, top_pt: float = 1.0) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("lnL", "lnR", "lnT", "lnB"):
        existing = tcPr.find(qn(f"a:{tag}"))
        if existing is not None:
            tcPr.remove(existing)
    # No vertical borders (clean booktabs look)
    for side in ("lnL", "lnR"):
        ln = OxmlElement(f"a:{side}")
        noFill = OxmlElement("a:noFill")
        ln.append(noFill)
        tcPr.append(ln)
    if top_hex:
        lnT = OxmlElement("a:lnT")
        lnT.set("w", str(int(top_pt * 12700)))
        sf = OxmlElement("a:solidFill")
        clr = OxmlElement("a:srgbClr")
        clr.set("val", top_hex)
        sf.append(clr)
        lnT.append(sf)
        tcPr.append(lnT)
    else:
        lnT = OxmlElement("a:lnT")
        lnT.append(OxmlElement("a:noFill"))
        tcPr.append(lnT)
    lnB = OxmlElement("a:lnB")
    lnB.set("w", str(int(bottom_pt * 12700)))
    sf = OxmlElement("a:solidFill")
    clr = OxmlElement("a:srgbClr")
    clr.set("val", bottom_hex)
    sf.append(clr)
    lnB.append(sf)
    tcPr.append(lnB)


def _add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 15.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = TEXT_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.text = text
    p.font.name = FONT
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.italic = italic
    p.font.color.rgb = color
    return tb


def _add_header(
    slide,
    assertion: str,
    eyebrow: str,
    page_label: str,
    is_backup: bool = False,
) -> None:
    # Eyebrow section label (14 pt — strict >= 14pt floor)
    _add_textbox(
        slide, 0.50, 0.14, 9.8, 0.30,
        eyebrow, font_size=14.0, bold=True,
        color=SLATE if is_backup else HUST_RED,
    )
    if is_backup:
        pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.85), Inches(0.14), Inches(1.98), Inches(0.32))
        pill.fill.solid()
        pill.fill.fore_color.rgb = SOFT_BG
        pill.line.color.rgb = SLATE
        pill.line.width = Pt(1.0)
        tf = pill.text_frame
        tf.margin_left = Inches(0.06)
        tf.margin_right = Inches(0.06)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.text = page_label
        p.font.name = FONT
        p.font.size = Pt(14.0)
        p.font.bold = True
        p.font.color.rgb = SLATE

    # Assertion Title (22 pt bold, crisp 2-line budget)
    tb = _add_textbox(
        slide, 0.50, 0.44, 12.33, 0.86,
        assertion, font_size=21.5, bold=True, color=TEXT_DARK,
    )
    tb.text_frame.paragraphs[0].line_spacing = 1.12

    # Clean hairline rule + HUST crimson left accent bar
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(1.34), Inches(12.33), Inches(0.02))
    rule.fill.solid()
    rule.fill.fore_color.rgb = BORDER
    rule.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(1.32), Inches(1.55), Inches(0.055))
    accent.fill.solid()
    accent.fill.fore_color.rgb = SLATE if is_backup else HUST_RED
    accent.line.fill.background()

    # Crisp white slide counter on the HUST crimson bottom footer bar (y = 6.99")
    _add_textbox(
        slide, 10.70, 6.99, 2.15, 0.36,
        page_label, font_size=14.0, bold=True, color=WHITE, align=PP_ALIGN.RIGHT,
    )


def _add_img_fit(
    slide,
    path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    center_h: bool = True,
    center_v: bool = True,
) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required presentation asset: {path}")
    with Image.open(path) as im:
        pw, ph = im.size
    aspect = pw / ph
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    x = left + (max_w - w) / 2.0 if center_h else left
    y = top + (max_h - h) / 2.0 if center_v else top
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    bullets: list[str],
    accent: RGBColor = HUST_RED,
    fill: RGBColor = WHITE,
    heading_size: float = 15.5,
    body_size: float = 14.2,
    border: RGBColor = BORDER_DARK,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = fill
    card.line.color.rgb = border
    card.line.width = Pt(1.0)

    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.08), Inches(height)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.18), Inches(top + 0.10), Inches(width - 0.28), Inches(height - 0.18)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = FONT
    p0.font.size = Pt(heading_size)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(5)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = FONT
        p.font.size = Pt(body_size)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(4)
        p.line_spacing = 1.12


def _add_booktabs_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    font_size: float = 14.0,
    highlight_row: int | None = None,
    right_align_cols: set[int] | None = None,
) -> None:
    right_align_cols = right_align_cols or set()
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = shape.table
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Inches(w)

    # Header row (Charcoal academic header)
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = TEXT_DARK
        _set_cell_margins(cell, left=0.07, right=0.07, top=0.05, bottom=0.05)
        _set_cell_border(cell, bottom_hex="1A1A1A", bottom_pt=1.5, top_hex="1A1A1A", top_pt=1.5)
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.RIGHT if j in right_align_cols else PP_ALIGN.LEFT

    # Body rows
    for i, row in enumerate(rows):
        is_hl = highlight_row is not None and i == highlight_row
        is_last = i == len(rows) - 1
        bg = HUST_TINT if is_hl else (WHITE if i % 2 == 0 else SOFT_BG)
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            _set_cell_margins(cell, left=0.07, right=0.07, top=0.04, bottom=0.04)
            _set_cell_border(
                cell,
                bottom_hex="1A1A1A" if is_last else "E2E8F0",
                bottom_pt=1.5 if is_last else 0.6,
            )
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = FONT
            p.font.size = Pt(font_size)
            p.font.bold = is_hl or j == 0
            p.font.color.rgb = HUST_RED if is_hl else TEXT_DARK
            p.alignment = PP_ALIGN.RIGHT if j in right_align_cols else PP_ALIGN.LEFT


def _add_kpi_pill(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    accent: RGBColor = HUST_RED,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = BORDER_DARK
    box.line.width = Pt(1.0)

    top_bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.07)
    )
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = accent
    top_bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.08), Inches(top + 0.14), Inches(width - 0.16), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = value
    p1.font.name = FONT
    p1.font.size = Pt(26.0)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.text = label
    p2.font.name = FONT
    p2.font.size = Pt(14.0)
    p2.font.color.rgb = SLATE
    p2.space_before = Pt(3)


def _add_strip(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    fill: RGBColor = SOFT_BG,
    border: RGBColor = BORDER_DARK,
    text_color: RGBColor = TEXT_DARK,
    font_size: float = 14.5,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.CENTER,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.adjustments[0] = 0.12
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = border
    box.line.width = Pt(1.0)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    p.text = text
    p.font.name = FONT
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = text_color


def build_deck() -> Path:
    full_cmp = _load_json("reports/metrics/compare_fulldev_cagate_cognews_vs_content.json")
    demo = _load_json("reports/benchmarks/demo_verification.json")
    sub = _load_json("reports/submissions/mind_large/test/exp14t3_mind_cagate_cognews/submission_manifest.json")

    ov14 = full_cmp["slices"]["overall"]["means"]["cagate_cognews_exp14t3"]
    ov05 = full_cmp["slices"]["overall"]["means"]["content_pop_exp05b"]
    cc14 = full_cmp["slices"]["catalog_cold_item"]["means"]["cagate_cognews_exp14t3"]
    cc05 = full_cmp["slices"]["catalog_cold_item"]["means"]["content_pop_exp05b"]

    hust_logo_bytes = _extract_hust_logo()
    prs = Presentation(str(TEMPLATE))
    _clear_template_slides(prs)

    # Template layout indices verified from hust_powerpoint_template_part01.pptx:
    # Layout 1 = Title and Content (pure white + skyline top-right + wave bottom-right)
    # Layout 4 = Comparison (pure white body + crisp #CD1628 HUST bottom bar)
    # Layout 7 = 2_Comparison (pure white body + crisp #CD1628 full bilingual HUST bottom bar)
    LAY_COVER = 1
    LAY_CONTENT_A = 7
    LAY_CONTENT_B = 4

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s = _new_clean_slide(prs, LAY_COVER)
    s.shapes.add_picture(io.BytesIO(hust_logo_bytes), Inches(0.55), Inches(0.38), width=Inches(3.65))

    _add_textbox(
        s, 0.55, 1.62, 10.5, 0.34,
        "IT 4613 · RECOMMENDER SYSTEMS FINAL DEFENSE",
        font_size=14.5, bold=True, color=HUST_RED,
    )
    _add_textbox(
        s, 0.55, 1.98, 10.8, 0.78,
        "CoG-News + CA-Gate + UA-P3",
        font_size=36.0, bold=True, color=TEXT_DARK,
    )
    _add_textbox(
        s, 0.55, 2.74, 10.2, 0.88,
        "Cold-Aware Multi-Interest News Recommendation, Reliability Gating & Responsible Serving on Microsoft MIND Large",
        font_size=19.5, color=SLATE,
    )

    # 4 Opaque KPI Pills (balanced 2-line labels, zero orphan words)
    _add_kpi_pill(s, 0.55, 3.88, 2.90, 1.24, f"{ov14['NDCG@10']:.4f}", f"Full Dev NDCG@10\n(+{(ov14['NDCG@10']-ov05['NDCG@10'])*100:.2f} pp ✓)", HUST_RED)
    _add_kpi_pill(s, 3.68, 3.88, 2.90, 1.24, f"{cc14['NDCG@10']:.4f}", f"Catalog-Cold NDCG\n(+{(cc14['NDCG@10']-cc05['NDCG@10'])*100:.2f} pp ✓)", HUST_RED)
    _add_kpi_pill(s, 6.81, 3.88, 2.90, 1.24, "12.25 ms", "CPU CoG-News\n(>12× speedup)", TEXT_DARK)
    _add_kpi_pill(s, 9.94, 3.88, 2.86, 1.24, "2.37M", "Full MIND Test\n(prediction.zip ✓)", TEXT_DARK)

    # Authors & Roles Panel (opaque white card for sharp contrast)
    auth = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.38), Inches(9.35), Inches(1.50))
    auth.adjustments[0] = 0.06
    auth.fill.solid()
    auth.fill.fore_color.rgb = WHITE
    auth.line.color.rgb = BORDER_DARK
    auth.line.width = Pt(1.0)

    tb = s.shapes.add_textbox(Inches(0.75), Inches(5.48), Inches(9.00), Inches(1.32))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Hoàng Tấn Phúc  ·  Nguyễn Quang Kiên  ·  Nguyễn Trung Hiếu"
    p.font.name = FONT
    p.font.size = Pt(16.0)
    p.font.bold = True
    p.font.color.rgb = TEXT_DARK

    p2 = tf.add_paragraph()
    p2.text = "Phúc: DeBERTa & MI-CASRec  |  Kiên: RGAT, CA-Gate, Serving & Demo"
    p2.font.name = FONT
    p2.font.size = Pt(14.0)
    p2.font.color.rgb = SLATE
    p2.space_before = Pt(6)

    p3 = tf.add_paragraph()
    p3.text = "Hiếu: Temporal Protocol, UA-P3, Eval & Full Test  ·  School of ICT, HUST · Dec 2026"
    p3.font.name = FONT
    p3.font.size = Pt(14.0)
    p3.font.color.rgb = SLATE
    p3.space_before = Pt(4)

    _add_notes(
        s,
        "Opening (0:30): Welcome committee members. Today we present CoG-News + CA-Gate + UA-P3, an end-to-end "
        "cold-aware news recommendation and serving system validated on the full Microsoft MIND Large benchmark. "
        "Part 1 (Phuc, 5m) covers problem motivation, zero-leakage protocol, key insight, and architecture; "
        "Part 2 (Kien, 5m) covers 2-hop RGAT, CA-Gate, UA-P3, 5-stage serving, and live demo; "
        "Part 3 (Hieu, 4.5m) covers Full Dev 376K results, ablations, real case studies, Full Test 2.37M, and future work.",
    )

    # =========================================================================
    # SLIDE 2: MOTIVATION & HOOK (Phúc)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_A)
    _add_header(
        s,
        "86% of MIND Test candidates never appeared in training, and 74% of clicks expire within 24 hours.",
        "PART 1 · MOTIVATION & DATASET REALITY (HOÀNG TẤN PHÚC)",
        "2 / 14",
    )
    _add_img_fit(s, FIGS / "fig_s2_motivation.png", 0.50, 1.48, 12.33, 4.35)
    _add_strip(
        s, 0.50, 5.98, 12.33, 0.72,
        "MIND Large Scale:  130,379 articles (86.7% have 0 Train clicks)  ·  4.05% CTR (1.52 clicks / 37.4 cands)  ·  87.2% Wikidata entity coverage",
        fill=SOFT_BG, border=BORDER_DARK, text_color=TEXT_DARK, font_size=14.8, bold=True,
    )
    _add_notes(
        s,
        "News recommendation is fundamentally a real-time cold-start race. Computing click ages causally across "
        "MIND Large Dev shows 73.8% of clicks happen within 24 hours (median 18.6h). Worse, on MIND Large Test, "
        "86.02% of all 93.1M candidate impressions are brand-new articles never seen during training—meaning any "
        "ID-only recommender is blind on the vast majority of test candidates.",
    )

    # =========================================================================
    # SLIDE 3: PROBLEM FORMULATION & TEMPORAL INTEGRITY (Phúc)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "We formulate CTR ranking under a zero-leakage temporal split and resolve five legacy pipeline flaws.",
        "PART 1 · PROBLEM FORMULATION & PROTOCOL",
        "3 / 14",
    )
    _add_img_fit(s, FIGS / "fig_s3_problem_protocol.png", 0.50, 1.45, 12.33, 3.60)

    _add_card(
        s, 0.50, 5.18, 3.92, 1.56,
        "1. Zero Dev Leakage",
        ["Split Nov 14 Temporal Val from Nov 15 Dev; paired user bootstrap CI."],
        accent=HUST_RED, fill=WHITE, heading_size=15.0, body_size=14.0,
    )
    _add_card(
        s, 4.70, 5.18, 3.92, 1.56,
        "2. Fixed Blind ID Noise",
        ["Replaced untrained Xavier gate & random cold SASRec vectors."],
        accent=TEXT_DARK, fill=WHITE, heading_size=15.0, body_size=14.0,
    )
    _add_card(
        s, 8.90, 5.18, 3.93, 1.56,
        "3. Fixed Cold Users & Serving",
        ["Added empty-history Pop fallback (+2.57 pp) & session-cold Ranker."],
        accent=TEXT_DARK, fill=WHITE, heading_size=15.0, body_size=14.0,
    )
    _add_notes(
        s,
        "Emphasize temporal integrity: MIND must NEVER be randomly split. We strictly train all branches and "
        "co-click edges on Sub-Train (Nov 9–13), perform all tuning, epoch selection, CA-Gate training, and UA-P3 "
        "selection on Temporal Val (Nov 14), and keep Dev (Nov 15, 376,471 impressions) completely untouched until final reporting.",
    )

    # =========================================================================
    # SLIDE 4: LIMITATIONS OF PRIOR WORK (Phúc)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "ID-based models collapse on unseen news (0.262–0.293), while static content misses multi-interest semantics.",
        "PART 1 · LIMITATIONS OF PRIOR WORK",
        "4 / 14",
    )
    _add_booktabs_table(
        s, 0.50, 1.54, 6.72, 5.05,
        ["Method", "Cold News", "Multi-Int.", "Core Bottleneck on MIND"],
        [
            ["BPR-MF", "Fails (0.293)", "No", "Zero CF signal on 86% unseen Test news"],
            ["ID-SASRec", "Fails (0.262)", "Single", "Below Random (0.287) on cold articles"],
            ["TF-IDF Content", "Good (0.497)", "Static avg", "Lexical only; averaging blurs topics"],
            ["Old Hybrid", "Noisy (0.470)", "Fixed", "Blind CF/Seq inject z-score noise"],
            ["Ours (CoG+CA)", "0.551 (+5.5)", "16-Int.", "Entity-bridged PLM + hard masking"],
        ],
        col_widths=[1.62, 1.38, 1.02, 2.70],
        font_size=14.0,
        highlight_row=4,
    )
    _add_img_fit(s, FIGS / "fig_s4_sota_gap.png", 7.36, 1.50, 5.47, 5.15)
    _add_notes(
        s,
        "On Full MIND Dev, ID-SASRec drops to 0.2617 on catalog-cold articles—worse than Random (0.2872). "
        "Even naively concatenating raw Wikidata entity embeddings into TF-IDF hurts overall NDCG (0.3915 -> 0.3865). "
        "We need both semantic+entity representation AND noise-free reliability switching.",
    )

    # =========================================================================
    # SLIDE 5: KEY INSIGHT / CORE IDEA — HERO SLIDE (Phúc)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_A)
    _add_header(
        s,
        "Bridging zero-click news via Wikidata entities and hard-masking blind ID branches unlocks cold and warm accuracy.",
        "PART 1 · KEY INSIGHT (CORE IDEA)",
        "5 / 14",
    )
    _add_img_fit(s, FIGS / "fig_s5_key_insight.png", 0.50, 1.48, 12.33, 4.45)
    _add_strip(
        s, 0.50, 6.02, 12.33, 0.68,
        "Core Synergy:  PLM + 2-Hop RGAT lifts cold CoG-News +10.4 pp over CPU features  ·  CA-Gate Hard Masking delivers 0.5513 Cold NDCG (+5.48 pp)",
        fill=HUST_TINT, border=HUST_RED, text_color=HUST_RED, font_size=14.5, bold=True,
    )
    _add_notes(
        s,
        "This is our single most important slide. Two complementary insights solve the MIND bottleneck: "
        "(1) A 2-hop heterogeneous Wikidata RGAT transfers collaborative co-click knowledge from warm articles "
        "through 50.9K shared entity hubs straight onto 0-click cold news; "
        "(2) CA-Gate inspects branch availability and hard-masks blind CF/SASRec branches to exact 0.0% so they never inject noise.",
    )

    # =========================================================================
    # SLIDE 6: SYSTEM ARCHITECTURE OVERVIEW (Phúc)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "Our 4-pillar architecture decouples GPU news encoding from 5-stage CPU serving for sub-100 ms inference.",
        "PART 1 · SYSTEM ARCHITECTURE OVERVIEW",
        "6 / 14",
    )
    _add_img_fit(s, FIGS / "fig_s6_architecture.png", 0.50, 1.50, 12.33, 5.15)
    _add_notes(
        s,
        "Highlight the clean systems engineering separation: DeBERTa-v3-base (top 4 layers with SpeedyFeed Alg. 2 cache) "
        "and 2-layer RGAT run offline once on a single Kaggle T4 GPU (~10.6h) and export a compact 133 MB static news table. "
        "All downstream evaluation (376K Dev, 2.37M Test) and 5-stage online serving run 100% on CPU with zero DeBERTa calls. "
        "Hand off smoothly to Kien for deep dives and live demo.",
    )

    # =========================================================================
    # SLIDE 7: DEEP DIVE 1 — COG-NEWS (RGAT & >12x CPU SPEEDUP) (Kiên)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_A)
    _add_header(
        s,
        "2-hop RGAT propagates CF signals to zero-click news, while einsum factorization cuts CPU latency >12×.",
        "PART 2 · DEEP DIVE: COG-NEWS (NGUYỄN QUANG KIÊN)",
        "7 / 14",
    )
    _add_img_fit(s, FIGS / "fig_s7_rgat_speedup.png", 0.50, 1.50, 12.33, 5.18)
    _add_notes(
        s,
        "Kien takes over. Left: Explain why 2 RGAT layers are mathematically necessary—Layer 1 passes warm co-click "
        "signals to entity hubs, Layer 2 passes them from entities to 0-click cold articles, while the gated residual "
        "protects the 12.8% isolated articles. Right: Explain our algebraic factorization eliminating the 4D [B,N,K,D] "
        "poly-attention tensor, cutting CPU latency from 149.2 ms to 12.25 ms with < 2e-6 max error.",
    )

    # =========================================================================
    # SLIDE 8: DEEP DIVE 2 — CA-GATE & INTERPRETABILITY (Kiên)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "CA-Gate hard-masks blind ID branches to exact 0.0% on cold news and shifts 56.3% weight to CoG-News.",
        "PART 2 · DEEP DIVE: CA-GATE RELIABILITY ARBITER",
        "8 / 14",
    )
    _add_img_fit(s, FIGS / "fig_s8_cagate_eq.png", 0.50, 1.52, 5.10, 2.22, center_h=False, center_v=False)
    _add_card(
        s, 0.50, 3.88, 5.10, 2.82,
        "Reliability Context & Clean Training",
        [
            "32-dim context φ: signal mask m_k, masked z-score, rank %, score spread, user/item clicks & history length.",
            "5 frozen Sub-Train branches; 2-layer MLP (64 hidden, GELU) trained with Listwise Softmax on 50K Val (45 min CPU).",
            "Single-pass online explainability returns both final scores & exact branch weights.",
        ],
        accent=HUST_RED, fill=WHITE, heading_size=15.0, body_size=14.0,
    )
    _add_img_fit(s, FIGS / "fig_s8_cagate_weights.png", 5.76, 1.50, 7.07, 5.20)
    _add_notes(
        s,
        "Point directly to the Catalog-Cold bar: Hard Masking strictly forces BPR and ID-SASRec to 0.0%, "
        "shifting 56.3% weight to CoG-News and 17.5% to Content. On Empty History, ID-SASRec drops to 0.0% "
        "and Popularity rises to 49.4% as an automatic safety net.",
    )

    # =========================================================================
    # SLIDE 9: RESPONSIBLE AI (UA-P3) & 5-STAGE SERVING + LIVE DEMO (Kiên)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_A)
    _add_header(
        s,
        "UA-P3 cuts topic miscalibration by 19.8% above Static P3, and 5-stage FAISS serving runs with 0% HTTP errors.",
        "PART 2 · RESPONSIBLE AI (UA-P3), SERVING & LIVE DEMO",
        "9 / 14",
    )
    _add_img_fit(s, FIGS / "fig_s9_uap3_serving.png", 0.50, 1.46, 12.33, 3.85)

    # 4-Badge Live Demo Verification Strip (14 pt minimum)
    sc = demo.get("scenarios", {})
    s1 = sc.get("1_warm_user", {})
    s2 = sc.get("2_session_cold_user", {})
    s3 = sc.get("3_uap3_diversify", {})
    s4 = sc.get("4_pure_cold_fallback", {})
    demo_cards = [
        ("Demo 1 · Warm User", f"{s1.get('latency_ms', 46.7):.1f} ms · Provenance + CA-Gate", TEXT_DARK),
        ("Demo 2 · Session Cold", f"{s2.get('latency_ms_b', 71.9):.0f}–{s2.get('latency_ms_a', 105.5):.0f} ms · Adapts ({s2.get('overlap_after_history_switch', 3)}/10 overlap)", TEXT_DARK),
        ("Demo 3 · UA-P3 Toggle", f"{s3.get('distinct_categories_before', 4)} → {s3.get('distinct_categories_after', 7)} categories in {s3.get('latency_ms', 65.5):.1f} ms", HUST_RED),
        ("Demo 4 · Pure Cold", f"Graceful COLD_USER in {s4.get('latency_ms', 2.3):.1f} ms", TEXT_DARK),
    ]
    for idx, (hd, sub_t, acc) in enumerate(demo_cards):
        lx = 0.50 + idx * 3.12
        _add_card(
            s, lx, 5.42, 2.98, 1.30,
            hd, [sub_t], accent=acc, fill=WHITE, heading_size=14.2, body_size=14.0,
        )
    _add_notes(
        s,
        "Left: Entropy-adaptive UA-P3 (Steck C_KL calibration) strictly dominates Static P3—cutting C_KL by 19.8% "
        "and raising Diversity +10.1 pp while staying above Content+Pop accuracy. Right: Production serving bundle "
        "scales to 26.7 RPS on 8 CPU cores with 0.00% HTTP 500 via deadline circuit breakers. "
        "PAUSE HERE FOR 2.5-MINUTE LIVE DEMO at http://127.0.0.1:8000/ demonstrating all 4 verified scenarios.",
    )

    # =========================================================================
    # SLIDE 10: EXPERIMENTAL SETUP (Hiếu)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "We evaluate on all 376,471 untouched MIND Dev impressions using official metrics and paired bootstrap CIs.",
        "PART 3 · EXPERIMENTAL SETUP (NGUYỄN TRUNG HIẾU)",
        "10 / 14",
    )
    _add_card(
        s, 0.50, 1.54, 6.02, 2.46,
        "1. Strict Chronological Split (0% Leakage)",
        [
            "Sub-Train (Nov 9–13, 1.80M impr.): train all 5 branches & Co-Click graph.",
            "Temporal Val (Nov 14, 431K impr.): epoch selection, CA-Gate (50K) & UA-P3.",
            "Full Dev Offline Test (Nov 15, 376,471 impr., 255,990 users): untouched.",
        ],
        accent=HUST_RED, fill=WHITE, heading_size=16.0, body_size=14.5,
    )
    _add_card(
        s, 6.80, 1.54, 6.03, 2.46,
        "2. Training Objective & Negative Sampling",
        [
            "CoG-News: Multi-Positive InfoNCE with K = 4 in-impression hard negatives + masked in-batch negatives (1× Kaggle T4, ~10.6 h).",
            "CA-Gate: Multi-click Listwise Softmax (6 epochs, AdamW lr = 0.002, ~45 min CPU) over 5 frozen branches.",
        ],
        accent=TEXT_DARK, fill=WHITE, heading_size=16.0, body_size=14.5,
    )
    _add_card(
        s, 0.50, 4.22, 6.02, 2.46,
        "3. Official Metrics & Statistical Rigor",
        [
            "5 ranking metrics: NDCG@10, Recall@10, MRR@10, plus exact AUC & MRR matching official msnews/MIND/evaluate.py.",
            "User-Clustered Paired Bootstrap (1,000 user resamples, 95% CI, p-value) against strongest baseline (Content+Pop exp05b).",
        ],
        accent=TEXT_DARK, fill=WHITE, heading_size=16.0, body_size=14.5,
    )
    _add_card(
        s, 6.80, 4.22, 6.03, 2.46,
        "4. 12 Baselines & 7 Diagnostic Slices",
        [
            "Baselines: Random, Popularity, ItemKNN, MF, BPR-MF, ID-SASRec, TF-IDF Content (+Entity / +P3 / +Pop), Old Hybrid.",
            "Slices: Overall, Warm/Cold User, Empty History, Catalog-Warm/Cold Item, Impressions with Cold Item.",
        ],
        accent=HUST_RED, fill=WHITE, heading_size=16.0, body_size=14.5,
    )
    _add_notes(
        s,
        "Hieu takes over Part 3. Emphasize methodological rigor: zero random splitting, exact match to Microsoft's "
        "official MIND evaluation metrics (AUC and MRR), and user-clustered paired bootstrap so correlated impressions "
        "from the same user never inflate significance.",
    )

    # =========================================================================
    # SLIDE 11: MAIN RESULTS — FULL DEV 376,471 IMPRESSIONS (Hiếu)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_A)
    _add_header(
        s,
        "CA-Gate + CoG-News beats all baselines across every metric (+1.54 pp NDCG@10) and surges +5.48 pp on cold news.",
        "PART 3 · MAIN EXPERIMENTAL RESULTS (FULL DEV · 376,471 IMPRESSIONS)",
        "11 / 14",
    )
    _add_img_fit(s, FIGS / "fig_s11_fulldev_results.png", 0.50, 1.48, 12.33, 4.35)
    _add_strip(
        s, 0.50, 5.96, 12.33, 0.74,
        f"All 5 Metrics (p < 10⁻⁴):   NDCG@10 {ov14['NDCG@10']:.4f} (+1.54)  ·  Recall@10 {ov14['Recall@10']:.4f} (+2.60)  ·  MRR@10 {ov14['MRR@10']:.4f} (+1.38)  ·  AUC {ov14['AUC']:.4f} (+2.47)  ·  MRR {ov14['MRR']:.4f} (+0.91)",
        fill=HUST_TINT, border=HUST_RED, text_color=HUST_RED, font_size=14.0, bold=True,
    )
    _add_notes(
        s,
        "On all 376,471 untouched MIND Dev impressions, our proposed model beats every baseline with p < 0.0001 on all 5 "
        "metrics and 6 out of 7 slices. Most importantly, on Catalog-Cold articles it achieves 0.5513 (+5.48 pp, +11.0% relative "
        "NDCG@10; +15.3% relative MRR@10). We also transparently flag the single losing slice—Empty History (-2.31 pp)—which we diagnose next.",
    )

    # =========================================================================
    # SLIDE 12: ABLATION STUDY & TRANSPARENT NEGATIVE RESULTS (Hiếu)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "Removing either CoG-News or CA-Gate degrades accuracy, confirming complementary warm and cold gains.",
        "PART 3 · ABLATION STUDY & HONEST NEGATIVE RESULTS",
        "12 / 14",
    )
    _add_img_fit(s, FIGS / "fig_s12_ablation.png", 0.48, 1.48, 7.48, 5.18)

    _add_textbox(
        s, 8.12, 1.48, 4.72, 0.36,
        "4 Verified Negative Results",
        font_size=15.0, bold=True, color=TEXT_DARK,
    )
    _add_booktabs_table(
        s, 8.12, 1.90, 4.72, 4.70,
        ["Hypothesis", "Outcome & Decision"],
        [
            ["Recency TF-IDF (hl=3)", "−1.20 pp Val (p<0.001) → keep uniform avg (4-wk history)"],
            ["logQ In-Batch Neg.", "Val 0.3794 → 0.3740 → disabled by default"],
            ["Time-Based LR Warmup", "Short warmup (~400 steps) broke DeBERTa (0.296) → step cosine"],
            ["CA-Gate 10 Epochs", "Overfit Nov 14 Val; Dev cold 0.579 → 0.543 → lock 6 epochs"],
        ],
        col_widths=[1.72, 3.00],
        font_size=14.0,
    )
    _add_notes(
        s,
        "Left: On identical Dev 20K impressions, GPU DeBERTa+RGAT lifts CoG-News catalog-cold +10.4 pp over CPU features "
        "(0.3688 -> 0.4731), while 4-branch CA-Gate excels on cold items (0.5551) but lags on warm users. Combining them "
        "surges +2.03 pp overall (0.3899 -> 0.4101) without losing cold accuracy (0.5529). Right: Four negative findings we kept and documented.",
    )

    # =========================================================================
    # SLIDE 13: QUALITATIVE CASE STUDY & ERROR ANALYSIS (Hiếu)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_A)
    _add_header(
        s,
        "Ours ranks a zero-click NFL–crime article #1 where TF-IDF fails (#8), while sudden topic shifts drive errors.",
        "PART 3 · QUALITATIVE CASE STUDY & ERROR DIAGNOSIS",
        "13 / 14",
    )
    # Left column: Real MIND Dev Success Case (Impression #94706)
    _add_card(
        s, 0.50, 1.50, 6.72, 5.18,
        "Real MIND Dev Win · Impr. #94706 (U164604, 28 Cands)",
        [
            "History (NFL + Crime):  [sports] 'Tom Brady & Lamar Jackson after Patriots–Ravens'  |  [news] 'Man on trial for capital murder'  |  [news] 'Ask Texas to halt execution'",
            "Ground-Truth Click [CATALOG-COLD · 0 Train Clicks · Wikidata Linked]:  [sports] 'Police investigating woman's death after Redskins' player Montae Nicholson took her to hospital'",
            "Baseline (Content+Pop) → Buried at Rank #8:  Top-3 are all repetitive [news] shooting/abortion headlines (lexical lock-in).",
            "Ours (CA-Gate + CoG-News) → Ranked #1 ✓:  CA-Gate hard-masks blind IDs (CF=0%, Seq=0%) and routes 69.4% weight to CoG-News, capturing the NFL + Crime intersection!",
        ],
        accent=HUST_RED, fill=WHITE, heading_size=15.0, body_size=14.0,
    )
    # Right column: Error Lift chart + 1-line real Failure Case
    _add_img_fit(s, FIGS / "fig_s13_error_lift.png", 7.40, 1.48, 5.42, 3.72)
    _add_card(
        s, 7.40, 5.30, 5.42, 1.38,
        "Failure Case · Impr. #6 (Topic Shift, 58 Cands)",
        [
            "History [sports]+[lifestyle] → surprise click [finance] 'Supporting adult children can ruin retirement'.",
        ],
        accent=SLATE, fill=SOFT_BG, heading_size=14.2, body_size=14.0,
    )
    _add_notes(
        s,
        "Left: Walk through real MIND Dev Impression 94706. The user reads NFL and crime stories and clicks a zero-click "
        "cold sports article about an NFL Redskins player under police investigation. TF-IDF locks onto shooting keywords "
        "and buries it at #8, whereas CA-Gate masks blind CF/Seq to 0% and CoG-News ranks it #1. "
        "Right: Error lift across 20K Dev shows Cold-News Click has 0.45x error lift (< half baseline error!), proving cold resilience.",
    )

    # =========================================================================
    # SLIDE 14: CONCLUSION, TEST READINESS & FUTURE WORK (Hiếu)
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "We deliver a verified cold-aware recommender at 2.37M-impression scale, with a label-free path for zero-history users.",
        "PART 3 · CONCLUSION & FUTURE WORK",
        "14 / 14",
    )
    val = sub.get("validation", {})
    _add_card(
        s, 0.50, 1.54, 6.02, 4.30,
        "Three Core Contributions",
        [
            "Cold-Aware Accuracy: CA-Gate + CoG-News beats all 12 baselines on 376,471 untouched MIND Dev impressions (+1.54 pp overall, +5.48 pp catalog-cold, p < 10⁻⁴).",
            "Responsible AI: UA-P3 dominates Static P3 on the Pareto frontier (−19.8% C_KL, +10.1 pp Diversity) alongside GDPR storage-minimization evidence.",
            f"End-to-End Scale: >12× CPU speedup (12.25 ms), 5-stage 130K FAISS service (0% HTTP 500, 263 tests), & validated Full Test ZIP ({val.get('impressions', 2370727):,} impr., 93.1M cands, unknown=0).",
        ],
        accent=HUST_RED, fill=WHITE, heading_size=16.0, body_size=14.4,
    )
    _add_card(
        s, 6.80, 1.54, 6.03, 4.30,
        "Limitations & Next Research Steps",
        [
            "Fix Empty History via Label-Free Exposure Prior: On 431K Temporal Val, raw 6h exposure shows an inverse effect (+exp AUC 0.456), while −log1p(E_6h) achieves AUC 0.5444 (beating stale clicks 0.5332 with 0% labels).",
            "Full 6-Day Consistent Refit: Retrain CoG-News on all 6 days (~11 h GPU) with aligned cold-user masking during gate training.",
            "Multi-Backbone & Official Leaderboard: Compare RoBERTa-base vs. DeBERTa-v3-base and submit prediction.zip to Microsoft MIND.",
        ],
        accent=TEXT_DARK, fill=WHITE, heading_size=16.0, body_size=14.4,
    )
    _add_strip(
        s, 0.50, 6.04, 12.33, 0.68,
        "Thank you for your attention!  —  Questions & Discussion Welcome  (Backup Slides B1–B4 Ready for Q&A)",
        fill=HUST_TINT, border=HUST_RED, text_color=HUST_RED, font_size=15.5, bold=True,
    )
    _add_notes(
        s,
        "Conclude cleanly at 15 minutes. Highlight the novel exposure-inversion finding for empty_history users "
        "(zero labels, never goes stale) and invite committee questions. Backup slides B1–B4 cover hyperparameters/hardware, "
        "UA-P3 + GDPR data minimization, empty-history root-cause & engineering resilience, and mandatory IT 4613 resource disclosure.",
    )

    # =========================================================================
    # BACKUP B1: HYPERPARAMETERS, TRAINING BUDGET & HARDWARE
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "Complete hyperparameter and hardware configuration enables deterministic GPU-to-CPU reproduction.",
        "BACKUP Q&A · HYPERPARAMETERS & HARDWARE",
        "Backup B1",
        is_backup=True,
    )
    _add_booktabs_table(
        s, 0.50, 1.54, 6.45, 5.10,
        ["CoG-News (exp13) Parameter", "Verified Setting"],
        [
            ["PLM Backbone", "microsoft/deberta-v3-base (184M, top 4 layers)"],
            ["Input & Embedding Dim", "[CAT]+[TITLE]+[ABS] ≤96 tok → d = 256"],
            ["Learning Rates & Schedule", "lr_plm=2e-5, lr_head=3e-4, cosine 24K (1.2K warm)"],
            ["SpeedyFeed Cache (Alg. 2)", "β=0.002, γ=20 steps, max 384 news/step"],
            ["MI-CASRec & Loss", "L≤50, 2L/8H Transf, K=16 Poly, K_neg=4 + in-batch"],
            ["RGAT 2-Layer Graph", "130.4K News + 50.9K Entities, 4H, top-10 PMI"],
            ["GPU Training Budget", "1× Kaggle T4 (16GB), ~10.6h (75% text / 25% graph)"],
        ],
        col_widths=[2.75, 3.70],
        font_size=14.0,
    )
    _add_booktabs_table(
        s, 7.18, 1.54, 5.65, 5.10,
        ["CA-Gate & Serving Spec", "Verified Setting"],
        [
            ["CA-Gate Architecture", "2-layer MLP (64 hidden, GELU, drop 0.1)"],
            ["Gate Context φ", "32 features (5×5 branch + 7 global)"],
            ["Gate Training (Val)", "50K Val impr., 6 epochs, AdamW lr=2e-3"],
            ["Gate Training Cost", "~45 min CPU (5 branches frozen)"],
            ["FAISS Exact Indexes", "130K×256 CoG, 130K×64 SVD, 19K×65 BPR"],
            ["Serving Host (No GPU)", "Linux x86_64, 8 CPU cores, RSS 388–907 MB"],
            ["Full Test 2.37M Runtime", "~7.6h CPU (82–98 impr/s, peak RAM 3.0 GB)"],
        ],
        col_widths=[2.25, 3.40],
        font_size=14.0,
    )
    _add_notes(s, "Backup B1 for Q&A on hyperparameters, VRAM optimizations (fp16 AMP + fp32 master weights + use_reentrant=False), and hardware.")

    # =========================================================================
    # BACKUP B2: FULL UA-P3 PARETO TABLE & GDPR DATA MINIMIZATION
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "3-day log retention cuts storage ~40% while preserving 96.5–99.0% utility alongside UA-P3 calibration.",
        "BACKUP Q&A · ACCURACY–DIVERSITY–PRIVACY TRADE-OFF",
        "Backup B2",
        is_backup=True,
    )
    _add_booktabs_table(
        s, 0.50, 1.54, 6.45, 5.10,
        ["Reranker Variant (Dev 20K)", "NDCG@10", "Div@10", "C_KL ↓"],
        [
            ["Baseline (CA-Gate)", "0.4101", "0.767", "1.467"],
            ["Static P3 (0.90/0.08/0.02)", "0.4071", "0.813", "1.362"],
            ["Static P3 (0.80/0.15/0.05)", "0.4016", "0.860", "1.304"],
            ["Static P3 (0.70/0.20/0.10)", "0.3931", "0.897", "1.290"],
            ["UA-P3 (0.80/0.15/0.05, cal=0)", "0.3996", "0.864", "1.265"],
            ["UA-P3 (0.80/0.15/0.05, cal=.05) ✓", "0.3979", "0.868", "1.176"],
            ["UA-P3 (0.80/0.15/0.05, cal=.10)", "0.3953", "0.869", "1.102"],
        ],
        col_widths=[3.25, 1.12, 1.04, 1.04],
        font_size=14.0,
        highlight_row=5,
        right_align_cols={1, 2, 3},
    )
    _add_img_fit(s, FIGS / "fig_b2_data_minimization.png", 7.12, 1.50, 5.71, 5.15)
    _add_notes(s, "Backup B2 for Q&A on filter-bubble calibration (Steck 2018 C_KL) and GDPR privacy-preserving data minimization.")

    # =========================================================================
    # BACKUP B3: EMPTY-HISTORY ROOT CAUSE & ENGINEERING RESILIENCE
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "2-day stale click popularity explains the empty-history drop; label-free inverted exposure recovers AUC 0.5444.",
        "BACKUP Q&A · EMPTY-HISTORY DIAGNOSIS & ENGINEERING RESILIENCE",
        "Backup B3",
        is_backup=True,
    )
    _add_card(
        s, 0.50, 1.54, 6.02, 5.12,
        "Root Cause of Empty History (−2.31 pp on Dev)",
        [
            "Only 3.0% of Dev (1.23% of Test) have empty history; popularity is the sole remaining signal.",
            "exp14t3 uses Sub-Train clicks (stopped Nov 13): on Nov 14 Val, 37.9% unseen → Pop works (exp14t3 AUC 0.5975); by Nov 15 Dev, 87.1% of clicked items have 0 Sub-Train clicks → AUC collapses to 0.5032.",
            "New Discovery (src/features/exposure.py, 0% labels): On 431K Val, +exposure is inverted (AUC 0.4556), while −log1p(E_6h) achieves AUC 0.5444 (empty_history 0.5424), beating stale clicks (0.5332) without ever going stale!",
        ],
        accent=HUST_RED, fill=WHITE, heading_size=15.5, body_size=14.0,
    )
    _add_card(
        s, 6.80, 1.54, 6.03, 5.12,
        "Production & Deployment Edge Cases Solved",
        [
            "Power-Loss Recovery on 2.37M Test: First run crashed at line 849,290 leaving 670 NUL bytes → added --resume + fsync/50K lines; verified byte-exact seam parity.",
            "OpenMP & GC Tail Spikes: Imported FAISS before threadpool_limits(1) and called gc.freeze() post-load to stabilize p99 latency.",
            "Overload Protection: Enforced total request_deadline_ms + BoundedSemaphore released only on actual worker completion (0% HTTP 500 at C=20).",
            "Cross-OS Portability: _PortablePickler normalizes Windows/Linux paths & casts all GPU tensors to CPU on bundle export.",
        ],
        accent=TEXT_DARK, fill=WHITE, heading_size=15.5, body_size=14.0,
    )
    _add_notes(s, "Backup B3 for deep technical Q&A on why empty_history dropped on Dev and real systems/production engineering challenges solved.")

    # =========================================================================
    # BACKUP B4: MANDATORY IT 4613 ACADEMIC INTEGRITY DISCLOSURE
    # =========================================================================
    s = _new_clean_slide(prs, LAY_CONTENT_B)
    _add_header(
        s,
        "Transparent inventory separates inherited datasets, pretrained weights, and libraries from original team code.",
        "BACKUP Q&A · ACADEMIC INTEGRITY DISCLOSURE (IT 4613)",
        "Backup B4",
        is_backup=True,
    )
    _add_booktabs_table(
        s, 0.50, 1.54, 12.33, 5.12,
        ["Category", "Inherited Resource / Prior Work", "Original Team Implementation"],
        [
            ["Dataset & Metrics", "Microsoft MIND Large (ACL'20); msnews/MIND evaluate.py; Wikidata 100d vec", "Chunked Parquet ingest, temporal_split.py, CSR feature store, user-clustered paired bootstrap"],
            ["Pretrained Weights", "microsoft/deberta-v3-base (184M, ICLR'23) via HuggingFace", "Multi-field PLMNewsEncoder, SpeedyFeed Alg. 2 cache, 2-stage T4 trainer & static CPU table export"],
            ["Algorithms", "BPR, SASRec, PLM-NR, SpeedyFeed, MINER, DIN, LSTUR, RGAT/GATv2, PP-Rec, Steck C_KL", "Pure-PyTorch CoG-News & RGAT (no PyG), >12× einsum speedup, novel CA-Gate & UA-P3 modules"],
            ["ML & Serving Stack", "PyTorch, FAISS-CPU, scikit-learn, FastAPI, Docker, pytest", "Checksummed 5-stage Serving Bundle, Multi-Source RRF, Circuit Breaker, Web UI & 263 automated tests"],
        ],
        col_widths=[2.15, 4.65, 5.53],
        font_size=14.0,
    )
    _add_notes(s, "Backup B4: Mandatory IT 4613 academic integrity disclosure clearly distinguishing inherited assets from original engineering work.")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    _downscale_oversized_media(OUT_PPTX, max_width=2560)
    return OUT_PPTX


def _downscale_oversized_media(pptx_path: Path, max_width: int = 2560) -> None:
    """Downscale giant 8000x4500 template background PNGs to crisp QHD (2560px) for fast opening & export."""
    tmp_path = pptx_path.with_suffix(".tmp.pptx")
    with zipfile.ZipFile(pptx_path, "r") as zin, zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.startswith("ppt/media/") and item.filename.lower().endswith(".png"):
                with Image.open(io.BytesIO(data)) as im:
                    if im.width > 4500:
                        new_h = int(round(im.height * (max_width / im.width)))
                        resized = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        resized.save(buf, format="PNG", optimize=True)
                        data = buf.getvalue()
            zout.writestr(item, data)
    tmp_path.replace(pptx_path)


if __name__ == "__main__":
    out = build_deck()
    print(f"Saved Stanford/HUST English presentation: {out} ({out.stat().st_size / 1024:.1f} KB)")
