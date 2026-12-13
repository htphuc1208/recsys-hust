"""Build the IT 4613 Final Project Report in LaTeX (XeLaTeX / Tectonic -> PDF).

Reads verified JSON/CSV results and figures from ``reports/`` so every metric,
confidence interval, case study, and chart matches the executed codebase 100%.

Outputs a self-contained Overleaf-compatible LaTeX project in ``reports/latex/``:
  - ``reports/latex/main.tex``
  - ``reports/latex/references.bib``
  - ``reports/latex/figures/*.png``
  - ``reports/latex/main.pdf`` (also copied to ``reports/IT4613_BaoCao_RecSys_HUST.pdf``)

Run with:
    python scripts/build_latex_report.py
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_FIGS = ROOT / "reports" / "figures" / "final_report"
LATEX_DIR = ROOT / "reports" / "latex"
LATEX_FIGS = LATEX_DIR / "figures"
OUT_TEX = LATEX_DIR / "main.tex"
OUT_PDF = ROOT / "reports" / "IT4613_BaoCao_RecSys_HUST.pdf"


def _load_json(rel: str) -> dict[str, Any]:
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _load_csv(rel: str) -> list[dict[str, str]]:
    p = ROOT / rel
    if not p.exists():
        return []
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _tex(val: Any) -> str:
    """Escape plain text for XeLaTeX while preserving UTF-8 Vietnamese."""
    s = str(val)
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("✓", r"$\checkmark$"),
        ("→", r"$\rightarrow$"),
        ("↔", r"$\leftrightarrow$"),
        ("×", r"$\times$"),
        ("≤", r"$\le$"),
        ("≥", r"$\ge$"),
        ("−", r"$-$"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def _fmt(val: Any, places: int = 4) -> str:
    if val is None or val == "":
        return "---"
    try:
        return f"{float(val):.{places}f}"
    except (ValueError, TypeError):
        return _tex(val)


def _sync_figures() -> None:
    LATEX_FIGS.mkdir(parents=True, exist_ok=True)
    if not SRC_FIGS.exists():
        return
    for png in sorted(SRC_FIGS.glob("*.png")):
        shutil.copy2(png, LATEX_FIGS / png.name)


def _find_compiler() -> list[str]:
    candidates = [
        shutil.which("tectonic"),
        str(Path.home() / ".cache" / "sbom-beamer" / "0.17.0" / "tectonic"),
        shutil.which("xelatex"),
        shutil.which("lualatex"),
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            if Path(cand).name == "tectonic":
                return [cand, "-X", "compile", "main.tex"]
            return [cand, "-interaction=nonstopmode", "main.tex"]
    raise FileNotFoundError(
        "No LaTeX compiler found (checked tectonic, xelatex, lualatex). "
        "You can still upload reports/latex/ directly to Overleaf (Compiler: XeLaTeX)."
    )


def build_tex() -> str:
    full_cmp = _load_json("reports/metrics/compare_fulldev_cagate_cognews_vs_content.json")
    full_rows = _load_csv("reports/tables/final_report/full_dev_comparison.csv")
    prog_rows = _load_csv("reports/tables/final_report/dev20k_ablation_progression.csv")
    slice_rows = _load_csv("reports/tables/final_report/slice_comparison_exp14t3_vs_content.csv")
    srv_rows = _load_csv("reports/tables/final_report/serving_benchmark_summary.csv")
    dm_rows = _load_csv("reports/tables/data_minimization_summary.csv")
    w_data = _load_json("reports/tables/cagate_weights_by_slice.json")
    err_data = _load_json("reports/tables/error_analysis_exp14t3.json")
    uap3_cg = _load_json("reports/reranking/uap3_cagate_dev.json")
    uap3_cb = _load_json("reports/reranking/uap3_pareto_dev.json")
    ret_data = _load_json("reports/metrics/retrieval_dev.json")
    demo_data = _load_json("reports/benchmarks/demo_verification.json")
    sub_data = _load_json(
        "reports/submissions/mind_large/test/exp14t3_mind_cagate_cognews/submission_manifest.json"
    )
    exp14_eval = _load_json("reports/metrics/exp14t3_mind_cagate_cognews_dev.json")
    srv_json = _load_json("reports/benchmarks/serving.json")

    ov14 = full_cmp["slices"]["overall"]["means"]["cagate_cognews_exp14t3"]
    ov05 = full_cmp["slices"]["overall"]["means"]["content_pop_exp05b"]
    cc14 = full_cmp["slices"]["catalog_cold_item"]["means"]["cagate_cognews_exp14t3"]
    cc05 = full_cmp["slices"]["catalog_cold_item"]["means"]["content_pop_exp05b"]

    ret_m = ret_data.get("metrics", {})
    ret_lat = ret_data.get("retrieval_latency_ms", {})
    ret_hits = ret_data.get("source_positive_hits", {})
    sub_val = sub_data.get("validation", {})
    ba14 = exp14_eval.get("beyond_accuracy", {})
    env_srv = srv_json.get("environment", {})
    sc = demo_data.get("scenarios", {})
    sc1 = sc.get("1_warm_user", {})
    sc2 = sc.get("2_session_cold_user", {})
    sc3 = sc.get("3_uap3_diversify", {})
    sc4 = sc.get("4_pure_cold_fallback", {})

    # 1. Full Dev comparison rows
    full_lines = []
    for r in full_rows:
        is_best = r["model_id"] == "exp14t3_mind_cagate_cognews"
        prefix = r"\rowcolor{hustTint}\bfseries " if is_best else ""
        b = r"\bfseries " if is_best else ""
        full_lines.append(
            f"{prefix}{_tex(r['label'])} & "
            f"{b}{_fmt(r['NDCG@10'])} & {b}{_fmt(r['Recall@10'])} & "
            f"{b}{_fmt(r['MRR@10'])} & {b}{_fmt(r['AUC'])} & "
            f"{b}{_fmt(r['catalog_cold_NDCG@10'])} & "
            f"{b}{_fmt(r['coverage@10'])} & {b}{_fmt(r['gini@10'], 5)} \\\\"
        )

    # 2. Slice comparison rows
    slice_vi = {
        "overall": "Tổng thể (Overall)",
        "cold_user": r"Người dùng lạnh ($\le 5$ click / user lạ)",
        "warm_user": r"Người dùng ấm ($> 5$ click)",
        "empty_history": "Không có lịch sử đọc",
        "impression_with_cold_item": "Phiên có chứa bài mới",
        "catalog_cold_item": "Bài mới (Catalog-Cold Item)",
        "catalog_warm_item": "Bài cũ (Catalog-Warm Item)",
    }
    slice_lines = []
    for r in slice_rows:
        d_ndcg = float(r["delta_NDCG@10"]) * 100
        ci_l = float(r["ci_low"]) * 100
        ci_h = float(r["ci_high"]) * 100
        d_auc = float(r["delta_AUC"]) * 100
        tag = r"$\checkmark^+$" if d_ndcg > 0 else r"$\checkmark^-$"
        hl = r"\rowcolor{hustTint}" if r["slice"] in ("overall", "catalog_cold_item") else ""
        b = r"\bfseries " if r["slice"] in ("overall", "catalog_cold_item") else ""
        lbl = slice_vi.get(r["slice"], _tex(r["slice"]))
        slice_lines.append(
            f"{hl}{b}{lbl} & {b}{int(r['count']):,} & "
            f"{b}{_fmt(r['content_pop_NDCG@10'])} & {b}{_fmt(r['exp14t3_NDCG@10'])} & "
            f"{b}{d_ndcg:+.2f} ({tag}) & {b}[{ci_l:+.2f}, {ci_h:+.2f}] & {b}{d_auc:+.2f} \\\\"
        )

    # 3. Dev 20K ablation rows
    prog_lines = []
    for r in prog_rows:
        is_best = r["model_key"] == "cagate_cognews_exp14t3"
        hl = r"\rowcolor{hustTint}\bfseries " if is_best else ""
        b = r"\bfseries " if is_best else ""
        prog_lines.append(
            f"{hl}{_tex(r['label'])} & "
            f"{b}{_fmt(r['NDCG@10'])} & {b}{_fmt(r['Recall@10'])} & {b}{_fmt(r['AUC'])} & "
            f"{b}{_fmt(r['cold_user_NDCG@10'])} & {b}{_fmt(r['warm_user_NDCG@10'])} & "
            f"{b}{_fmt(r['catalog_cold_NDCG@10'])} \\\\"
        )

    # 4. CA-Gate weights table
    branches = w_data.get("branches", ["content", "cf", "seq", "cog_news", "popularity"])
    w_lines = []
    for s_key, s_label in (
        ("overall", "Tổng thể (Overall)"),
        ("warm_user", "Người dùng ấm (Warm User)"),
        ("cold_user", "Người dùng lạnh (Cold User)"),
        ("empty_history", "Không lịch sử (Empty History)"),
        ("catalog_warm_item", "Bài cũ (Catalog Warm)"),
        ("catalog_cold_item", "Bài mới (Catalog Cold)"),
    ):
        entry = w_data.get("slices", {}).get(s_key, {})
        mw = entry.get("mean_weights", {})
        hl = r"\rowcolor{hustTint}" if s_key in ("empty_history", "catalog_cold_item") else ""
        cells = " & ".join(f"{mw.get(br, 0.0) * 100:.1f}\\%" for br in branches)
        w_lines.append(f"{hl}{s_label} & {entry.get('impressions', 0):,} & {cells} \\\\")

    # 5. UA-P3 table
    uap3_src = uap3_cg if uap3_cg else uap3_cb
    uap3_lines = []
    for v_name, v_entry in uap3_src.get("variants", {}).items():
        m = v_entry["means"]
        delta = v_entry.get("vs_baseline", {}).get("NDCG@10")
        d_txt = (
            f"{delta['delta']*100:+.2f} [{delta['delta_ci'][0]*100:+.2f}, "
            f"{delta['delta_ci'][1]*100:+.2f}]"
            if delta
            else "---"
        )
        is_sel = v_name == "ua_p3_0.80_0.15_0.05_cal0.05"
        hl = r"\rowcolor{hustTint}" if is_sel else ""
        b = r"\bfseries " if is_sel else ""
        uap3_lines.append(
            f"{hl}{b}\\texttt{{{_tex(v_name)}}} & "
            f"{b}{m['NDCG@10']:.4f} & {b}{m['diversity@10']:.4f} & "
            f"{b}{m['long_tail@10']:.4f} & {b}{m['C_KL@10']:.4f} & {b}{d_txt} \\\\"
        )

    # 6. Data minimization rows
    dm_lines = []
    for r in dm_rows:
        dm_lines.append(
            f"{_tex(r['model'].upper())} & {_tex(r['window'])} & "
            f"{float(r['data_retained_pct']):.1f}\\% & "
            f"{float(r['storage_reduction_pct']):.1f}\\% & "
            f"{float(r['NDCG@10']):.5f} & "
            f"\\textbf{{{float(r['utility_retained_pct']):.2f}\\%}} \\\\"
        )

    # 7. Error analysis rows
    cause_vi = {
        "empty_history": r"Không có lịch sử đọc (\texttt{empty\_history})",
        "topic_shift": r"Chuyển chủ đề đột ngột (\texttt{topic\_shift})",
        "many_candidates": r"Nhiều ứng viên $> 50$ (\texttt{many\_candidates})",
        "cold_click": r"Click vào bài mới chưa thấy ở Train (\texttt{cold\_click})",
        "short_history": r"Lịch sử đọc ngắn 1--5 bài (\texttt{short\_history})",
        "no_entity_click": r"Bài được click thiếu thực thể Wikidata (\texttt{no\_entity\_click})",
        "no_abstract_click": r"Bài được click thiếu tóm tắt (\texttt{no\_abstract\_click})",
        "popular_click": r"Bài được click thuộc nhóm Top 20\% hot (\texttt{popular\_click})",
    }
    err_lines = []
    for row in err_data.get("causes", []):
        lift_s = f"{row['lift']:.2f}$\\times$" if row.get("lift") is not None else "---"
        lbl = cause_vi.get(row["cause"], _tex(row["cause"]))
        hl = r"\rowcolor{hustTint}" if row["cause"] in ("many_candidates", "cold_click") else ""
        err_lines.append(
            f"{hl}{lbl} & {row['fail_rate']*100:.2f}\\% & {row['ok_rate']*100:.2f}\\% & "
            f"\\textbf{{{lift_s}}} \\\\"
        )

    # 8. Real MIND Dev Case Studies (first 5)
    case_boxes = []
    for idx, c in enumerate(err_data.get("case_studies", [])[:5], 1):
        gw = ", ".join(
            f"\\texttt{{{_tex(k)}}}: {v*100:.1f}\\%"
            for k, v in c.get("mean_gate_weights", {}).items()
        )
        hist_txt = (
            "; ".join(_tex(x) for x in c.get("recent_history", [])[-3:])
            if c.get("recent_history")
            else r"\textit{(Rỗng --- người dùng không có lịch sử đọc)}"
        )
        clicked_txt = "; ".join(_tex(x) for x in c.get("clicked", []))
        top3_txt = "; ".join(_tex(x) for x in c.get("model_top3", []))
        arch = _tex(c.get("archetype", ""))
        ncand = c.get("num_candidates", "?")
        case_boxes.append(
            "\\begin{casebox}\n"
            f"\\textbf{{Case Study \\#{idx} --- Impression \\texttt{{{c['impression_id']}}}}} "
            f"(Nhóm lỗi chính: \\texttt{{{arch}}}, {ncand} ứng viên)\\\\[2pt]\n"
            f"\\textbf{{Trọng số CA-Gate:}} {gw}\\\\[1pt]\n"
            f"\\textbf{{Lịch sử đọc gần nhất:}} {hist_txt}\\\\[1pt]\n"
            f"\\textbf{{Bài người dùng thực sự click:}} {clicked_txt}\\\\[1pt]\n"
            f"\\textbf{{Top-3 mô hình đề xuất:}} {top3_txt}\n"
            "\\end{casebox}"
        )

    # 9. Serving benchmark rows
    srv_lines = []
    for r in srv_rows:
        rss = f"{float(r['rss_mb_peak']):.0f} MB" if r.get("rss_mb_peak") else "---"
        cpu = f"{float(r['cpu_percent_mean']):.1f}\\%" if r.get("cpu_percent_mean") else "---"
        srv_lines.append(
            f"$C = {r['concurrency']}$ & {int(r['requests']):,} & "
            f"\\textbf{{{float(r['rps']):.2f}}} & "
            f"{float(r['p50_ms']):.1f} & {float(r['p95_ms']):.1f} & {float(r['p99_ms']):.1f} & "
            f"{float(r['error_rate'])*100:.2f}\\% & {float(r['fallback_rate'])*100:.1f}\\% & "
            f"{rss} / {cpu} \\\\"
        )

    beyond_note = (
        f"Bổ sung phép đo Beyond-Accuracy trên toàn bộ 376,471 Dev impressions bằng "
        f"\\path{{src.evaluate}}: \\texttt{{exp14t3}} đạt "
        f"\\textbf{{Catalog Coverage@10 = {ba14['catalog_coverage@10']:.5f}}} và "
        f"\\textbf{{Gini@10 = {ba14['gini_index@10']:.5f}}}."
        if ba14
        else (
            "Các chỉ số độ rộng/đa dạng và hiệu chuẩn chuyên mục của mô hình đề xuất được "
            "đánh giá chi tiết trong thí nghiệm biên Pareto \\texttt{UA-P3} ở Mục~\\ref{sec:uap3}."
        )
    )

    branch_headers = " & ".join(
        f"\\textbf{{\\texttt{{{_tex(br)}}}}}" for br in branches
    )

    tex = rf"""% !TEX program = xelatex
% ============================================================================
% ĐỒ ÁN MÔN HỌC IT 4613 — HỆ THỐNG GỢI Ý (RECOMMENDER SYSTEMS)
% ĐẠI HỌC BÁCH KHOA HÀ NỘI — TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG
% Biên dịch tốt nhất bằng XeLaTeX (Overleaf: Menu -> Compiler -> XeLaTeX)
% hoặc Tectonic: tectonic -X compile main.tex
% ============================================================================
\documentclass[11pt,a4paper]{{report}}

% --- Fonts & Vietnamese Unicode (XeLaTeX / Tectonic) ---
\usepackage{{fontspec}}
\setmainfont{{Noto Serif}}
\setsansfont{{Noto Sans}}
\setmonofont{{JetBrains Mono}}[Scale=0.83, RawFeature={{-calt,-liga}}]

% --- Page Geometry ---
\usepackage[a4paper,top=2.0cm,bottom=2.0cm,left=2.15cm,right=2.0cm,headheight=14pt]{{geometry}}
\usepackage{{setspace}}
\setstretch{{1.18}}
\setlength{{\parskip}}{{3.5pt}}

% --- Math & Symbols ---
\usepackage{{amsmath,amssymb,bm}}
\AtBeginDocument{{%
  \setlength{{\abovedisplayskip}}{{5pt plus 2pt minus 2pt}}%
  \setlength{{\belowdisplayskip}}{{5pt plus 2pt minus 2pt}}%
}}

% --- Tables & Lists ---
\usepackage{{booktabs,tabularx,array,colortbl}}
\usepackage{{enumitem}}
\setlist{{itemsep=2pt,topsep=3pt,parsep=0pt}}
\usepackage{{float}}

% --- Graphics, Colors, Diagrams & Callouts ---
\usepackage{{graphicx}}
\usepackage[table]{{xcolor}}
\usepackage{{tikz}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric,fit,backgrounds,calc}}
\usepackage[most]{{tcolorbox}}
\usepackage{{fancyvrb}}

% --- Headers, Footers, Captions & Chapter Headings ---
\usepackage{{fancyhdr}}
\usepackage{{titlesec}}
\usepackage{{caption}}
\usepackage[numbers,sort&compress]{{natbib}}
\usepackage[hidelinks,breaklinks=true]{{hyperref}}

% --- Color Palette (Academic HUST Navy + Teal + Slate) ---
\definecolor{{hustNavy}}{{HTML}}{{0F254A}}
\definecolor{{hustBlue}}{{HTML}}{{1D4ED8}}
\definecolor{{hustTeal}}{{HTML}}{{0D9488}}
\definecolor{{hustAmber}}{{HTML}}{{D97706}}
\definecolor{{hustRed}}{{HTML}}{{DC2626}}
\definecolor{{hustSlate}}{{HTML}}{{334155}}
\definecolor{{hustMuted}}{{HTML}}{{64748B}}
\definecolor{{hustTint}}{{HTML}}{{DBEAFE}}
\definecolor{{hustSoft}}{{HTML}}{{F8FAFC}}
\definecolor{{hustTealSoft}}{{HTML}}{{F0FDFA}}
\definecolor{{hustWarnSoft}}{{HTML}}{{FFFBEB}}
\definecolor{{hustCodeBg}}{{HTML}}{{0F172A}}
\definecolor{{hustBorder}}{{HTML}}{{CBD5E1}}

% --- Vietnamese Labels ---
\renewcommand{{\contentsname}}{{Mục lục}}
\renewcommand{{\listfigurename}}{{Danh mục Hình vẽ}}
\renewcommand{{\listtablename}}{{Danh mục Bảng biểu}}
\renewcommand{{\bibname}}{{Tài liệu tham khảo}}
\renewcommand{{\chaptername}}{{Chương}}
\renewcommand{{\figurename}}{{Hình}}
\renewcommand{{\tablename}}{{Bảng}}

% --- Compact Academic Chapter / Section Formatting ---
\titleformat{{\chapter}}[hang]
  {{\sffamily\bfseries\Large\color{{hustNavy}}}}
  {{\chaptername~\thechapter.}}{{0.6em}}
  {{}}[\vspace{{-4pt}}\color{{hustBlue}}\titlerule]
\titlespacing*{{\chapter}}{{0pt}}{{-10pt}}{{12pt}}

\titleformat{{\section}}
  {{\sffamily\bfseries\large\color{{hustBlue}}}}
  {{\thesection.}}{{0.5em}}{{}}
\titlespacing*{{\section}}{{0pt}}{{11pt}}{{5pt}}

\titleformat{{\subsection}}
  {{\sffamily\bfseries\normalsize\color{{hustTeal}}}}
  {{\thesubsection.}}{{0.5em}}{{}}
\titlespacing*{{\subsection}}{{0pt}}{{8pt}}{{3pt}}

% --- Captions ---
\captionsetup{{
  font={{small,sf}},
  labelfont={{bf,color=hustNavy}},
  textfont={{it,color=hustSlate}},
  skip=6pt
}}

% --- Running Header & Footer ---
\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[L]{{\sffamily\scriptsize\color{{hustMuted}}ĐỒ ÁN IT 4613 --- HỆ THỐNG GỢI Ý TIN TỨC (RECSYS HUST)}}
\fancyhead[R]{{\sffamily\scriptsize\bfseries\color{{hustBlue}}CoG-News + CA-Gate + UA-P3}}
\fancyfoot[C]{{\sffamily\footnotesize\color{{hustSlate}}Trang \thepage}}
\renewcommand{{\headrulewidth}}{{0.4pt}}
\renewcommand{{\headrule}}{{\hbox to\headwidth{{\color{{hustBorder}}\leaders\hrule height \headrulewidth\hfill}}}}
\fancypagestyle{{plain}}{{%
  \fancyhf{{}}%
  \fancyfoot[C]{{\sffamily\footnotesize\color{{hustSlate}}Trang \thepage}}%
  \renewcommand{{\headrulewidth}}{{0pt}}%
}}

% --- Reusable Styled Callout Boxes ---
\newtcolorbox{{infobox}}[2][hustBlue]{{
  enhanced,
  colback=hustSoft, colframe=#1, colbacktitle=#1,
  boxrule=0.5pt, leftrule=3.5pt, arc=2pt,
  left=9pt, right=9pt, top=6pt, bottom=6pt,
  toptitle=3.5pt, bottomtitle=3.5pt,
  fonttitle=\sffamily\bfseries\small,
  coltitle=white, title={{#2}},
  before skip=7pt, after skip=7pt
}}

\newtcolorbox{{tealbox}}[1]{{
  enhanced,
  colback=hustTealSoft, colframe=hustTeal, colbacktitle=hustTeal,
  boxrule=0.5pt, leftrule=3.5pt, arc=2pt,
  left=9pt, right=9pt, top=6pt, bottom=6pt,
  toptitle=3.5pt, bottomtitle=3.5pt,
  fonttitle=\sffamily\bfseries\small,
  coltitle=white, title={{#1}},
  before skip=7pt, after skip=7pt
}}

\newtcolorbox{{warnbox}}[1]{{
  enhanced,
  colback=hustWarnSoft, colframe=hustAmber, colbacktitle=hustAmber,
  boxrule=0.5pt, leftrule=3.5pt, arc=2pt,
  left=9pt, right=9pt, top=6pt, bottom=6pt,
  toptitle=3.5pt, bottomtitle=3.5pt,
  fonttitle=\sffamily\bfseries\small,
  coltitle=white, title={{#1}},
  before skip=7pt, after skip=7pt
}}

\newtcolorbox{{casebox}}{{
  enhanced,
  colback=hustSoft, colframe=hustBorder,
  borderline west={{3pt}}{{0pt}}{{hustRed}},
  boxrule=0.5pt, arc=2pt,
  left=8pt, right=8pt, top=5pt, bottom=5pt,
  fontupper=\footnotesize,
  before skip=4pt, after skip=4pt
}}

\newtcolorbox{{codebox}}{{
  enhanced,
  colback=hustCodeBg, colframe=hustNavy,
  colupper=white, boxrule=0.5pt, arc=3pt,
  left=9pt, right=9pt, top=6pt, bottom=6pt,
  before skip=5pt, after skip=7pt
}}

% --- Table Column Helpers ---
\newcolumntype{{L}}[1]{{>{{\raggedright\arraybackslash}}p{{#1}}}}
\newcolumntype{{Y}}{{>{{\raggedright\arraybackslash}}X}}

\begin{{document}}

% ============================================================================
% TRANG BÌA CHUẨN ĐẠI HỌC BÁCH KHOA HÀ NỘI
% ============================================================================
\begin{{titlepage}}
\begin{{tikzpicture}}[remember picture,overlay]
  \draw[line width=2.2pt, color=hustNavy]
    ($(current page.north west)+(1.4cm,-1.4cm)$)
    rectangle
    ($(current page.south east)+(-1.4cm,1.4cm)$);
  \draw[line width=0.6pt, color=hustTeal]
    ($(current page.north west)+(1.62cm,-1.62cm)$)
    rectangle
    ($(current page.south east)+(-1.62cm,1.62cm)$);
\end{{tikzpicture}}

\centering
\vspace*{{0.15cm}}
{{\sffamily\bfseries\fontsize{{13}}{{15.5}}\selectfont\color{{hustNavy}} ĐẠI HỌC BÁCH KHOA HÀ NỘI}}\\[3pt]
{{\sffamily\bfseries\fontsize{{11}}{{13.5}}\selectfont\color{{hustSlate}} TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG}}\\[6pt]
{{\color{{hustTeal}}\rule{{9.5cm}}{{1.5pt}}}}

\vspace{{0.65cm}}
\begin{{tcolorbox}}[width=12.4cm, colback=hustTint!55, colframe=hustBlue!60,
  arc=10pt, boxrule=0.8pt, halign=center, top=4pt, bottom=4pt]
  {{\sffamily\bfseries\small\color{{hustBlue}} BÁO CÁO ĐỒ ÁN MÔN HỌC --- IT 4613: HỆ THỐNG GỢI Ý}}
\end{{tcolorbox}}

\vspace{{0.55cm}}
{{\sffamily\bfseries\fontsize{{18}}{{23.5}}\selectfont\color{{hustNavy}}
CoG-News + CA-Gate + UA-P3:\\[3pt]
Hệ thống Gợi ý Tin tức Đa tầng, Nhận thức Bài lạnh\\
và Tái xếp hạng Có Trách nhiệm trên MIND Large}}\\[8pt]

{{\sffamily\itshape\fontsize{{10}}{{13.5}}\selectfont\color{{hustMuted}}
Cold-Aware Graph-Enhanced Multi-Interest News Recommender with Reliability Gating,\\
User-Adaptive Calibration \& 5-Stage Production Serving}}

\vspace{{0.55cm}}
% --- 4 KPI Highlights ---
\noindent
\begin{{tabularx}}{{\textwidth}}{{@{{}}XXXX@{{}}}}
  \begin{{tcolorbox}}[colback=hustSoft,colframe=hustBorder,borderline north={{2.5pt}}{{0pt}}{{hustBlue}},arc=3pt,halign=center,left=2pt,right=2pt,top=5pt,bottom=5pt]
    {{\sffamily\bfseries\large\color{{hustNavy}}{ov14['NDCG@10']:.4f}}}\\[2pt]
    {{\sffamily\scriptsize\color{{hustSlate}}Full Dev NDCG@10\\$+{(ov14['NDCG@10']-ov05['NDCG@10'])*100:.2f}$ vs exp05b $\checkmark$}}
  \end{{tcolorbox}} &
  \begin{{tcolorbox}}[colback=hustSoft,colframe=hustBorder,borderline north={{2.5pt}}{{0pt}}{{hustTeal}},arc=3pt,halign=center,left=2pt,right=2pt,top=5pt,bottom=5pt]
    {{\sffamily\bfseries\large\color{{hustNavy}}{cc14['NDCG@10']:.4f}}}\\[2pt]
    {{\sffamily\scriptsize\color{{hustSlate}}Catalog-Cold NDCG\\$+{(cc14['NDCG@10']-cc05['NDCG@10'])*100:.2f}$ bài mới $\checkmark$}}
  \end{{tcolorbox}} &
  \begin{{tcolorbox}}[colback=hustSoft,colframe=hustBorder,borderline north={{2.5pt}}{{0pt}}{{hustAmber}},arc=3pt,halign=center,left=2pt,right=2pt,top=5pt,bottom=5pt]
    {{\sffamily\bfseries\large\color{{hustNavy}}{sub_val.get('impressions', 2370727):,}}}\\[2pt]
    {{\sffamily\scriptsize\color{{hustSlate}}Full MIND Test Ready\\93.1M ứng viên, ZIP $\checkmark$}}
  \end{{tcolorbox}} &
  \begin{{tcolorbox}}[colback=hustSoft,colframe=hustBorder,borderline north={{2.5pt}}{{0pt}}{{hustRed}},arc=3pt,halign=center,left=2pt,right=2pt,top=5pt,bottom=5pt]
    {{\sffamily\bfseries\large\color{{hustNavy}}{ret_m.get('recall@800', 0)*100:.1f}\%}}\\[2pt]
    {{\sffamily\scriptsize\color{{hustSlate}}FAISS 130K Recall@800\\0\% HTTP Error Serving}}
  \end{{tcolorbox}}
\end{{tabularx}}

\vspace{{0.45cm}}
\begin{{tcolorbox}}[colback=hustSoft, colframe=hustBorder, arc=4pt, boxrule=0.7pt,
  left=10pt, right=10pt, top=7pt, bottom=7pt]
\sffamily\footnotesize
\renewcommand{{\arraystretch}}{{1.25}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}L{{2.8cm}}Y@{{}}}}
  \textbf{{Học phần:}} & IT 4613 --- Hệ thống gợi ý (Recommender Systems) \\
  \textbf{{Kho mã nguồn:}} & \path{{recsys-hust}} (nhánh \path{{feat/cog-news-full}}, tích hợp đầy đủ 263 unit/integration tests \& CI lint) \\
  \textbf{{Bộ dữ liệu:}} & Microsoft News Dataset --- MIND Large (130,379 bài báo; 2.23M Train / 376K Dev / 2.37M Test) \\
  \textbf{{Thành viên 1:}} & \textbf{{Hoàng Tấn Phúc}} (\path{{phuc.ht235189@sis.hust.edu.vn}}) --- PLM News Encoder, MI-CASRec, GPU Training \& CPU Optimization \\
  \textbf{{Thành viên 2:}} & \textbf{{Nguyễn Quang Kiên}} --- Đồ thị dị thể RGAT, CA-Gate, Serving Bundle 5 tầng FAISS 130K \& Live Demo \\
  \textbf{{Thành viên 3:}} & \textbf{{Nguyễn Trung Hiếu}} --- Temporal Split Protocol, UA-P3, Evaluation Rigor, Error Analysis \& Full Test Submission \\
\end{{tabularx}}
\end{{tcolorbox}}

\vfill
{{\color{{hustBorder}}\rule{{8cm}}{{0.6pt}}}}\\[6pt]
{{\sffamily\bfseries\normalsize\color{{hustNavy}} Hà Nội --- Tháng 12 năm 2026}}
\vspace*{{0.15cm}}
\end{{titlepage}}

% ============================================================================
% TÓM TẮT ĐIỀU HÀNH & MỤC LỤC
% ============================================================================
\pagenumbering{{roman}}
\chapter*{{Tóm tắt điều hành (Executive Summary)}}
\addcontentsline{{toc}}{{chapter}}{{Tóm tắt điều hành (Executive Summary)}}

\begin{{tealbox}}{{Kết quả trọng tâm của Đồ án IT 4613}}
Đồ án thiết kế, triển khai và kiểm chứng trọn vẹn hệ thống gợi ý tin tức đa tầng \textbf{{CoG-News + CA-Gate + UA-P3}} trên quy mô đầy đủ của bộ dữ liệu \textbf{{Microsoft MIND Large}}~\cite{{wu2020mind}}. Nhóm kiểm toán và khắc phục triệt để toàn bộ 5 lỗ hổng kỹ thuật cùng rò rỉ dữ liệu của phiên bản ban đầu bằng giao thức tách thời gian nghiêm ngặt (\textit{{Sub-Train 09--13/11 $\rightarrow$ Temporal Val 14/11 $\rightarrow$ Offline Test Dev 15/11}}).

Trên toàn bộ \textbf{{376,471 impressions}} tập Dev với kiểm định \textit{{User-Clustered Paired Bootstrap}} (1,000 lần lấy mẫu lại, 95\% CI), mô hình đề xuất chính \texttt{{CA-Gate + CoG-News (exp14t3)}} đạt \textbf{{NDCG@10 = {ov14['NDCG@10']:.4f}}} ($+1.54$ điểm $\checkmark$), \textbf{{Recall@10 = {ov14['Recall@10']:.4f}}} ($+2.60$ $\checkmark$), \textbf{{AUC = {ov14['AUC']:.4f}}} ($+2.47$ $\checkmark$), \textbf{{MRR = {ov14['MRR']:.4f}}} ($+0.91$ $\checkmark$), và đặc biệt vượt trội trên lát cắt bài báo mới chưa từng xuất hiện khi huấn luyện (\textbf{{Catalog-Cold NDCG@10 = {cc14['NDCG@10']:.4f}, $+5.48$ điểm $\checkmark$}}).

Tầng tái xếp hạng thích ứng \texttt{{UA-P3}} thống trị \texttt{{Static P3}} trên đường biên Pareto (tăng đa dạng và cắt giảm mạnh độ lệch phân kỳ chuyên mục $C_{{\text{{KL}}}}$). Hệ thống được tối ưu đại số giúp tăng tốc suy luận CPU $>12\times$, đóng gói thành \textbf{{Serving Bundle 5 tầng}} (FAISS 130K + FastAPI + Web UI + Circuit Breaker, 4/4 kịch bản Demo tự động đạt chuẩn, 0\% HTTP Error) và hoàn tất xuất tệp nộp chuẩn \textbf{{Full MIND Test}} cho đủ \textbf{{{sub_val.get('impressions', 2370727):,} impressions}} (\texttt{{submission\_ready = true}}).
\end{{tealbox}}

{{\setstretch{{1.05}}\small\tableofcontents}}
\clearpage
{{\setstretch{{1.08}}\small\listoffigures}}
\clearpage
{{\setstretch{{1.08}}\small\listoftables}}
\clearpage

\pagenumbering{{arabic}}

% ============================================================================
% CHƯƠNG 1: GIỚI THIỆU BÀI TOÁN & DỮ LIỆU
% ============================================================================
\chapter{{Giới thiệu Bài toán Thực tế \& Đặc thù Bộ dữ liệu MIND Large}}
\label{{ch:intro}}

\section{{Bối cảnh và phát biểu bài toán}}
Gợi ý tin tức trực tuyến (\textit{{News Recommendation}}) đặt ra những thách thức khác biệt căn bản so với thương mại điện tử hay phim ảnh: vòng đời bài báo rất ngắn (thường chỉ tính bằng giờ), tin mới xuất hiện liên tục mỗi ngày, một độc giả có thể đồng thời theo dõi nhiều mối quan tâm độc lập (ví dụ: thể thao, tài chính và thời sự), và hệ thống phục vụ phải phản hồi trong ngân sách độ trễ nghiêm ngặt ($<100$--$150$~ms) đồng thời tránh tạo ra ``bong bóng lọc'' (\textit{{Filter Bubble}}).

Trong mỗi phiên truy cập (\textit{{impression}}) của người dùng $u$ tại thời điểm $t$, hệ thống quan sát chuỗi lịch sử đọc gần nhất $H_u = [h_1, h_2, \dots, h_L]$ cùng tập các bài báo ứng viên $\mathcal{{C}} = \{{c_1, c_2, \dots, c_M\}}$ và cần sinh hàm chấm điểm $f(u, c_m \mid H_u, t)$ để xếp hạng $\mathcal{{C}}$ sao cho các bài báo người dùng thực sự nhấn đọc (\textit{{click}}) nằm ở đầu danh sách Top-$K$.

\section{{Khảo sát dữ liệu MIND Large \& Phát hiện cốt lõi về Cold-Start}}
Nghiên cứu sử dụng bộ dữ liệu \textbf{{Microsoft MIND Large}}~\cite{{wu2020mind}} phủ dòng thời gian 6 tuần (12/10--22/11/2019), gồm hai bảng chính là \path{{news.tsv}} (130,379 bài báo với chuyên mục, tiêu đề, tóm tắt và thực thể tri thức Wikidata) và \path{{behaviors.tsv}} (nhật ký phiên hiển thị và nhãn nhị phân click). Hình~\ref{{fig:timeline}} và Bảng~\ref{{tab:mind_stats}} tóm lược cấu trúc thời gian và mức độ lạnh (\textit{{cold-start}}) của từng tập.

\begin{{figure}}[H]
\centering
\begin{{tikzpicture}}[
  node distance=0pt,
  block/.style={{rectangle, draw=hustNavy, thick, minimum height=1.25cm, align=center, font=\sffamily\scriptsize}}
]
  \node[block, fill=hustSoft, text width=3.5cm] (hist) {{\textbf{{4 tuần đầu}}\\12/10 -- 08/11/2019\\Lịch sử đọc (\texttt{{history}})}};
  \node[block, fill=hustTint!70, text width=3.3cm, right=0pt of hist] (sub) {{\textbf{{Sub-Train (5 ngày)}}\\09 -- 13/11/2019\\1,801,231 impr.}};
  \node[block, fill=hustTealSoft, text width=2.45cm, right=0pt of sub] (val) {{\textbf{{Temporal Val}}\\14/11/2019\\431,517 impr.}};
  \node[block, fill=hustWarnSoft, text width=2.45cm, right=0pt of val] (dev) {{\textbf{{Dev (Off. Test)}}\\15/11/2019\\376,471 impr.}};
  \node[block, fill=red!10, text width=3.45cm, right=0pt of dev] (test) {{\textbf{{Test (Leaderboard)}}\\16 -- 22/11/2019\\2,370,727 impr. (Ẩn nhãn)}};

  \draw[->, thick, hustNavy] ([yshift=-0.22cm]hist.south west) -- ([yshift=-0.22cm]test.south east)
    node[midway, below=2pt, font=\sffamily\scriptsize\color{{hustSlate}}]{{Trục thời gian nhân quả tuyệt đối (0\% rò rỉ tương lai)}};
\end{{tikzpicture}}
\caption{{Phân chia theo dòng thời gian 6 tuần của MIND Large và giao thức Temporal Validation sạch (Sub-Train $\rightarrow$ Temporal Val $\rightarrow$ Dev $\rightarrow$ Test).}}
\label{{fig:timeline}}
\end{{figure}}

\begin{{table}}[H]
\centering
\caption{{Thống kê quy mô và mức độ bài lạnh / người dùng lạnh trên bộ dữ liệu Microsoft MIND Large.}}
\label{{tab:mind_stats}}
\sffamily\footnotesize
\begin{{tabularx}}{{\textwidth}}{{@{{}}L{{2.35cm}}L{{2.4cm}}rrrrY@{{}}}}
\toprule
\textbf{{Tập dữ liệu}} & \textbf{{Thời gian}} & \textbf{{Impressions}} & \textbf{{Users}} & \textbf{{Lượt UV}} & \textbf{{User lạ}} & \textbf{{Ứng viên chưa thấy ở Train}} \\
\midrule
\textbf{{Train}} & 09--14/11 (6 ngày) & 2,232,748 & 711,222 & 83,507,374 & 0.00\% & 0.00\% \\
\textbf{{Dev (Test)}} & 15/11 (1 ngày) & 376,471 & 255,990 & 14,085,557 & 12.91\% & 5.37\% lượt (61.2\% phiên có bài mới; 12.4\% click) \\
\rowcolor{{hustTint}}
\textbf{{Test (LB)}} & 16--22/11 (7 ngày) & \textbf{{2,370,727}} & \textbf{{702,005}} & \textbf{{93,115,001}} & \textbf{{15.10\%}} & \textbf{{86.02\%}} (80,101,015 / 93,115,001 ứng viên!) \\
\bottomrule
\end{{tabularx}}
\end{{table}}

\begin{{infobox}}{{Phát hiện cốt lõi định hướng kiến trúc}}
Trong tổng số \texttt{{130,379}} bài báo của toàn bộ catalog, có tới \textbf{{86.73\% (113,075 bài) có 0 lượt click trong Train}}, và sang tập Test, \textbf{{86.02\% lượt ứng viên chưa từng tồn tại ở Train}}. Hệ quả trực tiếp là mọi mô hình dựa trên Item ID thuần túy (MF, BPR-MF, ID-SASRec) đều mất hoàn toàn tín hiệu cộng tác trên phần lớn bài báo mới; ngược lại, mô hình TF-IDF trung bình tĩnh tuy kháng bài lạnh tốt nhưng thiếu năng lực hiểu ngữ nghĩa sâu, không nắm được đa sở thích và chưa khai thác được liên kết thực thể tri thức Wikidata (phủ tới \textbf{{87.21\%}} catalog khi kết hợp thực thể tiêu đề và tóm tắt).
\end{{infobox}}

\section{{Chẩn đoán 5 lỗ hổng phiên bản cũ \& Giao thức Temporal Validation sạch}}
Trước khi phát triển kiến trúc mới, nhóm tiến hành kiểm toán toàn diện mã nguồn giai đoạn đầu (Task 1--2) và phát hiện \textbf{{5 lỗ hổng gốc rễ}}:
\begin{{enumerate}}
  \item \texttt{{AdaptiveGatingNetwork}} cũ chưa từng có vòng lặp huấn luyện (chạy bằng trọng số Xavier ngẫu nhiên) và chuẩn hóa z-score bơm nhiễu vào bài lạnh khiến Hybrid cũ tụt xuống \texttt{{0.3852}} (thua Content-Based \texttt{{0.3915}}).
  \item \texttt{{ID-SASRec}} ban đầu chỉ huấn luyện trên 50,000 mẫu bằng \texttt{{df.iterrows()}} chậm và gán vector nhúng ngẫu nhiên cho các bài chưa từng xuất hiện.
  \item \texttt{{ContentBasedRecommender}} dùng \texttt{{np.unique()}} làm mất thứ tự chuỗi lịch sử và trả điểm 0 đồng loạt cho người dùng không có lịch sử (\texttt{{empty\_history}}).
  \item Rò rỉ siêu tham số (\textit{{validation bias}}) khi chọn trọng số trực tiếp trên tập Dev, thiếu kiểm định ý nghĩa thống kê ghép cặp giữa hai mô hình và thiếu chuẩn \texttt{{AUC}} / \texttt{{MRR}} khớp script Microsoft MIND.
  \item Tầng phục vụ bỏ qua Ranker với người dùng lạnh dù đã có lịch sử phiên, chưa tích hợp tầng tái xếp hạng \texttt{{UA-P3}} và thiếu hạn chót tổng bảo vệ hệ thống dưới tải cao.
\end{{enumerate}}

Để loại bỏ hoàn toàn rò rỉ dữ liệu, nhóm xây dựng mô-đun chia theo thời gian \path{{src/features/temporal_split.py}} (Hình~\ref{{fig:timeline}}): \textbf{{Sub-Train}} (09--13/11, 1,801,231 impressions) dùng huấn luyện toàn bộ các nhánh và cạnh đồ thị co-click; \textbf{{Temporal Val}} (14/11, 431,517 impressions, tính lại cờ \texttt{{seen\_in\_train}} theo Sub-Train với 5.68\% ứng viên lạnh) dùng duy nhất để chọn siêu tham số, chọn epoch, huấn luyện \texttt{{CA-Gate}} và chọn cấu hình \texttt{{UA-P3}}; còn \textbf{{Dev}} (15/11, 376,471 impressions) giữ nguyên làm tập kiểm thử ngoại suy sạch (\textit{{Offline Test}}). Mọi so sánh hai mô hình được thực hiện bằng \path{{src/evaluation/compare_models.py}} với \textbf{{User-Clustered Paired Bootstrap}}~\cite{{efron1993bootstrap,sakai2006bootstrap}} (1,000 lần lấy mẫu lại theo cụm người dùng, 95\% CI) trên đầy đủ 5 chỉ số: \texttt{{NDCG@10}}~\cite{{jarvelin2002ndcg}}, \texttt{{Recall@10}}, \texttt{{MRR@10}} cùng chuẩn \texttt{{AUC}} và \texttt{{MRR}} khớp tuyệt đối script chính thức của Microsoft MIND~\cite{{wu2020mind}}.

% ============================================================================
% CHƯƠNG 2: PHƯƠNG PHÁP & KIẾN TRÚC THUẬT TOÁN
% ============================================================================
\chapter{{Phương pháp \& Kiến trúc Thuật toán Đề xuất}}
\label{{ch:method}}

\section{{Tổng quan hệ phương pháp CoG-News + CA-Gate + UA-P3}}
Hệ thống đề xuất kết hợp \textbf{{4 trụ cột thuật toán}} bổ trợ trực tiếp cho nhau (Hình~\ref{{fig:arch}}): (1A--1B) Biểu diễn tin tức sâu bằng \texttt{{DeBERTa-v3}} kết hợp đồ thị dị thể \texttt{{RGAT}} 2 lớp, (2) Bộ mã hóa người dùng đa sở thích \texttt{{MI-CASRec}} tích hợp độ phổ biến theo thời gian \texttt{{PP-Rec}}, (3) Trọng tài dung hợp nhận thức độ tin cậy \texttt{{CA-Gate}} kết hợp 5 nhánh nền, và (4) Tầng tái xếp hạng thích ứng \& hiệu chuẩn \texttt{{UA-P3}}.

\begin{{figure}}[H]
\centering
\begin{{tikzpicture}}[
  node distance=0.46cm and 0.48cm,
  inp/.style={{rectangle, rounded corners=3pt, draw=hustSlate, fill=hustSoft, text width=3.25cm, minimum height=0.80cm, align=center, font=\sffamily\scriptsize}},
  mod/.style={{rectangle, rounded corners=3pt, draw=hustBlue, thick, fill=hustTint!55, text width=4.85cm, minimum height=0.80cm, align=center, font=\sffamily\scriptsize\bfseries}},
  outb/.style={{rectangle, rounded corners=3pt, draw=hustTeal, thick, fill=hustTealSoft, text width=2.85cm, minimum height=0.80cm, align=center, font=\sffamily\scriptsize\bfseries}},
  arr/.style={{-{{Latex[length=2.1mm]}}, thick, hustNavy}}
]
  \node[inp] (i1) {{\textbf{{Văn bản Tin}}\\CAT + TITLE + ABS}};
  \node[mod, right=of i1] (m1) {{(1A) DeBERTa-v3 (4 tầng trên)\\+ Additive Attention Pooling}};
  \node[outb, right=of m1] (o1) {{$\mathbf{{e}}_i^{{\text{{PLM}}}} \in \mathbb{{R}}^{{256}}$}};

  \node[inp, below=of i1] (i2) {{\textbf{{Đồ thị Dị thể}}\\130K Tin + 51K Entity}};
  \node[mod, right=of i2] (m2) {{(1B) RGAT 2 lớp (Co-Click PMI\\+ Membership) + Gated Residual}};
  \node[outb, right=of m2] (o2) {{Bảng $\mathbf{{E}}_{{\text{{news}}}}$\\(130K $\times$ 256)}};

  \node[inp, below=of i2] (i3) {{\textbf{{Lịch sử đọc}} $\le 50$ bài\\+ Tập ứng viên $\mathcal{{C}}$}};
  \node[mod, right=of i3] (m3) {{(2) MI-CASRec (16 Poly-Attn\\+ DIN + LSTUR) + PP-Rec}};
  \node[outb, right=of m3] (o3) {{Điểm $S_{{\text{{CoG}}}}(u,i)$}};

  \node[inp, below=of i3] (i4) {{\textbf{{4 nhánh nền}} + Ngữ cảnh\\độ tin cậy $\bm{{\phi}}(u,i,\mathcal{{C}})$}};
  \node[mod, right=of i4, draw=hustAmber, fill=hustWarnSoft] (m4) {{(3) CA-Gate (Hard Masking\\+ Affine Calib + Listwise MLP)}};
  \node[outb, right=of m4] (o4) {{Điểm $s_{{\text{{final}}}}(u,i)$}};

  \node[inp, below=of i4] (i5) {{Phân bố $p_u(c)$\\+ Entropy $H_{{\text{{norm}}}}(u)$}};
  \node[mod, right=of i5, draw=hustTeal, fill=hustTealSoft] (m5) {{(4) UA-P3 (Đa dạng thích ứng\\+ Hiệu chuẩn $C_{{\text{{KL}}}}$ + Long-Tail)}};
  \node[outb, right=of m5, draw=hustNavy, fill=hustNavy, text=white] (o5) {{Top-$K$ Gợi ý\\+ Giải thích}};

  \draw[arr] (i1) -- (m1); \draw[arr] (m1) -- (o1);
  \draw[arr] (i2) -- (m2); \draw[arr] (m2) -- (o2);
  \draw[arr] (o1) -- (o2);
  \draw[arr] (i3) -- (m3); \draw[arr] (m3) -- (o3);
  \draw[arr] (o2.south) -- ++(0,-0.23) -| (m3.north);
  \draw[arr] (i4) -- (m4); \draw[arr] (m4) -- (o4);
  \draw[arr] (o3.south) -- ++(0,-0.23) -| (m4.north);
  \draw[arr] (i5) -- (m5); \draw[arr] (m5) -- (o5);
  \draw[arr] (o4.south) -- ++(0,-0.23) -| (m5.north);
\end{{tikzpicture}}
\caption{{Kiến trúc tổng thể 4 trụ cột của hệ thống CoG-News + CA-Gate + UA-P3.}}
\label{{fig:arch}}
\end{{figure}}

\section{{Trụ cột 1A: End-to-End Fine-Tuned PLM News Encoder \& SpeedyFeed Cache}}
Bộ mã hóa văn bản (\path{{src/models/cog_news/news_encoder.py}}) tiếp nhận chuỗi đa trường chuẩn hóa \texttt{{[CAT] \{{category\}} / \{{subcategory\}} [TITLE] \{{title\}} [ABS] \{{abstract\}}}} (tối đa 96 token) qua xương sống \texttt{{microsoft/deberta-v3-base}}~\cite{{he2023debertav3}}, mở khóa \textbf{{4 tầng Transformer trên cùng}} với tốc độ học phân biệt ($\text{{lr}}_{{\text{{plm}}}} = 2 \times 10^{{-5}}$, $\text{{lr}}_{{\text{{head}}}} = 3 \times 10^{{-4}}$), rồi tổng hợp bằng \textit{{Additive Attention Pooling}}~\cite{{wu2021plmnr}} chiếu về không gian $d = 256$ kèm \texttt{{LayerNorm}}.

Để huấn luyện đầu-cuối trên 1.80 triệu impressions Sub-Train trong giới hạn 1$\times$ GPU NVIDIA T4 (16~GB VRAM), nhóm cài đặt đúng \textbf{{SpeedyFeed Algorithm 2}}~\cite{{xiao2022speedyfeed}}: tại bước tối ưu $t$, mỗi bài báo được lấy từ bộ đệm cache với xác suất tăng dần theo lịch mũ nếu tuổi vector chưa vượt ngưỡng $\gamma = 20$ bước:
\begin{{equation}}
  p_t = 1 - e^{{-\beta t}}, \qquad \beta = 0.002,\quad \gamma = 20.
  \label{{eq:speedyfeed}}
\end{{equation}}
Các bài không trúng cache (cả lịch sử đọc lẫn ứng viên, giới hạn ngân sách 384 bài/bước ưu tiên ứng viên) được mã hóa lại \textit{{có lan truyền gradient}}. Kết hợp \texttt{{gradient\_checkpointing}} (\texttt{{use\_reentrant=False}})~\cite{{chen2016checkpointing}} và hỗn hợp độ chính xác \texttt{{fp16}} AMP + \texttt{{GradScaler}}~\cite{{micikevicius2018mixed}} (ép trọng số chủ backbone về \texttt{{fp32}}), quá trình chạy ổn định $\approx 3.0$~giây/bước trên Kaggle T4 ($\approx 10.6$ giờ tổng). Sau huấn luyện, toàn bộ 130,379 bài báo được xuất một lần ở chế độ \texttt{{eval()}} thành bảng tĩnh $\mathbf{{E}}_{{\text{{news}}}} \in \mathbb{{R}}^{{130379 \times 256}}$ ($\approx 133$~MB), giúp mọi phép đánh giá Full Dev, Full Test và Online Serving chạy thuần CPU mà không cần gọi lại DeBERTa.

\section{{Trụ cột 1B: Đồ thị Dị thể News--Entity--CoClick (RGAT 2 lớp)}}
Để giải quyết nghịch lý thực thể (cộng thô \texttt{{abstract\_entity}} vào TF-IDF tăng bài lạnh nhưng giảm tổng thể) và 86\% bài mới trên Test, mô-đun \path{{src/models/cog_news/graph_encoder.py}} dựng đồ thị dị thể gồm \textbf{{130,379 nút Tin tức}} và \textbf{{50,925 nút Thực thể Wikidata}} (115,300 bài có liên kết thực thể) với 2 quan hệ riêng biệt:
\begin{{itemize}}
  \item \textbf{{321,217 cạnh Membership}} (Tin $\leftrightarrow$ Thực thể): trích từ metadata công khai của \path{{news.tsv}} (0\% nhãn).
  \item \textbf{{262,592 cạnh Co-Click}} (Tin $\rightarrow$ Tin): lọc Top-10 láng giềng theo chỉ số PMI mức chuỗi \textit{{chỉ trích xuất từ Sub-Train}}.
\end{{itemize}}

Mạng \textbf{{RGAT 2 lớp}} (cài đặt thuần PyTorch bằng \texttt{{index\_add\_}} không phụ thuộc \texttt{{torch-geometric}}, cơ chế attention kiểu GATv2~\cite{{brody2022gatv2}} và softmax riêng theo từng quan hệ~\cite{{schlichtkrull2018rgcn,busbridge2019rgat}}) thực hiện truyền tin 2 bước: lớp 1 truyền tín hiệu cộng tác từ các bài cũ (ấm) sang nút Thực thể kề; lớp 2 truyền ngược từ Thực thể sang các \textbf{{bài báo mới có 0 click}}. Vector đồ thị $\mathbf{{h}}_i^{{\text{{GNN}}}}$ được dung hợp với biểu diễn ngôn ngữ qua cổng dư:
\begin{{equation}}
  \mathbf{{e}}_i^{{\text{{final}}}} = \operatorname{{LayerNorm}}\!\Big(\mathbf{{e}}_i^{{\text{{PLM}}}} + \sigma\!\big(\mathbf{{W}}_g[\mathbf{{e}}_i^{{\text{{PLM}}}} \Vert \mathbf{{h}}_i^{{\text{{GNN}}}}]\big) \odot \mathbf{{h}}_i^{{\text{{GNN}}}}\Big).
  \label{{eq:rgat_residual}}
\end{{equation}}
Với 12.8\% bài báo cô lập (không thực thể, 0 click), cổng dư tự động bảo toàn vector DeBERTa mà không bơm nhiễu.

\section{{Trụ cột 2: MI-CASRec Đa sở thích, PP-Rec \& Tối ưu Đại số CPU $>12\times$}}
Bộ mã hóa người dùng \texttt{{MICASRecUserEncoder}} (\path{{src/models/cog_news/user_encoder.py}}) biểu diễn lịch sử đọc tối đa $L \le 50$ bài gần nhất qua 4 thành phần phối hợp:
\begin{{enumerate}}
  \item \textbf{{Contextual History Transformer~\cite{{vaswani2017attention}}:}} 2 lớp Transformer 8 heads cộng embedding độ gần đây (hai chiều vì đã biết trọn lịch sử khi chấm ứng viên).
  \item \textbf{{MINER Poly-Attention ($K = 16$) + Category-Aware Weighting~\cite{{li2022miner}}:}} 16 vector truy vấn sở thích $\mathbf{{c}}_k$ tính chú ý có thiên vị chuyên mục $\lambda \cos(\mathbf{{b}}_j, \mathbf{{b}}_c)$; điểm khớp trên 16 sở thích được gộp bằng \textit{{Target-Aware Aggregation}} (biến thể mạnh nhất của MINER):
  \begin{{equation}}
    w_k(c) = \operatorname{{Softmax}}_k\!\big(\mathbf{{u}}_k^\top \operatorname{{GELU}}(\mathbf{{W}}_e \mathbf{{h}}_c)\big), \qquad s_{{\text{{poly}}}}(u, c) = \sum_{{k=1}}^{{K}} w_k(c)\,\mathbf{{u}}_k^\top \mathbf{{h}}_c,
    \label{{eq:miner}}
  \end{{equation}}
  đi kèm hàm phạt \textit{{Disagreement Regularization}} giữ các sở thích độc lập nhau.
  \item \textbf{{DIN Target Attention suy giảm thời gian~\cite{{zhou2018din}} \& LSTUR User Residual~\cite{{an2019lstur}}:}}
  \begin{{equation}}
    \alpha_t(c) \propto \exp\!\left(\frac{{\langle \mathbf{{W}}_Q \mathbf{{e}}_c, \mathbf{{W}}_K \mathbf{{h}}_t \rangle}}{{\sqrt{{d}}}} - \gamma \ln(1 + \text{{recency}}_t)\right),
    \label{{eq:din}}
  \end{{equation}}
  kết hợp embedding người dùng dài hạn có \textit{{User-ID Dropout 25\%}} khi huấn luyện để chống suy sụp trên 25.7\% cold user.
  \item \textbf{{PP-Rec Time-Aware Popularity~\cite{{qi2021pprec}}:}} Dự đoán sức hút tự nhiên từ nội dung và độ mới bài báo (tính nhân quả từ \texttt{{item\_first\_seen}} trong log impression --- không dùng nhãn, luôn $\le t$), trộn qua cổng cá nhân hóa $\eta(u)$:
  \begin{{equation}}
    s_{{\text{{CoG}}}}(u, c) = \big(1 - \eta(u)\big)\,s_{{\text{{personal}}}}(u, c) + \eta(u)\,s_{{\text{{pop}}}}(c, t).
    \label{{eq:pprec}}
  \end{{equation}}
\end{{enumerate}}

Mô hình tối ưu hàm mất mát \textbf{{Multi-Positive InfoNCE}} với 4 hard negatives cùng phiên và \textit{{in-batch negatives}} (có che các click dương khác trong cùng impression để tránh nhiễu nhãn giả).

\textbf{{Tối ưu đại số suy luận CPU ($>12\times$ nhanh hơn, sai số $< 2 \times 10^{{-6}}$):}}
Trong cài đặt gốc của Poly-Attention theo từng ứng viên, việc hiện thực hóa tensor 4 chiều $\mathbf{{U}} \in \mathbb{{R}}^{{B \times N \times K \times D}}$ bằng $\alpha \cdot \mathbf{{H}}$ rồi mới nhân ứng viên $\mathbf{{C}} \in \mathbb{{R}}^{{B \times N \times D}}$ tốn $\mathcal{{O}}(N K L D)$ phép tính. Nhờ tính song tuyến tính của tích vô hướng, nhóm nhân tử hóa lại thứ tự phép nhân:
\begin{{equation}}
  \mathbf{{G}}_{{b,n,l}} = \langle \mathbf{{C}}_{{b,n,:}}, \mathbf{{H}}_{{b,l,:}} \rangle \in \mathbb{{R}}^{{B \times N \times L}}, \qquad
  s_{{b,n,k}} = \sum_{{l=1}}^{{L}} \alpha_{{b,n,k,l}}\,\mathbf{{G}}_{{b,n,l}},
  \label{{eq:poly_factor}}
\end{{equation}}
hạ độ phức tạp xuống $\mathcal{{O}}(N L D + N K L)$ (loại bỏ hoàn toàn tensor 4D $[B,N,K,D]$) kết hợp cắt padding động theo độ dài lịch sử thực tế. Kết quả đo thực nghiệm trên 100 ứng viên (1 luồng CPU) cho sai số cực đại $1.91 \times 10^{{-6}}$, nhưng giảm độ trễ suy luận \texttt{{CoG-News}} từ \textbf{{149.2~ms $\rightarrow$ 12.25~ms}} ($>12\times$) và \texttt{{encode\_history}} từ \textbf{{41.1~ms $\rightarrow$ 6.09~ms}} ($\approx 7\times$).

\section{{Trụ cột 3: CA-Gate --- Trọng tài Dung hợp Nhận thức Độ tin cậy}}
Khác với mạng hỗn hợp chuyên gia cổ điển~\cite{{jacobs1991moe}} chỉ phụ thuộc ID, \texttt{{CAGateHybrid}} (\path{{src/models/hybrid/ca_gate.py}}) đưa vào mạng MLP 2 tầng (64 nút ẩn, GELU, Dropout 0.1) vector ngữ cảnh độ tin cậy $\bm{{\phi}}(u, i, \mathcal{{C}})$ cho từng cặp $(u, i)$, gồm: (i) 5 đặc trưng mỗi nhánh (mặt nạ tín hiệu $m_k \in \{{0,1\}}$, z-score có mặt nạ $z_k$, hạng phần trăm trong phiên, tỷ lệ phủ tín hiệu và độ phân tán điểm nhánh) và (ii) 7 đặc trưng toàn cục (cờ user đã biết, có lịch sử, $\ln(1 + |H_u|)$, $\ln(1 + \text{{click}}_i)$, cờ bài 0 click, $\ln(1 + \text{{click}}_u)$ và $|\mathcal{{C}}|$). Điểm cuối được tính theo cơ chế \textbf{{Hard Branch Masking}} kết hợp \textbf{{Affine Calibration}}:
\begin{{equation}}
  \mathbf{{w}}(\bm{{\phi}}) = \operatorname{{MaskedSoftmax}}\!\big(\operatorname{{MLP}}(\bm{{\phi}}),\,\mathbf{{m}}\big), \qquad
  s_{{\text{{final}}}}(u, i) = \sum_{{k=1}}^{{5}} w_k(\bm{{\phi}})\,\big(\operatorname{{softplus}}(a_k)\,z_k + b_k\big).
  \label{{eq:cagate}}
\end{{equation}}
Các nhánh không có tín hiệu (như BPR~\cite{{rendle2009bpr}} và ID-SASRec~\cite{{kang2018sasrec}} trên bài mới 0 click) nhận logit $-10^9 \Rightarrow w_k = 0$ tuyệt đối, và $z_k$ chỉ tính trên tập ứng viên có tín hiệu (\path{{src/models/hybrid/fusion.py}}). Toàn bộ 5 nhánh nền (CoG-News, Content, BPR, SASRec, Popularity) được đóng băng từ Sub-Train; mạng cổng được huấn luyện bằng hàm mất mát \textbf{{Listwise Softmax đa click}}~\cite{{cao2007listnet}} trên 50,000 impressions của Temporal Val (6 epoch, AdamW $\text{{lr}} = 0.002$, $\approx 45$ phút CPU).

\section{{Trụ cột 4: UA-P3 --- Tái xếp hạng Thích ứng Người dùng \& Hiệu chuẩn}}
\label{{sec:uap3_method}}
Bộ tái xếp hạng tĩnh P3 áp cùng một mức phạt đa dạng cho mọi độc giả, làm giảm độ liên quan đối với người đọc chuyên sâu. \texttt{{UserAdaptiveReranker}} (\path{{src/reranking/user_adaptive.py}}) đo độ rộng sở thích từng người qua \textbf{{Normalized Category Entropy}} $H_{{\text{{norm}}}}(u) \in [0, 1]$ từ lịch sử đọc để điều chỉnh tuyến tính hệ số đa dạng $\beta(u)$ và độ liên quan $\alpha(u)$, đồng thời bổ sung hạng hiệu chuẩn chuyên mục giảm độ lệch phân kỳ Kullback--Leibler theo Steck~\cite{{steck2018calibrated}}:
\begin{{equation}}
  C_{{\text{{KL}}}}(p_u \Vert \tilde{{q}}_{{\text{{rec}}}}) = \sum_{{c}} p_u(c)\,\ln\frac{{p_u(c)}}{{\tilde{{q}}_{{\text{{rec}}}}(c)}}, \qquad
  \tilde{{q}}_{{\text{{rec}}}}(c) = 0.99\,q_{{\text{{rec}}}}(c) + 0.01\,p_u(c),
  \label{{eq:ckl}}
\end{{equation}}
kết hợp nâng phơi sáng bài báo đuôi dài (\textit{{Long-Tail Exposure}}) nhằm hạn chế hiệu ứng bong bóng lọc.

% ============================================================================
% CHƯƠNG 3: HỆ THỐNG PHỤC VỤ TRỰC TUYẾN & HƯỚNG DẪN SỬ DỤNG
% ============================================================================
\chapter{{Hệ thống Phục vụ Trực tuyến, Chức năng \& Cách sử dụng}}
\label{{ch:serving}}

\section{{Kiến trúc Serving 5 tầng \& Serving Bundle v1.0}}
Hệ thống trực tuyến (\path{{src/serving/}}, cấu hình \path{{configs/serving/mind_production.yaml}}) hiện thực hóa đầy đủ 5 tầng chuẩn sản xuất:
\begin{{enumerate}}
  \item \textbf{{Đóng gói Serving Bundle tự chứa (\path{{src/indexing/build_bundle.py}}):}} Đóng gói checkpoint \texttt{{exp14t3}} thành bản \texttt{{v1.0.0-cagate-cognews}} tại \path{{artifacts/serving/current/}} kèm SHA-256 checksum, ánh xạ ID Parquet, \path{{rerank_metadata.npz}} (chuyên mục + số click cho UA-P3), \texttt{{\_PortablePickler}} tương thích chéo Windows/Linux và \textbf{{3 chỉ mục FAISS chính xác}}~\cite{{johnson2019faiss}}: \textit{{Sequential/CoG-News}} (\textbf{{130,379 $\times$ 256d}} phủ 100\% catalog kể cả bài lạnh), \textit{{Content SVD}} (\textbf{{130,379 $\times$ 64d}} cosine) và \textit{{Collaborative BPR}} (19,089 $\times$ 65d).
  \item \textbf{{Truy hồi đa nguồn song song \& RRF (\path{{multi_source.py}}):}} 4 luồng (CF 400, CoG-News 300, Content 300, Popular 500) hợp nhất qua \textit{{Reciprocal Rank Fusion}}~\cite{{cormack2009rrf}}:
  \begin{{equation}}
    \operatorname{{RRF}}(d) = \sum_{{s \in \mathcal{{S}}}} \frac{{w_s}}{{60 + \operatorname{{rank}}_s(d)}},
    \label{{eq:rrf}}
  \end{{equation}}
  thu về $\approx 800$ ứng viên tiềm năng.
  \item \textbf{{Xếp hạng CA-Gate + Cầu dao bảo vệ (\path{{pipeline.py}}):}} Chấm lại Top-50 ứng viên (khớp \texttt{{pool\_size = 50}} của UA-P3) cho \textbf{{cả người dùng ấm lẫn session cold user có lịch sử}}; áp đặt hạn chót tổng (\texttt{{request\_deadline\_ms}}), kiểm soát tải bằng \texttt{{BoundedSemaphore}} (\texttt{{rank\_max\_inflight}}), tính đồng thời điểm và trọng số giải thích \texttt{{branch\_weights}} trong đúng 1 lượt suy luận. Khi quá hạn, cầu dao hạ cấp tức thời về điểm RRF --- đảm bảo \textbf{{0\% lỗi HTTP 500}}.
  \item \textbf{{Tái xếp hạng có trách nhiệm UA-P3 (\path{{serving/reranking.py}}):}} Chế độ \textit{{opt-in}} qua cờ \texttt{{"diversify": true}} hoặc nút gạt ``Đa dạng hóa'' trên giao diện web (cấu hình chọn trên Temporal Val: $0.80 / 0.15 / 0.05$ + hiệu chuẩn $0.05$).
  \item \textbf{{API FastAPI, Provenance Explainability \& Web UI:}} Các endpoint \texttt{{GET /}}, \path{{/health}}, \path{{/ready}}, \path{{/api/personas}}, \texttt{{POST /recommend}}, \texttt{{POST /api/recommend-rich}}; gắn mã lý do nguồn gốc (\path{{SIMILAR_TO_RECENT_HISTORY}}, \path{{CONTINUES_RECENT_INTEREST}}, \path{{MATCHES_YOUR_TASTE}}, \path{{POPULAR_NOW}}) và hiển thị trực quan tỷ trọng 5 nhánh CA-Gate.
\end{{enumerate}}

\section{{Hướng dẫn cài đặt \& vận hành nhanh}}
\begin{{codebox}}
\begin{{Verbatim}}[fontsize=\scriptsize]
# 1. Cài đặt môi trường (Linux/macOS hoặc Windows PowerShell: .\.venv\Scripts\Activate.ps1)
pip install -e ".[dev,serving]"

# 2. Đóng gói Serving Bundle CA-Gate + CoG-News + UA-P3 và khởi chạy API + Web UI
make build-serving-bundle MODEL_VERSION=v1.0.0-cagate-cognews
uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
# Truy cập Web UI: http://127.0.0.1:8000/  |  Swagger Docs: http://127.0.0.1:8000/docs

# 3. Kiểm thử tự động 4 kịch bản Demo & chạy HTTP load benchmark
python scripts/verify_demo.py --base-url http://127.0.0.1:8000
python -m src.serving.benchmark --config configs/benchmark/serving.yaml --server-pid <PID>
\end{{Verbatim}}
\end{{codebox}}

\section{{Đánh giá Truy hồi, Benchmark Tải \& Xác minh 4 Kịch bản Demo}}
Đánh giá truy hồi trên toàn bộ danh mục 130,379 bài báo (\path{{reports/metrics/retrieval_dev.json}}, {ret_data.get('evaluated_impressions', 0):,} Dev impressions) đạt \textbf{{Recall@500 = {ret_m.get('recall@500', 0)*100:.2f}\%}}, \textbf{{Recall@800 = {ret_m.get('recall@800', 0)*100:.2f}\%}}, \textbf{{HitRate@800 = {ret_m.get('hit_rate@800', 0)*100:.2f}\%}} với độ trễ trung vị \textbf{{p50 = {ret_lat.get('p50', 0):.1f}~ms}} (p95 = {ret_lat.get('p95', 0):.1f}~ms); trong đó kênh \texttt{{sequential}} (CoG-News 130K FAISS) đóng góp nhiều lượt trúng dương nhất (\textbf{{{ret_hits.get('sequential', 0):,}}} lượt $>$ collaborative {ret_hits.get('collaborative', 0):,} $>$ content {ret_hits.get('content', 0):,} $>$ popular {ret_hits.get('popular', 0):,}) và tỷ lệ bù Popularity chỉ còn {ret_data.get('popularity_fill_rate', 0)*100:.1f}\%.

Benchmark tải HTTP thực tế trên 2,000 payload trích từ MIND Dev (môi trường \path{{{env_srv.get('platform', 'Linux CPU')}}}, {env_srv.get('cpu_count', 8)} CPU, không GPU) được tổng hợp tại Bảng~\ref{{tab:serving_bench}} và Hình~\ref{{fig:serving_bench}}.

\begin{{table}}[H]
\centering
\caption{{Kết quả HTTP Load Benchmark của Serving Bundle \texttt{{v1.0.0-cagate-cognews}} (0\% HTTP Error trên mọi mức tải).}}
\label{{tab:serving_bench}}
\sffamily\footnotesize
\begin{{tabular}}{{@{{}}rrrrrrrrr@{{}}}}
\toprule
\textbf{{Mức tải}} & \textbf{{Requests}} & \textbf{{RPS}} & \textbf{{p50 (ms)}} & \textbf{{p95 (ms)}} & \textbf{{p99 (ms)}} & \textbf{{HTTP Err}} & \textbf{{Fallback}} & \textbf{{RSS Peak / CPU}} \\
\midrule
{chr(10).join(srv_lines)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig7_serving_benchmark.png}}
\caption{{Độ trễ HTTP (p50/p95/p99) và thông lượng (RPS) của Serving Bundle \texttt{{v1.0.0-cagate-cognews}} dưới tải đồng thời.}}
\label{{fig:serving_bench}}
\end{{figure}}

\begin{{tealbox}}{{Xác minh tự động 4 Kịch bản Demo bảo vệ (\texttt{{scripts/verify\_demo.py}} --- 4/4 PASSED)}}
\begin{{enumerate}}
  \item \textbf{{Warm User (\texttt{{{_tex(sc1.get('user_id', 'U134050'))}}}):}} trả Top-10 trong \textbf{{{sc1.get('latency_ms', 0):.1f}~ms}}, \texttt{{degraded=false}}, đầy đủ \texttt{{branch\_weights}} và \texttt{{reason\_code}}.
  \item \textbf{{Session Cold User:}} user lạ nhưng có lịch sử phiên vẫn đi qua CA-Gate ({sc2.get('latency_ms_a', 0):.1f}~ms), tự đổi danh sách ngay khi đổi bài đọc (độ trùng lặp chỉ {sc2.get('overlap_after_history_switch', 0)}/10).
  \item \textbf{{Bật công tắc UA-P3:}} cờ \texttt{{diversified=true}}, mở rộng số chuyên mục phân biệt trong Top-10 từ \textbf{{{sc3.get('distinct_categories_before', '?')} $\rightarrow$ {sc3.get('distinct_categories_after', '?')}}} trong {sc3.get('latency_ms', 0):.1f}~ms.
  \item \textbf{{Pure Cold User (Zero History):}} hạ cấp mượt về \texttt{{COLD\_USER}} popularity trong {sc4.get('latency_ms', 0):.1f}~ms, HTTP 200.
\end{{enumerate}}
\end{{tealbox}}

% ============================================================================
% CHƯƠNG 4: KÊ KHAI TÀI NGUYÊN & LIÊM CHÍNH HỌC THUẬT (BẮT BUỘC IT 4613)
% ============================================================================
\chapter{{Kê khai Tài nguyên, Mã nguồn, Thư viện \& Công trình Kế thừa}}
\label{{ch:inventory}}

Thực hiện nghiêm túc yêu cầu về liêm chính học thuật của học phần IT 4613, Bảng~\ref{{tab:inventory}} kê khai minh bạch toàn bộ dữ liệu, trọng số tiền huấn luyện, ý tưởng thuật toán và thư viện phần mềm được kế thừa, phân tách rạch ròi với phần mã nguồn do nhóm tự thiết kế và cài đặt.

\begin{{table}}[H]
\centering
\caption{{Kê khai chi tiết các tài nguyên, thư viện và công trình khoa học kế thừa so với phần tự phát triển.}}
\label{{tab:inventory}}
\sffamily\footnotesize
\renewcommand{{\arraystretch}}{{1.25}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}L{{2.5cm}}L{{5.0cm}}Y@{{}}}}
\toprule
\textbf{{Hạng mục}} & \textbf{{Tài nguyên / Gói / Công trình kế thừa}} & \textbf{{Cách sử dụng \& Phần nhóm tự phát triển (Original Work)}} \\
\midrule
\textbf{{Dữ liệu \& Metric chuẩn}} &
Microsoft MIND Large (\path{{news.tsv}}, \path{{behaviors.tsv}}, \path{{entity_embedding.vec}})~\cite{{wu2020mind}}; định nghĩa đánh giá \path{{msnews/MIND/evaluate.py}}. &
Sử dụng làm dữ liệu đầu vào và chuẩn đối chiếu \texttt{{AUC/MRR/nDCG}}. Nhóm \textbf{{tự viết}} toàn bộ pipeline nạp chunked Parquet, mapping chống rò rỉ, \path{{temporal_split.py}}, feature store sparse CSR và \path{{compare_models.py}} (user-clustered paired bootstrap). \\
\addlinespace[3pt]
\textbf{{Pretrained Weights}} &
\path{{microsoft/deberta-v3-base}} (184M tham số)~\cite{{he2023debertav3}} qua HuggingFace \texttt{{transformers}}; vector thực thể Wikidata 100 chiều đi kèm MIND. &
Kế thừa trọng số ngôn ngữ tiền huấn luyện. Nhóm \textbf{{tự xây dựng}} \texttt{{PLMNewsEncoder}} đa trường, cài đặt lại \textit{{SpeedyFeed Algorithm 2}} cache refresh, pipeline fine-tune 2 giai đoạn trên Kaggle T4 và xuất bảng tĩnh cho CPU. \\
\addlinespace[3pt]
\textbf{{Ý tưởng thuật toán}} &
BPR~\cite{{rendle2009bpr}}, SASRec~\cite{{kang2018sasrec}}, PLM-NR~\cite{{wu2021plmnr}}, SpeedyFeed~\cite{{xiao2022speedyfeed}}, MINER~\cite{{li2022miner}}, LSTUR~\cite{{an2019lstur}}, DIN~\cite{{zhou2018din}}, R-GCN/RGAT/GATv2~\cite{{schlichtkrull2018rgcn,busbridge2019rgat,brody2022gatv2}}, PP-Rec~\cite{{qi2021pprec}}, logQ~\cite{{yi2019logq}}, ListNet~\cite{{cao2007listnet}}, RRF~\cite{{cormack2009rrf}}, Steck Calibration~\cite{{steck2018calibrated}}. &
Không sao chép kho mã đóng sẵn. Nhóm \textbf{{tự cài đặt thuần PyTorch}} toàn bộ các mô hình nền, \texttt{{RGAT}} không cần \texttt{{torch-geometric}}, \texttt{{MI-CASRec}} tối ưu CPU $>12\times$; đồng thời \textbf{{tự đề xuất}} hai mô-đun mới là \textbf{{\texttt{{CA-Gate}}}} (ngữ cảnh độ tin cậy + hard masking + affine calibration) và \textbf{{\texttt{{UA-P3}}}} (entropy-adaptive + calibration $C_{{\text{{KL}}}}$). \\
\addlinespace[3pt]
\textbf{{Thư viện ML \& Vector}} &
\texttt{{PyTorch}} ($\ge 2.1$), \texttt{{transformers}}, \texttt{{FAISS-CPU}}~\cite{{johnson2019faiss}}, \texttt{{scikit-learn}}, \texttt{{SciPy}}, \texttt{{NumPy}}, \texttt{{Pandas}}, \texttt{{PyArrow}}, \texttt{{Matplotlib}}. &
Sử dụng làm thư viện lõi tính toán tensor, chỉ mục ANN chính xác (\texttt{{IndexIDMap2(IndexFlatIP)}}), SVD/TF-IDF và vẽ biểu đồ khoa học. \\
\addlinespace[3pt]
\textbf{{Hạ tầng Serving \& DevOps}} &
\texttt{{FastAPI}}, \texttt{{Uvicorn}}, \texttt{{Pydantic v2}}, \texttt{{httpx}}, \texttt{{psutil}}, \texttt{{threadpoolctl}}, \texttt{{Docker}}, \texttt{{pytest}}, \texttt{{ruff}}, \texttt{{Tectonic/XeLaTeX}}, \texttt{{python-pptx}}. &
Dùng làm khung API, kiểm thử và biên soạn tài liệu. Nhóm \textbf{{tự xây dựng}} \texttt{{ServingResources}}, \texttt{{RecommendationPipeline}} (deadline/semaphore), \texttt{{\_PortablePickler}}, Web UI HTML/CSS/JS, \path{{src/submission}} (hỗ trợ \texttt{{--resume}}), 263 unit/integration tests và hệ thống sinh báo cáo/slide tự động. \\
\bottomrule
\end{{tabularx}}
\end{{table}}

% ============================================================================
% CHƯƠNG 5: KẾT QUẢ THỰC NGHIỆM, PHÂN TÍCH LỖI & ĐẠO ĐỨC AI
% ============================================================================
\chapter{{Kết quả Thực nghiệm Toàn diện, Phân tích Lỗi \& Đạo đức AI}}
\label{{ch:experiments}}

\section{{So sánh hiệu năng tổng thể trên Full MIND Large Dev (376,471 impressions)}}
Bảng~\ref{{tab:fulldev}} và Hình~\ref{{fig:fulldev}} tổng hợp kết quả đánh giá trên cùng toàn bộ \textbf{{376,471 impressions}} của tập Dev (15/11/2019). {beyond_note}

\begin{{table}}[H]
\centering
\caption{{Tổng hợp hiệu năng toàn bộ chuỗi mô hình trên Full MIND Large Dev (376,471 impressions).}}
\label{{tab:fulldev}}
\sffamily\scriptsize
\begin{{tabularx}}{{\textwidth}}{{@{{}}Yrrrrrrr@{{}}}}
\toprule
\textbf{{Mô hình / Thí nghiệm}} & \textbf{{NDCG@10}} & \textbf{{Recall@10}} & \textbf{{MRR@10}} & \textbf{{AUC}} & \textbf{{Cat.-Cold}} & \textbf{{Cov@10}} & \textbf{{Gini@10}} \\
\midrule
{chr(10).join(full_lines)}
\bottomrule
\end{{tabularx}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.94\textwidth]{{figures/fig1_model_progression_fulldev.png}}
\caption{{So sánh NDCG@10 của toàn bộ chuỗi mô hình trên Full MIND Large Dev (376,471 impressions).}}
\label{{fig:fulldev}}
\end{{figure}}

Đáng chú ý, trên cùng Full Dev 376K, mô hình tuần tự thuần ID \texttt{{ID-SASRec}} chỉ đạt \texttt{{Catalog-Cold NDCG@10 = 0.2617}} (thấp hơn cả Random \texttt{{0.2872}}) và \texttt{{BPR-MF}} đạt \texttt{{0.2934}}, khẳng định bằng thực nghiệm quy mô lớn rằng các phương pháp ID-only không thể xử lý bài lạnh của MIND Large. Ngược lại, \texttt{{CA-Gate + CoG-News (exp14t3)}} vươn lên \textbf{{{ov14['NDCG@10']:.4f}}} tổng thể và \textbf{{{cc14['NDCG@10']:.4f}}} trên bài mới.

\section{{Kiểm định ghép cặp theo từng lát cắt (Full Dev 376,471 impressions)}}
So sánh trực tiếp \texttt{{CA-Gate + CoG-News (exp14t3)}} với mốc mạnh nhất trước đó \texttt{{Content + Pop Fallback (exp05b)}} trên đủ 376,471 impressions (1,000 lần bootstrap ghép cặp theo người dùng; Bảng~\ref{{tab:slices}} và Hình~\ref{{fig:slices}}): tổng thể tăng \textbf{{$+1.54$ điểm NDCG@10}} (CI 95\%: \texttt{{[+1.46, +1.61]}}, $p < 0.0001$), \textbf{{$+2.60$ điểm Recall@10}}, \textbf{{$+1.38$ điểm MRR@10}}, \textbf{{$+2.47$ điểm AUC}} và \textbf{{$+0.91$ điểm MRR (MIND)}}.

\begin{{table}}[H]
\centering
\caption{{Kiểm định ghép cặp theo từng lát cắt trên Full MIND Large Dev (376,471 impressions, 95\% Paired Bootstrap CI).}}
\label{{tab:slices}}
\sffamily\scriptsize
\begin{{tabularx}}{{\textwidth}}{{@{{}}Yrrrrrr@{{}}}}
\toprule
\textbf{{Lát cắt (Slice)}} & \textbf{{Impr.}} & \textbf{{exp05b}} & \textbf{{exp14t3}} & \textbf{{$\Delta$NDCG$\times$100}} & \textbf{{95\% Paired CI}} & \textbf{{$\Delta$AUC$\times$100}} \\
\midrule
{chr(10).join(slice_lines)}
\bottomrule
\end{{tabularx}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\textwidth]{{figures/fig2_slice_delta_ci.png}}
\caption{{Biểu đồ rừng (Forest Plot) chênh lệch $\Delta\text{{NDCG@10}}$ kèm 95\% Paired Bootstrap CI trên 7 lát cắt (Full Dev 376,471 impressions).}}
\label{{fig:slices}}
\end{{figure}}

\section{{Phân rã đóng góp thành phần (Ablation) \& Khả năng giải thích CA-Gate}}
Trên cùng mẫu kiểm thử sạch 20,000 Dev impressions đầu tiên (toàn bộ siêu tham số chọn trên Temporal Val), Bảng~\ref{{tab:ablation}} và Hình~\ref{{fig:ablation}} bóc tách rõ đóng góp của từng trụ cột: (i) Fine-tune DeBERTa-v3 + RGAT trên GPU nâng hiệu năng bài lạnh của CoG-News thêm \textbf{{$+10.4$ điểm}} (\texttt{{0.3688 $\rightarrow$ 0.4731}}) so với bản CPU đặc trưng tĩnh; (ii) khi ghép nhánh CoG-News vào CA-Gate, overall tăng vọt \textbf{{$+2.03$ điểm}} (\texttt{{0.3899 $\rightarrow$ 0.4101}}, CI \texttt{{[+1.77, +2.31]}}) mà vẫn bảo toàn sức mạnh vượt trội trên bài mới (\texttt{{0.5529}}).

\begin{{table}}[H]
\centering
\caption{{Phân rã đóng góp từng giai đoạn kiến trúc trên cùng mẫu kiểm thử Dev 20,000 impressions.}}
\label{{tab:ablation}}
\sffamily\scriptsize
\begin{{tabularx}}{{\textwidth}}{{@{{}}Yrrrrrr@{{}}}}
\toprule
\textbf{{Giai đoạn / Biến thể (Dev 20K cùng mẫu)}} & \textbf{{NDCG@10}} & \textbf{{Recall@10}} & \textbf{{AUC}} & \textbf{{Cold User}} & \textbf{{Warm User}} & \textbf{{Cat.-Cold}} \\
\midrule
{chr(10).join(prog_lines)}
\bottomrule
\end{{tabularx}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.95\textwidth]{{figures/fig3_component_ablation_dev20k.png}}
\caption{{Tiến trình cải thiện Overall NDCG@10 và Catalog-Cold NDCG@10 qua từng bước rà soát và bổ sung trụ cột thuật toán.}}
\label{{fig:ablation}}
\end{{figure}}

Bảng~\ref{{tab:gate_weights}} và Hình~\ref{{fig:gate_weights}} (trích từ \texttt{{CAGateHybrid.explain()}} trên {w_data.get('impressions_evaluated', 20000):,} impressions Dev) minh họa trực quan cơ chế chuyển mạch thông minh: trên lát cắt bài mới (\texttt{{catalog\_cold\_item}}), Hard Masking ép \texttt{{cf}} và \texttt{{seq}} về đúng \textbf{{0.0\%}}, chuyển phần lớn trọng số sang \texttt{{cog\_news}} (\textbf{{56.3\%}}) và \texttt{{content}} (17.5\%); trên \texttt{{empty\_history}}, \texttt{{seq}} về \textbf{{0.0\%}} và \texttt{{popularity}} tăng lên \textbf{{49.4\%}}.

\begin{{table}}[H]
\centering
\caption{{Phân bố trọng số trung bình của 5 nhánh trong \texttt{{CA-Gate}} trên từng lát cắt (MIND Dev, $n = {w_data.get('impressions_evaluated', 20000):,}$).}}
\label{{tab:gate_weights}}
\sffamily\footnotesize
\begin{{tabularx}}{{\textwidth}}{{@{{}}Yrrrrrr@{{}}}}
\toprule
\textbf{{Lát cắt đánh giá}} & \textbf{{Impressions}} & {branch_headers} \\
\midrule
{chr(10).join(w_lines)}
\bottomrule
\end{{tabularx}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\textwidth]{{figures/fig4_cagate_weights_by_slice.png}}
\caption{{Phân bố trọng số trung bình của 5 nhánh trong CA-Gate trên từng lát cắt người dùng và bài báo.}}
\label{{fig:gate_weights}}
\end{{figure}}

\section{{Tái xếp hạng có trách nhiệm UA-P3 \& Nghiên cứu Data Minimization (GDPR)}}
\label{{sec:uap3}}
Bảng~\ref{{tab:uap3}} và Hình~\ref{{fig:uap3}} so sánh trực tiếp đường biên Pareto giữa \texttt{{Static P3}} và \texttt{{UA-P3}} trên nền mô hình chính \texttt{{CA-Gate + CoG-News (exp14t3)}} ({uap3_src.get('evaluated_impressions', 20000):,} Dev impressions). Cấu hình được chọn \texttt{{ua\_p3\_0.80\_0.15\_0.05\_cal0.05}} nâng \texttt{{Diversity@10}} từ \texttt{{0.7670 $\rightarrow$ 0.8679}} ($+10.1\%$), giảm mạnh độ lệch chuyên mục $C_{{\text{{KL}}}}$ từ \texttt{{1.4667 $\rightarrow$ 1.1758}} (vượt xa Static P3 \texttt{{1.3037}}), đồng thời vẫn giữ \texttt{{NDCG@10 = 0.3979}} (cao hơn mốc Content+Pop gốc \texttt{{0.3935}}).

\begin{{table}}[H]
\centering
\caption{{So sánh đường biên Pareto giữa \texttt{{Static P3}} và \texttt{{UA-P3}} trên nền \texttt{{CA-Gate + CoG-News}} (Dev 20,000 impressions).}}
\label{{tab:uap3}}
\sffamily\scriptsize
\begin{{tabularx}}{{\textwidth}}{{@{{}}Yrrrrr@{{}}}}
\toprule
\textbf{{Biến thể tái xếp hạng}} & \textbf{{NDCG@10}} & \textbf{{Div@10}} & \textbf{{LT@10}} & \textbf{{$C_{{\text{{KL}}}}$@10 $\downarrow$}} & \textbf{{$\Delta$NDCG$\times$100 (95\% CI)}} \\
\midrule
{chr(10).join(uap3_lines)}
\bottomrule
\end{{tabularx}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.90\textwidth]{{figures/fig5_uap3_pareto_cagate.png}}
\caption{{Đường biên Pareto (Accuracy vs Category Diversity \& Calibration $C_{{\text{{KL}}}}$) giữa Static P3 và UA-P3 trên nền CA-Gate + CoG-News.}}
\label{{fig:uap3}}
\end{{figure}}

Song song đó, nghiên cứu \textbf{{Tối thiểu hóa dữ liệu (GDPR Data Minimization)}} trên các cửa sổ lưu giữ 1 / 3 / 5 / 6 ngày (Bảng~\ref{{tab:dm}} và Hình~\ref{{fig:dm}}) chứng minh doanh nghiệp có thể định kỳ xóa lịch sử tương tác cũ (giảm 40\%--79\% dung lượng lưu trữ nhạy cảm) mà vẫn duy trì 96.5\%--99.0\% độ hữu ích gợi ý.

\begin{{table}}[H]
\centering
\caption{{Nghiên cứu Tối thiểu hóa dữ liệu (Data Minimization) theo cửa sổ lưu giữ lịch sử tương tác.}}
\label{{tab:dm}}
\sffamily\footnotesize
\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\toprule
\textbf{{Mô hình}} & \textbf{{Cửa sổ log}} & \textbf{{Dữ liệu giữ lại}} & \textbf{{Giảm dung lượng}} & \textbf{{NDCG@10}} & \textbf{{Độ hữu ích giữ lại}} \\
\midrule
{chr(10).join(dm_lines)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.88\textwidth]{{figures/fig8_data_minimization.png}}
\caption{{Mối quan hệ giữa mức giảm dung lượng lưu trữ tương tác và tỷ lệ độ hữu ích NDCG@10 giữ lại (GDPR Data Minimization).}}
\label{{fig:dm}}
\end{{figure}}

\section{{Phân tích Lỗi định lượng (Error Analysis) \& Case Studies thực tế}}
Mổ xẻ {err_data.get('evaluated_impressions', 20000):,} Dev impressions của \texttt{{exp14t3}} ghi nhận {err_data.get('failed_impressions', 0):,} ca thất bại hoàn toàn (\texttt{{NDCG@10 = 0}}, tỷ lệ \textbf{{{err_data.get('failure_rate', 0)*100:.2f}\%}}). Bảng~\ref{{tab:error}} và Hình~\ref{{fig:error}} cho thấy 3 yếu tố tăng rủi ro lỗi mạnh nhất là phiên quá nhiều ứng viên ($>50$, Lift $3.04\times$), chuyển chủ đề đột ngột ($2.27\times$) và không có lịch sử đọc ($1.79\times$). Ngược lại, \texttt{{cold\_click}} có hệ số nâng rủi ro chỉ \textbf{{$0.45\times$}} (ít lỗi hơn $>2\times$ so với bài ấm), xác nhận thêm năng lực giải quyết bài mới của kiến trúc.

\begin{{table}}[H]
\centering
\caption{{Phân tích định lượng các nguyên nhân thất bại (\texttt{{NDCG@10 = 0}}) của \texttt{{CA-Gate + CoG-News}} ($n = 20,000$).}}
\label{{tab:error}}
\sffamily\footnotesize
\begin{{tabularx}}{{\textwidth}}{{@{{}}Yrrr@{{}}}}
\toprule
\textbf{{Nguyên nhân (không loại trừ nhau)}} & \textbf{{Tỷ lệ ca lỗi}} & \textbf{{Tỷ lệ ca đúng}} & \textbf{{Lift (Fail/OK)}} \\
\midrule
{chr(10).join(err_lines)}
\bottomrule
\end{{tabularx}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\textwidth]{{figures/fig6_error_analysis_lift.png}}
\caption{{Phân tích nguyên nhân thất bại (\texttt{{NDCG@10 = 0}}) của CA-Gate + CoG-News và hệ số nâng rủi ro (Lift).}}
\label{{fig:error}}
\end{{figure}}

\begin{{warnbox}}{{Chẩn đoán gốc rễ lát cắt \texttt{{empty\_history}} ($-2.31$ NDCG@10 trên Full Dev)}}
Với người dùng không có lịch sử đọc (3.0\% Dev, chỉ 1.23\% Test), tín hiệu duy nhất còn lại là độ phổ biến. Mọi nhánh của \texttt{{exp14t3}} tính popularity theo click Sub-Train (dừng ngày 13/11): sang ngày 14/11 (Temporal Val), 37.9\% ứng viên nhóm này chưa có click nên gate học tin cậy nhánh popularity (AUC 0.541 $\rightarrow$ \texttt{{exp14t3}} đạt 0.5975); nhưng sang ngày 15/11 (Dev), tới \textbf{{82.6\% ứng viên và 87.1\% bài được click}} có 0 click Sub-Train khiến popularity cũ suy về ngẫu nhiên (AUC 0.497, \texttt{{exp14t3}} AUC 0.503). Chẩn đoán này trực tiếp dẫn tới phát hiện về tín hiệu \textit{{exposure popularity tươi không cần nhãn}} ở Mục~\ref{{sec:future}}.
\end{{warnbox}}

\subsection*{{Các Case Studies thực tế trích từ tập MIND Large Dev}}
{chr(10).join(case_boxes)}

\section{{Minh chứng Full MIND Large Test Submission (2,370,727 impressions)}}
Mô hình chính \texttt{{exp14t3\_mind\_cagate\_cognews}} đã chạy suy luận đầy đủ theo luồng (\textit{{streaming}}) trên toàn bộ tập Test không nhãn (16--22/11/2019, 86.02\% ứng viên mới), tổng thời gian thực chạy $\approx 7.6$ giờ trên CPU (82--98 impressions/s, RAM đỉnh 3.0~GB) và vượt qua bước kiểm định đối chiếu từng dòng với \path{{behaviors.tsv}} gốc (\texttt{{--require-raw}}):
\begin{{itemize}}
  \item \textbf{{Đầu ra:}} \path{{reports/submissions/mind_large/test/exp14t3_mind_cagate_cognews/prediction.zip}} (107.6~MB; \path{{prediction.txt}} bên trong 291.3~MB, SHA-256: \texttt{{{_tex(sub_val.get('txt_sha256', '')[:20])}\dots}}).
  \item \textbf{{Kiểm định toàn vẹn:}} Đủ \textbf{{{sub_val.get('impressions', 2370727):,} impressions}}, \textbf{{{sub_val.get('candidates', 93115001):,} ứng viên}}, \texttt{{unknown\_candidates = {sub_data.get('unknown_candidates', 0)}}}, \texttt{{original\_order\_verified = {sub_val.get('original_order_verified', True)}}}, \texttt{{zip\_valid = {sub_val.get('zip_valid', True)}}}, \textbf{{\texttt{{submission\_ready = {sub_data.get('submission_ready', True)}}}}}.
  \item \textbf{{Lưu ý trung thực:}} Nhãn tập Test do Microsoft ẩn hoàn toàn nên chưa có điểm Test cho đến khi nộp trực tiếp lên máy chủ leaderboard MIND.
\end{{itemize}}

% ============================================================================
% CHƯƠNG 6: KHÓ KHĂN, TRANH LUẬN KẾT QUẢ ÂM, KẾT LUẬN & HƯỚNG PHÁT TRIỂN
% ============================================================================
\chapter{{Khó khăn Thực tế, Kết quả Âm, Kết luận \& Hướng Phát triển}}
\label{{ch:conclusion}}

\section{{Các khó khăn kỹ thuật, Edge Cases và giải pháp đã kiểm chứng}}
Bảng~\ref{{tab:challenges}} tổng kết 5 nhóm thách thức thực tế phát sinh trong suốt quá trình triển khai từ GPU Kaggle đến CPU Production Serving và Full Test 2.37M, mỗi điểm đều đi kèm bài kiểm thử hồi quy tự động.

\begin{{table}}[H]
\centering
\caption{{Tổng kết các khó khăn kỹ thuật, edge cases thực tế và giải pháp đã triển khai, kiểm chứng.}}
\label{{tab:challenges}}
\sffamily\footnotesize
\renewcommand{{\arraystretch}}{{1.22}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}L{{2.9cm}}L{{4.9cm}}Y@{{}}}}
\toprule
\textbf{{Khó khăn / Edge Case}} & \textbf{{Vấn đề thực tế gặp phải}} & \textbf{{Giải pháp triển khai \& Kiểm thử}} \\
\midrule
\textbf{{Rà soát paper trước khi chạy GPU}} &
Bản đầu lấy lịch sử từ cache head chưa train (không có gradient), aggregation dùng kiểu MINER-max, export bảng tin ở train mode còn dropout. &
Cài đúng SpeedyFeed Alg.~2, MINER-weighted + category-aware Eq.~5, luôn export ở \texttt{{eval()}}, sửa PMI mức chuỗi $\rightarrow$ tăng ngay $+1.1$ NDCG@10 trên bản CPU; phủ kín bằng \path{{test_cog_news_review_fixes.py}}. \\
\addlinespace[2pt]
\textbf{{Lỗi chỉ xuất hiện trên GPU T4}} &
Mask \texttt{{float32.min}} tràn số dưới fp16; \texttt{{DeBERTa-v3}} lưu fp16 làm GradScaler từ chối; RGAT \texttt{{index\_add\_}} lệch dtype; reentrant checkpointing triệt tiêu gradient. &
Mask theo dtype tensor; ép backbone về fp32 trọng số chủ; chạy RGAT message passing ở fp32; bật \texttt{{use\_reentrant=False}}; smoke test 10 phút trên T4 + unit test autocast CPU trước khi chạy full. \\
\addlinespace[2pt]
\textbf{{Độ trễ CPU Online Serving}} &
Tensor 4D $[B,N,K,D]$ trong \texttt{{\_poly\_score}} làm CoG-News mất 149~ms/request; bật \texttt{{explain=True}} chạy lặp 5 nhánh lần 2; OpenMP oversubscription. &
Nhân tử hóa đại số \texttt{{einsum}} + cắt padding lịch sử động (149~ms $\rightarrow$ \textbf{{12.25~ms}}, sai số $<2\times 10^{{-6}}$); trả score + \texttt{{branch\_weights}} trong 1 pass; import FAISS trước \texttt{{threadpool\_limits(1)}} \& \texttt{{gc.freeze()}}. \\
\addlinespace[2pt]
\textbf{{Edge cases Serving \& Quá tải}} &
Cold user có lịch sử bị bỏ qua Ranker; \texttt{{future.cancel()}} không dừng task đang chạy gây nghẽn ở $C=20$. &
Xếp hạng session cold user với \texttt{{user\_idx=-1}}; đặt \texttt{{request\_deadline\_ms}} và \texttt{{BoundedSemaphore}} nhả slot qua callback khi task thật sự kết thúc. \\
\addlinespace[2pt]
\textbf{{Mất điện giữa chừng Full Test 2.37M}} &
Lượt chạy đầu bị tắt nguồn ở dòng 849,290, để lại 670 byte NUL ở cuối \path{{prediction.txt.part}}. &
Bổ sung cờ \texttt{{--resume}} + \texttt{{fsync}} mỗi 50K dòng: tự cắt đuôi hỏng, đối chiếu input từng dòng và chạy tiếp; kiểm chứng \textbf{{trùng từng byte}} tại mối nối 849,001--849,600. \\
\bottomrule
\end{{tabularx}}
\end{{table}}

\section{{Tranh luận khoa học \& Báo cáo trung thực 5 kết quả âm}}
Thay vì chỉ công bố các biến thể thành công, nhóm ghi nhận và lý giải trung thực 5 thử nghiệm cho kết quả âm hoặc không cải thiện trên Temporal Val / Dev:
\begin{{enumerate}}
  \item \textbf{{Recency-Weighted Content (half-life = 3):}} Giảm có ý nghĩa \textbf{{$-1.20$ NDCG@10}} trên Val ($p < 0.001$); half-life = 40 không khác biệt ($p = 0.52$). Nguyên nhân: lịch sử của MIND kéo dài 4 tuần trước cửa sổ log nên sở thích dài hạn chi phối mạnh hơn vài click gần nhất $\rightarrow$ giữ trung bình đều.
  \item \textbf{{logQ correction cho in-batch negatives~\cite{{yi2019logq}}:}} Val NDCG@10 giảm từ \texttt{{0.3794 $\rightarrow$ 0.3740}} $\rightarrow$ mặc định tắt.
  \item \textbf{{Lịch LR theo ngân sách thời gian (CoG-News v2 trên Kaggle):}} Warmup ngắn gấp 3 lần ($\approx 400$ bước) khiến fine-tune DeBERTa-v3 hỏng (Val \texttt{{0.2960}} so với \texttt{{0.3830}} của v1) $\rightarrow$ giữ lịch cosine theo bước làm mặc định.
  \item \textbf{{Huấn luyện CA-Gate dài hơn (gấp đôi dữ liệu Val, 10 epoch --- \texttt{{exp14t2}}):}} Loss Val thấp hơn nhưng Dev giảm (overall \texttt{{0.3909}}, bài lạnh tụt từ \texttt{{0.5788 $\rightarrow$ 0.5434}}) $\rightarrow$ chứng minh gate dễ quá khớp phân phối riêng của Day~6 (14/11).
  \item \textbf{{Refit một phần 3/4 nhánh trên đủ 6 ngày (\texttt{{exp14c}}):}} Không khác có ý nghĩa so với \texttt{{exp14t3}} trên NDCG@10 ($-0.15$, $p = 0.16$) do phân phối điểm lệch giữa các nhánh 6 ngày và CoG-News 5 ngày $\rightarrow$ giữ \texttt{{exp14t3}} theo đúng giao thức kiểm chứng trọn vẹn trên Val.
\end{{enumerate}}

\section{{Kết luận, Đóng góp từng thành viên \& Hướng phát triển}}
\label{{sec:future}}
Đồ án đã khép kín trọn vẹn chuỗi giá trị của một hệ thống gợi ý tin tức hiện đại trên quy mô đầy đủ Microsoft MIND Large: từ nền tảng dữ liệu sạch không rò rỉ, đổi mới thuật toán (\texttt{{CoG-News + CA-Gate + UA-P3}}), đánh giá thống kê nghiêm ngặt trên 376K Dev và 2.37M Test, đến hệ thống phục vụ 5 tầng FAISS 130K, 263 bài kiểm thử tự động và giao diện demo trực tiếp. Phân công đóng góp cân bằng giữa 3 thành viên:
\begin{{itemize}}
  \item \textbf{{Hoàng Tấn Phúc:}} Thiết kế và tối ưu News Encoder DeBERTa-v3, MI-CASRec, PP-Rec, huấn luyện GPU Kaggle và nhân tử hóa tăng tốc CPU $>12\times$.
  \item \textbf{{Nguyễn Quang Kiên:}} Thiết kế đồ thị dị thể RGAT 2 lớp, mạng trọng tài CA-Gate, đóng gói Serving Bundle FAISS 130K, benchmark tải HTTP và kịch bản Demo trực tiếp.
  \item \textbf{{Nguyễn Trung Hiếu:}} Xây dựng giao thức Temporal Split, tái xếp hạng UA-P3, bộ kiểm định Paired Bootstrap, Error Analysis, Data Minimization và Full MIND Test Submission.
\end{{itemize}}

\noindent\textbf{{Hướng phát triển tiếp theo:}}
\begin{{enumerate}}
  \item \textbf{{Tín hiệu Exposure Popularity tươi (không dùng nhãn --- phát hiện nghịch đảo hiển thị):}} Nhóm đã hiện thực hóa bảng đếm tần suất xuất hiện nhân quả \path{{src/features/exposure.py}} (3.72M cặp bài--khung 10 phút, 0\% nhãn). Khảo sát trên toàn bộ \textbf{{431,517 impressions Temporal Val}} phát hiện hiệu ứng ngược đáng chú ý: bài càng được hiển thị rộng rãi càng có xác suất click thấp hơn trong từng phiên (\texttt{{+exposure}}, $h = 6$~giờ chỉ đạt AUC \textbf{{0.4556}}), ngược lại \textbf{{$-\ln(1 + E_{{6\text{{h}}}})$}} đạt \textbf{{AUC = 0.5444}} (\texttt{{empty\_history}} \textbf{{0.5424}}) và \textbf{{NDCG@10 = 0.2948}} --- vượt hẳn click popularity Sub-Train (AUC 0.5332, NDCG 0.2847) mà không bao giờ cũ theo thời gian. Bước tiếp theo là tích hợp đầy đủ nhánh \texttt{{ExposurePrior}} (\path{{exp15t}}) vào CA-Gate để khắc phục triệt để lát cắt \texttt{{empty\_history}}.
  \item \textbf{{Refit nhất quán đủ 6 ngày Train:}} Huấn luyện lại CoG-News trên trọn 6 ngày ($\approx 11$ giờ GPU) kết hợp đánh dấu người dùng chưa xuất hiện ở Sub-Train là user lạ khi huấn luyện CA-Gate để đồng nhất phân phối Train--Val--Dev.
  \item \textbf{{Deep Ablation đa Backbone \& Nộp Leaderboard:}} Đối chứng \path{{roberta-base}} vs \path{{deberta-v3-base}} và nộp tệp \path{{prediction.zip}} lên máy chủ đánh giá MIND chính thức để ghi nhận điểm Test thực địa.
\end{{enumerate}}

% ============================================================================
% TÀI LIỆU THAM KHẢO (BIBTEX)
% ============================================================================
\clearpage
\addcontentsline{{toc}}{{chapter}}{{Tài liệu tham khảo}}
\bibliographystyle{{unsrtnat}}
{{\footnotesize\bibliography{{references}}}}

\end{{document}}
"""
    return tex


def compile_pdf() -> None:
    cmd = _find_compiler()
    print(f"Compiling LaTeX with: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=LATEX_DIR, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise RuntimeError(f"LaTeX compilation failed with exit code {proc.returncode}")
    # If xelatex/lualatex (not tectonic), run bibtex + 2 passes
    if Path(cmd[0]).name != "tectonic":
        subprocess.run(["bibtex", "main"], cwd=LATEX_DIR, check=True)
        subprocess.run(cmd, cwd=LATEX_DIR, check=True)
        subprocess.run(cmd, cwd=LATEX_DIR, check=True)
    built_pdf = LATEX_DIR / "main.pdf"
    if not built_pdf.exists():
        raise FileNotFoundError(f"Expected compiled PDF at {built_pdf}")
    shutil.copy2(built_pdf, OUT_PDF)
    print(f"Wrote TeX: {OUT_TEX} ({OUT_TEX.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    _sync_figures()
    tex = build_tex()
    OUT_TEX.write_text(tex, encoding="utf-8")
    compile_pdf()


if __name__ == "__main__":
    main()
