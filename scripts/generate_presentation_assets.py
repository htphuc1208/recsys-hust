"""Generate 300-DPI Stanford/MIT Assertion-Evidence figures & diagrams for the English HUST defense deck.

Design system (60-30-10):
- Canvas: Pure white (#FFFFFF) / soft neutral (#F8F9FA)
- Neutral text & baselines: Charcoal (#1A1A1A), Slate (#4A5568), Baseline Grey (#BDBDBD)
- Single accent color: HUST Crimson Red (#CD1628) reserved for Ours & highlighted takeaways
- Typography: Noto Sans, physical 1:1 slide inches so font sizes >= 14 pt on projected slides
- Zero chartjunk: no top/right spines, no gridlines, direct labeling (no detached legends)

Outputs written to: ``reports/figures/presentation_en/``

Run with:
    uv run python scripts/generate_presentation_assets.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures" / "presentation_en"

# 60-30-10 HUST Academic Palette
WHITE = "#FFFFFF"
SOFT_BG = "#F8F9FA"
TEXT_DARK = "#1A1A1A"
SLATE = "#4A5568"
MUTED = "#64748B"
GREY_BAR = "#BDBDBD"
GREY_DARK = "#718096"
GREY_LIGHT = "#E2E8F0"
HUST_RED = "#CD1628"
HUST_DEEP = "#BA1F24"
HUST_TINT = "#FDECEE"
HUST_TINT_DARK = "#F9D0D5"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Noto Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": GREY_LIGHT,
        "axes.linewidth": 0.8,
        "xtick.color": SLATE,
        "ytick.color": TEXT_DARK,
        "text.color": TEXT_DARK,
        "mathtext.fontset": "dejavusans",
    }
)


def _load_json(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _load_csv(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _clean_ax(ax: plt.Axes, hide_left: bool = False, hide_bottom: bool = False) -> None:
    ax.set_facecolor(WHITE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not hide_left)
    ax.spines["bottom"].set_visible(not hide_bottom)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(False)


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = WHITE,
    ec: str = "#CBD5E1",
    lw: float = 1.4,
    text_color: str = TEXT_DARK,
    fontsize: float = 13.5,
    bold: bool = False,
    subtext: str | None = None,
    subsize: float = 11.5,
    subcolor: str = SLATE,
    rounding: float = 0.02,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    cx, cy = x + w / 2.0, y + h / 2.0
    if subtext:
        ax.text(
            cx,
            cy + h * 0.17,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=text_color,
            zorder=4,
        )
        ax.text(
            cx,
            cy - h * 0.19,
            subtext,
            ha="center",
            va="center",
            fontsize=subsize,
            color=subcolor,
            zorder=4,
            linespacing=1.22,
        )
    else:
        ax.text(
            cx,
            cy,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=text_color,
            zorder=4,
            linespacing=1.22,
        )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = SLATE,
    lw: float = 1.8,
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=7,head_width=4.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Slide 2: Motivation — 24h News Click Decay + 86% Unseen Test Explosion
# ---------------------------------------------------------------------------
def build_s2_motivation() -> Path:
    # Compute unbiased click-age distribution directly from Dev impressions & item_first_seen
    first_seen = np.load(ROOT / "data/processed/mind_large/features/item_first_seen.npy")
    dev_df = pd.read_parquet(ROOT / "data/processed/mind_large/dev/impressions")
    rng = np.random.default_rng(42)
    sample_dev = dev_df.iloc[rng.choice(len(dev_df), size=50000, replace=False)]

    ages_clicked: list[float] = []
    for row in sample_dev.itertuples():
        t = int(pd.Timestamp(row.timestamp).timestamp())
        for idx, lab in zip(row.candidate_item_idxs, row.labels, strict=True):
            if lab == 1 and 0 <= idx < len(first_seen) and first_seen[idx] > 0:
                ages_clicked.append(max(0.0, (t - int(first_seen[idx])) / 3600.0))
    ages = np.asarray(ages_clicked, dtype=np.float64)

    thresholds = [6, 12, 24, 48, 72]
    cum_pcts = [float(np.mean(ages <= h) * 100.0) for h in thresholds]
    med_h = float(np.median(ages))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.25, 4.30), dpi=300, gridspec_kw={"width_ratios": [1.12, 1.0]}
    )
    fig.patch.set_facecolor(WHITE)

    # Panel A: Cumulative Click Share vs Article Age
    _clean_ax(ax1)
    xs = np.arange(len(thresholds))
    bar_colors = [GREY_BAR, GREY_BAR, HUST_RED, GREY_BAR, GREY_BAR]
    bars = ax1.bar(xs, cum_pcts, width=0.56, color=bar_colors, edgecolor="none", zorder=3)
    ax1.plot(xs, cum_pcts, color=TEXT_DARK, marker="o", linewidth=1.8, markersize=6, zorder=4)

    for i, (b, pct) in enumerate(zip(bars, cum_pcts, strict=True)):
        is_hl = i == 2
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            pct + 3.2,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=14.5 if is_hl else 13.5,
            fontweight="bold",
            color=HUST_RED if is_hl else TEXT_DARK,
        )

    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"≤ {h}h" for h in thresholds], fontsize=13.5, fontweight="bold")
    ax1.set_ylim(0, 120)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=12.5)
    ax1.set_xlabel("Article Age Since First Appearance (Hours)", fontsize=13.0, fontweight="bold", labelpad=6)
    ax1.set_ylabel("Cumulative Share of Clicks", fontsize=13.0, fontweight="bold", labelpad=6)
    ax1.set_title("A. News Relevance Decays Within 24 Hours", fontsize=14.8, fontweight="bold", loc="left", pad=12)

    # Direct median callout box cleanly in top-left white space
    ax1.annotate(
        f"Median click age:\n{med_h:.1f} hours",
        xy=(2, cum_pcts[2]),
        xytext=(-0.38, 84),
        fontsize=12.5,
        fontweight="bold",
        color=HUST_RED,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": HUST_TINT, "edgecolor": HUST_RED, "linewidth": 1.2},
        arrowprops={"arrowstyle": "->", "color": HUST_RED, "lw": 1.6, "connectionstyle": "arc3,rad=-0.18"},
    )

    # Panel B: Unseen Candidate Explosion Across Splits
    _clean_ax(ax2)
    splits = ["Train\n(Nov 9–14)", "Dev\n(Nov 15)", "Test LB\n(Nov 16–22)"]
    unseen = [0.0, 5.37, 86.02]
    colors_b = [GREY_BAR, GREY_DARK, HUST_RED]
    xs2 = np.arange(len(splits))
    bars2 = ax2.bar(xs2, unseen, width=0.52, color=colors_b, edgecolor="none", zorder=3)

    for i, (b, val) in enumerate(zip(bars2, unseen, strict=True)):
        is_hl = i == 2
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            val + 2.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=17.0 if is_hl else 14.0,
            fontweight="bold",
            color=HUST_RED if is_hl else TEXT_DARK,
        )

    ax2.annotate(
        "80.1M / 93.1M\nunseen views!",
        xy=(2, 86.02),
        xytext=(0.45, 68),
        fontsize=13.5,
        fontweight="bold",
        color=HUST_RED,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": HUST_TINT, "edgecolor": HUST_RED, "linewidth": 1.2},
        arrowprops={"arrowstyle": "->", "color": HUST_RED, "lw": 1.6, "connectionstyle": "arc3,rad=-0.12"},
    )

    ax2.set_xticks(xs2)
    ax2.set_xticklabels(splits, fontsize=13.5, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=12.5)
    ax2.set_ylabel("Unseen Candidate Views (%)", fontsize=13.5, fontweight="bold", labelpad=6)
    ax2.set_title("B. Cold-Start Shock Explodes on Test", fontsize=15.0, fontweight="bold", loc="left", pad=12)

    fig.tight_layout(w_pad=3.2)
    out_path = OUT / "fig_s2_motivation.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Slide 3: Problem Formulation & Zero-Leakage 6-Week Temporal Timeline
# ---------------------------------------------------------------------------
def build_s3_problem_protocol() -> Path:
    fig, ax = plt.subplots(figsize=(12.25, 3.60), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 12.25)
    ax.set_ylim(0, 3.60)
    ax.axis("off")

    # Top Section: Input -> Scorer -> Output
    ax.text(0.05, 3.40, "A. CTR Ranking Formulation", fontsize=13.8, fontweight="bold", color=TEXT_DARK)
    _box(
        ax, 0.05, 2.15, 3.65, 1.12,
        "User History $H_u$ + Time $t$",
        fc=SOFT_BG, ec="#CBD5E1", lw=1.3, fontsize=12.2, bold=True,
        subtext="$[d_1, \\dots, d_L]$ ($L\\leq 50$, med. 19)\n+ Candidate pool $\\mathcal{C}$ (mean 37.4)",
        subsize=10.2, rounding=0.08,
    )
    _arrow(ax, 3.74, 2.71, 4.26, 2.71, color=TEXT_DARK, lw=2.0)

    _box(
        ax, 4.30, 2.15, 3.62, 1.12,
        "Scorer  $f(u, d_c \\mid H_u, t)$",
        fc=HUST_TINT, ec=HUST_RED, lw=2.0, text_color=HUST_RED, fontsize=12.6, bold=True,
        subtext="Title · Abstract · Category · Entities\nCold-Aware Fusion + Calibrated Rerank",
        subsize=10.0, subcolor=TEXT_DARK, rounding=0.08,
    )
    _arrow(ax, 7.96, 2.71, 8.48, 2.71, color=HUST_RED, lw=2.0)

    _box(
        ax, 8.52, 2.15, 3.68, 1.12,
        "Ranked Top-$K$ News List",
        fc=SOFT_BG, ec="#CBD5E1", lw=1.3, fontsize=12.2, bold=True,
        subtext="Maximize NDCG@10, AUC, MRR\nConstraints: <100 ms & low $C_{\\mathrm{KL}}$",
        subsize=10.0, rounding=0.08,
    )

    # Bottom Section: 6-Week Chronological Split Timeline
    ax.text(0.05, 1.78, "B. Strict 6-Week Chronological Split (Zero Future Leakage)", fontsize=13.8, fontweight="bold", color=TEXT_DARK)

    blocks = [
        (0.05, 2.15, "History (4 wks)", "Oct 12 – Nov 8\nUser read logs", SOFT_BG, "#CBD5E1", TEXT_DARK, 1.2),
        (2.30, 2.40, "Sub-Train (5d)", "Nov 9 – 13\n1.80M impr. (Branches)", "#F1F5F9", "#94A3B8", TEXT_DARK, 1.3),
        (4.80, 2.55, "Temporal Val (1d)", "Nov 14 · 431K impr.\nTune + CA-Gate + UA-P3", HUST_TINT, HUST_RED, HUST_RED, 2.2),
        (7.45, 2.25, "Dev Test (1d)", "Nov 15 · 376K impr.\nUntouched Offline Test", "#F1F5F9", TEXT_DARK, TEXT_DARK, 1.8),
        (9.80, 2.40, "Test LB (7d)", "Nov 16 – 22 · 2.37M\n86% Unseen (Hidden)", SOFT_BG, "#94A3B8", SLATE, 1.3),
    ]
    for x, w, title, sub, fc, ec, tc, lw in blocks:
        _box(
            ax, x, 0.56, w, 1.08, title,
            fc=fc, ec=ec, lw=lw, text_color=tc, fontsize=11.6, bold=True,
            subtext=sub, subsize=9.5, subcolor=TEXT_DARK if tc == HUST_RED else SLATE,
            rounding=0.06,
        )

    # Causal Time Arrow cleanly separated above caption
    _arrow(ax, 0.08, 0.34, 12.18, 0.34, color=TEXT_DARK, lw=2.0)
    ax.text(
        6.12, 0.05,
        "Strict Causal Time Axis — No Random Splitting · No Dev Hyperparameter Leakage",
        ha="center", va="bottom", fontsize=11.4, fontweight="bold", color=SLATE,
    )

    out_path = OUT / "fig_s3_problem_protocol.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Slide 4: Limitations of Prior Work — Cold vs Overall Gap Chart
# ---------------------------------------------------------------------------
def build_s4_sota_gap() -> Path:
    rows = {r["model_id"]: r for r in _load_csv("reports/tables/final_report/full_dev_comparison.csv")}
    order = [
        ("exp05_mind_sasrec", "ID-SASRec"),
        ("exp04_mind_bpr", "BPR-MF"),
        ("exp10_mind_hybrid", "Old Hybrid"),
        ("exp05b_mind_content_pop", "Content + Pop"),
        ("exp14t3_mind_cagate_cognews", "Ours (CA-Gate\n+ CoG-News)"),
    ]
    labels = [lab for _, lab in order]
    overall = [float(rows[m]["NDCG@10"]) for m, _ in order]
    cold = [float(rows[m]["catalog_cold_NDCG@10"]) for m, _ in order]

    fig, ax = plt.subplots(figsize=(5.55, 4.95), dpi=300)
    fig.patch.set_facecolor(WHITE)
    _clean_ax(ax)

    y = np.arange(len(labels))
    h = 0.34

    # Overall bars (bottom half of pair) and Catalog-Cold bars (top half of pair)
    c_ov = [GREY_BAR, GREY_BAR, GREY_BAR, GREY_DARK, HUST_DEEP]
    c_cd = ["#D6D9DE", "#D6D9DE", "#D6D9DE", "#94A3B8", HUST_RED]

    ax.barh(y - h / 2, overall, height=h, color=c_ov, label="Overall NDCG@10", zorder=3)
    ax.barh(y + h / 2, cold, height=h, color=c_cd, edgecolor=WHITE, linewidth=0.6, label="Catalog-Cold NDCG@10", zorder=3)

    for i, (ov, cd) in enumerate(zip(overall, cold, strict=True)):
        is_ours = i == len(labels) - 1
        ax.text(
            ov + 0.008, y[i] - h / 2, f"{ov:.3f}",
            va="center", ha="left", fontsize=12.5,
            fontweight="bold" if is_ours else "normal",
            color=HUST_DEEP if is_ours else SLATE,
        )
        ax.text(
            cd + 0.008, y[i] + h / 2, f"{cd:.3f}",
            va="center", ha="left", fontsize=13.0 if is_ours else 12.5,
            fontweight="bold" if is_ours else "normal",
            color=HUST_RED if is_ours else TEXT_DARK,
        )

    # Highlight random floor for Cold cleanly in open bottom-right space
    ax.axvline(0.2872, color=SLATE, linestyle="--", linewidth=1.2, zorder=2)
    ax.annotate(
        "Random floor\n(0.287)",
        xy=(0.2872, 0.48),
        xytext=(0.47, 0.32),
        fontsize=11.0,
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 1.2},
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=12.2, fontweight="bold")
    for tick, is_o in zip(ax.get_yticklabels(), [False, False, False, False, True], strict=True):
        if is_o:
            tick.set_color(HUST_RED)
    ax.set_xlim(0, 0.67)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["0.0", "0.2", "0.4", "0.6"], fontsize=11.8)
    ax.set_xlabel("Full Dev NDCG@10 (n = 376,471)", fontsize=12.5, fontweight="bold", labelpad=6)
    ax.set_title("Cold-News Collapse vs. Ours", fontsize=14.0, fontweight="bold", loc="left", pad=26)

    # Clean 2-item inline legend with zero overlap
    handles = [
        mpatches.Patch(color=HUST_RED, label="Top bar: Catalog-Cold"),
        mpatches.Patch(color=GREY_DARK, label="Bottom bar: Overall"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-0.03, 1.09),
        ncol=2,
        frameon=False,
        fontsize=10.6,
        handlelength=1.0,
        columnspacing=1.0,
    )

    fig.tight_layout()
    out_path = OUT / "fig_s4_sota_gap.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Slide 5: Key Insight — Hero Diagram (Legacy View vs Our Two-Part Insight)
# ---------------------------------------------------------------------------
def build_s5_key_insight() -> Path:
    fig, ax = plt.subplots(figsize=(12.25, 4.45), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 12.25)
    ax.set_ylim(0, 4.45)
    ax.axis("off")

    # Left container: Prior Models (Muted Grey)
    left_panel = FancyBboxPatch(
        (0.05, 0.12), 5.38, 4.22,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor=SOFT_BG, edgecolor="#CBD5E1", linewidth=1.4, zorder=1,
    )
    ax.add_patch(left_panel)
    ax.text(2.74, 4.08, "Legacy Models on Unseen News", ha="center", va="center",
            fontsize=13.2, fontweight="bold", color=SLATE, zorder=2)

    _box(ax, 0.25, 2.95, 2.38, 0.85, "User History", fc=WHITE, ec="#CBD5E1", fontsize=10.6, bold=True,
         subtext="[NFL] Patriots–Ravens\n[Crime] Murder Trial", subsize=9.2, rounding=0.06)
    _box(ax, 2.85, 2.95, 2.38, 0.85, "Cold Item (0 Clicks)", fc=WHITE, ec="#94A3B8", fontsize=10.4, bold=True,
         subtext="[Sports] NFL player\nunder police inquiry", subsize=9.2, rounding=0.06)

    _arrow(ax, 1.44, 2.93, 1.44, 2.44, color=GREY_DARK, lw=1.6)
    _arrow(ax, 4.04, 2.93, 4.04, 2.44, color=GREY_DARK, lw=1.6)

    _box(ax, 0.25, 1.38, 2.38, 1.02, "ID Models (BPR/Seq)", fc="#EDF2F7", ec="#CBD5E1",
         text_color=SLATE, fontsize=10.2, bold=True, subtext="clicks = 0 → blind ID\nInjects ensemble noise", subsize=9.0, rounding=0.06)
    _box(ax, 2.85, 1.38, 2.38, 1.02, "TF-IDF Content", fc="#EDF2F7", ec="#CBD5E1",
         text_color=SLATE, fontsize=10.4, bold=True, subtext="Static lexical overlap\nMisses NFL + Crime link", subsize=9.0, rounding=0.06)

    _arrow(ax, 1.44, 1.36, 2.50, 0.94, color=GREY_DARK, lw=1.5)
    _arrow(ax, 4.04, 1.36, 2.98, 0.94, color=GREY_DARK, lw=1.5)

    _box(ax, 0.25, 0.28, 4.98, 0.62, "Buried at Rank #8  (Cold NDCG 0.26–0.50)",
         fc="#E2E8F0", ec="#94A3B8", text_color=TEXT_DARK, fontsize=10.2, bold=True, rounding=0.06)

    # Center VS Arrow
    _arrow(ax, 5.54, 2.25, 6.08, 2.25, color=HUST_RED, lw=2.8)

    # Right container: Our Two-Part Key Insight (Crisp White + HUST Red Accent)
    right_panel = FancyBboxPatch(
        (6.18, 0.12), 6.02, 4.22,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor=WHITE, edgecolor=HUST_RED, linewidth=2.0, zorder=1,
    )
    ax.add_patch(right_panel)
    ax.text(9.19, 4.08, "Our Insight: Entity Bridge + Hard Masking", ha="center", va="center",
            fontsize=12.6, fontweight="bold", color=HUST_RED, zorder=2)

    # Insight 1: 2-Hop RGAT Graph Bridge
    ax.text(6.38, 3.68, "1. 2-Hop Wikidata RGAT + DeBERTa (CoG-News)",
            fontsize=11.0, fontweight="bold", color=TEXT_DARK)
    _box(ax, 6.38, 2.62, 1.56, 0.86, "Warm News", fc=SOFT_BG, ec="#94A3B8", fontsize=10.4, bold=True,
         subtext="Rich clicks\n(Sub-Train)", subsize=9.0, rounding=0.06)
    _arrow(ax, 7.97, 3.05, 8.43, 3.05, color=HUST_RED, lw=2.0)
    ax.text(8.20, 3.22, "Hop 1", ha="center", fontsize=9.0, fontweight="bold", color=HUST_RED)

    _box(ax, 8.47, 2.62, 1.52, 0.86, "Wikidata\nEntities", fc=HUST_TINT, ec=HUST_RED, lw=1.8,
         text_color=HUST_RED, fontsize=10.2, bold=True, subtext="50.9K hubs", subsize=9.0, rounding=0.06)
    _arrow(ax, 10.02, 3.05, 10.48, 3.05, color=HUST_RED, lw=2.0)
    ax.text(10.25, 3.22, "Hop 2", ha="center", fontsize=9.0, fontweight="bold", color=HUST_RED)

    _box(ax, 10.52, 2.62, 1.48, 0.86, "Cold News", fc=HUST_RED, ec=HUST_RED, lw=1.5,
         text_color=WHITE, fontsize=10.4, bold=True, subtext="0 clicks!\nNow warm", subsize=9.0, subcolor="#FDECEE", rounding=0.06)

    # Divider inside right panel
    ax.plot([6.38, 12.00], [2.42, 2.42], color=GREY_LIGHT, linewidth=1.2)

    # Insight 2: CA-Gate Hard Masking
    ax.text(6.38, 2.18, "2. Reliability-Aware Hard Masking (CA-Gate)",
            fontsize=11.0, fontweight="bold", color=TEXT_DARK)
    _box(ax, 6.38, 1.14, 2.52, 0.86, "Blind IDs Masked", fc=SOFT_BG, ec="#94A3B8", fontsize=10.2, bold=True,
         subtext="BPR = 0% · SASRec = 0%\n(logit = −∞ on cold news)", subsize=8.9, rounding=0.06)
    _arrow(ax, 8.93, 1.57, 9.33, 1.57, color=HUST_RED, lw=2.0)
    _box(ax, 9.37, 1.14, 2.63, 0.86, "Dynamic Weight Shift", fc=HUST_TINT, ec=HUST_RED, lw=1.6,
         text_color=HUST_RED, fontsize=10.2, bold=True,
         subtext="CoG 56.3% + Content 17.5%\n+ Pop 26.2% (0% ID noise)", subsize=8.8, subcolor=TEXT_DARK, rounding=0.06)

    _box(ax, 6.38, 0.28, 5.62, 0.62, "Ranked #1  →  +5.48 pp Cold NDCG (0.5513)",
         fc=HUST_RED, ec=HUST_RED, text_color=WHITE, fontsize=10.6, bold=True, rounding=0.06)

    out_path = OUT / "fig_s5_key_insight.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Slide 6: System Architecture Overview (Offline GPU -> Static Table -> CPU)
# ---------------------------------------------------------------------------
def build_s6_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(12.25, 5.00), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 12.25)
    ax.set_ylim(0, 5.00)
    ax.axis("off")

    # Zone A: Offline GPU Precomputation
    z_a = FancyBboxPatch(
        (0.05, 0.14), 4.18, 4.72,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor=SOFT_BG, edgecolor="#CBD5E1", linewidth=1.3, zorder=1,
    )
    ax.add_patch(z_a)
    ax.text(2.14, 4.58, "OFFLINE GPU (~10.6h · 1× T4)", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=SLATE)

    _box(ax, 0.24, 3.45, 3.80, 0.86, "Multi-Field News Input", fc=WHITE, ec="#CBD5E1",
         fontsize=11.2, bold=True, subtext="[CAT] + [TITLE] + [ABS] (≤96 tok)\n130.4K Articles + 50.9K Entities", subsize=9.5, rounding=0.06)
    _arrow(ax, 2.14, 3.43, 2.14, 3.07, color=TEXT_DARK, lw=1.8)

    _box(ax, 0.24, 2.15, 3.80, 0.88, "Pillar 1A · DeBERTa-v3 Encoder", fc=WHITE, ec=TEXT_DARK, lw=1.5,
         fontsize=11.2, bold=True, subtext="Top 4 Layers + Additive Attn\nSpeedyFeed Cache (β=0.002, γ=20)", subsize=9.4, rounding=0.06)
    _arrow(ax, 2.14, 2.13, 2.14, 1.77, color=TEXT_DARK, lw=1.8)

    _box(ax, 0.24, 0.85, 3.80, 0.88, "Pillar 1B · 2-Layer Hetero RGAT", fc=HUST_TINT, ec=HUST_RED, lw=1.8,
         text_color=HUST_RED, fontsize=11.2, bold=True, subtext="321K Membership + 263K PMI Edges\nGATv2 + Gated Residual Fusion", subsize=9.4, subcolor=TEXT_DARK, rounding=0.06)

    ax.text(2.14, 0.42, "Exported once in eval() → 0 GPU online!", ha="center", va="center",
            fontsize=10.4, fontweight="bold", color=HUST_RED)

    # Bridge Node: Static News Table E_news
    _arrow(ax, 4.06, 1.29, 4.50, 2.45, color=HUST_RED, lw=2.3)
    _box(ax, 4.52, 1.88, 1.44, 1.28, "Static Table\n$E_{\\mathrm{news}}$", fc=HUST_RED, ec=HUST_RED, lw=1.8,
         text_color=WHITE, fontsize=11.5, bold=True, subtext="130K × 256d\n(133 MB)", subsize=9.8, subcolor="#FDECEE", rounding=0.08)

    # Zone B: Pure-CPU Inference & 5-Stage Serving
    z_b = FancyBboxPatch(
        (6.24, 0.14), 5.96, 4.72,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor=WHITE, edgecolor=HUST_RED, linewidth=1.8, zorder=1,
    )
    ax.add_patch(z_b)
    ax.text(9.22, 4.58, "PURE-CPU INFERENCE & 5-STAGE ONLINE SERVING", ha="center", va="center",
            fontsize=11.2, fontweight="bold", color=HUST_RED)

    # Arrows from Static Table into Zone B
    _arrow(ax, 5.98, 2.78, 6.44, 3.70, color=HUST_RED, lw=2.0)
    _arrow(ax, 5.98, 2.18, 6.44, 0.88, color=SLATE, lw=1.6, ls="--")

    # Pillar 2
    _box(ax, 6.48, 3.30, 5.50, 0.96, "Pillar 2 · MI-CASRec + PP-Rec (CoG-News)",
         fc=SOFT_BG, ec=TEXT_DARK, lw=1.4, fontsize=11.2, bold=True,
         subtext="History Transf. (L≤50) → 16-Interest Poly-Attn + DIN + LSTUR\n+ Causal Time Popularity  ·  Factorized CPU: 12.25 ms",
         subsize=9.4, rounding=0.06)

    # Pillar 3
    _arrow(ax, 9.22, 3.28, 9.22, 2.92, color=TEXT_DARK, lw=1.8)
    _box(ax, 6.48, 1.88, 5.50, 1.00, "Pillar 3 · CA-Gate Reliability Arbiter",
         fc=HUST_TINT, ec=HUST_RED, lw=1.8, text_color=HUST_RED, fontsize=11.2, bold=True,
         subtext="Fuses 5 Frozen Branches (CoG, Content, BPR, Seq, Pop)\n32-dim Context φ → Hard Branch Masking + Affine Calib.",
         subsize=9.4, subcolor=TEXT_DARK, rounding=0.06)

    _arrow(ax, 9.22, 1.86, 9.22, 1.48, color=HUST_RED, lw=2.0)

    # Pillar 4: 5-Stage Serving
    _box(ax, 6.48, 0.36, 5.50, 1.08, "Pillar 4 · UA-P3 & 5-Stage Serving Bundle",
         fc=SOFT_BG, ec=TEXT_DARK, lw=1.4, fontsize=11.2, bold=True,
         subtext="3× Exact FAISS (130K CoG, 130K SVD, 19K BPR) → RRF (~800)\n→ CA-Gate Top-50 → Opt-in UA-P3 (Entropy + C_KL) → FastAPI",
         subsize=9.4, rounding=0.06)

    out_path = OUT / "fig_s6_architecture.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Slide 7: Deep Dive 1 — 2-Hop RGAT Formula + MI-CASRec >12x CPU Speedup
# ---------------------------------------------------------------------------
def build_s7_rgat_speedup() -> Path:
    fig = plt.figure(figsize=(12.25, 4.95), dpi=300)
    fig.patch.set_facecolor(WHITE)

    # Left panel: 2-Hop RGAT diagram + Gated Residual equation
    ax1 = fig.add_axes([0.01, 0.03, 0.455, 0.94])
    ax1.set_facecolor(WHITE)
    ax1.set_xlim(0, 6.0)
    ax1.set_ylim(0, 5.0)
    ax1.axis("off")

    panel_l = FancyBboxPatch((0.05, 0.08), 5.88, 4.82, boxstyle="round,pad=0,rounding_size=0.12",
                             facecolor=SOFT_BG, edgecolor="#CBD5E1", linewidth=1.2, zorder=1)
    ax1.add_patch(panel_l)
    ax1.text(0.28, 4.58, "A. 2-Hop Heterogeneous RGAT (Pure PyTorch)", fontsize=12.2, fontweight="bold", color=TEXT_DARK)

    # Mini Graph: Warm News -> Entity -> Cold News
    _box(ax1, 0.25, 3.15, 1.56, 0.95, "Warm News", fc=WHITE, ec="#94A3B8", lw=1.4,
         fontsize=10.8, bold=True, subtext="263K PMI\nCo-Click edges", subsize=9.2, rounding=0.08)
    _arrow(ax1, 1.84, 3.62, 2.22, 3.62, color=HUST_RED, lw=2.0)
    ax1.text(2.03, 3.84, "L1", ha="center", fontsize=10.2, fontweight="bold", color=HUST_RED)

    _box(ax1, 2.26, 3.15, 1.50, 0.95, "Wikidata\nEntity", fc=HUST_TINT, ec=HUST_RED, lw=1.8,
         text_color=HUST_RED, fontsize=10.6, bold=True, subtext="50.9K hubs\n321K edges", subsize=9.2, rounding=0.08)
    _arrow(ax1, 3.79, 3.62, 4.17, 3.62, color=HUST_RED, lw=2.0)
    ax1.text(3.98, 3.84, "L2", ha="center", fontsize=10.2, fontweight="bold", color=HUST_RED)

    _box(ax1, 4.21, 3.15, 1.52, 0.95, "Cold News\n(0 Clicks)", fc=HUST_RED, ec=HUST_RED, lw=1.4,
         text_color=WHITE, fontsize=10.6, bold=True, subtext="Receives CF\nvia entity!", subsize=9.2, subcolor="#FDECEE", rounding=0.08)

    # Gated Residual Equation Box
    eq_box = FancyBboxPatch((0.25, 1.45), 5.48, 1.38, boxstyle="round,pad=0,rounding_size=0.08",
                            facecolor=WHITE, edgecolor=HUST_RED, linewidth=1.4, zorder=2)
    ax1.add_patch(eq_box)
    ax1.text(0.42, 2.54, "Gated Residual Fusion (per-relation GATv2):", fontsize=10.8, fontweight="bold", color=SLATE, zorder=3)
    ax1.text(
        2.98, 2.02,
        r"$\mathbf{e}_i^{\mathrm{final}} = \mathrm{LN}\!\left(\mathbf{e}_i^{\mathrm{PLM}} + \mathbf{g}_i \odot \mathbf{h}_i^{\mathrm{GNN}}\right)$",
        ha="center", va="center", fontsize=13.2, color=TEXT_DARK, zorder=3,
    )
    ax1.text(
        2.98, 1.62,
        r"$\mathbf{g}_i = \sigma\!\left(\mathbf{W}_g[\mathbf{e}_i^{\mathrm{PLM}} \Vert \mathbf{h}_i^{\mathrm{GNN}}]\right)$  $\leftarrow$ adaptive cold gate",
        ha="center", va="center", fontsize=10.6, fontweight="bold", color=HUST_RED, zorder=3,
    )

    # Key Verified Callouts (concise, zero overflow)
    ax1.text(0.28, 1.04, "• Preserves DeBERTa on 12.8% isolated articles.", fontsize=10.6, color=TEXT_DARK)
    ax1.text(0.28, 0.64, "• Stage-2 Graph lifts Val NDCG: 0.3830 → 0.3846.", fontsize=10.6, fontweight="bold", color=HUST_RED)
    ax1.text(0.28, 0.26, "• Co-Click edges strictly from Sub-Train (0% leak).", fontsize=10.4, color=SLATE)

    # Right panel: MI-CASRec Algebraic Factorization + Speedup Bar Chart
    ax2 = fig.add_axes([0.495, 0.46, 0.495, 0.51])
    ax2.set_facecolor(WHITE)
    ax2.set_xlim(0, 6.2)
    ax2.set_ylim(0, 2.7)
    ax2.axis("off")

    panel_r = FancyBboxPatch((0.02, 0.05), 6.12, 2.58, boxstyle="round,pad=0,rounding_size=0.12",
                             facecolor=SOFT_BG, edgecolor="#CBD5E1", linewidth=1.2, zorder=1)
    ax2.add_patch(panel_r)
    ax2.text(0.20, 2.34, "B. MI-CASRec Poly-Attn (K=16) & Factorization", fontsize=12.4, fontweight="bold", color=TEXT_DARK)
    ax2.text(0.20, 1.96, "• History Transf. + MINER Poly-Attn + DIN + PP-Rec (+0.78 Val)",
             fontsize=10.2, color=SLATE)

    eq_box2 = FancyBboxPatch((0.20, 0.22), 5.76, 1.52, boxstyle="round,pad=0,rounding_size=0.08",
                             facecolor=WHITE, edgecolor=HUST_RED, linewidth=1.4, zorder=2)
    ax2.add_patch(eq_box2)
    ax2.text(0.36, 1.48, "Eliminates 4D Tensor [B,N,K,D] → O(NLD + NKL):",
             fontsize=10.6, fontweight="bold", color=SLATE, zorder=3)
    ax2.text(
        3.08, 0.98,
        r"$\mathbf{G}_{b,n,l} = \langle \mathbf{C}_{b,n,:},\,\mathbf{H}_{b,l,:}\rangle$,   $s_{b,n,k} = \sum_{l=1}^{L}\alpha_{b,n,k,l}\,\mathbf{G}_{b,n,l}$",
        ha="center", va="center", fontsize=12.4, fontweight="bold", color=HUST_RED, zorder=3,
    )
    ax2.text(
        3.08, 0.44,
        "Exact equivalence: max diff = 1.91 × 10⁻⁶ + dynamic trim",
        ha="center", va="center", fontsize=10.2, color=TEXT_DARK, zorder=3,
    )

    # Bottom-right subplot: Measured CPU Latency Bars (100 cands, 1 thread)
    ax3 = fig.add_axes([0.585, 0.10, 0.395, 0.28])
    _clean_ax(ax3)
    methods = ["Factorized\n(Ours)", "Naive 4D\nPoly-Attn"]
    lat = [12.25, 149.2]
    colors = [HUST_RED, GREY_BAR]
    ax3.barh(methods, lat, height=0.56, color=colors, zorder=3)
    ax3.text(12.25 + 4, 0, "12.25 ms (>12× faster!)", va="center", fontsize=11.6, fontweight="bold", color=HUST_RED)
    ax3.text(149.2 + 4, 1, "149.2 ms", va="center", fontsize=11.4, fontweight="bold", color=SLATE)
    ax3.set_xlim(0, 215)
    ax3.set_xticks([0, 50, 100, 150])
    ax3.set_xticklabels(["0", "50", "100", "150 ms"], fontsize=11.0)
    ax3.tick_params(axis="y", labelsize=11.0)
    ax3.set_title("CPU Latency (100 cands · encode_hist 41.1 → 6.1 ms)",
                  fontsize=10.6, fontweight="bold", loc="left", pad=6, color=TEXT_DARK)

    out_path = OUT / "fig_s7_rgat_speedup.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Slide 8: CA-Gate Highlighted Equations + 5-Branch Weight Shift Bar Chart
# ---------------------------------------------------------------------------
def build_s8_cagate() -> tuple[Path, Path]:
    # 1. Crisp 300-DPI Equation Box
    fig_eq, ax_eq = plt.subplots(figsize=(5.10, 2.20), dpi=300)
    fig_eq.patch.set_facecolor(WHITE)
    ax_eq.set_facecolor(WHITE)
    ax_eq.set_xlim(0, 5.10)
    ax_eq.set_ylim(0, 2.20)
    ax_eq.axis("off")

    box = FancyBboxPatch((0.05, 0.05), 5.00, 2.10, boxstyle="round,pad=0,rounding_size=0.10",
                         facecolor=SOFT_BG, edgecolor=HUST_RED, linewidth=1.6)
    ax_eq.add_patch(box)
    ax_eq.text(2.55, 1.88, "Hard Branch Masking + Affine Calibration", ha="center", va="center",
               fontsize=11.2, fontweight="bold", color=SLATE)
    ax_eq.text(
        2.55, 1.40,
        r"$\mathbf{w}(\phi) = \mathrm{MaskedSoftmax}\!\left(\mathrm{MLP}(\phi),\,\mathbf{m}\right)$",
        ha="center", va="center", fontsize=12.4, fontweight="bold", color=HUST_RED,
    )
    ax_eq.text(
        2.55, 0.78,
        r"$s_{\mathrm{final}}(u,i) = \sum_{k=1}^{5} w_k(\phi)\left(\mathrm{softplus}(a_k)\,z_k + b_k\right)$",
        ha="center", va="center", fontsize=12.0, color=TEXT_DARK,
    )
    ax_eq.text(2.55, 0.24, r"Blind branch: $m_k = 0 \Rightarrow \mathrm{logit} = -10^9 \Rightarrow w_k \equiv 0.0$",
               ha="center", va="center", fontsize=9.8, fontweight="bold", color=SLATE)

    eq_path = OUT / "fig_s8_cagate_eq.png"
    fig_eq.savefig(eq_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig_eq)

    # 2. Redesigned 100%-Stacked Horizontal Bar Chart of Slice Weights
    rows = {r["slice"]: r for r in _load_csv("reports/tables/cagate_weights_by_slice.csv")}
    slice_order = [
        ("empty_history", "Empty History\n(n = 547)"),
        ("catalog_cold_item", "Catalog-Cold\n(n = 12.2K)"),
        ("catalog_warm_item", "Catalog-Warm\n(n = 20.0K)"),
        ("cold_user", "Cold User\n(n = 5.0K)"),
        ("warm_user", "Warm User\n(n = 15.0K)"),
        ("overall", "Overall\n(n = 20.0K)"),
    ]
    branches = [
        ("cog_news", "CoG-News (Ours)", HUST_RED, WHITE),
        ("content", "Content", "#334155", WHITE),
        ("popularity", "Popularity", "#64748B", WHITE),
        ("seq", "ID-SASRec", "#CBD5E1", TEXT_DARK),
        ("cf", "BPR-MF", "#E2E8F0", TEXT_DARK),
    ]

    fig, ax = plt.subplots(figsize=(7.10, 4.95), dpi=300)
    fig.patch.set_facecolor(WHITE)
    _clean_ax(ax, hide_bottom=True)

    y = np.arange(len(slice_order))
    left = np.zeros(len(slice_order))

    for col_key, label, color, tcol in branches:
        vals = np.array([float(rows[s][col_key]) * 100.0 for s, _ in slice_order])
        ax.barh(y, vals, left=left, height=0.60, color=color, edgecolor=WHITE, linewidth=1.2, label=label, zorder=3)
        for i, v in enumerate(vals):
            if v >= 9.5:
                ax.text(
                    left[i] + v / 2.0,
                    y[i],
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=12.2 if col_key == "cog_news" else 11.5,
                    fontweight="bold" if col_key == "cog_news" or (i in (0, 1) and v > 25) else "normal",
                    color=tcol,
                    zorder=4,
                )
        left += vals

    # Explicit 0.0% callout on Catalog-Cold (row index 1) and Empty History (row index 0)
    ax.text(101.2, 1.0, "CF=0%\nSeq=0%", va="center", ha="left", fontsize=11.5, fontweight="bold", color=HUST_RED)
    ax.text(101.2, 0.0, "Seq=0%", va="center", ha="left", fontsize=11.5, fontweight="bold", color=SLATE)

    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in slice_order], fontsize=12.5, fontweight="bold")
    ax.get_yticklabels()[1].set_color(HUST_RED)
    ax.set_xlim(0, 114)
    ax.set_xticks([])
    ax.set_title("Learned CA-Gate Branch Weights by Slice (Dev 20K)", fontsize=14.5, fontweight="bold", loc="left", pad=30)

    # Clean single-row horizontal legend right under title (zero box border)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.10),
        ncol=5,
        frameon=False,
        fontsize=10.8,
        handlelength=1.1,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    fig.tight_layout()
    chart_path = OUT / "fig_s8_cagate_weights.png"
    fig.savefig(chart_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return eq_path, chart_path


# ---------------------------------------------------------------------------
# Slide 9: Responsible AI (UA-P3 Pareto) + 5-Stage Serving Benchmark
# ---------------------------------------------------------------------------
def build_s9_uap3_serving() -> Path:
    uap3 = _load_json("reports/reranking/uap3_cagate_dev.json")["variants"]
    srv_rows = _load_csv("reports/tables/final_report/serving_benchmark_summary.csv")
    ret = _load_json("reports/metrics/retrieval_dev.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.25, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.patch.set_facecolor(WHITE)

    # Panel A: Pareto Frontier (C_KL@10 ↓ vs NDCG@10 ↑)
    _clean_ax(ax1)
    base_pt = uap3["baseline"]["means"]
    p3_keys = ["p3_0.90_0.08_0.02", "p3_0.80_0.15_0.05", "p3_0.70_0.20_0.10"]
    ua_keys = [
        "ua_p3_0.90_0.08_0.02_cal0.00",
        "ua_p3_0.80_0.15_0.05_cal0.00",
        "ua_p3_0.80_0.15_0.05_cal0.05",
        "ua_p3_0.80_0.15_0.05_cal0.10",
        "ua_p3_0.70_0.20_0.10_cal0.10",
    ]

    p3_x = [uap3[k]["means"]["C_KL@10"] for k in p3_keys]
    p3_y = [uap3[k]["means"]["NDCG@10"] for k in p3_keys]
    ua_x = [uap3[k]["means"]["C_KL@10"] for k in ua_keys]
    ua_y = [uap3[k]["means"]["NDCG@10"] for k in ua_keys]

    # Plot uncalibrated baseline dot cleanly to the right of square
    ax1.scatter([base_pt["C_KL@10"]], [base_pt["NDCG@10"]], s=105, color=TEXT_DARK, marker="s", zorder=5)
    ax1.text(base_pt["C_KL@10"] - 0.015, base_pt["NDCG@10"], "Uncalibrated\nCA-Gate",
             ha="left", va="center", fontsize=10.8, fontweight="bold", color=TEXT_DARK)

    # Static P3 curve (grey)
    ax1.plot(p3_x, p3_y, color=GREY_DARK, linestyle="--", marker="o", linewidth=2.0, markersize=7.5, zorder=3)
    ax1.text(1.315, 0.3888, "Static P3\n(Uniform)", fontsize=11.2, fontweight="bold", color=GREY_DARK, ha="left")

    # UA-P3 curve (HUST Red)
    ax1.plot(ua_x, ua_y, color=HUST_RED, linestyle="-", marker="D", linewidth=2.4, markersize=7.5, zorder=4)

    # Highlight selected production operating point
    sel = uap3["ua_p3_0.80_0.15_0.05_cal0.05"]["means"]
    ax1.scatter([sel["C_KL@10"]], [sel["NDCG@10"]], s=175, color=HUST_RED, edgecolors=WHITE, linewidth=1.8, marker="D", zorder=6)
    ax1.annotate(
        f"Selected UA-P3\nC_KL −19.8% · Div +10.1 pp\nNDCG = {sel['NDCG@10']:.4f}",
        xy=(sel["C_KL@10"], sel["NDCG@10"]),
        xytext=(1.255, 0.4058),
        fontsize=10.6,
        fontweight="bold",
        color=HUST_RED,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": HUST_TINT, "edgecolor": HUST_RED, "linewidth": 1.2},
        arrowprops={"arrowstyle": "->", "color": HUST_RED, "lw": 1.6, "connectionstyle": "arc3,rad=0.15"},
    )

    # Content+Pop reference horizontal floor cleanly inside empty left zone
    ax1.axhline(0.3935, color="#94A3B8", linestyle=":", linewidth=1.3, zorder=2)
    ax1.text(1.488, 0.3941, "Content+Pop (0.3935)", ha="left", va="bottom", fontsize=10.2, color=SLATE)

    ax1.invert_xaxis()  # Lower C_KL is better -> move right for better calibration!
    ax1.set_xlim(1.50, 1.05)
    ax1.set_ylim(0.3845, 0.4150)
    ax1.set_xlabel(r"Category Miscalibration $C_{\mathrm{KL}}@10$ (Lower is Better $\rightarrow$)", fontsize=12.0, fontweight="bold", labelpad=5)
    ax1.set_ylabel("NDCG@10 (Higher is Better ↑)", fontsize=12.0, fontweight="bold", labelpad=5)
    ax1.tick_params(labelsize=11.0)
    ax1.set_title("A. UA-P3 Dominates Static P3 Frontier", fontsize=13.8, fontweight="bold", loc="left", pad=10)

    # Panel B: Serving Load Benchmark (RPS bars with white inside labels + p50 line above)
    _clean_ax(ax2)
    concs = [f"C={int(r['concurrency'])}" for r in srv_rows]
    rps = [float(r["rps"]) for r in srv_rows]
    p50 = [float(r["p50_ms"]) for r in srv_rows]
    xs = np.arange(len(concs))

    bars = ax2.bar(xs, rps, width=0.52, color=HUST_RED, alpha=0.90, zorder=3)
    for i, (b, val) in enumerate(zip(bars, rps, strict=True)):
        ty = 1.9 if i == 0 else val * 0.44
        ax2.text(b.get_x() + b.get_width() / 2.0, ty, f"{val:.1f} RPS" if i == 0 else f"{val:.1f}\nRPS",
                 ha="center", va="center", fontsize=10.2 if i == 0 else 10.6, fontweight="bold", color=WHITE, zorder=4)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(concs, fontsize=12.0, fontweight="bold")
    ax2.set_ylim(0, 35)
    ax2.set_ylabel("Throughput (Req/s)", fontsize=12.0, fontweight="bold", color=HUST_RED, labelpad=5)
    ax2.tick_params(axis="y", labelsize=11.0, colors=HUST_RED)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["right"].set_color("#CBD5E1")
    ax2_r.plot(xs, p50, color=TEXT_DARK, marker="o", linewidth=2.2, markersize=7, zorder=5)
    for xi, lv in zip(xs, p50, strict=True):
        ax2_r.text(xi, lv + 48, f"{lv:.0f} ms", ha="center", va="bottom",
                   fontsize=11.0, fontweight="bold", color=TEXT_DARK,
                   bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 1.2, "alpha": 0.85}, zorder=6)
    ax2_r.set_ylim(0, 960)
    ax2_r.set_ylabel("p50 Latency (ms)", fontsize=12.0, fontweight="bold", color=TEXT_DARK, labelpad=6)
    ax2_r.tick_params(axis="y", labelsize=11.0, colors=TEXT_DARK)

    rec800 = ret["metrics"]["recall@800"] * 100.0
    ax2.text(
        0.02, 0.93,
        f"0% HTTP 500 · FAISS 130K Recall@800 = {rec800:.1f}%",
        transform=ax2.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": SOFT_BG, "edgecolor": "#CBD5E1"},
        zorder=7,
    )
    ax2.set_title("B. 5-Stage CPU Serving Under Load", fontsize=13.8, fontweight="bold", loc="left", pad=10)

    fig.tight_layout(w_pad=3.2)
    out_path = OUT / "fig_s9_uap3_serving.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Slide 11: Full Dev Main Results (Grey Baselines vs Red Ours + 7-Slice Forest)
# ---------------------------------------------------------------------------
def build_s11_fulldev_results() -> Path:
    dev_rows = {r["model_id"]: r for r in _load_csv("reports/tables/final_report/full_dev_comparison.csv")}
    slice_rows = _load_csv("reports/tables/final_report/slice_comparison_exp14t3_vs_content.csv")

    model_order = [
        ("exp00_mind_random", "Random"),
        ("exp01_mind_popularity", "Popularity"),
        ("exp05_mind_sasrec", "ID-SASRec"),
        ("exp04_mind_bpr", "BPR-MF"),
        ("exp10_mind_hybrid", "Old Hybrid (untrained)"),
        ("exp12_mind_content_abstract_entity", "Content + Entity"),
        ("exp05_mind_content", "Content-Based"),
        ("exp05b_mind_content_pop", "Content + Pop (Best Ref)"),
        ("exp14t3_mind_cagate_cognews", "CA-Gate + CoG-News (Ours)"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.25, 4.30), dpi=300, gridspec_kw={"width_ratios": [1.14, 1.0]}
    )
    fig.patch.set_facecolor(WHITE)

    # Panel A: Horizontal Model Comparison (Grey vs HUST Red)
    _clean_ax(ax1)
    y = np.arange(len(model_order))
    vals = [float(dev_rows[m]["NDCG@10"]) for m, _ in model_order]
    labels = [lab for _, lab in model_order]
    colors = [GREY_BAR] * 7 + [GREY_DARK, HUST_RED]

    ax1.barh(y, vals, height=0.62, color=colors, zorder=3)
    for i, v in enumerate(vals):
        is_ours = i == len(vals) - 1
        is_ref = i == len(vals) - 2
        txt = f"{v:.4f}  (+1.54 pp)" if is_ours else f"{v:.4f}"
        ax1.text(
            v + 0.003, y[i], txt,
            va="center", ha="left",
            fontsize=12.5 if is_ours else 11.8,
            fontweight="bold" if (is_ours or is_ref) else "normal",
            color=HUST_RED if is_ours else (TEXT_DARK if is_ref else SLATE),
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=11.8, fontweight="bold")
    ax1.get_yticklabels()[-1].set_color(HUST_RED)
    ax1.set_xlim(0.25, 0.468)
    ax1.set_xticks([0.25, 0.30, 0.35, 0.40, 0.45])
    ax1.set_xticklabels(["0.25", "0.30", "0.35", "0.40", "0.45"], fontsize=11.5)
    ax1.set_xlabel("Full Dev NDCG@10 (n = 376,471 Impressions)", fontsize=12.5, fontweight="bold", labelpad=5)
    ax1.set_title("A. Full MIND Large Dev Model Comparison", fontsize=14.0, fontweight="bold", loc="left", pad=10)

    # Panel B: 7-Slice Paired Bootstrap Forest Plot
    _clean_ax(ax2)
    slice_map = {r["slice"]: r for r in slice_rows}
    s_order = [
        ("empty_history", "Empty History (11.3K)"),
        ("cold_user", "Cold User (96.7K)"),
        ("catalog_warm_item", "Catalog-Warm (348.8K)"),
        ("impression_with_cold_item", "Impr. w/ Cold (230.4K)"),
        ("overall", "Overall (376.5K)"),
        ("warm_user", "Warm User (279.8K)"),
        ("catalog_cold_item", "Catalog-Cold (46.5K)"),
    ]
    ys = np.arange(len(s_order))
    ax2.axvline(0.0, color=TEXT_DARK, linestyle="--", linewidth=1.2, zorder=2)

    for i, (sk, _slab) in enumerate(s_order):
        r = slice_map[sk]
        d = float(r["delta_NDCG@10"]) * 100.0
        lo = float(r["ci_low"]) * 100.0
        hi = float(r["ci_high"]) * 100.0
        is_neg = d < 0
        is_cold = sk == "catalog_cold_item"
        col = SLATE if is_neg else HUST_RED
        ax2.errorbar(
            d, i, xerr=[[d - lo], [hi - d]],
            fmt="D" if is_cold else "o",
            color=col, ecolor=col, elinewidth=2.2, capsize=4,
            markersize=9.5 if is_cold else 7.0, zorder=4,
        )
        if is_neg:
            ax2.text(d, i + 0.30, f"{d:+.2f}", va="bottom", ha="center", fontsize=11.8, fontweight="bold", color=SLATE)
        else:
            extra = " (+11.0%)" if is_cold else ""
            ax2.text(hi + 0.22, i, f"{d:+.2f}{extra}", va="center", ha="left",
                     fontsize=12.5 if is_cold else 11.8, fontweight="bold", color=HUST_RED)

    ax2.set_yticks(ys)
    ax2.set_yticklabels([lab for _, lab in s_order], fontsize=11.6, fontweight="bold")
    ax2.get_yticklabels()[-1].set_color(HUST_RED)
    ax2.set_xlim(-3.8, 9.2)
    ax2.set_ylim(-0.6, 6.7)
    ax2.set_xticks([-2, 0, 2, 4, 6])
    ax2.set_xticklabels(["−2", "0", "+2", "+4", "+6 pp"], fontsize=11.5)
    ax2.set_xlabel("ΔNDCG@10 × 100 vs. Content+Pop (95% Paired CI)", fontsize=12.2, fontweight="bold", labelpad=5)
    ax2.set_title("B. Gains Across 6/7 Slices (Bootstrap p < 10⁻⁴)", fontsize=14.0, fontweight="bold", loc="left", pad=10)

    fig.tight_layout(w_pad=2.8)
    out_path = OUT / "fig_s11_fulldev_results.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Slide 12: Component Ablation (Overall vs Catalog-Cold Synergy on Dev 20K)
# ---------------------------------------------------------------------------
def build_s12_ablation() -> Path:
    rows = {r["model_key"]: r for r in _load_csv("reports/tables/final_report/dev20k_ablation_progression.csv")}
    order = [
        ("hybrid_static_masked", "Static Masked Hybrid"),
        ("cognews_cpu_old_exp13s2", "CoG-News CPU (pre-audit)"),
        ("cognews_cpu_reviewfix_exp13s3", "CoG-News CPU (post-audit)"),
        ("cagate_exp14t", "w/o CoG-News (CA-Gate 4-br)"),
        ("cognews_gpu_exp13", "w/o CA-Gate (CoG-News GPU)"),
        ("cagate_cognews_exp14t3", "Full: CA-Gate + CoG (Ours)"),
    ]
    labels = [lab for _, lab in order]
    ov = [float(rows[k]["NDCG@10"]) for k, _ in order]
    cd = [float(rows[k]["catalog_cold_NDCG@10"]) for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.45, 4.95), dpi=300, sharey=True, gridspec_kw={"width_ratios": [1.0, 1.0]}
    )
    fig.patch.set_facecolor(WHITE)
    y = np.arange(len(labels))
    cols = [GREY_BAR, GREY_BAR, GREY_BAR, GREY_DARK, GREY_DARK, HUST_RED]

    # Left: Overall NDCG@10
    _clean_ax(ax1)
    ax1.barh(y, ov, height=0.58, color=cols, zorder=3)
    for i, v in enumerate(ov):
        is_o = i == len(ov) - 1
        ax1.text(v + 0.0025, i, f"{v:.4f}", va="center", ha="left",
                 fontsize=12.0 if is_o else 11.2, fontweight="bold" if is_o else "normal",
                 color=HUST_RED if is_o else TEXT_DARK)
    ax1.axvline(float(rows["content_pop_exp05b"]["NDCG@10"]), color=SLATE, linestyle=":", linewidth=1.3, zorder=2)
    ax1.text(0.3942, 0.30, "Ref\n0.3935", fontsize=10.5, color=SLATE)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=11.8, fontweight="bold")
    ax1.get_yticklabels()[-1].set_color(HUST_RED)
    ax1.set_xlim(0.34, 0.432)
    ax1.set_xticks([0.35, 0.38, 0.41])
    ax1.set_xticklabels(["0.35", "0.38", "0.41"], fontsize=11.2)
    ax1.set_title("Overall NDCG@10", fontsize=13.5, fontweight="bold", loc="left", pad=10)

    # Right: Catalog-Cold NDCG@10
    _clean_ax(ax2)
    ax2.barh(y, cd, height=0.58, color=cols, zorder=3)
    for i, v in enumerate(cd):
        is_o = i == len(cd) - 1
        extra = " (+10.4)" if i == 4 else ""
        ax2.text(v + 0.005, i, f"{v:.4f}{extra}", va="center", ha="left",
                 fontsize=12.0 if is_o else 11.0, fontweight="bold" if (is_o or i == 4) else "normal",
                 color=HUST_RED if is_o else TEXT_DARK)
    ax2.axvline(float(rows["content_pop_exp05b"]["catalog_cold_NDCG@10"]), color=SLATE, linestyle=":", linewidth=1.3, zorder=2)
    ax2.set_xlim(0.30, 0.655)
    ax2.set_xticks([0.35, 0.45, 0.55])
    ax2.set_xticklabels(["0.35", "0.45", "0.55"], fontsize=11.2)
    ax2.set_title("Catalog-Cold NDCG@10", fontsize=13.5, fontweight="bold", loc="left", pad=10)

    fig.suptitle("Same Dev 20K Impressions: Full Model Adds +2.03 pp Overall Without Losing Cold Power",
                 fontsize=12.0, fontweight="bold", color=SLATE, x=0.54, y=0.02)
    fig.tight_layout(rect=[0, 0.05, 1, 1], w_pad=1.6)
    out_path = OUT / "fig_s12_ablation.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Slide 13: Error Analysis Risk-Lift Horizontal Bars
# ---------------------------------------------------------------------------
def build_s13_error_lift() -> Path:
    err = _load_json("reports/tables/error_analysis_exp14t3.json")
    name_map = {
        "many_candidates": ">50 Candidates",
        "topic_shift": "Topic Shift",
        "empty_history": "Empty History",
        "no_entity_click": "No Wikidata Entity",
        "short_history": "Short History (1–5)",
        "popular_click": "Popular Click",
        "no_abstract_click": "No Abstract",
        "cold_click": "Cold-News Click",
    }
    causes = [c for c in err["causes"] if c["cause"] != "popular_click"]
    causes.reverse()  # highest lift at top

    labels = [name_map[c["cause"]] for c in causes]
    lifts = [float(c["lift"]) for c in causes]
    colors = []
    for c in causes:
        if c["lift"] >= 2.0:
            colors.append(HUST_RED)
        elif c["cause"] == "cold_click":
            colors.append(TEXT_DARK)
        elif c["lift"] >= 1.5:
            colors.append(GREY_DARK)
        else:
            colors.append(GREY_BAR)

    fig, ax = plt.subplots(figsize=(5.35, 3.65), dpi=300)
    fig.patch.set_facecolor(WHITE)
    _clean_ax(ax)

    y = np.arange(len(labels))
    ax.barh(y, lifts, height=0.60, color=colors, zorder=3)
    ax.axvline(1.0, color=TEXT_DARK, linestyle="--", linewidth=1.2, zorder=2)

    for i, (c, lv) in enumerate(zip(causes, lifts, strict=True)):
        is_hi = lv >= 2.0
        is_cold = c["cause"] == "cold_click"
        txt = f"{lv:.2f}×  (<½ error risk!)" if is_cold else f"{lv:.2f}×"
        ax.text(
            lv + 0.08, i, txt,
            va="center", ha="left",
            fontsize=12.0 if (is_hi or is_cold) else 11.2,
            fontweight="bold" if (is_hi or is_cold) else "normal",
            color=HUST_RED if is_hi else (TEXT_DARK if is_cold else SLATE),
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.8, fontweight="bold")
    ax.get_yticklabels()[0].set_color(TEXT_DARK)
    ax.get_yticklabels()[-1].set_color(HUST_RED)
    ax.get_yticklabels()[-2].set_color(HUST_RED)
    ax.set_xlim(0, 3.85)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["0×", "1.0×", "2.0×", "3.0×"], fontsize=11.5)
    ax.set_xlabel("Failure Risk Lift (Fail Rate / Success Rate)", fontsize=12.0, fontweight="bold", labelpad=5)
    ax.set_title(f"Failure Drivers (NDCG@10 = 0: {err['failure_rate']*100:.1f}% of 20K)",
                 fontsize=13.0, fontweight="bold", loc="left", pad=8)

    fig.tight_layout()
    out_path = OUT / "fig_s13_error_lift.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Backup B2: GDPR Data Minimization (Storage Reduction vs Utility Retained)
# ---------------------------------------------------------------------------
def build_b2_data_minimization() -> Path:
    rows = _load_csv("reports/tables/data_minimization_summary.csv")
    by_model: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_model.setdefault(r["model"].upper(), []).append(r)

    win_order = {"all": 0, "5d": 1, "3d": 2, "1d": 3}
    fig, ax = plt.subplots(figsize=(5.70, 4.65), dpi=300)
    fig.patch.set_facecolor(WHITE)
    _clean_ax(ax)

    for mkey, _label, color, marker, yoff in [
        ("BPR", "BPR-MF", HUST_RED, "D", 1.1),
        ("CONTENT_BASED", "Content-Based", SLATE, "o", -2.0),
    ]:
        pts = sorted(by_model.get(mkey, []), key=lambda r: win_order.get(r["window"], 9))
        xs = [float(p["storage_reduction_pct"]) for p in pts]
        ys = [float(p["utility_retained_pct"]) for p in pts]
        ax.plot(xs, ys, color=color, marker=marker, linewidth=2.4, markersize=8, zorder=4)
        for p, x, y in zip(pts, xs, ys, strict=True):
            w = p["window"]
            if w == "all":
                continue
            ax.text(
                x, y + yoff,
                f"{w}: {y:.1f}%",
                ha="center", va="bottom" if yoff > 0 else "top",
                fontsize=11.5, fontweight="bold", color=color,
            )

    # Direct series labels cleanly separated from points
    ax.text(58, 97.4, "BPR-MF", fontsize=12.2, fontweight="bold", color=HUST_RED)
    ax.text(56, 91.2, "Content-Based", fontsize=12.2, fontweight="bold", color=SLATE)

    # Highlight 3-day sweet spot band
    ax.axvspan(35, 45, color=HUST_TINT, alpha=0.65, zorder=1)
    ax.text(40, 86.2, "3-Day Window\n~40% Storage Cut\n96.5–99.0% Utility",
            ha="center", va="bottom", fontsize=11.2, fontweight="bold", color=HUST_RED)

    ax.set_xlim(-4, 88)
    ax.set_ylim(85, 102.5)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=11.8)
    ax.set_yticks([85, 90, 95, 100])
    ax.set_yticklabels(["85%", "90%", "95%", "100%"], fontsize=11.8)
    ax.set_xlabel("Interaction Log Storage Reduction (%)", fontsize=12.5, fontweight="bold", labelpad=6)
    ax.set_ylabel("Retained NDCG@10 Utility (%)", fontsize=12.5, fontweight="bold", labelpad=6)
    ax.set_title("GDPR Data Minimization: Utility vs. Storage", fontsize=13.8, fontweight="bold", loc="left", pad=10)

    fig.tight_layout()
    out_path = OUT / "fig_b2_data_minimization.png"
    fig.savefig(out_path, dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    generated = [
        build_s2_motivation(),
        build_s3_problem_protocol(),
        build_s4_sota_gap(),
        build_s5_key_insight(),
        build_s6_architecture(),
        build_s7_rgat_speedup(),
        *build_s8_cagate(),
        build_s9_uap3_serving(),
        build_s11_fulldev_results(),
        build_s12_ablation(),
        build_s13_error_lift(),
        build_b2_data_minimization(),
    ]
    print(f"Generated {len(generated)} 300-DPI academic assets in {OUT}:")
    for p in generated:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
