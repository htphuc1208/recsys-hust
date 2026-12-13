"""Generate a 2x2 Hyperparameter Sensitivity figure for Chapter 5 from verified repo sweeps.

Panels:
  (a) Content Feature Weight Sensitivity (Title weight vs NDCG@10, from weight_sweep_results.csv)
  (b) History Recency Decay Half-life on Temporal Val (with 95% Paired Bootstrap CI vs flat)
  (c) UA-P3 Calibration Weight lambda_cal Trade-off (NDCG@10, Diversity@10, C_KL@10 on Dev 20K)
  (d) ExposurePrior Half-life h on Full Temporal Val (431,517 impressions, Overall & Empty History AUC)

Output:
  - reports/figures/final_report/fig_hyperparam_sensitivity.png
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures" / "final_report" / "fig_hyperparam_sensitivity.png"

NAVY = "#0F254A"
BLUE = "#1D4ED8"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#334155"
MUTED = "#64748B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # ------------------------------------------------------------------
    # (a) Content Feature Weight Sweep (Title weight vs NDCG@10)
    # ------------------------------------------------------------------
    sweep_path = ROOT / "reports" / "content_tuning" / "exp05_mind_content" / "weight_sweep_results.csv"
    by_title: dict[float, list[float]] = defaultdict(list)
    by_title_cold: dict[float, list[float]] = defaultdict(list)
    with sweep_path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            tw = round(float(row["title_weight"]), 2)
            by_title[tw].append(float(row["NDCG@10"]))
            if "cold_item_NDCG@10" in row and row["cold_item_NDCG@10"]:
                by_title_cold[tw].append(float(row["cold_item_NDCG@10"]))
    tws = sorted(by_title.keys())
    max_ov = [max(by_title[t]) for t in tws]
    mean_ov = [float(np.mean(by_title[t])) for t in tws]
    min_ov = [min(by_title[t]) for t in tws]

    ax_a.fill_between(tws, min_ov, max_ov, color=BLUE, alpha=0.14, label="Khoảng min–max trên mọi tổ hợp còn lại")
    ax_a.plot(tws, max_ov, "-o", color=NAVY, lw=2.0, ms=5.5, label="Cấu hình tốt nhất theo $w_{\\mathrm{title}}$")
    ax_a.plot(tws, mean_ov, "--s", color=TEAL, lw=1.6, ms=4.5, label="Trung bình theo $w_{\\mathrm{title}}$")
    best_idx = int(np.argmax(max_ov))
    ax_a.scatter([tws[best_idx]], [max_ov[best_idx]], color=RED, s=65, zorder=6)
    ax_a.annotate(f"Đỉnh lưới: $w_{{\\mathrm{{title}}}}={tws[best_idx]:.1f}$\nNDCG@10={max_ov[best_idx]:.4f}",
                  xy=(tws[best_idx], max_ov[best_idx]),
                  xytext=(tws[best_idx] - 0.34, max_ov[best_idx] - 0.008),
                  arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0},
                  fontsize=8.2, fontweight="bold", color=NAVY,
                  bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFBEB", "ec": AMBER, "lw": 0.8})
    ax_a.set_title("(a) Độ nhạy Trọng số Tiêu đề ($w_{\\mathrm{title}}$) — Content-Based", fontsize=10.3, fontweight="bold", color=NAVY, pad=8)
    ax_a.set_xlabel("Trọng số đặc trưng Tiêu đề ($w_{\\mathrm{title}}$)", fontsize=9.2, color=SLATE)
    ax_a.set_ylabel("NDCG@10 (Validation Sweep)", fontsize=9.2, color=SLATE)
    ax_a.grid(True)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # (b) History Recency Half-life Sensitivity (Temporal Val 20K)
    # ------------------------------------------------------------------
    rec = json.loads((ROOT / "reports" / "content_tuning" / "recency_sweep_val.json").read_text(encoding="utf-8"))
    ov_rec = rec["slices"]["overall"]
    ref_val = ov_rec["means"]["flat"]["NDCG@10"]
    hl_keys = ["hl_3", "hl_5", "hl_10", "hl_20", "hl_40", "flat"]
    hl_labels = ["3", "5", "10", "20", "40", "Flat ($\\infty$)"]
    deltas = []
    err_lo = []
    err_hi = []
    for k in hl_keys:
        if k == "flat":
            deltas.append(0.0)
            err_lo.append(0.0)
            err_hi.append(0.0)
        else:
            info = ov_rec["vs_reference"][k]["NDCG@10"]
            d = info["delta"] * 100.0
            ci = info["delta_ci"]
            deltas.append(d)
            err_lo.append(d - ci[0] * 100.0)
            err_hi.append(ci[1] * 100.0 - d)
    x_b = np.arange(len(hl_keys))
    bar_colors = [RED if d < -0.15 else (TEAL if k == "flat" else BLUE) for d, k in zip(deltas, hl_keys, strict=False)]
    ax_b.axhline(0.0, color=NAVY, lw=1.1, linestyle="--")
    ax_b.errorbar(x_b, deltas, yerr=[err_lo, err_hi], fmt="o-", color=NAVY, ecolor=SLATE,
                  elinewidth=1.4, capsize=4, lw=1.8, ms=6, zorder=4)
    for i, (d, c) in enumerate(zip(deltas, bar_colors, strict=False)):
        ax_b.scatter([x_b[i]], [d], color=c, s=55, zorder=5)
        if i <= 2:
            ax_b.text(x_b[i] + 0.14, d - 0.04, f"{d:+.2f}", ha="left", va="center", fontsize=8.3, fontweight="bold", color=c)
        else:
            ax_b.text(x_b[i], d + err_hi[i] + 0.07, f"{d:+.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=c)
    ax_b.set_title("(b) Chu kỳ bán rã Độ gần đây Lịch sử (Temporal Val 20K)", fontsize=10.3, fontweight="bold", color=NAVY, pad=8)
    ax_b.set_xlabel("Chu kỳ bán rã lịch sử (số bài gần nhất)", fontsize=9.2, color=SLATE)
    ax_b.set_ylabel("$\\Delta$NDCG@10 $\\times 100$ so với Flat (95% CI)", fontsize=9.2, color=SLATE)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(hl_labels, fontsize=8.8)
    ax_b.set_ylim(-1.62, 0.36)
    ax_b.grid(True)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.text(0.43, 0.07, f"Mốc Flat (trung bình đều): NDCG@10 = {ref_val:.4f}\nSuy giảm nhanh (hl=3) làm mất sở thích dài hạn\n($\\Delta=-1.20$, $p<0.001$).",
              transform=ax_b.transAxes, fontsize=7.8, color=SLATE,
              bbox={"boxstyle": "round,pad=0.32", "fc": "#F8FAFC", "ec": "#CBD5E1"})

    # ------------------------------------------------------------------
    # (c) UA-P3 Calibration Weight lambda_cal (Dev 20K on CA-Gate)
    # ------------------------------------------------------------------
    uap3 = json.loads((ROOT / "reports" / "reranking" / "uap3_cagate_dev.json").read_text(encoding="utf-8"))
    variants = {k: v["means"] for k, v in uap3["variants"].items()}
    cal_keys = [
        ("baseline", "Gốc\n(No P3)"),
        ("ua_p3_0.80_0.15_0.05_cal0.00", "$\\lambda_{\\mathrm{cal}}=0.00$"),
        ("ua_p3_0.80_0.15_0.05_cal0.05", "$\\lambda_{\\mathrm{cal}}=0.05$\n(Chọn)"),
        ("ua_p3_0.80_0.15_0.05_cal0.10", "$\\lambda_{\\mathrm{cal}}=0.10$"),
    ]
    x_c = np.arange(len(cal_keys))
    ndcgs = [variants[k]["NDCG@10"] for k, _ in cal_keys]
    divs = [variants[k]["diversity@10"] for k, _ in cal_keys]
    ckls = [variants[k]["C_KL@10"] for k, _ in cal_keys]

    l1 = ax_c.plot(x_c, ndcgs, "-o", color=BLUE, lw=2.0, ms=6, label="NDCG@10 $\\uparrow$ (trục trái)")
    l2 = ax_c.plot(x_c, divs, "-s", color=TEAL, lw=2.0, ms=6, label="Category Diversity@10 $\\uparrow$ (trục trái)")
    ax_c.set_ylim(0.35, 0.94)
    ax_c.set_ylabel("NDCG@10 & Diversity@10", fontsize=9.2, color=NAVY)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([lbl for _, lbl in cal_keys], fontsize=8.5)
    ax_c.set_xlabel("Trọng số hiệu chuẩn chuyên mục $\\lambda_{\\mathrm{cal}}$ (với $\\beta_0=0.15, \\gamma_0=0.05$)", fontsize=9.0, color=SLATE)
    ax_c.set_title("(c) Độ nhạy Trọng số Hiệu chuẩn $\\lambda_{\\mathrm{cal}}$ của UA-P3 (Dev 20K)", fontsize=10.3, fontweight="bold", color=NAVY, pad=8)
    ax_c.grid(True)
    ax_c.spines["top"].set_visible(False)

    ax_cr = ax_c.twinx()
    l3 = ax_cr.plot(x_c, ckls, "--^", color=RED, lw=2.0, ms=6.5, label="Độ lệch hiệu chuẩn $C_{\\mathrm{KL}}$@10 $\\downarrow$ (trục phải)")
    ax_cr.set_ylabel("$C_{\\mathrm{KL}}$@10 (càng thấp càng tốt)", fontsize=9.2, color=RED)
    ax_cr.set_ylim(0.95, 1.63)
    ax_cr.spines["top"].set_visible(False)

    ax_c.axvspan(1.72, 2.28, color=AMBER, alpha=0.12)
    for i in range(len(x_c)):
        ax_c.text(x_c[i], ndcgs[i] + 0.022, f"{ndcgs[i]:.4f}", ha="center", fontsize=7.7, color=BLUE, fontweight="bold")
        if i == 0:
            ax_c.text(x_c[i] + 0.04, divs[i] - 0.048, f"{divs[i]:.4f}", ha="left", fontsize=7.7, color=TEAL, fontweight="bold")
            ax_cr.text(x_c[i] + 0.04, ckls[i] + 0.032, f"{ckls[i]:.3f}", ha="left", fontsize=7.7, color=RED, fontweight="bold")
        elif i == 3:
            ax_c.text(x_c[i], divs[i] + 0.024, f"{divs[i]:.4f}", ha="center", fontsize=7.7, color=TEAL, fontweight="bold")
            ax_cr.text(x_c[i], ckls[i] + 0.034, f"{ckls[i]:.3f}", ha="center", fontsize=7.7, color=RED, fontweight="bold")
        else:
            ax_c.text(x_c[i], divs[i] + 0.024, f"{divs[i]:.4f}", ha="center", fontsize=7.7, color=TEAL, fontweight="bold")
            ax_cr.text(x_c[i], ckls[i] - 0.055, f"{ckls[i]:.3f}", ha="center", fontsize=7.7, color=RED, fontweight="bold")
    lines = l1 + l2 + l3
    ax_c.legend(lines, [ln.get_label() for ln in lines], loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # (d) ExposurePrior Half-life Sensitivity on Full Temporal Val (431,517)
    # Verified numbers from reports/cog_news_progress.md §4d
    # ------------------------------------------------------------------
    exp_labels = ["1 giờ", "3 giờ", "6 giờ\n(Chọn)", "24 giờ", "Không giảm\n($\\infty$)"]
    auc_ov = [0.5411, 0.5438, 0.5444, 0.5431, 0.5417]
    auc_eh = [0.5395, 0.5423, 0.5424, 0.5401, 0.5384]
    click_pop_ov = 0.5332
    click_pop_eh = 0.5392

    x_d = np.arange(len(exp_labels))
    ax_d.plot(x_d, auc_ov, "-o", color=NAVY, lw=2.1, ms=6.2, label="$-\\ln(1+E_h)$ — Tổng thể (431,517 impr.)")
    ax_d.plot(x_d, auc_eh, "-s", color=TEAL, lw=2.0, ms=5.8, label="$-\\ln(1+E_h)$ — Không lịch sử (Empty History)")
    ax_d.axhline(click_pop_ov, color=AMBER, linestyle="--", lw=1.4, label=f"Click Pop Sub-Train — Tổng thể (AUC={click_pop_ov:.4f})")
    ax_d.axhline(click_pop_eh, color=RED, linestyle=":", lw=1.4, label=f"Click Pop Sub-Train — Empty Hist. (AUC={click_pop_eh:.4f})")
    ax_d.scatter([2], [auc_ov[2]], color=RED, s=70, zorder=6)
    for i in range(len(x_d)):
        ax_d.text(x_d[i], auc_ov[i] + 0.0008, f"{auc_ov[i]:.4f}", ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
        ax_d.text(x_d[i], auc_eh[i] - 0.0014, f"{auc_eh[i]:.4f}", ha="center", fontsize=7.6, color=TEAL)

    ax_d.set_title("(d) Chu kỳ bán rã $h$ của Tín hiệu ExposurePrior (431K Temporal Val)", fontsize=10.3, fontweight="bold", color=NAVY, pad=8)
    ax_d.set_xlabel("Chu kỳ bán rã hiển thị $h$ (giờ)", fontsize=9.2, color=SLATE)
    ax_d.set_ylabel("AUC (chuẩn Microsoft MIND)", fontsize=9.2, color=SLATE)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(exp_labels, fontsize=8.6)
    ax_d.set_ylim(0.531, 0.548)
    ax_d.grid(True)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="lower center", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout(pad=1.6)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
