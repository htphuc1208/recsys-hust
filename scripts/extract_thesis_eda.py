"""Extract extended MIND Large EDA statistics & publication-grade figures for Chapter 3.

Outputs:
  - reports/tables/thesis_eda_extended.json
  - reports/figures/final_report/fig_eda_subcategories.png
  - reports/figures/final_report/fig_eda_lifespan_clicks.png
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed" / "mind_large"
OUT_JSON = ROOT / "reports" / "tables" / "thesis_eda_extended.json"
OUT_FIGS = ROOT / "reports" / "figures" / "final_report"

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


def load_unified_catalog() -> dict[str, Any]:
    """Deduplicate news across train, dev, test splits by item_idx."""
    seen: dict[int, tuple[str, str, int, int]] = {}
    for split in ("train", "dev", "test"):
        news_dir = PROC / split / "news"
        for pf in sorted(news_dir.glob("*.parquet")):
            tbl = pq.read_table(pf, columns=["item_idx", "category", "subcategory", "title", "abstract"])
            idxs = tbl["item_idx"].to_pylist()
            cats = tbl["category"].to_pylist()
            subcats = tbl["subcategory"].to_pylist()
            titles = tbl["title"].to_pylist()
            abstracts = tbl["abstract"].to_pylist()
            for idx, cat, sub, t, a in zip(idxs, cats, subcats, titles, abstracts, strict=False):
                if idx is None or idx < 0 or idx in seen:
                    continue
                t_words = len((t or "").split())
                a_words = len((a or "").split())
                seen[int(idx)] = (str(cat or ""), str(sub or ""), t_words, a_words)

    cat_counts = Counter(v[0] for v in seen.values())
    subcat_counts = Counter(v[1] for v in seen.values())
    t_lens = np.array([v[2] for v in seen.values()], dtype=np.int32)
    a_lens = np.array([v[3] for v in seen.values()], dtype=np.int32)
    combined_words = t_lens + a_lens

    return {
        "total_unique_articles": len(seen),
        "num_categories": len(cat_counts),
        "num_subcategories": len(subcat_counts),
        "top_15_categories": [{"category": k, "count": v, "pct": round(100.0 * v / len(seen), 2)} for k, v in cat_counts.most_common(15)],
        "top_15_subcategories": [{"subcategory": k, "count": v, "pct": round(100.0 * v / len(seen), 2)} for k, v in subcat_counts.most_common(15)],
        "title_words": {
            "mean": round(float(t_lens.mean()), 2),
            "median": float(np.median(t_lens)),
            "p95": float(np.percentile(t_lens, 95)),
            "max": int(t_lens.max()),
        },
        "abstract_words": {
            "mean": round(float(a_lens.mean()), 2),
            "median": float(np.median(a_lens)),
            "p95": float(np.percentile(a_lens, 95)),
            "max": int(a_lens.max()),
            "missing_pct": round(float((a_lens == 0).mean() * 100.0), 2),
        },
        "combined_words_p95": float(np.percentile(combined_words, 95)),
        "combined_words_le_80_pct": round(float((combined_words <= 80).mean() * 100.0), 2),
    }


def analyze_impressions_and_lifespan() -> tuple[dict[str, Any], np.ndarray]:
    """Compute click count distribution, daily CTR, and clicked-article age distribution."""
    first_seen = np.load(PROC / "features" / "item_first_seen.npy")
    valid_fs_threshold = 10**12  # sentinel is ~4.6e18

    split_stats: dict[str, Any] = {}
    daily_stats: dict[str, dict[str, int]] = {}
    dev_click_ages_hours: list[np.ndarray] = []
    train_click_ages_hours: list[np.ndarray] = []

    for split in ("train", "dev"):
        imp_dir = PROC / split / "impressions"
        clicks_per_imp = Counter()
        total_impr = 0
        total_cands = 0
        total_clicks = 0

        for pf in sorted(imp_dir.glob("*.parquet")):
            tbl = pq.read_table(pf, columns=["timestamp", "candidate_item_idxs", "labels"])
            ts_col = tbl["timestamp"]
            # Convert timestamp to int64 unix seconds
            ts_sec = ts_col.cast("timestamp[s]").to_numpy().astype("datetime64[s]").astype(np.int64)
            ts_dates = [str(x)[:10] for x in ts_col.cast("timestamp[s]").to_numpy().astype("datetime64[D]")]
            cands_list = tbl["candidate_item_idxs"].to_pylist()
            labels_list = tbl["labels"].to_pylist()

            batch_ages = []
            for d_str, t_s, cands, labs in zip(ts_dates, ts_sec, cands_list, labels_list, strict=False):
                total_impr += 1
                n_c = len(cands)
                n_pos = sum(1 for x in labs if x == 1)
                total_cands += n_c
                total_clicks += n_pos
                bucket = str(n_pos) if n_pos <= 4 else "5+"
                clicks_per_imp[bucket] += 1

                if d_str not in daily_stats:
                    daily_stats[d_str] = {"split": split, "impressions": 0, "candidates": 0, "clicks": 0}
                daily_stats[d_str]["impressions"] += 1
                daily_stats[d_str]["candidates"] += n_c
                daily_stats[d_str]["clicks"] += n_pos

                # Lifespan for clicked items (for dev: full; for train: sample days 11-14 after burn-in)
                if split == "dev" or (split == "train" and d_str >= "2019-11-11"):
                    for c_idx, lab in zip(cands, labs, strict=False):
                        if lab == 1 and 0 <= c_idx < len(first_seen):
                            fs = int(first_seen[c_idx])
                            if 0 < fs < valid_fs_threshold and t_s >= fs:
                                batch_ages.append((t_s - fs) / 3600.0)
            if batch_ages:
                arr = np.array(batch_ages, dtype=np.float32)
                if split == "dev":
                    dev_click_ages_hours.append(arr)
                else:
                    train_click_ages_hours.append(arr)

        non_clicks = total_cands - total_clicks
        split_stats[split] = {
            "impressions": total_impr,
            "candidates": total_cands,
            "clicks": total_clicks,
            "non_clicks": non_clicks,
            "ctr_pct": round(100.0 * total_clicks / total_cands, 3),
            "neg_to_pos_ratio": round(non_clicks / max(total_clicks, 1), 2),
            "clicks_per_impression_dist": {
                k: {"count": clicks_per_imp[k], "pct": round(100.0 * clicks_per_imp[k] / total_impr, 2)}
                for k in ("1", "2", "3", "4", "5+")
            },
        }

    dev_ages = np.concatenate(dev_click_ages_hours) if dev_click_ages_hours else np.array([], dtype=np.float32)
    train_ages = np.concatenate(train_click_ages_hours) if train_click_ages_hours else np.array([], dtype=np.float32)

    def summarize_ages(arr: np.ndarray) -> dict[str, Any]:
        if arr.size == 0:
            return {}
        return {
            "count": int(arr.size),
            "mean_hours": round(float(arr.mean()), 2),
            "median_hours": round(float(np.median(arr)), 2),
            "p25_hours": round(float(np.percentile(arr, 25)), 2),
            "p75_hours": round(float(np.percentile(arr, 75)), 2),
            "p90_hours": round(float(np.percentile(arr, 90)), 2),
            "p95_hours": round(float(np.percentile(arr, 95)), 2),
            "within_6h_pct": round(float((arr <= 6.0).mean() * 100.0), 2),
            "within_12h_pct": round(float((arr <= 12.0).mean() * 100.0), 2),
            "within_24h_pct": round(float((arr <= 24.0).mean() * 100.0), 2),
            "within_48h_pct": round(float((arr <= 48.0).mean() * 100.0), 2),
            "within_72h_pct": round(float((arr <= 72.0).mean() * 100.0), 2),
        }

    daily_list = []
    for d_str in sorted(daily_stats.keys()):
        row = daily_stats[d_str]
        daily_list.append({
            "date": d_str,
            "split": row["split"],
            "impressions": row["impressions"],
            "candidates": row["candidates"],
            "clicks": row["clicks"],
            "ctr_pct": round(100.0 * row["clicks"] / max(row["candidates"], 1), 3),
        })

    result = {
        "splits": split_stats,
        "daily_ctr": daily_list,
        "clicked_article_lifespan": {
            "dev_day7": summarize_ages(dev_ages),
            "train_days3_to_6": summarize_ages(train_ages),
        },
    }
    return result, dev_ages


def plot_subcategories_and_entities(catalog: dict[str, Any]) -> None:
    """2-panel figure: (a) Top-15 Subcategories, (b) Wikidata Entity Complementarity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Top-15 Subcategories
    top_sub = catalog["top_15_subcategories"][::-1]
    labels = [r["subcategory"] for r in top_sub]
    counts = [r["count"] for r in top_sub]
    colors = [BLUE if i >= len(labels) - 3 else TEAL for i in range(len(labels))]
    bars = ax1.barh(labels, counts, color=colors, edgecolor="none", height=0.72)
    ax1.set_title("(a) Top-15 Chuyên mục con (Subcategories) — Catalog 130,379 bài", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax1.set_xlabel("Số lượng bài báo", fontsize=9.5, color=SLATE)
    ax1.grid(axis="x", zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="both", labelsize=8.5)
    max_c = max(counts)
    ax1.set_xlim(0, max_c * 1.18)
    for b, r in zip(bars, top_sub, strict=False):
        ax1.text(b.get_width() + max_c * 0.015, b.get_y() + b.get_height() / 2,
                 f"{r['count']:,} ({r['pct']:.1f}%)", va="center", fontsize=8, color=SLATE)

    # Panel B: Entity Complementarity across splits
    comp_path = ROOT / "reports" / "tables" / "news_entity_complementarity.csv"
    rows = []
    with comp_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    split_map = {"overall": "Toàn catalog\n(130.4K)", "train": "Train\n(101.5K)", "dev": "Dev mới\n(2.6K)", "test": "Test mới\n(26.2K)"}
    x_labels = [split_map.get(r["split"], r["split"]) for r in rows]
    both = np.array([float(r["both_pct"]) for r in rows])
    t_only = np.array([float(r["title_only_pct"]) for r in rows])
    a_only = np.array([float(r["abstract_only_pct"]) for r in rows])
    neither = np.array([float(r["neither_pct"]) for r in rows])
    x = np.arange(len(x_labels))
    w = 0.55

    ax2.bar(x, both, w, label="Cả Tiêu đề & Tóm tắt", color=NAVY)
    ax2.bar(x, t_only, w, bottom=both, label="Chỉ có ở Tiêu đề", color=BLUE)
    ax2.bar(x, a_only, w, bottom=both + t_only, label="Chỉ có ở Tóm tắt (+bổ trợ)", color=TEAL)
    ax2.bar(x, neither, w, bottom=both + t_only + a_only, label="Không có thực thể (Cô lập)", color="#CBD5E1")

    for i in range(len(x)):
        cov = both[i] + t_only[i] + a_only[i]
        ax2.text(x[i], cov - 4.5, f"{cov:.1f}%", ha="center", va="top", color="white", fontweight="bold", fontsize=8.5)
        ax2.text(x[i], 101.5, f"Cô lập {neither[i]:.1f}%", ha="center", va="bottom", color=MUTED, fontsize=7.8)

    ax2.set_title("(b) Độ phủ & Tính bổ trợ Thực thể Wikidata", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax2.set_ylabel("Tỷ lệ bài báo (%)", fontsize=9.5, color=SLATE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.5)
    ax2.set_ylim(0, 112)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False, fontsize=8)

    plt.tight_layout()
    out = OUT_FIGS / "fig_eda_subcategories.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_lifespan_and_clicks(imp_data: dict[str, Any], dev_ages: np.ndarray) -> None:
    """2-panel figure: (a) Clicks-per-impression & Daily CTR, (b) Article Lifespan CDF on Dev."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: Clicks per impression (Train vs Dev)
    buckets = ["1", "2", "3", "4", "5+"]
    train_pct = [imp_data["splits"]["train"]["clicks_per_impression_dist"][b]["pct"] for b in buckets]
    dev_pct = [imp_data["splits"]["dev"]["clicks_per_impression_dist"][b]["pct"] for b in buckets]
    x = np.arange(len(buckets))
    w = 0.36
    b1 = ax1.bar(x - w / 2, train_pct, w, label="Train (CTR = 4.05%, tỷ lệ 1 : 23.7)", color=BLUE)
    b2 = ax1.bar(x + w / 2, dev_pct, w, label="Dev (CTR = 4.08%, tỷ lệ 1 : 23.5)", color=TEAL)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, color=SLATE)
    ax1.set_title("(a) Phân bố số lượt Click mỗi phiên (Impressions)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax1.set_xlabel("Số bài báo được click trong một phiên hiển thị", fontsize=9.5, color=SLATE)
    ax1.set_ylabel("Tỷ lệ phiên hiển thị (%)", fontsize=9.5, color=SLATE)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b} click" for b in buckets], fontsize=9)
    ax1.set_ylim(0, 82)
    ax1.grid(axis="y", zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)

    # Panel B: Article Lifespan (Age at Click in Hours on Dev)
    clipped = np.clip(dev_ages, 0, 120)
    bins = np.linspace(0, 120, 49)
    ax2.hist(clipped, bins=bins, density=True, color=BLUE, alpha=0.35, edgecolor=BLUE, linewidth=0.5, label="Mật độ phân bố tuổi bài khi click")
    ax2.set_title("(b) Vòng đời tin tức: Tuổi bài báo tại thời điểm được Click (Dev)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax2.set_xlabel("Thời gian kể từ lần xuất hiện đầu tiên (giờ)", fontsize=9.5, color=SLATE)
    ax2.set_ylabel("Mật độ xác suất", fontsize=9.5, color=BLUE)
    ax2.set_xlim(0, 120)
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)

    ax2r = ax2.twinx()
    sorted_ages = np.sort(dev_ages)
    xs = np.linspace(0, 120, 241)
    cdf = np.searchsorted(sorted_ages, xs, side="right") / max(len(sorted_ages), 1) * 100.0
    ax2r.plot(xs, cdf, color=RED, linewidth=2.2, label="Hàm phân bố tích lũy (CDF %)")
    ax2r.set_ylabel("Tỷ lệ lượt click tích lũy (%)", fontsize=9.5, color=RED)
    ax2r.set_ylim(0, 105)
    ax2r.spines["top"].set_visible(False)

    life = imp_data["clicked_article_lifespan"]["dev_day7"]
    med = life["median_hours"]
    w24 = life["within_24h_pct"]
    w48 = life["within_48h_pct"]
    ax2.axvline(24, color=AMBER, linestyle="--", linewidth=1.3)
    ax2r.scatter([24, 48], [w24, w48], color=RED, s=36, zorder=5)
    ax2r.annotate(f"24 giờ: {w24:.1f}% click", xy=(24, w24), xytext=(34, w24 - 14),
                  arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0},
                  fontsize=8.3, fontweight="bold", color=NAVY,
                  bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFBEB", "ec": AMBER, "lw": 0.8})
    ax2r.annotate(f"48 giờ: {w48:.1f}% click\n(Trung vị: {med:.1f} giờ)", xy=(48, w48), xytext=(60, w48 - 22),
                  arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0},
                  fontsize=8.3, fontweight="bold", color=NAVY,
                  bbox={"boxstyle": "round,pad=0.25", "fc": "#F0FDFA", "ec": TEAL, "lw": 0.8})

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8)

    plt.tight_layout()
    out = OUT_FIGS / "fig_eda_lifespan_clicks.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    print("Loading unified catalog...")
    catalog = load_unified_catalog()
    print("Analyzing impressions & article lifespan...")
    imp_data, dev_ages = analyze_impressions_and_lifespan()
    payload = {"catalog": catalog, "impressions": imp_data}
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    plot_subcategories_and_entities(catalog)
    plot_lifespan_and_clicks(imp_data, dev_ages)
    print("Summary:", json.dumps({
        "subcategories": catalog["num_subcategories"],
        "dev_lifespan": imp_data["clicked_article_lifespan"]["dev_day7"],
        "dev_ctr": imp_data["splits"]["dev"]["ctr_pct"],
        "dev_neg_pos": imp_data["splits"]["dev"]["neg_to_pos_ratio"],
    }, indent=2))


if __name__ == "__main__":
    main()
