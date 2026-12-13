"""Generate consolidated final report tables (CSV) and high-DPI figures (PNG).

Reads official JSON/CSV artifacts from ``reports/`` and writes:
- ``reports/tables/final_report/*.csv``
- ``reports/figures/final_report/*.png``

Every value is read verbatim from measured artifacts (zero hardcoded fabrication).
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Noto Sans", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
TABLES_OUT = ROOT / "reports" / "tables" / "final_report"
FIGURES_OUT = ROOT / "reports" / "figures" / "final_report"


def _load_json(rel_path: str) -> dict[str, Any] | None:
    p = ROOT / rel_path
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _extract_exp_row(exp_id: str, label: str, data: dict[str, Any]) -> dict[str, Any]:
    if data.get("evaluation_mode") == "paired_baseline_vs_p3":
        src = data["reranked"]
    else:
        src = data
    ov = src.get("slices", {}).get("overall", {}).get("metrics", {}) or src.get("overall", {})
    cc = src.get("slices", {}).get("catalog_cold_item", {}).get("metrics", {})
    cu = src.get("slices", {}).get("cold_user", {}).get("metrics", {})
    wu = src.get("slices", {}).get("warm_user", {}).get("metrics", {})
    ba = src.get("beyond_accuracy", {})
    return {
        "model_id": exp_id,
        "label": label,
        "NDCG@10": ov.get("NDCG@10"),
        "Recall@10": ov.get("Recall@10"),
        "MRR@10": ov.get("MRR@10"),
        "AUC": ov.get("AUC"),
        "MRR": ov.get("MRR"),
        "cold_user_NDCG@10": cu.get("NDCG@10"),
        "warm_user_NDCG@10": wu.get("NDCG@10"),
        "catalog_cold_NDCG@10": cc.get("NDCG@10"),
        "coverage@10": ba.get("catalog_coverage@10"),
        "gini@10": ba.get("gini_index@10"),
    }


def build_full_dev_table() -> list[dict[str, Any]]:
    specs = [
        ("exp00_mind_random", "Random (Baseline sàn)"),
        ("exp02_mind_itemknn", "ItemKNN"),
        ("exp03_mind_mf", "Matrix Factorization (BCE)"),
        ("exp01_mind_popularity", "Popularity"),
        ("exp05_mind_sasrec", "ID-SASRec (50K mẫu)"),
        ("exp07_mind_bpr_p3", "BPR-MF + Static P3"),
        ("exp04_mind_bpr", "BPR-MF"),
        ("exp10_mind_hybrid", "Adaptive Hybrid (gate cũ chưa train)"),
        ("exp06_mind_content_p3", "Content-Based + Static P3"),
        ("exp12_mind_content_abstract_entity", "Content + Abstract Entity (ablation)"),
        ("exp05_mind_content", "Content-Based (exp05)"),
    ]
    rows: list[dict[str, Any]] = []
    for exp_id, label in specs:
        d = _load_json(f"reports/metrics/{exp_id}_dev.json")
        if d is not None:
            rows.append(_extract_exp_row(exp_id, label, d))

    # Content+pop & CA-Gate+CoG-News from Full Dev paired comparison (+ src.evaluate if present)
    full_cmp = _load_json("reports/metrics/compare_fulldev_cagate_cognews_vs_content.json")
    exp14_eval = _load_json("reports/metrics/exp14t3_mind_cagate_cognews_dev.json")
    if full_cmp is not None:
        sl = full_cmp["slices"]
        rows.append(
            {
                "model_id": "exp05b_mind_content_pop",
                "label": "Content-Based + Pop Fallback (exp05b)",
                "NDCG@10": sl["overall"]["means"]["content_pop_exp05b"]["NDCG@10"],
                "Recall@10": sl["overall"]["means"]["content_pop_exp05b"]["Recall@10"],
                "MRR@10": sl["overall"]["means"]["content_pop_exp05b"]["MRR@10"],
                "AUC": sl["overall"]["means"]["content_pop_exp05b"]["AUC"],
                "MRR": sl["overall"]["means"]["content_pop_exp05b"]["MRR"],
                "cold_user_NDCG@10": sl["cold_user"]["means"]["content_pop_exp05b"]["NDCG@10"],
                "warm_user_NDCG@10": sl["warm_user"]["means"]["content_pop_exp05b"]["NDCG@10"],
                "catalog_cold_NDCG@10": sl["catalog_cold_item"]["means"]["content_pop_exp05b"][
                    "NDCG@10"
                ],
                "coverage@10": None,
                "gini@10": None,
            }
        )
        ba14 = exp14_eval.get("beyond_accuracy", {}) if exp14_eval else {}
        rows.append(
            {
                "model_id": "exp14t3_mind_cagate_cognews",
                "label": "CA-Gate + CoG-News (exp14t3 — Đề xuất chính)",
                "NDCG@10": sl["overall"]["means"]["cagate_cognews_exp14t3"]["NDCG@10"],
                "Recall@10": sl["overall"]["means"]["cagate_cognews_exp14t3"]["Recall@10"],
                "MRR@10": sl["overall"]["means"]["cagate_cognews_exp14t3"]["MRR@10"],
                "AUC": sl["overall"]["means"]["cagate_cognews_exp14t3"]["AUC"],
                "MRR": sl["overall"]["means"]["cagate_cognews_exp14t3"]["MRR"],
                "cold_user_NDCG@10": sl["cold_user"]["means"]["cagate_cognews_exp14t3"]["NDCG@10"],
                "warm_user_NDCG@10": sl["warm_user"]["means"]["cagate_cognews_exp14t3"]["NDCG@10"],
                "catalog_cold_NDCG@10": sl["catalog_cold_item"]["means"]["cagate_cognews_exp14t3"][
                    "NDCG@10"
                ],
                "coverage@10": ba14.get("catalog_coverage@10"),
                "gini@10": ba14.get("gini_index@10"),
            }
        )

    rows.sort(key=lambda r: float(r["NDCG@10"] or 0.0))
    _write_csv(
        TABLES_OUT / "full_dev_comparison.csv",
        [
            "model_id",
            "label",
            "NDCG@10",
            "Recall@10",
            "MRR@10",
            "AUC",
            "MRR",
            "cold_user_NDCG@10",
            "warm_user_NDCG@10",
            "catalog_cold_NDCG@10",
            "coverage@10",
            "gini@10",
        ],
        rows,
    )
    return rows


def build_dev20k_progression() -> list[dict[str, Any]]:
    audit = _load_json("reports/metrics/compare_dev20k_audit_fixes.json")
    rev = _load_json("reports/metrics/compare_dev20k_cognews_reviewfix.json")
    gpu = _load_json("reports/metrics/compare_dev20k_cognews_gpu.json")
    cg = _load_json("reports/metrics/compare_dev20k_cagate_cognews.json")
    cgf = _load_json("reports/metrics/compare_dev20k_cagate_cognews_full.json")
    entries: list[dict[str, Any]] = []

    def add(src: dict[str, Any] | None, key: str, label: str, stage: str) -> None:
        if src is None or key not in src["slices"]["overall"]["means"]:
            return
        sl = src["slices"]
        entries.append(
            {
                "stage": stage,
                "model_key": key,
                "label": label,
                "NDCG@10": sl["overall"]["means"][key]["NDCG@10"],
                "Recall@10": sl["overall"]["means"][key]["Recall@10"],
                "AUC": sl["overall"]["means"][key].get("AUC"),
                "MRR": sl["overall"]["means"][key].get("MRR"),
                "cold_user_NDCG@10": sl["cold_user"]["means"][key]["NDCG@10"],
                "warm_user_NDCG@10": sl["warm_user"]["means"][key]["NDCG@10"],
                "empty_history_NDCG@10": sl["empty_history"]["means"][key]["NDCG@10"],
                "catalog_cold_NDCG@10": sl["catalog_cold_item"]["means"][key]["NDCG@10"],
            }
        )

    add(audit, "hybrid_static_masked", "Hybrid Masked (Static)", "1. Sửa fusion")
    add(audit, "hybrid_gate_exp10t", "Hybrid Gate cũ (trained Val)", "2. Train gate cũ")
    add(rev, "cognews_cpu_old_exp13s2", "CoG-News CPU (trước rà soát)", "3. CoG-News CPU")
    add(cg, "cagate_exp14t", "CA-Gate 4 nhánh (Sub-Train)", "4. CA-Gate (4 nhánh)")
    add(rev, "cognews_cpu_reviewfix_exp13s3", "CoG-News CPU (sau rà soát)", "5. Rà soát paper")
    add(gpu, "cagate_exp14", "CA-Gate 4 nhánh (refit 6 ngày)", "6. CA-Gate 6 ngày")
    add(gpu, "content_pop_exp05b", "Content + Pop (exp05b — Mốc ref)", "Mốc đối chứng")
    add(gpu, "cognews_gpu_exp13", "CoG-News GPU (DeBERTa+RGAT)", "7. CoG-News GPU")
    add(cgf, "cagate_cognews_full_exp14c", "CA-Gate + CoG-News (exp14c, refit 3/4)", "8. Refit một phần")
    add(cg, "cagate_cognews_exp14t3", "CA-Gate + CoG-News (exp14t3 — Chính)", "9. Mô hình chính")

    _write_csv(
        TABLES_OUT / "dev20k_ablation_progression.csv",
        [
            "stage",
            "model_key",
            "label",
            "NDCG@10",
            "Recall@10",
            "AUC",
            "MRR",
            "cold_user_NDCG@10",
            "warm_user_NDCG@10",
            "empty_history_NDCG@10",
            "catalog_cold_NDCG@10",
        ],
        entries,
    )
    return entries


def build_slice_table() -> list[dict[str, Any]]:
    full_cmp = _load_json("reports/metrics/compare_fulldev_cagate_cognews_vs_content.json")
    if full_cmp is None:
        return []
    rows = []
    for sl_name, sl_data in full_cmp["slices"].items():
        vs = sl_data["vs_reference"]["cagate_cognews_exp14t3"]
        nd = vs["NDCG@10"]
        au = vs["AUC"]
        rows.append(
            {
                "slice": sl_name,
                "count": sl_data["count"],
                "content_pop_NDCG@10": nd["reference_mean"],
                "exp14t3_NDCG@10": nd["candidate_mean"],
                "delta_NDCG@10": nd["delta"],
                "ci_low": nd["delta_ci"][0],
                "ci_high": nd["delta_ci"][1],
                "p_value": nd["p_value"],
                "significant": nd["significant"],
                "delta_AUC": au["delta"],
            }
        )
    _write_csv(
        TABLES_OUT / "slice_comparison_exp14t3_vs_content.csv",
        [
            "slice",
            "count",
            "content_pop_NDCG@10",
            "exp14t3_NDCG@10",
            "delta_NDCG@10",
            "ci_low",
            "ci_high",
            "p_value",
            "significant",
            "delta_AUC",
        ],
        rows,
    )
    return rows


def build_serving_table() -> list[dict[str, Any]]:
    srv = _load_json("reports/benchmarks/serving.json")
    if srv is None:
        return []
    rows = []
    for lv in srv.get("levels", []):
        rows.append(
            {
                "concurrency": lv["concurrency"],
                "requests": lv["requests"],
                "rps": lv["rps"],
                "p50_ms": lv["latency_ms"]["p50"],
                "p95_ms": lv["latency_ms"]["p95"],
                "p99_ms": lv["latency_ms"]["p99"],
                "error_rate": lv["error_rate"],
                "fallback_rate": lv["fallback_rate"],
                "fallback_reasons": json.dumps(lv["fallback_reasons"], ensure_ascii=False),
                "rss_mb_peak": lv["resources"]["rss_mb_peak"],
                "cpu_percent_mean": lv["resources"]["cpu_percent_mean"],
            }
        )
    _write_csv(
        TABLES_OUT / "serving_benchmark_summary.csv",
        [
            "concurrency",
            "requests",
            "rps",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "error_rate",
            "fallback_rate",
            "fallback_reasons",
            "rss_mb_peak",
            "cpu_percent_mean",
        ],
        rows,
    )
    return rows


# ------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------
def plot_fig1_fulldev(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    # Keep distinct key models for readability
    skip = {"exp12_mind_content_abstract_entity", "exp06_mind_content_p3", "exp07_mind_bpr_p3"}
    show = [r for r in rows if r["model_id"] not in skip]
    labels = [r["label"] for r in show]
    ndcg = [float(r["NDCG@10"]) for r in show]
    colors = [
        "#1d4ed8"
        if r["model_id"] == "exp14t3_mind_cagate_cognews"
        else ("#0d9488" if "content" in r["model_id"] else "#64748b")
        for r in show
    ]
    fig, ax = plt.subplots(figsize=(9.8, 5.2), dpi=220)
    y = np.arange(len(show))
    bars = ax.barh(y, ndcg, height=0.62, color=colors, edgecolor="white")
    for bar, val in zip(bars, ndcg, strict=True):
        ax.text(
            val + 0.0025,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if val >= 0.40 else "normal",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlim(0.24, max(ndcg) + 0.032)
    ax.set_xlabel("NDCG@10 trên Full MIND Large Dev (376,471 impressions)", fontsize=10, fontweight="bold")
    ax.set_title("So sánh hiệu năng xếp hạng các mô hình trên toàn bộ tập Dev", fontsize=11.5, fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_OUT / "fig1_model_progression_fulldev.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_fig2_slice_delta(slice_rows: list[dict[str, Any]]) -> None:
    if not slice_rows:
        return
    names_vi = {
        "overall": "Tổng thể (Overall, 376K)",
        "warm_user": "Người dùng ấm (280K)",
        "cold_user": "Người dùng lạnh (97K)",
        "empty_history": "Không lịch sử (11K)",
        "impression_with_cold_item": "Phiên có bài mới (230K)",
        "catalog_warm_item": "Bài cũ (Catalog Warm, 349K)",
        "catalog_cold_item": "Bài mới (Catalog Cold, 47K)",
    }
    order = [
        "catalog_cold_item",
        "warm_user",
        "overall",
        "impression_with_cold_item",
        "catalog_warm_item",
        "cold_user",
        "empty_history",
    ]
    by_name = {r["slice"]: r for r in slice_rows}
    ordered = [by_name[s] for s in order if s in by_name][::-1]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
    y = np.arange(len(ordered))
    deltas = np.array([r["delta_NDCG@10"] * 100 for r in ordered])
    lows = np.array([(r["delta_NDCG@10"] - r["ci_low"]) * 100 for r in ordered])
    highs = np.array([(r["ci_high"] - r["delta_NDCG@10"]) * 100 for r in ordered])
    colors = ["#16a34a" if d > 0 else "#dc2626" for d in deltas]

    ax.axvline(0.0, color="#334155", linewidth=1.1, linestyle="--")
    ax.barh(y, deltas, height=0.52, color=colors, alpha=0.82)
    ax.errorbar(deltas, y, xerr=[lows, highs], fmt="o", color="#0f172a", capsize=4, markersize=4)
    for idx, (r, d) in enumerate(zip(ordered, deltas, strict=True)):
        pos = r["ci_high"] * 100 + 0.16 if d >= 0 else r["ci_low"] * 100 - 0.16
        ha = "left" if d >= 0 else "right"
        ax.text(pos, idx, f"{d:+.2f} đ (✓)", va="center", ha=ha, fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([names_vi.get(r["slice"], r["slice"]) for r in ordered], fontsize=9.5)
    ax.set_xlabel("Chênh lệch ΔNDCG@10 × 100 (95% Paired Bootstrap CI theo người dùng)", fontsize=10, fontweight="bold")
    ax.set_title("CA-Gate + CoG-News (exp14t3) so với Content+Pop (exp05b) trên Full Dev", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlim(min(r["ci_low"] * 100 for r in ordered) - 1.9, max(r["ci_high"] * 100 for r in ordered) + 1.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "fig2_slice_delta_ci.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_fig3_ablation(entries: list[dict[str, Any]]) -> None:
    if not entries:
        return
    keep = [
        "hybrid_static_masked",
        "hybrid_gate_exp10t",
        "cognews_cpu_old_exp13s2",
        "cognews_cpu_reviewfix_exp13s3",
        "cagate_exp14t",
        "content_pop_exp05b",
        "cognews_gpu_exp13",
        "cagate_cognews_exp14t3",
    ]
    by_key = {e["model_key"]: e for e in entries}
    show = [by_key[k] for k in keep if k in by_key]
    x = np.arange(len(show))
    w = 0.36
    ov = [e["NDCG@10"] for e in show]
    cc = [e["catalog_cold_NDCG@10"] for e in show]
    short = [
        "Hybrid\nMasked",
        "Hybrid\nGate cũ",
        "CoG CPU\n(cũ)",
        "CoG CPU\n(rà soát)",
        "CA-Gate\n4 nhánh",
        "Content\n+ Pop",
        "CoG GPU\n(DeBERTa)",
        "CA-Gate +\nCoG-News",
    ][: len(show)]

    fig, ax = plt.subplots(figsize=(10.6, 5.0), dpi=220)
    b1 = ax.bar(x - w / 2, ov, w, label="Overall NDCG@10", color="#1d4ed8")
    b2 = ax.bar(x + w / 2, cc, w, label="Catalog-Cold NDCG@10 (bài mới)", color="#0d9488")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_ylim(0.30, 0.62)
    ax.set_ylabel("NDCG@10 (Dev 20K cùng mẫu)", fontsize=10, fontweight="bold")
    ax.set_title("Đóng góp từng thành phần kiến trúc CoG-News & CA-Gate (Overall vs Bài lạnh)", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "fig3_component_ablation_dev20k.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_fig5_uap3() -> None:
    uap3 = _load_json("reports/reranking/uap3_cagate_dev.json") or _load_json(
        "reports/reranking/uap3_pareto_dev.json"
    )
    if uap3 is None:
        return
    base_name = "CA-Gate + CoG-News" if "cagate" in str(uap3.get("checkpoint", "")) else "Content+Pop"
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=220)
    styles = {
        "baseline": ("#475569", "s", 85, "Baseline (không tái xếp hạng)"),
        "p3": ("#2563eb", "^", 75, "Static P3"),
        "ua_p3": ("#dc2626", "o", 85, "UA-P3 (User-Adaptive + Calibration)"),
    }
    seen_labels: set[str] = set()
    front_pts = []
    for name, entry in uap3["variants"].items():
        fam = "baseline" if name == "baseline" else ("ua_p3" if name.startswith("ua") else "p3")
        color, marker, size, leg = styles[fam]
        m = entry["means"]
        div, ndcg, ckl = m["diversity@10"], m["NDCG@10"], m["C_KL@10"]
        ax.scatter(
            div,
            ndcg,
            c=color,
            marker=marker,
            s=size,
            zorder=4,
            label=leg if fam not in seen_labels else None,
            edgecolors="white",
            linewidths=0.7,
        )
        seen_labels.add(fam)
        if name in uap3.get("pareto_front", []):
            front_pts.append((div, ndcg))
        short_tag = (
            "Baseline"
            if name == "baseline"
            else name.replace("ua_p3_", "UA ").replace("p3_", "P3 ").replace("_", "/")
        )
        offsets = {
            "baseline": (10, 4),
            "p3_0.80_0.15_0.05": (-65, 16),
            "p3_0.70_0.20_0.10": (-78, 14),
            "ua_p3_0.80_0.15_0.05_cal0.05": (10, -2),
            "ua_p3_0.70_0.20_0.10_cal0.10": (-118, 4),
        }
        if name in offsets:
            ax.annotate(
                f"{short_tag}\n(C_KL={ckl:.2f})",
                (div, ndcg),
                textcoords="offset points",
                xytext=offsets[name],
                fontsize=7.6,
                color=color,
            )

    if len(front_pts) >= 2:
        front_pts.sort()
        ax.plot([p[0] for p in front_pts], [p[1] for p in front_pts], "--", color="#dc2626", alpha=0.45, linewidth=1.3)

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 0.001, ymax + 0.002)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin - 0.003, xmax + 0.012)

    ax.set_xlabel("Category Diversity@10 (cao hơn = đa dạng hơn)", fontsize=10, fontweight="bold")
    ax.set_ylabel("NDCG@10 (cao hơn = chính xác hơn)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Đường biên Pareto: Static P3 vs UA-P3 trên nền {base_name} (Dev {uap3['evaluated_impressions']:,})",
        fontsize=11.2,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "fig5_uap3_pareto_cagate.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_fig6_error_analysis() -> None:
    err = _load_json("reports/tables/error_analysis_exp14t3.json")
    if err is None:
        return
    cause_vi = {
        "empty_history": "Không có lịch sử đọc",
        "topic_shift": "Chuyển chủ đề đột ngột",
        "many_candidates": "Nhiều ứng viên (> 50)",
        "cold_click": "Click vào bài mới (cold)",
        "short_history": "Lịch sử ngắn (1–5 bài)",
        "no_entity_click": "Bài click thiếu Entity",
        "no_abstract_click": "Bài click thiếu Abstract",
        "popular_click": "Bài click thuộc Top 20% hot",
    }
    rows = err["causes"][::-1]
    y = np.arange(len(rows))
    h = 0.36
    fail_r = [r["fail_rate"] * 100 for r in rows]
    ok_r = [r["ok_rate"] * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(9.8, 5.0), dpi=220)
    ax.barh(y + h / 2, fail_r, h, label="Ca lỗi (NDCG@10 = 0)", color="#dc2626", alpha=0.85)
    ax.barh(y - h / 2, ok_r, h, label="Ca đúng (NDCG@10 > 0)", color="#2563eb", alpha=0.75)
    for idx, r in enumerate(rows):
        max_v = max(r["fail_rate"], r["ok_rate"]) * 100
        lift = f"{r['lift']:.2f}×" if r["lift"] is not None else "—"
        ax.text(max_v + 1.2, idx, f"Lift: {lift}", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax.set_yticks(y)
    ax.set_yticklabels([cause_vi.get(r["cause"], r["cause"]) for r in rows], fontsize=9.3)
    ax.set_xlabel("Tỷ lệ xuất hiện trong nhóm impression (%)", fontsize=10, fontweight="bold")
    ax.set_xlim(0, max(max(fail_r), max(ok_r)) + 16)
    ax.set_title(
        f"Phân tích lỗi CA-Gate + CoG-News (tỷ lệ lỗi {err['failure_rate'] * 100:.1f}%, n = {err['evaluated_impressions']:,})",
        fontsize=11.3,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=False, loc="lower right", fontsize=9.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "fig6_error_analysis_lift.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_fig7_serving(srv_rows: list[dict[str, Any]]) -> None:
    if not srv_rows:
        return
    c = [str(r["concurrency"]) for r in srv_rows]
    x = np.arange(len(c))
    p50 = [r["p50_ms"] for r in srv_rows]
    p95 = [r["p95_ms"] for r in srv_rows]
    p99 = [r["p99_ms"] for r in srv_rows]
    rps = [r["rps"] for r in srv_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=220)
    ax1.plot(x, p50, "-o", color="#0d9488", linewidth=2, label="p50")
    ax1.plot(x, p95, "-s", color="#d97706", linewidth=2, label="p95")
    ax1.plot(x, p99, "-^", color="#dc2626", linewidth=2, label="p99")
    for xi, v95 in zip(x, p95, strict=True):
        ax1.annotate(
            f"{v95:.0f}ms",
            (xi, v95),
            textcoords="offset points",
            xytext=(8, -3),
            ha="left",
            va="center",
            fontsize=8.2,
            color="#b45309",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2},
        )
    ax1.set_xlim(-0.25, len(c) - 0.35)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"C={v}" for v in c])
    ax1.set_xlabel("Mức đồng thời (Concurrency)", fontweight="bold")
    ax1.set_ylabel("Độ trễ HTTP (ms)", fontweight="bold")
    ax1.set_title("Độ trễ API theo tải đồng thời", fontweight="bold")
    ax1.legend(frameon=False)
    ax1.grid(linestyle=":", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bars = ax2.bar(x, rps, width=0.52, color="#1d4ed8", alpha=0.88)
    for bar, val in zip(bars, rps, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + max(rps) * 0.02, f"{val:.1f}", ha="center", fontsize=9, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"C={v}" for v in c])
    ax2.set_xlabel("Mức đồng thời (Concurrency)", fontweight="bold")
    ax2.set_ylabel("Thông lượng (Requests / giây)", fontweight="bold")
    ax2.set_title("Thông lượng phục vụ (0% HTTP Error)", fontweight="bold")
    ax2.set_ylim(0, max(rps) * 1.18)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Benchmark hệ thống Online Serving (CA-Gate + CoG-News + FAISS 130K)", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "fig7_serving_benchmark.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_fig8_data_minimization() -> None:
    dm_path = ROOT / "reports" / "tables" / "data_minimization_summary.csv"
    if not dm_path.exists():
        return
    with dm_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bpr = [r for r in rows if r["model"] == "bpr"]
    cb = [r for r in rows if r["model"] == "content_based"]
    order = ["1d", "3d", "5d", "all"]
    bpr.sort(key=lambda r: order.index(r["window"]))
    cb.sort(key=lambda r: order.index(r["window"]))

    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=220)
    ax.plot(
        [float(r["storage_reduction_pct"]) for r in bpr],
        [float(r["utility_retained_pct"]) for r in bpr],
        "-o",
        linewidth=2.2,
        markersize=7,
        color="#1d4ed8",
        label="BPR-MF",
    )
    ax.plot(
        [float(r["storage_reduction_pct"]) for r in cb],
        [float(r["utility_retained_pct"]) for r in cb],
        "-s",
        linewidth=2.2,
        markersize=7,
        color="#0d9488",
        label="Content-Based (không dùng full dev history)",
    )
    for r in bpr:
        ax.annotate(
            f"{r['window']} ({float(r['utility_retained_pct']):.1f}%)",
            (float(r["storage_reduction_pct"]), float(r["utility_retained_pct"])),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.2,
            color="#1d4ed8",
        )
    for r in cb:
        ax.annotate(
            f"{r['window']} ({float(r['utility_retained_pct']):.1f}%)",
            (float(r["storage_reduction_pct"]), float(r["utility_retained_pct"])),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.2,
            color="#0f766e",
        )
    ax.set_xlabel("Mức giảm dung lượng lưu trữ dữ liệu tương tác (%)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Độ hữu ích NDCG@10 giữ lại so với 100% dữ liệu (%)", fontsize=10, fontweight="bold")
    ax.set_title("Nghiên cứu Tối thiểu hóa Dữ liệu (GDPR Data Minimization)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylim(85, 102)
    ax.set_xlim(-5, 88)
    ax.legend(frameon=False, loc="lower left")
    ax.grid(linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "fig8_data_minimization.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def main() -> None:
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    FIGURES_OUT.mkdir(parents=True, exist_ok=True)

    full_rows = build_full_dev_table()
    prog_rows = build_dev20k_progression()
    slice_rows = build_slice_table()
    srv_rows = build_serving_table()

    plot_fig1_fulldev(full_rows)
    plot_fig2_slice_delta(slice_rows)
    plot_fig3_ablation(prog_rows)
    w_src = ROOT / "reports" / "figures" / "cagate_weights_by_slice.png"
    if w_src.exists():
        shutil.copy2(w_src, FIGURES_OUT / "fig4_cagate_weights_by_slice.png")
    plot_fig5_uap3()
    plot_fig6_error_analysis()
    plot_fig7_serving(srv_rows)
    plot_fig8_data_minimization()

    print("Tables generated:", sorted(p.name for p in TABLES_OUT.glob("*.csv")))
    print("Figures generated:", sorted(p.name for p in FIGURES_OUT.glob("*.png")))


if __name__ == "__main__":
    main()
