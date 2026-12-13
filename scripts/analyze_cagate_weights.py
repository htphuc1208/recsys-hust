"""Interpretability analysis for CA-Gate: branch weight distributions across evaluation slices.

Computes per-candidate gate weights ``w_k`` from ``CAGateHybrid.explain()`` on MIND Dev
impressions and aggregates mean weights across:

- ``overall``
- ``warm_user`` (> 5 history clicks, known user)
- ``cold_user`` (unknown user or <= 5 history clicks)
- ``empty_history`` (0 history clicks)
- ``catalog_warm_item`` (candidate seen in train)
- ``catalog_cold_item`` (candidate unseen in train)

Exports CSV, JSON and a clean stacked-bar figure for the final report and slides.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pyarrow.dataset as ds

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.base import BaseRecommender
from src.models.hybrid.ca_gate import _unix_seconds

SLICES = (
    "overall",
    "warm_user",
    "cold_user",
    "empty_history",
    "catalog_warm_item",
    "catalog_cold_item",
)

SLICE_LABELS = {
    "overall": "Tổng thể\n(Overall)",
    "warm_user": "Người dùng ấm\n(Warm User)",
    "cold_user": "Người dùng lạnh\n(Cold User)",
    "empty_history": "Không lịch sử\n(Empty Hist.)",
    "catalog_warm_item": "Bài cũ\n(Catalog Warm)",
    "catalog_cold_item": "Bài mới\n(Catalog Cold)",
}

BRANCH_LABELS = {
    "cog_news": "CoG-News (PLM+RGAT)",
    "content": "Content (TF-IDF+Entity)",
    "cf": "BPR-MF (CF)",
    "seq": "ID-SASRec (Seq)",
    "popularity": "Popularity Prior",
}

BRANCH_COLORS = {
    "cog_news": "#1d4ed8",
    "content": "#0d9488",
    "cf": "#d97706",
    "seq": "#7c3aed",
    "popularity": "#dc2626",
}


def analyze_weights(
    checkpoint: str | Path,
    impressions_path: str | Path,
    sample_size: int = 10_000,
    cold_user_threshold: int = 5,
) -> dict[str, Any]:
    model = BaseRecommender.load(checkpoint)
    if not hasattr(model, "explain") or not hasattr(model, "branches"):
        raise TypeError("Checkpoint must be a CAGateHybrid with explain() and branches.")
    branch_names = list(model.branches.keys())

    sums = {s: np.zeros(len(branch_names), dtype=np.float64) for s in SLICES}
    counts = dict.fromkeys(SLICES, 0)
    imp_counts = dict.fromkeys(SLICES, 0)

    dataset = ds.dataset(str(impressions_path), format="parquet")
    columns = [
        "user_idx",
        "history_item_idxs",
        "candidate_item_idxs",
        "labels",
        "candidate_seen_in_train_mask",
    ]
    if "timestamp" in dataset.schema.names:
        columns.append("timestamp")

    evaluated = 0
    for batch in dataset.to_batches(columns=columns, batch_size=2048):
        rows = batch.to_pydict()
        for i in range(len(rows["user_idx"])):
            labels = rows["labels"][i] or []
            if sum(labels) == 0:
                continue
            user_idx = int(rows["user_idx"][i])
            history = rows["history_item_idxs"][i] or []
            candidates = np.asarray(rows["candidate_item_idxs"][i], dtype=np.int64)
            seen = np.asarray(rows["candidate_seen_in_train_mask"][i], dtype=bool)
            stamp = rows["timestamp"][i] if "timestamp" in rows else None
            out = model.explain(
                user_idx,
                candidates,
                history,
                impression_time=_unix_seconds(stamp),
            )
            w = np.stack([out[f"w_{b}"] for b in branch_names], axis=1)  # [N, K]
            n = w.shape[0]

            sums["overall"] += w.sum(axis=0)
            counts["overall"] += n
            imp_counts["overall"] += 1

            is_cold_user = user_idx < 0 or len(history) <= cold_user_threshold
            u_slice = "cold_user" if is_cold_user else "warm_user"
            sums[u_slice] += w.sum(axis=0)
            counts[u_slice] += n
            imp_counts[u_slice] += 1

            if len(history) == 0:
                sums["empty_history"] += w.sum(axis=0)
                counts["empty_history"] += n
                imp_counts["empty_history"] += 1

            if seen.any():
                sums["catalog_warm_item"] += w[seen].sum(axis=0)
                counts["catalog_warm_item"] += int(seen.sum())
                imp_counts["catalog_warm_item"] += 1
            if (~seen).any():
                sums["catalog_cold_item"] += w[~seen].sum(axis=0)
                counts["catalog_cold_item"] += int((~seen).sum())
                imp_counts["catalog_cold_item"] += 1

            evaluated += 1
            if sample_size is not None and evaluated >= sample_size:
                break
        if sample_size is not None and evaluated >= sample_size:
            break

    summary: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "impressions_evaluated": evaluated,
        "branches": branch_names,
        "slices": {},
    }
    for s in SLICES:
        denom = max(1, counts[s])
        means = (sums[s] / denom).tolist()
        summary["slices"][s] = {
            "impressions": imp_counts[s],
            "candidates": counts[s],
            "mean_weights": {b: round(float(val), 4) for b, val in zip(branch_names, means, strict=True)},
        }
    return summary


def plot_weights(summary: dict[str, Any], figure_path: Path) -> None:
    plt.rcParams["font.family"] = ["Noto Sans", "DejaVu Sans", "sans-serif"]
    branches = summary["branches"]
    order = [b for b in ("cog_news", "content", "cf", "seq", "popularity") if b in branches]
    for b in branches:
        if b not in order:
            order.append(b)

    x = np.arange(len(SLICES))
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=220)
    bottom = np.zeros(len(SLICES), dtype=np.float64)

    for b in order:
        vals = np.array([summary["slices"][s]["mean_weights"][b] * 100.0 for s in SLICES])
        color = BRANCH_COLORS.get(b, "#64748b")
        label = BRANCH_LABELS.get(b, b)
        bars = ax.bar(x, vals, bottom=bottom, width=0.58, label=label, color=color, edgecolor="white", linewidth=0.8)
        for idx, (bar, v) in enumerate(zip(bars, vals, strict=True)):
            if v >= 6.5:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom[idx] + v / 2,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.5,
                    fontweight="bold",
                )
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([SLICE_LABELS[s] for s in SLICES], fontsize=9.5)
    ax.set_ylabel("Trọng số trung bình CA-Gate (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 104)
    ax.set_title(
        f"Cơ chế chuyển mạch thích ứng của CA-Gate theo từng lát cắt (MIND Dev, n = {summary['impressions_evaluated']:,})",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=len(order), frameon=False, fontsize=9)
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze CA-Gate weights across MIND Dev slices")
    parser.add_argument(
        "--checkpoint", default="artifacts/checkpoints/exp14t3_mind_cagate_cognews_ca_gate.pkl"
    )
    parser.add_argument("--impressions", default="data/processed/mind_large/dev/impressions")
    parser.add_argument("--sample-size", type=int, default=10_000)
    parser.add_argument("--csv-out", default="reports/tables/cagate_weights_by_slice.csv")
    parser.add_argument("--json-out", default="reports/tables/cagate_weights_by_slice.json")
    parser.add_argument("--fig-out", default="reports/figures/cagate_weights_by_slice.png")
    args = parser.parse_args()

    summary = analyze_weights(args.checkpoint, args.impressions, sample_size=args.sample_size)
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    branches = summary["branches"]
    csv_path = Path(args.csv_out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["slice", "impressions", "candidates", *branches])
        writer.writeheader()
        for s in SLICES:
            entry = summary["slices"][s]
            writer.writerow(
                {
                    "slice": s,
                    "impressions": entry["impressions"],
                    "candidates": entry["candidates"],
                    **entry["mean_weights"],
                }
            )

    plot_weights(summary, Path(args.fig_out))
    print(json.dumps(summary["slices"], indent=2))


if __name__ == "__main__":
    main()
