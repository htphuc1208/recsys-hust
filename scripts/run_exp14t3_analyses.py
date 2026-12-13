"""Single-load analysis runner for the primary CA-Gate + CoG-News model (exp14t3).

Loads the 1.4 GB checkpoint ONCE and computes three complementary analyses in one pass
over the same MIND Dev impressions (keeping RAM low and avoiding duplicate inference):

1. Failure / Error Analysis (causes, fail/ok lift, diverse real MIND case studies)
   -> reports/tables/error_analysis_exp14t3.{csv,json,md}
2. CA-Gate Interpretability (mean branch weights w_k across 6 slices + stacked bar plot)
   -> reports/tables/cagate_weights_by_slice.{csv,json}
   -> reports/figures/cagate_weights_by_slice.png
3. Responsible Re-ranking Pareto (Static P3 vs UA-P3 directly on CA-Gate + CoG-News)
   -> reports/reranking/uap3_cagate_dev.{json,md,png}
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from array import array
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds
import torch

from scripts.analyze_cagate_weights import SLICES as WEIGHT_SLICES
from scripts.analyze_cagate_weights import plot_weights
from src.analysis.error_analysis import CAUSES, load_news_lookup, tag_impression
from src.evaluation.bootstrap import BootstrapSettings
from src.evaluation.compare_models import paired_model_comparison
from src.evaluation.item_slices import HEAD, build_item_popularity_groups
from src.evaluation.ranking_metrics import mrr_at_k, ndcg_at_k
from src.models.base import BaseRecommender
from src.models.hybrid.ca_gate import _unix_seconds
from src.reranking.evaluate_uap3 import (
    METRICS as UAP3_METRICS,
)
from src.reranking.evaluate_uap3 import (
    _diversity,
    build_variants,
    pareto_front,
    plot_pareto,
)
from src.reranking.pipeline import load_item_catalog, load_train_click_counts
from src.reranking.user_adaptive import (
    UserAdaptiveReranker,
    category_distribution,
    kl_divergence,
)


def run_all_analyses(
    checkpoint: str | Path,
    impressions_path: str | Path,
    items_mapping: str | Path,
    news_paths: list[str],
    train_interactions: str | Path,
    sample_size: int = 20_000,
    num_resamples: int = 500,
    cold_user_threshold: int = 5,
    num_cases: int = 6,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    torch.set_num_threads(1)
    started = time.perf_counter()

    categories = load_item_catalog(items_mapping, news_paths)
    num_items = len(categories)
    click_counts = load_train_click_counts(train_interactions, num_items)
    head_codes = build_item_popularity_groups(click_counts, head_fraction=0.20).group_codes
    news = load_news_lookup(news_paths, num_items)
    vocabulary = {name: i for i, name in enumerate(sorted({c for c in categories if c}))}
    variants = build_variants(categories, click_counts)

    model = BaseRecommender.load(checkpoint)
    branch_names = list(model.branches.keys())

    # 1. Error analysis state
    err_counts = {"fail": dict.fromkeys(CAUSES, 0), "ok": dict.fromkeys(CAUSES, 0)}
    err_totals = {"fail": 0, "ok": 0}
    cases: list[dict[str, Any]] = []
    seen_case_buckets: set[str] = set()

    # 2. CA-Gate weights state
    w_sums = {s: np.zeros(len(branch_names), dtype=np.float64) for s in WEIGHT_SLICES}
    w_counts = dict.fromkeys(WEIGHT_SLICES, 0)
    w_imps = dict.fromkeys(WEIGHT_SLICES, 0)

    # 3. UA-P3 Pareto state
    uap3_users = array("q")
    uap3_rows: dict[str, array] = {name: array("f") for name in variants}
    kl_users = array("q")
    kl_rows: dict[str, array] = {name: array("f") for name in variants}

    dataset = ds.dataset(str(impressions_path), format="parquet")
    columns = [
        "impression_id",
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
            history = [int(h) for h in (rows["history_item_idxs"][i] or [])]
            candidates = [int(c) for c in rows["candidate_item_idxs"][i]]
            cand_arr = np.asarray(candidates, dtype=np.int64)
            seen_arr = np.asarray(rows["candidate_seen_in_train_mask"][i], dtype=bool)
            stamp = rows["timestamp"][i] if "timestamp" in rows else None

            out = model.explain(
                user_idx,
                cand_arr,
                history,
                impression_time=_unix_seconds(stamp),
            )
            scores = np.asarray(out["score"], dtype=np.float64).reshape(-1)
            w = np.stack([out[f"w_{b}"] for b in branch_names], axis=1)  # [N, K]
            n = w.shape[0]

            # --- Update CA-Gate weights ---
            w_sums["overall"] += w.sum(axis=0)
            w_counts["overall"] += n
            w_imps["overall"] += 1
            is_cold_user = user_idx < 0 or len(history) <= cold_user_threshold
            u_slice = "cold_user" if is_cold_user else "warm_user"
            w_sums[u_slice] += w.sum(axis=0)
            w_counts[u_slice] += n
            w_imps[u_slice] += 1
            if len(history) == 0:
                w_sums["empty_history"] += w.sum(axis=0)
                w_counts["empty_history"] += n
                w_imps["empty_history"] += 1
            if seen_arr.any():
                w_sums["catalog_warm_item"] += w[seen_arr].sum(axis=0)
                w_counts["catalog_warm_item"] += int(seen_arr.sum())
                w_imps["catalog_warm_item"] += 1
            if (~seen_arr).any():
                w_sums["catalog_cold_item"] += w[~seen_arr].sum(axis=0)
                w_counts["catalog_cold_item"] += int((~seen_arr).sum())
                w_imps["catalog_cold_item"] += 1

            # --- Update Error Analysis ---
            clicked = [c for c, lab in zip(candidates, labels, strict=True) if int(lab) == 1]
            truth = set(clicked)
            ranked = [candidates[j] for j in np.argsort(-scores, kind="stable")]
            ndcg = ndcg_at_k(ranked, truth, 10)
            outcome = "fail" if ndcg == 0.0 else "ok"
            seen_map = dict(zip(candidates, seen_arr.tolist(), strict=True))
            tags = tag_impression(history, clicked, len(candidates), seen_map, news, head_codes)
            err_totals[outcome] += 1
            for cause, active in tags.items():
                err_counts[outcome][cause] += int(active)
            if outcome == "fail" and len(cases) < num_cases:
                # Pick diverse failure archetypes for report case studies
                bucket = None
                for candidate_bucket in (
                    "empty_history",
                    "cold_click",
                    "topic_shift",
                    "no_entity_click",
                    "many_candidates",
                ):
                    if tags[candidate_bucket] and candidate_bucket not in seen_case_buckets:
                        bucket = candidate_bucket
                        break
                if bucket is None and history and tags["topic_shift"]:
                    bucket = f"topic_shift_{len(cases)}"
                if bucket is not None:
                    seen_case_buckets.add(bucket)
                    cases.append(
                        {
                            "archetype": bucket,
                            "impression_id": int(rows["impression_id"][i]),
                            "num_candidates": len(candidates),
                            "causes": [c for c, v in tags.items() if v],
                            "mean_gate_weights": {
                                b: round(float(w[:, k].mean()), 3)
                                for k, b in enumerate(branch_names)
                            },
                            "recent_history": [
                                f"[{news['category'][h]}] {news['title'][h]}"
                                for h in history[-5:]
                                if 0 <= h < num_items
                            ],
                            "clicked": [
                                f"[{news['category'][c]}] {news['title'][c]}" for c in clicked
                            ],
                            "model_top3": [
                                f"[{news['category'][c]}] {news['title'][c]}" for c in ranked[:3]
                            ],
                        }
                    )

            # --- Update UA-P3 Pareto ---
            profile = category_distribution(categories, history, vocabulary)
            has_profile = bool(profile.sum() > 0)
            cluster = user_idx if user_idx >= 0 else -(evaluated + 1)
            uap3_users.append(cluster)
            if has_profile:
                kl_users.append(cluster)
            for name, reranker in variants.items():
                if reranker is None:
                    var_ranked = ranked
                elif isinstance(reranker, UserAdaptiveReranker):
                    var_ranked = reranker.rerank(
                        candidates, scores, top_k=10, history_item_idxs=history
                    )
                else:
                    var_ranked = reranker.rerank(candidates, scores, top_k=10)
                top = var_ranked[:10]
                top_categories = [categories[item] for item in top]
                long_tail = float(np.mean(head_codes[np.asarray(top)] != HEAD))
                kl = 0.0
                if has_profile:
                    rec = category_distribution(categories, top, vocabulary)
                    kl = kl_divergence(profile, 0.99 * rec + 0.01 * profile)
                    kl_rows[name].append(kl)
                uap3_rows[name].extend(
                    [
                        ndcg_at_k(var_ranked, truth, 10),
                        mrr_at_k(var_ranked, truth, 10),
                        _diversity(top_categories),
                        long_tail,
                        kl,
                    ]
                )

            evaluated += 1
            if evaluated % 5000 == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"Processed {evaluated:,}/{sample_size:,} impressions "
                    f"({evaluated / elapsed:.1f} imp/s)",
                    flush=True,
                )
            if sample_size is not None and evaluated >= sample_size:
                break
        if sample_size is not None and evaluated >= sample_size:
            break

    elapsed = round(time.perf_counter() - started, 2)

    # Assemble 1. Error Analysis
    err_table = []
    for cause in CAUSES:
        fail_rate = err_counts["fail"][cause] / max(1, err_totals["fail"])
        ok_rate = err_counts["ok"][cause] / max(1, err_totals["ok"])
        err_table.append(
            {
                "cause": cause,
                "fail_count": err_counts["fail"][cause],
                "ok_count": err_counts["ok"][cause],
                "fail_rate": round(fail_rate, 4),
                "ok_rate": round(ok_rate, 4),
                "lift": round(fail_rate / ok_rate, 3) if ok_rate > 0 else None,
            }
        )
    err_table.sort(key=lambda row: -(row["lift"] or 0))
    error_report = {
        "checkpoint": str(checkpoint),
        "impressions_path": str(impressions_path),
        "evaluated_impressions": evaluated,
        "failed_impressions": err_totals["fail"],
        "failure_rate": round(err_totals["fail"] / max(1, evaluated), 4),
        "eval_time_seconds": elapsed,
        "causes": err_table,
        "case_studies": cases,
    }

    # Assemble 2. CA-Gate Weights
    weights_report: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "impressions_evaluated": evaluated,
        "branches": branch_names,
        "slices": {},
    }
    for s in WEIGHT_SLICES:
        denom = max(1, w_counts[s])
        means = (w_sums[s] / denom).tolist()
        weights_report["slices"][s] = {
            "impressions": w_imps[s],
            "candidates": w_counts[s],
            "mean_weights": {
                b: round(float(val), 4) for b, val in zip(branch_names, means, strict=True)
            },
        }

    # Assemble 3. UA-P3 Pareto
    settings = BootstrapSettings(num_resamples=num_resamples)
    user_array = np.frombuffer(uap3_users, dtype=np.int64)
    kl_user_array = np.frombuffer(kl_users, dtype=np.int64)
    matrices = {
        name: np.frombuffer(values, dtype=np.float32).reshape(-1, len(UAP3_METRICS))
        for name, values in uap3_rows.items()
    }
    kl_matrices = {
        name: np.frombuffer(values, dtype=np.float32).reshape(-1, 1)
        for name, values in kl_rows.items()
    }
    uap3_report: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "impressions_path": str(impressions_path),
        "evaluated_impressions": evaluated,
        "impressions_with_history": int(kl_user_array.size),
        "eval_time_seconds": elapsed,
        "variants": {},
    }
    base = matrices["baseline"]
    for name, matrix in matrices.items():
        means = {
            metric: round(float(matrix[:, j].mean()), 6) for j, metric in enumerate(UAP3_METRICS)
        }
        if kl_matrices[name].size:
            means["C_KL@10"] = round(float(kl_matrices[name].mean()), 6)
        entry: dict[str, Any] = {"means": means}
        if name != "baseline":
            entry["vs_baseline"] = paired_model_comparison(
                user_array, base[:, :4], matrix[:, :4], UAP3_METRICS[:4], settings
            )
            if kl_matrices[name].size:
                entry["vs_baseline"].update(
                    paired_model_comparison(
                        kl_user_array,
                        kl_matrices["baseline"],
                        kl_matrices[name],
                        ("C_KL@10",),
                        settings,
                    )
                )
        uap3_report["variants"][name] = entry
    uap3_report["pareto_front"] = pareto_front(uap3_report["variants"])

    return error_report, weights_report, uap3_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run combined analyses on exp14t3")
    parser.add_argument(
        "--checkpoint", default="artifacts/checkpoints/exp14t3_mind_cagate_cognews_ca_gate.pkl"
    )
    parser.add_argument("--impressions", default="data/processed/mind_large/dev/impressions")
    parser.add_argument("--items-mapping", default="data/processed/mind_large/mappings/items")
    parser.add_argument(
        "--train-interactions",
        default="data/processed/mind_large/temporal/subtrain/positive_interactions",
    )
    parser.add_argument(
        "--news-paths",
        nargs="*",
        default=[
            "data/processed/mind_large/train/news",
            "data/processed/mind_large/dev/news",
            "data/processed/mind_large/test/news",
        ],
    )
    parser.add_argument("--sample-size", type=int, default=20_000)
    parser.add_argument("--num-resamples", type=int, default=500)
    args = parser.parse_args()

    error_report, weights_report, uap3_report = run_all_analyses(
        checkpoint=args.checkpoint,
        impressions_path=args.impressions,
        items_mapping=args.items_mapping,
        news_paths=args.news_paths,
        train_interactions=args.train_interactions,
        sample_size=args.sample_size,
        num_resamples=args.num_resamples,
    )

    # Save 1. Error Analysis
    err_base = Path("reports/tables/error_analysis_exp14t3")
    err_base.parent.mkdir(parents=True, exist_ok=True)
    err_base.with_suffix(".json").write_text(
        json.dumps(error_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with err_base.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["cause", "fail_count", "ok_count", "fail_rate", "ok_rate", "lift"]
        )
        writer.writeheader()
        writer.writerows(error_report["causes"])
    md_lines = [
        f"# Error Analysis — `exp14t3_mind_cagate_cognews` ({error_report['evaluated_impressions']:,} Dev impressions)",
        "",
        f"- **Failed impressions (`NDCG@10 = 0`):** {error_report['failed_impressions']:,} "
        f"({error_report['failure_rate'] * 100:.2f}%)",
        "",
        "| Nguyên nhân (Cause) | Tỷ lệ trên ca lỗi | Tỷ lệ trên ca đúng | Lift (Fail/OK) |",
        "|---|---:|---:|---:|",
    ]
    for row in error_report["causes"]:
        lift_s = f"{row['lift']:.2f}×" if row["lift"] is not None else "—"
        md_lines.append(
            f"| `{row['cause']}` | {row['fail_rate'] * 100:.2f}% | {row['ok_rate'] * 100:.2f}% | {lift_s} |"
        )
    md_lines.extend(["", "## Case Studies thực tế từ MIND Dev", ""])
    for idx, case in enumerate(error_report["case_studies"], 1):
        md_lines.append(
            f"### Case {idx}: Impression `{case['impression_id']}` (`{case['archetype']}`, {case['num_candidates']} ứng viên)"
        )
        md_lines.append(f"- **Nhãn nguyên nhân:** {', '.join(f'`{c}`' for c in case['causes'])}")
        md_lines.append(
            "- **Trọng số CA-Gate:** "
            + ", ".join(f"`{k}`={v * 100:.1f}%" for k, v in case["mean_gate_weights"].items())
        )
        md_lines.append(
            "- **Lịch sử đọc gần nhất:** "
            + ("; ".join(case["recent_history"][-3:]) if case["recent_history"] else "*(Rỗng)*")
        )
        md_lines.append("- **Bài người dùng thực sự click:** " + "; ".join(case["clicked"]))
        md_lines.append("- **Top-3 mô hình gợi ý:** " + "; ".join(case["model_top3"]))
        md_lines.append("")
    err_base.with_suffix(".md").write_text("\n".join(md_lines), encoding="utf-8")

    # Save 2. CA-Gate Weights
    w_json = Path("reports/tables/cagate_weights_by_slice.json")
    w_json.write_text(json.dumps(weights_report, indent=2, ensure_ascii=False), encoding="utf-8")
    branches = weights_report["branches"]
    w_csv = Path("reports/tables/cagate_weights_by_slice.csv")
    with w_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["slice", "impressions", "candidates", *branches])
        writer.writeheader()
        for s in WEIGHT_SLICES:
            entry = weights_report["slices"][s]
            writer.writerow(
                {
                    "slice": s,
                    "impressions": entry["impressions"],
                    "candidates": entry["candidates"],
                    **entry["mean_weights"],
                }
            )
    plot_weights(weights_report, Path("reports/figures/cagate_weights_by_slice.png"))

    # Save 3. UA-P3 Pareto on CA-Gate
    uap3_out = Path("reports/reranking/uap3_cagate_dev.json")
    uap3_out.parent.mkdir(parents=True, exist_ok=True)
    uap3_out.write_text(json.dumps(uap3_report, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_pareto(uap3_report, uap3_out.with_suffix(".png"))
    u_lines = [
        "| Variant | NDCG@10 | Div@10 | LT@10 | C_KL@10 | ΔNDCG (CI) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, entry in uap3_report["variants"].items():
        m = entry["means"]
        delta = entry.get("vs_baseline", {}).get("NDCG@10")
        delta_text = (
            f"{delta['delta']:+.4f} [{delta['delta_ci'][0]:+.4f}, {delta['delta_ci'][1]:+.4f}]"
            if delta
            else "—"
        )
        u_lines.append(
            f"| {name} | {m['NDCG@10']:.4f} | {m['diversity@10']:.4f} | {m['long_tail@10']:.4f} "
            f"| {m['C_KL@10']:.4f} | {delta_text} |"
        )
    u_lines.extend(["", f"Pareto front: {', '.join(uap3_report['pareto_front'])}"])
    uap3_out.with_suffix(".md").write_text("\n".join(u_lines), encoding="utf-8")

    print("=== DONE ALL 3 ANALYSES ===", flush=True)
    print(f"Elapsed: {error_report['eval_time_seconds']}s", flush=True)
    print("\n".join(u_lines), flush=True)


if __name__ == "__main__":
    main()
