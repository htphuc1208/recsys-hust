"""Selection on internal validation; paired user inference after immutable lock."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from scripts.neural_content.full_training.common import (
    ART,
    COUNTS,
    DRIVE,
    MODELS,
    REPORT,
    copy_verified,
    immutable_json,
    locked,
    model_config,
)
from src.evaluation.bootstrap import BootstrapSettings, paired_bootstrap_comparison
from src.models.neural_content.utils import file_hash, read_json, write_json

METRICS = ["NDCG@10", "Recall@10", "MRR@10"]


def table(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def selection(name, seed, scope="internal"):
    return read_json(REPORT / "selections" / f"{name}_{scope}_seed_{seed}.json")["selected"]


def shortlist():
    scores = {name: selection(name, 0)["ndcg_at_10"] for name in MODELS}
    winner = max(scores, key=scores.get)
    result = {
        "seed_0_full_internal_scores": scores,
        "multi_seed_models": list(dict.fromkeys(["NCB-Full", winner])),
        "selection_rule": "extra seeds 1,2 for NCB-Full and seed-0 best neural model if different; final selection uses three-seed means",
        "additional_quality_configurations": 0,
        "maximum_additional_configurations": 3,
        "decision": "Complete the pre-specified models; no speculative extra tuning configurations.",
    }
    immutable_json(REPORT / "multi_seed_plan.json", result)
    return result


def lock_configuration():
    path = REPORT / "locked_configuration.json"
    if path.exists():
        return locked()
    plan = read_json(REPORT / "multi_seed_plan.json")
    scores, budgets, details = {}, {}, {}
    for name in plan["multi_seed_models"]:
        rows = [selection(name, seed) for seed in [0, 1, 2]]
        values = [row["ndcg_at_10"] for row in rows]
        scores[name] = float(np.mean(values))
        details[name] = {
            "seeds": [0, 1, 2],
            "values": values,
            "mean": scores[name],
            "std": float(np.std(values, ddof=1)),
            "selected_epochs": [row["epoch"] for row in rows],
        }
        # Fix an epoch budget before OfficialTrain fitting or Dev reading.
        budgets[name] = max(
            1,
            int(
                np.ceil(
                    np.median([row["epoch"] for row in rows])
                    * COUNTS["internal_train"]
                    / COUNTS["official_train"]
                )
            ),
        )
    winner = max(scores, key=scores.get)
    C07 = read_json(REPORT / "C07_training_internal.json")
    value = {
        "locked_unix": time.time(),
        "evaluation": {"configuration_locked": True, "official_dev_tuning": False},
        "selected_neural_model": winner,
        "internal_multi_seed_evidence": details,
        "epoch_budgets": budgets,
        "epoch_budget_rule": "ceil(median full-validation selected internal epochs * 1801231 / 2232748), minimum 1; cosine scheduler T_max remains 10",
        "configurations": {
            name: model_config(name, scope="official", epochs=budgets[name]) for name in budgets
        },
        "C07": {"num_boost_round": int(C07["best_iteration"]), "early_stopping_on_dev": False},
        "selection_metric": "mean per-seed full Internal Validation project NDCG@10",
        "selection_scope": "431517 impressions/all candidates; 3 training seeds per eligible model",
        "unseeded_models_eligible_for_final_selection": False,
        "official_refits": {
            winner: [0, 1, 2],
            **({"NCB-Full": [0]} if winner != "NCB-Full" else {}),
        },
        "no_dev_labels_read_for_selection": True,
        "source_identity_sha256": file_hash(REPORT / "source_identity.json"),
    }
    immutable_json(path, value)
    copy_verified(path, DRIVE / path.name)
    return value


def load_contributions(metric_path):
    path = Path(metric_path).with_suffix(".contributions.npz")
    with np.load(path) as data:
        return {name: data[name].copy() for name in data.files}


def paired_rows(baseline, model, label, *, slices=True):
    rows = []
    names = [key[: -len("__metrics")] for key in baseline if key.endswith("__metrics")]
    for name in names:
        if not slices and name != "overall":
            continue
        for suffix in ["__users", "__indices"]:
            if not np.array_equal(baseline[name + suffix], model[name + suffix]):
                raise ValueError("Paired cohort mismatch: " + label + "/" + name)
        base, new = baseline[name + "__metrics"], model[name + "__metrics"]
        assert base.shape == new.shape
        if not len(base):
            rows.append(
                {
                    "comparison": label,
                    "slice": name,
                    "metric": "N/A",
                    "observations": 0,
                    "status": "N/A: empty slice",
                }
            )
            continue
        result = paired_bootstrap_comparison(
            baseline[name + "__users"],
            base,
            new,
            METRICS,
            BootstrapSettings(num_resamples=1000, unit="user", seed=42),
        )
        for metric, value in result.items():
            rows.append(
                {
                    "comparison": label,
                    "slice": name,
                    "metric": metric,
                    "observations": len(base),
                    "users": len(np.unique(baseline[name + "__users"])),
                    "baseline_mean": value["baseline_mean"],
                    "new_mean": value["reranked_mean"],
                    "delta": value["delta"],
                    "ci_low": value["delta_ci"][0],
                    "ci_high": value["delta_ci"][1],
                    "bootstrap_unit": "user",
                    "resamples": 1000,
                }
            )
    return rows


def average_contributions(paths):
    """Mean of matched metric contributions, never an ensemble of raw scores."""
    values = [load_contributions(path) for path in paths]
    result = {}
    for key in values[0]:
        if key.endswith("__metrics"):
            result[key] = np.mean([value[key] for value in values], axis=0)
        else:
            assert all(np.array_equal(value[key], values[0][key]) for value in values)
            result[key] = values[0][key]
    return result


def classify(mean_delta, ci_low, seed_deltas, protocol_valid=True):
    if not protocol_valid:
        return "INCOMPLETE"
    if mean_delta <= 0:
        return "NO IMPROVEMENT"
    if ci_low > 0 and len(seed_deltas) == 3 and all(delta > 0 for delta in seed_deltas):
        return "SUCCESS"
    return "PROMISING"


def official_analysis():
    lock = locked()
    selected = lock["selected_neural_model"]
    baseline = REPORT / "metrics/Original-exp05_official_dev.json"
    replica = REPORT / "metrics/C00_official_dev.json"
    tree = REPORT / "metrics/C07_official_dev.json"
    official = {"Original-exp05": [baseline], "C00": [replica], "C07": [tree]}
    for name, seeds in lock["official_refits"].items():
        official[name] = [Path(selection(name, seed, "official")["path"]) for seed in seeds]
    baseline_metrics = read_json(baseline)
    baseline_values = load_contributions(baseline)
    paired, slice_rows, metric_rows, summaries, quality, efficiency = [], [], [], [], [], []
    alignment = read_json(baseline.with_suffix(".predictions.json"))["alignment_sha256"]
    # Internal results are separate tables and never substituted for Official Dev.
    for name, paths in official.items():
        scores = []
        for seed, path in enumerate(paths):
            result = read_json(path)
            assert result["counts"]["all_labeled"] == COUNTS["dev"]
            prediction = read_json(path.with_suffix(".predictions.json"))
            assert (
                prediction["impressions"] == COUNTS["dev"]
                and prediction["alignment_sha256"] == alignment
            )
            scores.append(result["project_metrics"]["NDCG@10"])
            metric_rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "impressions": COUNTS["dev"],
                    **result["project_metrics"],
                    "official_MRR": result["official_mind"]["MRR"],
                    "official_AUC": result["official_mind"]["AUC"],
                    "official_NDCG@10": result["official_mind"]["NDCG@10"],
                    "metrics_path": str(path),
                }
            )
            for group, row in result["project_existing_evaluator"]["slices"].items():
                slice_rows.append(
                    {
                        "model": name,
                        "seed": seed,
                        "slice": group,
                        "count": row["count"],
                        **row["metrics"],
                    }
                )
            quality.append(
                {
                    "model": name,
                    "seed": seed,
                    **result["project_existing_evaluator"].get("beyond_accuracy", {}),
                    "semantic_ILD": "N/A: no common all-model semantic ILD collected; category ILD is explicit",
                    "cohort": "project-evaluable OfficialDev impressions",
                }
            )
            efficiency.append(
                {
                    "model": name,
                    "seed": seed,
                    **result["computational"],
                    "metric_scope": "full OfficialDev evaluation including export and Python metrics",
                    "hardware": "T4 GPU neural; CPU C00/C07",
                    "training_seconds": sum(
                        row["training_seconds"]
                        for row in read_json(
                            ART
                            / "checkpoints"
                            / f"{name}_official_seed_{seed}"
                            / "training_summary.json"
                        )["history"]
                    )
                    if name in MODELS
                    else read_json(REPORT / "C07_training_official.json")["training_seconds"]
                    if name == "C07"
                    else None,
                }
            )
        summaries.append(
            {
                "model": name,
                "seeds": len(scores),
                "ndcg_at_10_mean": float(np.mean(scores)),
                "ndcg_at_10_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
                "training_seed_std_is_bootstrap_ci": False,
            }
        )
        values = average_contributions(paths)
        if name != "Original-exp05":
            paired.extend(paired_rows(baseline_values, values, name + " - Original-exp05"))
            if len(paths) == 3:
                for seed, path in enumerate(paths):
                    paired.extend(
                        paired_rows(
                            baseline_values,
                            load_contributions(path),
                            f"{name}/seed_{seed} - Original-exp05",
                        )
                    )
    final_paths = official[selected]
    final_contrib = average_contributions(final_paths)
    paired.extend(paired_rows(load_contributions(tree), final_contrib, selected + " - C07"))
    paired.extend(paired_rows(load_contributions(replica), final_contrib, selected + " - C00"))
    if selected != "NCB-Full":
        paired.extend(
            paired_rows(
                average_contributions(official["NCB-Full"]), final_contrib, selected + " - NCB-Full"
            )
        )
    primary = next(
        row
        for row in paired
        if row["comparison"] == selected + " - Original-exp05"
        and row["slice"] == "overall"
        and row["metric"] == "NDCG@10"
    )
    reference = baseline_metrics["project_metrics"]["NDCG@10"]
    seed_deltas = [
        read_json(path)["project_metrics"]["NDCG@10"] - reference for path in final_paths
    ]
    replica_difference = float(
        np.max(
            np.abs(
                load_contributions(replica)["overall__metrics"]
                - baseline_values["overall__metrics"]
            )
        )
    )
    historical_gap = reference - 0.39147
    baseline_reproduction = {
        "historical_reference": 0.39147,
        "reproduced_original_official_dev_ndcg_at_10": reference,
        "C00_official_dev_ndcg_at_10": read_json(replica)["project_metrics"]["NDCG@10"],
        "max_metric_contribution_difference": replica_difference,
        "difference_from_historical": historical_gap,
        "matches_historical_at_5_decimals": round(reference, 5) == 0.39147,
        "same_alignment_sha256": alignment,
        "feature_generation_parity": read_json(REPORT / "original_feature_parity.json"),
        "historical_gap_explanation": "Current source exp05 is reproduced on every OfficialDev impression. Historical rounded score may use a different recorded split, feature artifact, top-k deduplication or metric population; no Dev tuning is performed to force agreement. Current paired comparison uses this measured source reproduction."
        if abs(historical_gap) > 0.000005
        else "Reproduced to the precision of the historical reference.",
        "official_MRR_definition": "mean reciprocal rank of every positive, untruncated",
        "project_MRR_at_10_definition": "reciprocal rank of first positive within top 10",
        "source": [
            "configs/experiment/exp05_mind_content.yaml",
            "src/features/news_content.py",
            "src/models/content_based/recommender.py",
        ],
    }
    write_json(REPORT / "baseline_reproduction.json", baseline_reproduction)
    assert replica_difference < 1e-6, "C00 failed actual source reproduction parity"
    classification = classify(primary["delta"], primary["ci_low"], seed_deltas)
    result = {
        "classification": classification,
        "selected_model": selected,
        "original_official_dev_ndcg_at_10": reference,
        "NCB_Full_official_dev_ndcg_at_10": [
            read_json(path)["project_metrics"]["NDCG@10"] for path in official["NCB-Full"]
        ],
        "final_official_dev_mean": reference + float(np.mean(seed_deltas)),
        "absolute_improvement": float(np.mean(seed_deltas)),
        "relative_improvement_percent": 100 * float(np.mean(seed_deltas)) / reference
        if reference
        else None,
        "paired_primary": primary,
        "training_seed_deltas": seed_deltas,
        "std_definition": "sample standard deviation across independently trained seeds; paired bootstrap CI uses matched user clusters",
        "raw_score_ensemble": False,
        "evaluated_impressions_per_run": COUNTS["dev"],
        "locked_unix": lock["locked_unix"],
    }
    write_json(REPORT / "execution_summary.json", result)
    table(REPORT / "official_dev_metrics.csv", metric_rows)
    table(REPORT / "official_dev_multi_seed_summary.csv", summaries)
    table(REPORT / "paired_comparisons.csv", [row for row in paired if row["slice"] == "overall"])
    table(
        REPORT / "slice_paired_comparisons.csv",
        [row for row in paired if row["slice"] != "overall"],
    )
    table(REPORT / "slice_metrics.csv", slice_rows)
    table(REPORT / "recommendation_quality_metrics.csv", quality)
    table(REPORT / "efficiency_comparison.csv", efficiency)
    return result


def internal_tables():
    metrics, histories = [], []
    for path in sorted((REPORT / "selections").glob("*_internal_seed_*.json")):
        record = read_json(path)
        selected = record["selected"]
        result = read_json(selected["path"])
        metrics.append(
            {
                "model": record["model"],
                "seed": record["seed"],
                "selected_epoch": selected["epoch"],
                "impressions": COUNTS["validation"],
                **result["project_metrics"],
                "selection": "full internal validation",
            }
        )
    for name in ["C00", "C07"]:
        path = REPORT / f"metrics/{name}_internal_validation.json"
        if path.exists():
            metrics.append(
                {
                    "model": name,
                    "seed": 0,
                    "impressions": COUNTS["validation"],
                    **read_json(path)["project_metrics"],
                }
            )
    for path in sorted((REPORT / "histories").glob("*.json")):
        value = read_json(path)
        for row in value["history"]:
            histories.append(
                {"model": value["model"], "seed": value["seed"], "fit_scope": value["scope"], **row}
            )
    table(REPORT / "full_internal_validation_metrics.csv", metrics)
    table(REPORT / "full_internal_training_history.csv", histories)
    return metrics, histories


def audit_tables():
    counts = read_json(REPORT / "trainable_parameter_counts.json")
    table(REPORT / "parameter_counts.csv", counts)
    table(REPORT / "gradient_audit.csv", read_json(REPORT / "gradient_audit.json")["parameters"])
    table(REPORT / "gpu_benchmark.csv", read_json(REPORT / "gpu_batch_benchmark.json")["cases"])
    comparison = []
    for name in ["C00", "C07", *MODELS]:
        cfg = model_config(name if name in MODELS else "H01")
        comparison.append(
            {
                "model": name,
                "groups": ";".join(cfg["model"]["groups"])
                if name in MODELS
                else "title/category/subcategory"
                if name == "C00"
                else "all lexical content groups",
                "transformer_layers": cfg["model"]["transformer_layers"] if name in MODELS else 0,
                "actual_interests": 4 if name == "NCB-Full" else 1 if name in MODELS else 0,
                "candidate_history_attention": name == "NCB-Full",
                "lexical_features": name in ["H01", "NCB-Full", "C07"],
                "ranking": cfg["model"]["ranking"]
                if name in MODELS
                else "fixed cosine weights"
                if name == "C00"
                else "LambdaMART",
                "loss": str(cfg["loss"]) if name in MODELS else "not neural",
                "content_only": True,
            }
        )
    table(REPORT / "architecture_comparison.csv", comparison)


def figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    output = REPORT / "figures"
    output.mkdir(exist_ok=True)
    dev = pd.read_csv(REPORT / "official_dev_metrics.csv")
    seed = pd.read_csv(REPORT / "official_dev_multi_seed_summary.csv")
    pairs = pd.read_csv(REPORT / "paired_comparisons.csv")
    history = pd.read_csv(REPORT / "full_internal_training_history.csv")
    slices = pd.read_csv(REPORT / "slice_metrics.csv")
    efficiency = pd.read_csv(REPORT / "efficiency_comparison.csv")
    arch = pd.read_csv(REPORT / "parameter_counts.csv")
    baseline = read_json(REPORT / "execution_summary.json")["original_official_dev_ndcg_at_10"]

    def save(name, title, ylabel):
        plt.title(title)
        plt.ylabel(ylabel)
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(output / (name + ".png"), dpi=160)
        plt.close()

    dev.groupby("model")[["NDCG@10", "Recall@10", "MRR@10"]].mean().plot.bar(figsize=(10, 5))
    save("official_dev_overall", "Official Dev: complete candidate sets", "Metric")
    seed.plot.bar(x="model", y="ndcg_at_10_mean", legend=False, figsize=(9, 5))
    save("ndcg_at_10", "Official Dev NDCG@10", "NDCG@10")
    plt.figure(figsize=(9, 5))
    plt.bar(seed.model, 100 * (seed.ndcg_at_10_mean - baseline) / baseline)
    save("relative_improvement", "Relative change from reproduced exp05", "Percent")
    plt.figure(figsize=(9, 5))
    plt.bar(seed.model, seed.ndcg_at_10_mean, yerr=seed.ndcg_at_10_std.fillna(0), capsize=5)
    save(
        "multi_seed_mean_std", "Training-seed mean and sample std (single seeds: no std)", "NDCG@10"
    )
    p = pairs[(pairs.metric == "NDCG@10") & ~pairs.comparison.str.contains("/seed_")]
    plt.figure(figsize=(11, 5))
    plt.errorbar(
        p.comparison,
        p.delta,
        yerr=np.vstack([np.maximum(0, p.delta - p.ci_low), np.maximum(0, p.ci_high - p.delta)]),
        fmt="o",
        capsize=4,
    )
    plt.axhline(0, color="black", linewidth=0.7)
    save("paired_bootstrap_ci", "Paired user bootstrap, 1000 resamples, 95% CI", "Delta NDCG@10")
    for column, name, title in [
        ("train_loss", "training_loss", "Training loss"),
        ("validation_ndcg_at_10", "validation_ndcg", "Fixed monitoring validation NDCG@10"),
    ]:
        plt.figure(figsize=(10, 6))
        for (model, seed_id, scope), group in history.groupby(["model", "seed", "fit_scope"]):
            if scope == "internal":
                plt.plot(group.epoch, group[column], label=f"{model}/s{seed_id}")
        plt.legend(fontsize=7)
        plt.xlabel("Completed full epochs")
        save(name, title, column)
    for selected_slices, name, title in [
        (
            ["cold_user", "catalog_cold_item", "zero_click_item"],
            "cold_start",
            "Cold-start slices (OfficialTrain definitions)",
        ),
        (["head_item", "long_tail_item"], "head_long_tail", "Head and long-tail relevant items"),
    ]:
        frame = slices[slices["slice"].isin(selected_slices)].pivot_table(
            index="model", columns="slice", values="NDCG@10", aggfunc="mean"
        )
        frame.plot.bar(figsize=(10, 5))
        save(name, title, "NDCG@10")
    efficiency.groupby("model")[["inference_seconds", "training_seconds"]].mean().plot.bar(
        figsize=(10, 5), logy=True
    )
    save("efficiency", "Training and complete evaluation elapsed time", "Seconds (log scale)")
    arch.plot.bar(
        x="model",
        y=["trainable_parameters", "frozen_ranker_parameters"],
        stacked=True,
        figsize=(9, 5),
    )
    save("architecture", "Ranker parameter counts (PLM cache excluded)", "Parameters")


def final_documents():
    summary = read_json(REPORT / "execution_summary.json")
    lock = locked()
    internal, _ = internal_tables()
    selected = summary["selected_model"]
    ci = summary["paired_primary"]
    tree_comparison = next(
        row
        for row in csv.DictReader((REPORT / "paired_comparisons.csv").open(encoding="utf-8"))
        if row["comparison"] == selected + " - C07" and row["metric"] == "NDCG@10"
    )
    diagnostics = (
        read_json(REPORT / "full_model_diagnostics.json")
        if (REPORT / "full_model_diagnostics.json").exists()
        else {"status": "not collected"}
    )
    text = f"""# NCB-V2 — Kết quả full training

Phân loại: **{summary["classification"]}**. Mô hình được chọn trước khi mở Official Dev: **{selected}**.

Content-Based gốc (source exp05, reproduce trên toàn bộ 376.471 impressions) đạt NDCG@10 **{summary["original_official_dev_ndcg_at_10"]:.8f}**.
NCB-Full Official Dev: {summary["NCB_Full_official_dev_ndcg_at_10"]}.
Final NCB-V2 trung bình ba training seeds đạt **{summary["final_official_dev_mean"]:.8f}**; delta **{summary["absolute_improvement"]:+.8f}**, tương đối **{summary["relative_improvement_percent"]:+.3f}%**.
Paired bootstrap theo user, 1.000 resamples, CI 95% cho delta NDCG@10: [{ci["ci_low"]}, {ci["ci_high"]}].
Delta của từng training seed: {summary["training_seed_deltas"]}. So với C07, delta={tree_comparison["delta"]}, CI=[{tree_comparison["ci_low"]}, {tree_comparison["ci_high"]}].

## Protocol và giới hạn

Internal Train 1.801.231; Internal Validation 431.517. Mỗi epoch hoàn thành đi qua toàn bộ Internal Train; không giới hạn optimizer steps. Monitoring cố định 10.000 impressions dùng để early stopping; checkpoint tốt nhất trên monitoring và epoch cuối (loại trùng) được đánh giá lại trên toàn bộ Internal Validation trước khi chọn cấu hình. Quy tắc này được đăng ký trước training. C00/C07 và bốn neural variants đã chạy theo thứ tự đăng ký. Seed 1,2 được bổ sung cho NCB-Full và mô hình seed 0 tốt nhất nếu khác. Final được chọn theo trung bình của ba seeds có đủ coverage, không chọn best seed.

OfficialTrain refit mới từ đầu dùng đủ 2.232.748 impressions, epoch budget khóa trước Dev: {lock["epoch_budgets"]}. TF-IDF/metadata/normalization/click counts được fit lại theo scope OfficialTrain; frozen Qwen cache giữ nguyên và kiểm checksum. Official Dev không dùng early stopping, lựa chọn epoch hoặc tuning. Catalog-cold dựa trên train catalog; zero-click/head/tail chỉ dựa vào positive candidate labels OfficialTrain và chỉ phục vụ phân tích.

Tất cả mô hình dùng cùng impression IDs/users/candidates/labels, stable tie-breaking theo thứ tự candidate gốc, không sampled negatives khi evaluation. Official MRR là trung bình reciprocal rank của mọi positive, không cắt tại 10; project MRR@10 là first-positive trong top 10. Không trộn hai định nghĩa.

Training-seed std tách biệt bootstrap CI. So sánh trung bình nhiều seeds lấy trung bình metric contribution của cùng impression, không gộp thành 3 lần số samples độc lập và không ensemble raw scores. Slice không có observation ghi N/A. Chất lượng đề xuất có coverage, Gini, novelty theo train clicks, category ILD; semantic ILD không được thu thập chung nên ghi N/A. Chi phí inference trong bảng bao gồm export và tính metrics, không phải latency serving thuần.

Giá trị TF-IDF + Qwen được xem qua H01/S06 trên Internal Validation; lợi ích kiến trúc phức tạp được xem qua NCB-Full và mô hình đơn giản trên cùng scope. Đây là so sánh các cấu hình, không tách được quan hệ nhân quả của từng thành phần khi loss/ranker cũng khác. Không suy diễn Official Dev cho model chỉ có Internal Validation.

Chi tiết: full_internal_validation_metrics.csv, official_dev_metrics.csv, official_dev_multi_seed_summary.csv, paired_comparisons.csv, slice_metrics.csv, slice_paired_comparisons.csv, recommendation_quality_metrics.csv, efficiency_comparison.csv và baseline_reproduction.json. Chênh lệch so với historical 0,39147 được trình bày trong baseline_reproduction.json; không chỉnh cấu hình để ép khớp Dev.

Chẩn đoán Full: {diagnostics.get("conclusion", diagnostics.get("status"))}. Bằng chứng numeric chi tiết nằm trong full_model_diagnostics.json. Không chạy thêm speculative tuning configurations.

Recovery neural dùng optimizer-boundary state, sampler RNG, scheduler và AMP scaler. LightGBM dùng native tree continuation; nếu gián đoạn, early-stop patience bắt đầu lại và được ghi rõ. Runtime bị thu hồi cần khôi phục Drive trong runtime mới, không có CPU fallback cho neural.
"""
    (REPORT / "final_report.md").write_text(text, encoding="utf-8")
    recommendation = (
        "Có thể cân nhắc thay Content-Based gốc sau khi đối chiếu chi phí inference và yêu cầu triển khai; cải thiện đã vượt kiểm định và nhất quán trên ba seeds."
        if summary["classification"] == "SUCCESS"
        else "Chưa khuyến nghị thay Content-Based gốc dựa trên bằng chứng hiện có. Giữ baseline, xem xét CI, seed stability và chi phí trong các bảng kết quả."
    )
    (REPORT / "final_recommendation.md").write_text(
        f"# Khuyến nghị\n\n{recommendation}\n\nKết luận: {summary['classification']}. Final được chọn trên Internal Validation: {selected}. Không tuning tiếp trên Official Dev.\n",
        encoding="utf-8",
    )
    return summary
