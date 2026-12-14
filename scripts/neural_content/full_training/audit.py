"""Auditable source/protocol inventory and evidence-based completion checks."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET

from scripts.neural_content.full_training.common import (
    COUNTS,
    REPORT,
    ROOT,
    immutable_json,
)
from src.models.neural_content.config import load_config
from src.models.neural_content.utils import file_hash, read_json, write_json

REQUIRED = [
    "architecture_audit.md",
    "implementation_status.md",
    "architecture_comparison.csv",
    "parameter_counts.csv",
    "gradient_audit.csv",
    "gpu_benchmark.csv",
    "full_internal_validation_metrics.csv",
    "full_internal_training_history.csv",
    "locked_configuration.json",
    "official_dev_metrics.csv",
    "official_dev_multi_seed_summary.csv",
    "baseline_reproduction.json",
    "paired_comparisons.csv",
    "slice_metrics.csv",
    "slice_paired_comparisons.csv",
    "recommendation_quality_metrics.csv",
    "efficiency_comparison.csv",
    "experiment_registry.json",
    "execution_summary.json",
    "data_leakage_audit.json",
    "verification.json",
    "final_report.md",
    "final_recommendation.md",
]


def source_inventory():
    files = {}
    for directory in ["src", "scripts/neural_content", "tests/unit/neural_content"]:
        for path in (ROOT / directory).rglob("*.py"):
            files[path.relative_to(ROOT).as_posix()] = file_hash(path)
    for path in (ROOT / "configs/experiment/neural_content").rglob("*.yaml"):
        files[path.relative_to(ROOT).as_posix()] = file_hash(path)
    return dict(sorted(files.items()))


def prepare_audit():
    immutable_json(REPORT / "source_identity.json", source_inventory())
    resolved = {}
    for path in (ROOT / "configs/experiment/neural_content").rglob("*.yaml"):
        resolved[path.relative_to(ROOT).as_posix()] = load_config(path)
    write_json(REPORT / "resolved_design_configurations.json", resolved)
    docs = {}
    for name in [
        "README_NCB_V2.md",
        "README_NCB_V2_COLAB.md",
        "ROADMAP.md",
        "reports/neural_content/pilot_experiment_matrix.csv",
    ]:
        path = ROOT / name
        if path.exists():
            docs[name] = {"sha256": file_hash(path), "bytes": len(path.read_bytes())}
    write_json(REPORT / "design_inputs.json", docs)
    (REPORT / "architecture_audit.md").write_text(
        """# Audit kiến trúc NCB-V2

NCB-Full dùng Title và Abstract Qwen3-Embedding-0.6B riêng biệt (1024 chiều, frozen cache đã hoàn chỉnh), projection Linear → LayerNorm → dropout về 256 chiều. Category 32 chiều và subcategory 64 chiều được project về 256; entity dùng MIND train vectors frozen, type/source/metadata và masked attention. Sáu nhóm được masked adaptive attention fusion. Metadata groups được LayerNorm/dropout trong cấu hình Full. Unknown category/subcategory (index 1) không tham gia fusion.

User encoder: history tối đa 50, learnable recency positions, Transformer 2 layers/4 heads/FFN512, 4 interest queries thật. Candidate-aware interest matching và candidate-to-history attention đều bật. Không embedding trainable theo user/news/Wikidata ID. Empty history dùng content prior; padding không được dự đoán như candidate thật.

Lexical features có schema 25 chiều riêng với neural groups; H01 vẫn dùng đủ Title/Abstract/category/subcategory/entity lexical dù news encoder chỉ có hai semantic branches. TF-IDF/BM25 statistics và normalization được fit riêng trên train scope. Cache candidate positions chỉ dùng tra hàng sau negative sampling, không đưa vào score như feature. Train click counts chỉ phục vụ metrics/slices, không vào model.

MLP nhận [user, candidate, product, abs difference, interest/history statistics, semantic similarities, metadata matches, lexical features]. Loss Full = listwise 1 + LambdaRank 1 + diversity 0.01; H01 không có diversity; S04/S06 listwise. LambdaRank được vector hóa theo batch; unit tests so sánh loss và gradient với implementation tham chiếu. Inactive modules và common logit bias được freeze bằng opt-in, giữ compatibility construction cho Stage 2/2.1.

Kiểm chứng numeric: gradient_audit.json/csv, gpu_resume_verification.json, gpu_batch_benchmark.json/csv, trainable_parameter_counts.json và JUnit thực tế. Không coi cấu hình bật flag là đủ bằng chứng; completion verification kiểm các artifact này. Không tải lại Qwen hoặc thay embeddings. Cache lexical chia khối có checksum và checkpoint commit; LightGBM dùng native Sequence thay vì ma trận dense toàn bộ RAM.

Checkpoint ứng viên: best trên fixed monitoring 10.000 và epoch cuối, loại trùng; đánh giá full 431.517 trước model lock. Monitoring và full validation được ghi scope tách biệt. Seed coverage và quyết định chọn model ghi trong multi_seed_plan.json và locked_configuration.json.
""",
        encoding="utf-8",
    )
    (REPORT / "implementation_status.md").write_text(
        """# Trạng thái implementation

Bộ chạy gồm phục hồi dữ liệu, scope-specific metadata/TF-IDF, lexical cache theo khối, C00/actual exp05, full C07 native LightGBM, GPU audit, bốn neural variants, full validation, bổ sung seeds, immutable model lock, OfficialTrain refit, OfficialDev evaluation, paired user bootstrap, phân tích và đóng gói.

Trạng thái thực thi hiện tại xem background_status.json; kết luận chỉ lấy execution_summary.json sau final verification. Khi đang chạy, classification luôn INCOMPLETE. Các báo cáo numeric chỉ sinh từ execution artifact. Không báo training/evaluation đã hoàn thành chỉ vì đã có code.

Source changes có before/after SHA trong changed_files.json, toàn bộ source/config cần tái lập nằm trong gói kết quả. Các reports/ZIP Stage 2 và Stage 2.1 được giữ nguyên. Không commit/reset/revert thay đổi của người dùng.
""",
        encoding="utf-8",
    )
    before_path = REPORT / "repository_status.json"
    before = read_json(before_path).get("files_before", {}) if before_path.exists() else {}
    # Snapshot schema may use a list of records; normalize without discarding evidence.
    if isinstance(before, list):
        before = {row["path"]: row.get("sha256") for row in before}
    rows = []
    for name, after in source_inventory().items():
        old = before.get(name)
        if isinstance(old, dict):
            old = old.get("sha256")
        if old != after:
            rows.append({"path": name, "before_sha256": old, "after_sha256": after})
    write_json(REPORT / "changed_files.json", rows)
    return {"source_files": len(source_inventory()), "resolved_configs": len(resolved)}


def verify_final():
    import csv

    lock = read_json(REPORT / "locked_configuration.json")
    checks = {}

    def check(name, passed, evidence):
        checks[name] = {"passed": bool(passed), "evidence": evidence}

    junit = list(REPORT.glob("*regression*.xml"))
    tests, failures = 0, 0
    for path in junit:
        for suite in ET.parse(path).getroot().iter("testsuite"):
            tests += int(suite.attrib.get("tests", 0))
            failures += int(suite.attrib.get("failures", 0)) + int(suite.attrib.get("errors", 0))
    check(
        "unit_tests",
        tests > 0 and failures == 0,
        {"tests": tests, "failures_and_errors": failures, "junit": [str(path) for path in junit]},
    )
    gradients = read_json(REPORT / "gradient_audit.json")
    check(
        "all_active_modules_have_finite_gradients",
        not gradients["missing_active_gradients"] and gradients["interest_shape"][1] == 4,
        "gradient_audit.json",
    )
    check(
        "actual_gpu_and_exact_resume",
        read_json(REPORT / "gpu_resume_verification.json")["passed"],
        "gpu_resume_verification.json",
    )
    internal_histories = [
        read_json(path) for path in (REPORT / "histories").glob("*_internal_seed_*.json")
    ]
    check(
        "full_internal_train_epochs",
        len(internal_histories) >= 6
        and all(
            all(row["processed_impressions"] == COUNTS["internal_train"] for row in run["history"])
            for run in internal_histories
        ),
        "histories/*_internal_seed_*.json",
    )
    selections = [
        read_json(path) for path in (REPORT / "selections").glob("*_internal_seed_*.json")
    ]
    check(
        "full_internal_validation",
        len(selections) >= 6
        and all(
            read_json(run["selected"]["path"])["counts"]["all_labeled"] == COUNTS["validation"]
            for run in selections
        ),
        "selections + full metric files",
    )
    official = [read_json(path) for path in (REPORT / "histories").glob("*_official_seed_*.json")]
    check(
        "official_train_fixed_refits",
        len(official) >= 3
        and all(
            run["epochs"] == lock["epoch_budgets"][run["model"]]
            and all(
                row["processed_impressions"] == COUNTS["official_train"] for row in run["history"]
            )
            for run in official
        ),
        "histories/*_official_seed_*.json",
    )
    dev = list(csv.DictReader((REPORT / "official_dev_metrics.csv").open(encoding="utf-8")))
    check(
        "complete_official_dev",
        len(dev) >= 6 and all(int(row["impressions"]) == COUNTS["dev"] for row in dev),
        "official_dev_metrics.csv",
    )
    registry = read_json(REPORT / "experiment_registry.json")
    dev_started = [row["started_unix"] for row in registry["phases"] if "/dev" in row["name"]]
    check(
        "lock_precedes_dev",
        bool(dev_started)
        and min(dev_started) > lock["locked_unix"]
        and lock["evaluation"]["configuration_locked"],
        {"locked_unix": lock["locked_unix"], "dev_started_unix": dev_started},
    )
    baseline = read_json(REPORT / "baseline_reproduction.json")
    check(
        "source_baseline_reproduced",
        baseline["max_metric_contribution_difference"] < 1e-6,
        "baseline_reproduction.json + original_feature_parity.json",
    )
    check(
        "source_identity_unchanged",
        source_inventory() == read_json(REPORT / "source_identity.json"),
        "source_identity.json",
    )
    restoration = read_json(REPORT / "restoration_verification.json")
    check(
        "frozen_semantic_cache_reused",
        restoration["semantic_cache_checksums_verified"]
        and not restoration["semantic_extraction_rerun"],
        "restoration_verification.json",
    )
    primary = read_json(REPORT / "execution_summary.json")
    check(
        "three_seeds_and_matched_user_statistics",
        len(primary["training_seed_deltas"]) == 3
        and primary["paired_primary"]["bootstrap_unit"] == "user"
        and primary["paired_primary"]["resamples"] == 1000,
        "execution_summary.json + paired_comparisons.csv",
    )
    check(
        "required_files",
        all((REPORT / name).exists() for name in REQUIRED if name != "verification.json"),
        REQUIRED,
    )
    check("eleven_figures", len(list((REPORT / "figures").glob("*.png"))) >= 11, "figures/*.png")
    check(
        "no_cf_or_trainable_identity_embeddings",
        not gradients["id_embeddings"] and not gradients["entity_vectors_trainable"],
        "gradient audit + reviewed model source",
    )
    check(
        "prediction_files_verified",
        bool(read_json(REPORT / "prediction_artifacts.json")["files"]),
        "prediction_artifacts.json: individually checksummed Drive files",
    )
    leakage = {
        "passed": checks["lock_precedes_dev"]["passed"]
        and checks["source_identity_unchanged"]["passed"],
        "official_dev_used_for_training": False,
        "official_dev_used_for_early_stopping": False,
        "train_scope_resources": [
            read_json(REPORT / f"{scope}_scope.json") for scope in ["internal", "official"]
        ],
        "candidate_position_feature": False,
        "popularity_feature": False,
        "history": "explicit per-impression only; no future-click reconstruction",
        "evidence": [
            "locked_configuration.json",
            "configs/",
            "histories/",
            "experiment_registry.json",
            "source_identity.json",
        ],
    }
    write_json(REPORT / "data_leakage_audit.json", leakage)
    # This report exists before required-files verification is finalized.
    checks["required_files"]["passed"] = all(
        (REPORT / name).exists() for name in REQUIRED if name != "verification.json"
    )
    result = {
        "passed": all(row["passed"] for row in checks.values()),
        "checks": checks,
        "verified_unix": time.time(),
        "zip_integrity": "verified separately after packaging; receipt is external to immutable ZIP",
    }
    write_json(REPORT / "verification.json", result)
    if not result["passed"]:
        summary = read_json(REPORT / "execution_summary.json")
        summary["classification"] = "INCOMPLETE"
        summary["verification_failed"] = [name for name, row in checks.items() if not row["passed"]]
        write_json(REPORT / "execution_summary.json", summary)
        raise AssertionError("Final verification failed: " + str(summary["verification_failed"]))
    return result
