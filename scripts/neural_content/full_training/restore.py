"""Restore existing MIND/cache artifacts on a replacement runtime, without extraction."""

import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path("/content/recsys-hust")
DRIVE = Path("/content/drive/MyDrive/RecSys-HUST/NCB_V2")
ARCHIVE = Path("/content/ncb_v2_full_source_v1.zip")
STATE = Path("/content/ncb_v2_full_restore_status.json")
state = {
    "status": "running",
    "classification": "INCOMPLETE",
    "pid": os.getpid(),
    "current_stage": "restore/source",
    "started_unix": time.time(),
    "completed": [],
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def publish():
    value = json.dumps(state, indent=2) + "\n"
    for target in [STATE, ROOT / "reports/neural_content/full_training/background_status.json"]:
        if target == STATE or ROOT.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".tmp")
            temporary.write_text(value)
            temporary.replace(target)
    if (DRIVE / "full_training").exists():
        (DRIVE / "full_training/background_status.json").write_text(value)


def extract_checked(z, target, names):
    for name in names:
        destination = (target / name).resolve()
        assert target.resolve() in destination.parents
        if name.endswith("/"):
            continue
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output, 8 * 1024**2)


try:
    assert (DRIVE / "stage_2/semantic/qwen3_0_6b_full").is_dir(), (
        "Mount the existing Drive project first"
    )
    (DRIVE / "full_training").mkdir(exist_ok=True)
    # Do not create ROOT before git clone, or overwrite an unrelated checkout.
    STATE.write_text(json.dumps(state, indent=2) + "\n")
    marker = ROOT / "reports/neural_content/full_training/bootstrap_source.json"
    if not ROOT.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "--branch",
                "hieu/content-base",
                "https://github.com/htphuc1208/recsys-hust.git",
                str(ROOT),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "checkout", "2e761e6708c42ea8c381a848515ec2dc723ef856"], cwd=ROOT, check=True
        )
        assert (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            == "2e761e6708c42ea8c381a848515ec2dc723ef856"
        )
    else:
        assert marker.exists(), (
            "Existing checkout is not owned by this restoration; preserving its files"
        )
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest = json.loads(z.read("full_training_deployment.json"))
        for name, expected in manifest.items():
            destination = (ROOT / name).resolve()
            assert ROOT in destination.parents
            data = z.read(name)
            assert hashlib.sha256(data).hexdigest() == expected
            if marker.exists() and destination.exists():
                assert sha(destination) == expected, name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps({"archive_sha256": sha(ARCHIVE), "source_files": manifest}, indent=2) + "\n"
    )
    publish()
    print("Latest source restored and verified", flush=True)
    persistence = json.loads(
        (DRIVE / "first_t4_run/reports/drive_persistence_verification.json").read_text()
    )
    restored = {}
    for name, target in [
        ("prepared_splits_and_budgets", ROOT / "data/splits/neural_content"),
        ("metadata", ROOT / "data/processed/mind_large/features/neural_content/metadata"),
        ("mappings", ROOT / "data/processed/mind_large/mappings"),
    ]:
        state.update(current_stage="restore/" + name, processed_files=0)
        publish()
        source = Path(persistence[name]["path"])
        inventory = json.loads((source / "persistence_manifest.json").read_text())["files"]
        for index, item in enumerate(inventory):
            destination = (target / item["path"]).resolve()
            assert target.resolve() in destination.parents
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(source / item["path"], destination)
            assert (
                destination.stat().st_size == item["file_size"]
                and sha(destination) == item["sha256"]
            )
            if (index + 1) % 10 == 0:
                state.update(processed_files=index + 1, total_files=len(inventory))
                publish()
                print(name + ": " + str(index + 1) + "/" + str(len(inventory)), flush=True)
        restored[name] = {"files": len(inventory), "checksums_verified": True}
    state["current_stage"] = "restore/full_semantic_cache"
    publish()
    verification = json.loads((DRIVE / "stage_2/semantic_cache_verification.json").read_text())
    cache = ROOT / "data/processed/mind_large/features/neural_content/semantic/qwen3_0_6b"
    for field in ["title", "abstract"]:
        source = DRIVE / "stage_2/semantic/qwen3_0_6b_full" / field
        metadata = json.loads((source / "manifest.json").read_text())
        assert (
            metadata == verification[field]["manifest"]
            and metadata["complete"]
            and metadata["completed_count"] == 130379
        )
        target = cache / field
        target.mkdir(parents=True, exist_ok=True)
        for filename, expected in metadata["checksums"].items():
            destination = target / filename
            if not destination.exists():
                shutil.copyfile(source / filename, destination)
            assert sha(destination) == expected
        shutil.copyfile(source / "manifest.json", target / "manifest.json")
        print("Full cache verified: " + field, flush=True)
    state["current_stage"] = "restore/raw_news_metadata"
    publish()
    raw = DRIVE / "handover/ncb_v2_required_raw_data.zip"
    assert sha(raw) == "b664bddc226d30f2ac05c68e8b7d94a5f7b1977096476f2a8b5c647dc191fd40"
    with zipfile.ZipFile(raw) as z:
        extract_checked(z, ROOT, z.namelist())
    state["current_stage"] = "restore/official_train_and_dev_parquets"
    publish()
    original = Path("/content/drive/MyDrive/recsys/recsys-hust-main.zip")
    assert original.exists(), (
        "Existing processed-data archive missing; no dataset will be silently regenerated"
    )
    with zipfile.ZipFile(original) as z:
        selected = [
            name
            for name in z.namelist()
            if (
                "/data/processed/mind_large/train/impressions/" in "/" + name
                or "/data/processed/mind_large/dev/impressions/" in "/" + name
            )
            and name.endswith(".parquet")
        ]
        assert selected, "Official train/dev parquet files absent from existing archive"
        for index, name in enumerate(selected):
            relative = "data/processed/mind_large/" + name.split("data/processed/mind_large/", 1)[1]
            destination = (ROOT / relative).resolve()
            assert ROOT in destination.parents
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output, 8 * 1024**2)
            if (index + 1) % 10 == 0:
                state.update(processed_files=index + 1, total_files=len(selected))
                publish()
    import pyarrow.parquet as pq

    counts = {
        split: sum(
            pq.ParquetFile(p).metadata.num_rows
            for p in (ROOT / "data/processed/mind_large" / split / "impressions").glob("*.parquet")
        )
        for split in ["train", "dev"]
    }
    assert counts == {"train": 2232748, "dev": 376471}, counts
    report = {
        "status": "verified",
        "restored": restored,
        "official_counts": counts,
        "semantic_cache_checksums_verified": True,
        "semantic_extraction_rerun": False,
        "qwen_weights_downloaded": False,
        "original_processed_archive": str(original),
        "source_archive_sha256": sha(ARCHIVE),
    }
    (marker.parent / "restoration_verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    state.update(
        status="ready",
        current_stage="ready_for_full_pipeline",
        completed=["source_and_data_restore"],
        finished_unix=time.time(),
    )
    publish()
    print("FULL_SOURCE_AND_DATA_READY", flush=True)
except BaseException as error:
    import traceback

    state.update(
        status="failed",
        error_type=type(error).__name__,
        error=str(error),
        traceback=traceback.format_exc(),
    )
    publish()
    traceback.print_exc()
    raise
