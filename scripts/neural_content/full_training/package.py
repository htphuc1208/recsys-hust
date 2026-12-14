"""Publish predictions separately and package only reviewable experiment evidence."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

from scripts.neural_content.full_training.audit import REQUIRED
from scripts.neural_content.full_training.common import (
    ART,
    DRIVE,
    REPORT,
    ROOT,
    copy_verified,
)
from src.models.neural_content.utils import file_hash, read_json, write_json


def persist_predictions():
    dest = DRIVE / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted((REPORT / "metrics").glob("*.predictions.json")):
        metric = path.with_name(path.name.replace(".predictions.json", ".json"))
        if not metric.exists():
            continue
        manifest = read_json(path)
        remote_manifest = dest / path.name
        # Already persisted exports can be referenced after a new runtime restore.
        if remote_manifest.exists():
            assert read_json(remote_manifest)["alignment_sha256"] == manifest["alignment_sha256"]
            continue
        files = {}
        for name, info in manifest["files"].items():
            local = path.parent / name
            assert file_hash(local) == info["sha256"]
            if name.endswith(".alignment.jsonl.gz"):
                relative = "shared/" + manifest["alignment_sha256"] + ".alignment.jsonl.gz"
                target = dest / relative
                if target.exists():
                    # Same uncompressed alignment; gzip header/filename may differ.
                    files[relative] = {"bytes": target.stat().st_size, "sha256": file_hash(target)}
                    continue
            else:
                relative = name
                target = dest / relative
            checksum = copy_verified(local, target)
            files[relative] = {"bytes": target.stat().st_size, "sha256": checksum}
        remote = dict(manifest, files=files, drive_directory=str(dest))
        write_json(remote_manifest, remote)
    inventory = []
    for path in sorted(dest.glob("*.predictions.json")):
        manifest = read_json(path)
        files = []
        for name, info in manifest["files"].items():
            actual = dest / name
            assert actual.exists() and actual.stat().st_size == info["bytes"]
            # copy_verified verified hashes on publication; final packaging rechecks all bytes.
            files.append({"path": str(actual), **info})
        inventory.append(
            {
                "manifest": str(path),
                "manifest_sha256": file_hash(path),
                "impressions": manifest["impressions"],
                "alignment_sha256": manifest["alignment_sha256"],
                "files": files,
            }
        )
    write_json(
        REPORT / "prediction_artifacts.json",
        {
            "files": inventory,
            "storage": "separate on Drive; manifests and metric contributions in ZIP",
        },
    )
    return inventory


def package_results():
    assert read_json(REPORT / "verification.json")["passed"]
    inventory = persist_predictions()
    # Read every separately stored prediction byte once at completion.
    verified = {}
    for record in inventory:
        for row in record["files"]:
            if row["path"] not in verified:
                assert file_hash(row["path"]) == row["sha256"]
                verified[row["path"]] = row["sha256"]
    write_json(
        REPORT / "prediction_checksum_verification.json", {"passed": True, "files": verified}
    )
    archive = ART / "ncb_v2_full_training_results.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise FileExistsError("Completed result archive already exists; use its verified receipt")
    partial = archive.with_suffix(".zip.tmp")
    files = {}
    for path in sorted(REPORT.rglob("*")):
        if (
            path.is_file()
            and not path.name.endswith(".tmp")
            and ".interrupted-" not in path.name
            and not (".predictions." in path.name and path.name.endswith(".gz"))
        ):
            files[path.relative_to(ROOT).as_posix()] = path
    for directory, pattern in [
        ("src", "*.py"),
        ("scripts/neural_content", "*.py"),
        ("tests/unit/neural_content", "*.py"),
        ("configs/experiment/neural_content", "*.yaml"),
    ]:
        for path in (ROOT / directory).rglob(pattern):
            files[path.relative_to(ROOT).as_posix()] = path
    for name in [
        "pyproject.toml",
        "README_NCB_V2.md",
        "README_NCB_V2_COLAB.md",
        "configs/colab_ncb_constraints.txt",
    ]:
        if (ROOT / name).exists():
            files[name] = ROOT / name
    manifest = {
        name: {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        for name, path in files.items()
    }
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, path in files.items():
            z.write(path, name)
        for record in inventory:
            path = Path(record["manifest"])
            z.write(path, "prediction_manifests/" + path.name)
        z.writestr("full_training_archive_manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(partial) as z:
        assert z.testzip() is None
        assert all(
            "reports/neural_content/full_training/" + name in z.namelist() for name in REQUIRED
        )
        for name, info in manifest.items():
            import hashlib

            assert hashlib.sha256(z.read(name)).hexdigest() == info["sha256"]
    partial.replace(archive)
    checksum = copy_verified(archive, DRIVE / archive.name)
    receipt = {
        "status": "completed",
        "classification": read_json(REPORT / "execution_summary.json")["classification"],
        "archive_path": str(archive),
        "drive_path": str(DRIVE / archive.name),
        "bytes": archive.stat().st_size,
        "sha256": checksum,
        "zip_crc_verified": True,
        "required_files_verified": True,
        "files": len(files),
        "completed_unix": time.time(),
    }
    parts = []
    with archive.open("rb") as source:
        while block := source.read(8 * 1024**2):
            path = archive.with_name(archive.name + f".part_{len(parts):05d}")
            path.write_bytes(block)
            parts.append({"path": str(path), "bytes": len(block), "sha256": file_hash(path)})
    receipt["download_parts"] = parts
    write_json(REPORT / "archive_receipt.json", receipt)
    write_json(DRIVE / "archive_receipt.json", receipt)
    return receipt
