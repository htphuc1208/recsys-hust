"""Build a guarded source delta, then upload it with the Colab Contents API."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts/neural_content/full_training"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="ncb-t4")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    old = {}
    with zipfile.ZipFile(ART / "full_source_v1.zip") as z:
        for name in z.namelist():
            if not name.endswith("/"):
                old[name] = hashlib.sha256(z.read(name)).hexdigest()
    previous = ART / "last_uploaded_delta.json"
    prior = json.loads(previous.read_text())["files"] if previous.exists() else {}
    files = set()
    for directory, pattern in [
        ("src", "*.py"),
        ("scripts/neural_content", "*.py"),
        ("tests/unit/neural_content", "*.py"),
        ("configs/experiment/neural_content", "*.yaml"),
    ]:
        files.update(
            path for path in (ROOT / directory).rglob(pattern) if "__pycache__" not in path.parts
        )
    files.update([ROOT / "reports/neural_content/full_training/repository_status.json"])
    manifest = {"before": {}, "files": {}}
    archive = ART / "full_delta.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(files):
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            checksum = hashlib.sha256(data).hexdigest()
            if old.get(name) != checksum:
                manifest["before"][name] = [old.get(name), prior.get(name)]
                manifest["files"][name] = checksum
                z.writestr(name, data)
        z.writestr("full_delta_manifest.json", json.dumps(manifest, indent=2))
    (ART / "current_delta.json").write_text(json.dumps(manifest, indent=2))
    print(f"Delta: {len(manifest['files'])} files, {archive.stat().st_size} bytes")
    if args.upload:
        from colab_cli.common import state
        from colab_cli.contents import ContentsClient

        client = ContentsClient(state.get_session(args.session))
        client.upload(str(archive), "/content/ncb_v2_full_delta.zip")
        previous.write_text(json.dumps({"files": manifest["files"]}, indent=2))
        print("Uploaded guarded delta")


if __name__ == "__main__":
    main()
