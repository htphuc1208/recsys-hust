"""Package current source including untracked implementation; never commit or push."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

from src.models.neural_content.utils import file_hash, write_json


def package(output="artifacts/neural_content/handover/ncb_v2_source.zip"):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        )
        .decode()
        .split("\0")
    )
    files = [
        Path(name)
        for name in names
        if name and Path(name).is_file() and not name.startswith(("data/", "artifacts/"))
    ]
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if path.suffix == ".sh":
                info = zipfile.ZipInfo(path.as_posix())
                info.create_system = 3
                info.external_attr = 0o100755 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, path.read_bytes().replace(b"\r\n", b"\n"))
            else:
                archive.write(path, path.as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise OSError("Source archive verification failed")
    write_json(
        output.with_suffix(".manifest.json"),
        {
            "file": output.name,
            "file_size": output.stat().st_size,
            "sha256": file_hash(output),
            "files": len(files),
            "branch": subprocess.check_output(["git", "branch", "--show-current"]).decode().strip(),
            "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
            "includes_uncommitted_source": True,
            "dataset_included": False,
            "pretrained_weights_included": False,
            "shell_scripts_normalized_for_linux": True,
        },
    )
    print(output)


if __name__ == "__main__":
    package()
