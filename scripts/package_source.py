"""Build the clean source-code ZIP required for the IT4613 submission.

Includes code, configs, tests, notebooks, scripts, lightweight reports and build files;
excludes datasets, checkpoints, serving bundles, virtualenvs and caches. Only files
tracked by git are packaged, so local scratch files never leak into the archive.

    python scripts/package_source.py --output dist/recsys-hust-source.zip
"""

from __future__ import annotations

import argparse
import subprocess
import zipfile
from pathlib import Path

INCLUDE_ROOTS = (
    "src/",
    "configs/",
    "tests/",
    "notebooks/",
    "scripts/",
    "docs/",
    "reports/",
    "Dockerfile",
    "docker-compose.yml",
    "Makefile",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "ROADMAP.md",
    "data/README.md",
)
EXCLUDE_SUFFIXES = (".pkl", ".pt", ".npy", ".npz", ".faiss", ".parquet", ".zip", ".tgz")
MAX_FILE_BYTES = 20 * 1024 * 1024


def tracked_files(repo: Path) -> list[str]:
    output = subprocess.run(
        ["git", "ls-files"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    return [line for line in output.splitlines() if line]


def select(files: list[str], repo: Path) -> list[str]:
    chosen = []
    for name in files:
        if not any(name == root or name.startswith(root) for root in INCLUDE_ROOTS):
            continue
        if name.endswith(EXCLUDE_SUFFIXES) or "__pycache__" in name:
            continue
        path = repo / name
        if path.is_file() and path.stat().st_size <= MAX_FILE_BYTES:
            chosen.append(name)
    return sorted(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package source code into a clean ZIP")
    parser.add_argument("--output", default="dist/recsys-hust-source.zip")
    parser.add_argument("--prefix", default="recsys-hust")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    files = select(tracked_files(repo), repo)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(repo / name, f"{args.prefix}/{name}")
    size_mb = output.stat().st_size / 1024 / 1024
    print(f"Wrote {output} ({len(files)} files, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
