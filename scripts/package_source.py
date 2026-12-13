"""Build a clean source-code ZIP for cloud GPU upload or IT4613 submission.

Includes code, configs, tests, notebooks, scripts, lightweight reports and build files;
excludes datasets, checkpoints, serving bundles, virtualenvs and caches. By default,
includes tracked and non-ignored working-tree files (use --tracked-only for Git index only).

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
    "data/README.md",
)
EXCLUDE_SUFFIXES = (".pkl", ".pt", ".npy", ".npz", ".faiss", ".parquet", ".zip", ".tgz")
MAX_FILE_BYTES = 20 * 1024 * 1024


def tracked_files(repo: Path) -> list[str]:
    output = subprocess.run(
        ["git", "ls-files"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    return [line for line in output.splitlines() if line]


def working_tree_files(repo: Path) -> list[str]:
    """Return tracked and non-ignored untracked files from the working tree."""
    output = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in output.splitlines() if line]


def select(files: list[str], repo: Path) -> list[str]:
    repo_root = repo.resolve()
    chosen = []
    for name in files:
        if not any(
            name == root or (root.endswith("/") and name.startswith(root))
            for root in INCLUDE_ROOTS
        ):
            continue
        if name.endswith(EXCLUDE_SUFFIXES) or "__pycache__" in name:
            continue
        path = repo_root / name
        if (
            path.resolve().is_relative_to(repo_root)
            and path.is_file()
            and path.stat().st_size <= MAX_FILE_BYTES
        ):
            chosen.append(name)
    return sorted(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package source code into a clean ZIP")
    parser.add_argument("--output", default="dist/recsys-hust-source.zip")
    parser.add_argument("--prefix", default="recsys-hust")
    parser.add_argument(
        "--tracked-only",
        action="store_true",
        help="Package only Git-tracked files (exclude untracked working-tree files)",
    )
    parser.add_argument(
        "--include",
        action="append",
        type=Path,
        default=[],
        metavar="REPO_FILE",
        help="Include an additional eligible file relative to the repo root (repeatable)",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    explicit = set()
    for path in args.include:
        if path.is_absolute() or ".." in path.parts:
            parser.error(f"--include expects a repo-relative path: {path}")
        explicit.add(path.as_posix())
    base_files = tracked_files(repo) if args.tracked_only else working_tree_files(repo)
    files = select(sorted(set(base_files) | explicit), repo)
    if missing := explicit.difference(files):
        parser.error(f"Cannot include these files: {', '.join(sorted(missing))}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(repo / name, f"{args.prefix}/{name}")
    size_mb = output.stat().st_size / 1024 / 1024
    print(f"Wrote {output} ({len(files)} files, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
