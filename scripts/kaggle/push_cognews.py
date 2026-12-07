"""Package the source snapshot and push the CoG-News Kaggle GPU kernel.

    python scripts/kaggle/push_cognews.py --mode smoke   # ≈10 min pipeline check
    python scripts/kaggle/push_cognews.py --mode full    # full run (time-budgeted)
    python scripts/kaggle/push_cognews.py --mode full --download   # fetch outputs later
    python scripts/kaggle/push_cognews.py --download --kernel cognews-train   # an older run

Credentials come from the environment (``KAGGLE_API_TOKEN``) or the repository ``.env``
(never printed). Only an allowlist (``src/``, ``configs/``, ``pyproject.toml`` and the
first-seen array) is uploaded, as a *private* dataset; the data dataset
``mind-large-cognews-data`` must already exist.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KAGGLE = REPO / ".venv" / "bin" / "kaggle"
SRC_SLUG = "recsys-hust-cognews-src"
DATA_SLUG = "mind-large-cognews-data"
FIRST_SEEN = REPO / "data/processed/mind_large/features/item_first_seen.npy"
STAGE = Path("/tmp/kaggle_cognews_stage")


def load_env() -> None:
    env_file = REPO / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(KAGGLE), *args], check=check, capture_output=True, text=True, env=os.environ
    )


def _source_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    if "__pycache__" in info.name or info.name.endswith((".pyc", ".pyo")):
        return None
    return info


def package_source(stage: Path, owner: str) -> None:
    stage.mkdir(parents=True, exist_ok=True)
    with tarfile.open(stage / "recsys_src.tar", "w") as tar:
        for name in ("src", "configs", "pyproject.toml"):
            tar.add(REPO / name, arcname=name, filter=_source_filter)
        tar.add(FIRST_SEEN, arcname="extra/item_first_seen.npy")
    metadata = {
        "title": SRC_SLUG,
        "id": f"{owner}/{SRC_SLUG}",
        "licenses": [{"name": "other"}],
        "description": "Private source snapshot of the IT4613 recsys-hust CoG-News code.",
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2))


def wait_dataset_ready(ref: str, timeout_s: int = 900) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        status = kaggle("datasets", "status", ref, check=False).stdout.strip().lower()
        if "ready" in status:
            return
        time.sleep(15)
    raise TimeoutError(f"dataset {ref} not ready after {timeout_s}s")


def push_source(owner: str, message: str) -> None:
    stage = STAGE / "src"
    if stage.exists():
        for path in stage.iterdir():
            path.unlink()
    package_source(stage, owner)
    ref = f"{owner}/{SRC_SLUG}"
    exists = kaggle("datasets", "status", ref, check=False).returncode == 0
    if exists:
        result = kaggle("datasets", "version", "-p", str(stage), "-m", message, "-t", "-r", "skip")
    else:
        result = kaggle("datasets", "create", "-p", str(stage), "-t", "-r", "skip")
    print(result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "source pushed")
    wait_dataset_ready(ref)


KERNEL_SLUGS = {"smoke": "cognews-smoke-v2", "full": "cognews-train-v2"}


def push_kernel(owner: str, mode: str) -> str:
    slug = KERNEL_SLUGS[mode]
    stage = STAGE / slug
    stage.mkdir(parents=True, exist_ok=True)
    code = (REPO / "scripts/kaggle/cognews_kernel.py").read_text(encoding="utf-8")
    (stage / "cognews_kernel.py").write_text(code.replace("__MODE__", mode), encoding="utf-8")
    metadata = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "cognews_kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,  # Hugging Face download of microsoft/deberta-v3-base
        "dataset_sources": [f"{owner}/{DATA_SLUG}", f"{owner}/{SRC_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    result = kaggle("kernels", "push", "-p", str(stage), "--accelerator", "NvidiaTeslaT4")
    output = (result.stdout + result.stderr).strip()
    print(output)
    if "error" in output.lower():  # the CLI exits 0 on e.g. "Maximum batch GPU session count"
        raise SystemExit(f"kernel push failed: {output}")
    return f"{owner}/{slug}"


def download(owner: str, slug: str, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    result = kaggle("kernels", "output", f"{owner}/{slug}", "-p", str(target))
    print(result.stdout.strip()[-2000:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--owner", default=None)
    parser.add_argument("--skip-source", action="store_true")
    parser.add_argument("--download", action="store_true", help="fetch kernel outputs instead")
    parser.add_argument("--target", default="artifacts/kaggle")
    parser.add_argument(
        "--kernel", default=None, help="kernel slug to download (default: the --mode kernel)"
    )
    args = parser.parse_args()
    load_env()
    owner = args.owner or os.environ.get("KAGGLE_USERNAME") or "ainemermaid"
    if args.download:
        slug = args.kernel or KERNEL_SLUGS[args.mode]
        download(owner, slug, REPO / args.target / (args.kernel or args.mode))
        return
    if not args.skip_source:
        push_source(owner, f"CoG-News source for {args.mode} run")
    ref = push_kernel(owner, args.mode)
    print(f"pushed {ref}: https://www.kaggle.com/code/{ref}")


if __name__ == "__main__":
    main()
