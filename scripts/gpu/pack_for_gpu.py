"""Pack only the processed Parquet files needed to train & evaluate PLM-MINER on a cloud GPU.

Creates a lightweight uncompressed tar (~850 MB, because Parquet files are already zstd
compressed) that uploads to RunPod / Vast.ai in 1–2 minutes instead of copying 10+ GB of
raw MIND TSV files.

Usage:
    python scripts/gpu/pack_for_gpu.py --output dist/mind_gpu_bundle.tar
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

REQUIRED_PATHS = (
    "data/processed/mind_large/temporal/subtrain/impressions",
    "data/processed/mind_large/temporal/subtrain/positive_interactions",
    "data/processed/mind_large/temporal/val/impressions",
    "data/processed/mind_large/train/impressions",
    "data/processed/mind_large/dev/impressions",
    "data/processed/mind_large/train/positive_interactions",
    "data/processed/mind_large/mappings/items",
    "data/processed/mind_large/mappings/users",
    "data/processed/mind_large/train/news",
    "data/processed/mind_large/dev/news",
    "data/processed/mind_large/test/news",
)


def pack_bundle(repo_root: Path, output: Path) -> tuple[int, float]:
    missing = [rel for rel in REQUIRED_PATHS if not (repo_root / rel).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required processed data paths (run prepare_mind & temporal_split first):\n"
            + "\n".join(f"  - {m}" for m in missing)
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with tarfile.open(output, "w") as archive:
        for rel in REQUIRED_PATHS:
            src = repo_root / rel
            if src.is_file():
                archive.add(src, arcname=rel)
                file_count += 1
            else:
                for item in sorted(src.rglob("*")):
                    if item.is_file():
                        archive.add(item, arcname=item.relative_to(repo_root).as_posix())
                        file_count += 1
    size_mb = output.stat().st_size / (1024 * 1024)
    return file_count, size_mb


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack MIND Parquet subset for RunPod / Vast.ai GPU")
    parser.add_argument("--output", default="dist/mind_gpu_bundle.tar")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    count, size_mb = pack_bundle(repo_root, Path(args.output))
    print(f"Packed {count} files ({size_mb:.1f} MB) -> {args.output}")
    print("\nNext steps on RunPod / Vast.ai:")
    print(f"  1. Upload: scp -P <PORT> {args.output} root@<HOST>:/workspace/recsys-hust/")
    print("  2. Extract: tar -xf mind_gpu_bundle.tar")
    print("  3. Run inside tmux: bash scripts/gpu/run_cloud_gpu.sh")


if __name__ == "__main__":
    main()
