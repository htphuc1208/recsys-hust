"""Self-contained setup (and release packer) for the PLM-MINER v2 Refit demo.

Why chunked release files?
    GitHub enforces a hard 100 MB per-file limit (and warns above 50 MB) for standard
    Git repositories. The trained Stage 2 Refit checkpoint is ~130 MB (128 MB news_table
    + 1.2 MB MINERUserEncoder), so ``--pack`` splits it into three <=45 MB parts under
    ``artifacts/release/`` together with compact demo metadata (~20 MB total).

Usage (for anyone cloning the repo to test the demo — NO 5 GB MIND download needed):
    python scripts/setup_demo.py
    python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000

Maintainer usage (pack artifacts/release/ from local trained artifacts):
    python scripts/setup_demo.py --pack
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_RELEASE_DIR = ROOT / "artifacts" / "release"
DEFAULT_CHECKPOINT = (
    ROOT / "artifacts" / "checkpoints" / "exp06_mind_plm_miner_refit_plm_miner.pkl"
)
DEFAULT_TRAINABLE = (
    ROOT / "artifacts" / "plm_miner" / "exp06_refit_news_encoder_trainable.pt"
)
DEFAULT_NEWS_TABLE = ROOT / "artifacts" / "plm_miner" / "exp06_refit_news_table.npy"
DEFAULT_SERVING_DIR = ROOT / "artifacts" / "serving" / "current"
DEFAULT_MODEL_VERSION = "v2.1.0-plm-miner-refit"
CHUNK_SIZE_BYTES = 45 * 1024 * 1024  # 45 MiB (< 50 MB GitHub warning limit)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _export_news_catalog(dest: Path) -> int:
    """Export deduplicated news metadata across dev/train/test for standalone Web UI."""
    seen: set[str] = set()
    cols = ["news_id", "title", "category", "subcategory", "abstract", "url"]
    rows: dict[str, list[str]] = {c: [] for c in cols}
    for split in ("dev", "train", "test"):
        news_dir = ROOT / "data" / "processed" / "mind_large" / split / "news"
        if not news_dir.exists():
            continue
        table = ds.dataset(str(news_dir), format="parquet").to_table(columns=cols)
        pyd = table.to_pydict()
        for i, nid in enumerate(pyd["news_id"]):
            nid_s = str(nid)
            if nid_s in seen:
                continue
            seen.add(nid_s)
            rows["news_id"].append(nid_s)
            rows["title"].append(str(pyd["title"][i] or ""))
            rows["category"].append(str(pyd["category"][i] or ""))
            rows["subcategory"].append(str(pyd["subcategory"][i] or ""))
            rows["abstract"].append(str(pyd["abstract"][i] or ""))
            rows["url"].append(str(pyd["url"][i] or ""))
    if not seen:
        raise FileNotFoundError(
            "No processed MIND news tables found under data/processed/mind_large/*/news."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_table = pa.table(rows)
    pq.write_table(out_table, dest, compression="zstd", compression_level=9)
    return len(seen)


def _export_demo_personas(dest: Path) -> int:
    """Export real MIND reading histories for the 10 demo personas."""
    from src.serving.metadata import _sample_histories

    _sample_histories.cache_clear()
    histories = _sample_histories()
    if not histories:
        raise FileNotFoundError(
            "Could not extract demo persona histories from data/processed/mind_large/*/impressions."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(histories, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(histories)


def pack_release(
    *,
    release_dir: Path = DEFAULT_RELEASE_DIR,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    trainable: Path = DEFAULT_TRAINABLE,
    news_table: Path = DEFAULT_NEWS_TABLE,
    serving_dir: Path = DEFAULT_SERVING_DIR,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> Path:
    """Pack Refit checkpoint (split into <=45 MiB parts) + compact demo metadata."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not trainable.is_file():
        raise FileNotFoundError(f"Trainable encoder weights not found: {trainable}")

    release_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = release_dir / "demo_bundle_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale parts before writing fresh ones
    for old_part in release_dir.glob(f"{checkpoint.name}.part*"):
        old_part.unlink()

    parts: list[dict[str, Any]] = []
    with checkpoint.open("rb") as src:
        idx = 0
        while True:
            chunk = src.read(CHUNK_SIZE_BYTES)
            if not chunk:
                break
            part_name = f"{checkpoint.name}.part{idx:02d}"
            part_path = release_dir / part_name
            part_path.write_bytes(chunk)
            parts.append(
                {
                    "file": part_name,
                    "size_bytes": len(chunk),
                    "sha256": hashlib.sha256(chunk).hexdigest(),
                }
            )
            idx += 1

    trainable_dest = release_dir / trainable.name
    shutil.copy2(trainable, trainable_dest)

    # Copy compact serving metadata built by build_bundle
    for rel_src, dst_name in (
        (serving_dir / "mappings" / "users.parquet", "users.parquet"),
        (serving_dir / "mappings" / "items.parquet", "items.parquet"),
        (serving_dir / "rerank_metadata.npz", "rerank_metadata.npz"),
    ):
        if not rel_src.is_file():
            raise FileNotFoundError(
                f"Serving bundle asset missing: {rel_src}. Build serving bundle first."
            )
        shutil.copy2(rel_src, meta_dir / dst_name)

    num_articles = _export_news_catalog(meta_dir / "news_catalog.parquet")
    num_personas = _export_demo_personas(meta_dir / "demo_personas.json")

    manifest: dict[str, Any] = {
        "model_version": model_version,
        "checkpoint": {
            "target": "artifacts/checkpoints/exp06_mind_plm_miner_refit_plm_miner.pkl",
            "size_bytes": checkpoint.stat().st_size,
            "sha256": sha256_file(checkpoint),
            "parts": parts,
        },
        "news_encoder_trainable": {
            "file": trainable.name,
            "target": "artifacts/plm_miner/exp06_refit_news_encoder_trainable.pt",
            "size_bytes": trainable_dest.stat().st_size,
            "sha256": sha256_file(trainable_dest),
        },
        "news_table": {
            "target": "artifacts/plm_miner/exp06_refit_news_table.npy",
            "sha256": sha256_file(news_table) if news_table.is_file() else None,
        },
        "demo_bundle_meta": {
            "dir": "demo_bundle_meta",
            "num_articles": num_articles,
            "num_personas": num_personas,
            "files": {
                name: {
                    "size_bytes": (meta_dir / name).stat().st_size,
                    "sha256": sha256_file(meta_dir / name),
                }
                for name in (
                    "users.parquet",
                    "items.parquet",
                    "rerank_metadata.npz",
                    "news_catalog.parquet",
                    "demo_personas.json",
                )
            },
        },
    }
    manifest_path = release_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Packed release manifest: {manifest_path}")
    print(
        f"  Checkpoint parts: {len(parts)} x <=45 MiB | "
        f"News catalog: {num_articles:,} articles | Personas: {num_personas}"
    )
    return manifest_path


def setup_demo(
    *,
    release_dir: Path = DEFAULT_RELEASE_DIR,
    serving_dir: Path = DEFAULT_SERVING_DIR,
    skip_bundle: bool = False,
) -> None:
    """Restore Refit checkpoint and build a self-contained serving bundle locally."""
    manifest_path = release_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Release manifest not found at {manifest_path}. "
            "Ensure you pulled the full repository with artifacts/release/."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Reassemble & verify Refit checkpoint
    ckpt_spec = manifest["checkpoint"]
    ckpt_target = ROOT / ckpt_spec["target"]
    ckpt_target.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_target.is_file() and sha256_file(ckpt_target) == ckpt_spec["sha256"]:
        print(f"[1/4] Checkpoint already verified: {ckpt_target}")
    else:
        print(f"[1/4] Reassembling {ckpt_target} from {len(ckpt_spec['parts'])} parts...")
        tmp = ckpt_target.with_suffix(".pkl.tmp")
        with tmp.open("wb") as out:
            for part in ckpt_spec["parts"]:
                part_path = release_dir / part["file"]
                if not part_path.is_file():
                    raise FileNotFoundError(f"Missing checkpoint part: {part_path}")
                data = part_path.read_bytes()
                got_part = hashlib.sha256(data).hexdigest()
                if got_part != part["sha256"]:
                    raise ValueError(
                        f"Checksum mismatch on {part_path}: expected {part['sha256']}, got {got_part}"
                    )
                out.write(data)
        got = sha256_file(tmp)
        if got != ckpt_spec["sha256"]:
            tmp.unlink(missing_ok=True)
            raise ValueError(
                f"Reassembled checkpoint checksum mismatch: expected {ckpt_spec['sha256']}, got {got}"
            )
        tmp.replace(ckpt_target)
        print(f"      Verified SHA-256 OK ({ckpt_target.stat().st_size / (1024 * 1024):.1f} MiB)")

    # 2. Restore trainable news encoder delta weights
    tr_spec = manifest["news_encoder_trainable"]
    tr_src = release_dir / tr_spec["file"]
    tr_target = ROOT / tr_spec["target"]
    tr_target.parent.mkdir(parents=True, exist_ok=True)
    if tr_target.is_file() and sha256_file(tr_target) == tr_spec["sha256"]:
        print(f"[2/4] Trainable encoder already verified: {tr_target}")
    else:
        shutil.copy2(tr_src, tr_target)
        got = sha256_file(tr_target)
        if got != tr_spec["sha256"]:
            raise ValueError(f"Checksum mismatch on {tr_target}")
        print(f"[2/4] Restored trainable encoder: {tr_target}")

    # 3. Extract exp06_refit_news_table.npy locally from checkpoint
    nt_spec = manifest.get("news_table", {})
    nt_target = ROOT / nt_spec.get("target", "artifacts/plm_miner/exp06_refit_news_table.npy")
    nt_target.parent.mkdir(parents=True, exist_ok=True)
    expected_nt_sha = nt_spec.get("sha256")
    if nt_target.is_file() and (not expected_nt_sha or sha256_file(nt_target) == expected_nt_sha):
        print(f"[3/4] News table already verified: {nt_target}")
    else:
        from src.models.plm_miner.recommender import PLMMINERRecommender

        model = PLMMINERRecommender.load(ckpt_target)
        np.save(nt_target, model.news_table)
        if expected_nt_sha and sha256_file(nt_target) != expected_nt_sha:
            raise ValueError(f"Extracted news_table checksum mismatch: {nt_target}")
        print(f"[3/4] Extracted news_table: {nt_target} ({model.news_table.shape})")

    if skip_bundle:
        print("[4/4] Skipping serving bundle build (--skip-bundle).")
        return

    # 4. Build checksummed FAISS serving bundle + portable UI metadata
    from src.indexing.build_bundle import build_serving_bundle

    meta_dir = release_dir / manifest["demo_bundle_meta"]["dir"]
    print(f"[4/4] Building self-contained FAISS serving bundle -> {serving_dir} ...")
    build_serving_bundle(
        checkpoint=ckpt_target,
        users_mapping=meta_dir / "users.parquet",
        items_mapping=meta_dir / "items.parquet",
        output_dir=serving_dir,
        model_version=manifest["model_version"],
        rerank_metadata_path=meta_dir / "rerank_metadata.npz",
        overwrite=True,
    )
    bundle_meta_out = serving_dir / "metadata"
    bundle_meta_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(meta_dir / "news_catalog.parquet", bundle_meta_out / "news_catalog.parquet")
    shutil.copy2(meta_dir / "demo_personas.json", bundle_meta_out / "demo_personas.json")

    print("\nSetup complete! Start the demo server with:")
    print("  python -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000")
    print("Then open http://127.0.0.1:8000/ or run:")
    print("  python scripts/verify_demo.py --base-url http://127.0.0.1:8000")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Restore PLM-MINER v2 Refit checkpoint & build self-contained demo bundle"
    )
    parser.add_argument(
        "--pack",
        action="store_true",
        help="Maintainer mode: pack local trained checkpoint & demo metadata into artifacts/release/",
    )
    parser.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--serving-dir", type=Path, default=DEFAULT_SERVING_DIR)
    parser.add_argument("--skip-bundle", action="store_true")
    args = parser.parse_args()

    if args.pack:
        pack_release(release_dir=args.release_dir, serving_dir=args.serving_dir)
    else:
        setup_demo(
            release_dir=args.release_dir,
            serving_dir=args.serving_dir,
            skip_bundle=args.skip_bundle,
        )


if __name__ == "__main__":
    main()
