from __future__ import annotations

import argparse
from pathlib import Path

from src.models.neural_content.utils import file_hash, read_json


def verify(root):
    root = Path(root)
    manifest = read_json(root / "persistence_manifest.json")
    if not manifest.get("complete"):
        raise ValueError("Artifact inventory incomplete")
    for entry in manifest["files"]:
        path = (root / entry["path"]).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("Inventory path escapes artifact root")
        if (
            not path.is_file()
            or path.stat().st_size != entry["file_size"]
            or file_hash(path) != entry["sha256"]
        ):
            raise ValueError(f"Invalid artifact {entry['path']}")
    print(f"Verified {len(manifest['files'])} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    verify(parser.parse_args().root)
