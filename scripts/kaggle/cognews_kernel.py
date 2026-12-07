"""Kaggle GPU kernel: train CoG-News (DeBERTa-v3 + RGAT + MI-CASRec) under the temporal protocol.

Rendered and pushed by ``scripts/kaggle/push_cognews.py`` (which fills in ``MODE``).
Inputs (private Kaggle datasets attached to the kernel):
  * ``mind-large-cognews-data`` — preprocessed MIND Large (Sub-Train / Val / Dev impressions,
    news, mappings, entity vectors);
  * ``recsys-hust-cognews-src`` — this repository's ``src/`` + ``configs/`` snapshot and
    ``extra/item_first_seen.npy``.
Outputs (``/kaggle/working``): checkpoint, news table, training summary, config, status
and log, downloaded with ``python scripts/kaggle/push_cognews.py --mode full --download``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

MODE = "__MODE__"  # "smoke" (≈10 min pipeline check) or "full"
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")  # saved as kernel output: artifacts, reports, logs only
SCRATCH = Path("/tmp/cognews")  # code copy, data symlink, token cache (not saved)
STARTED = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:7.0f}s] {message}", flush=True)


def find_root(marker: str) -> Path:
    """Directory under /kaggle/input that contains ``marker`` (dataset mount paths vary)."""
    for path in INPUT.rglob(Path(marker).name):
        if path.as_posix().endswith(marker):
            return Path(path.as_posix()[: -len(marker)].rstrip("/"))
    raise FileNotFoundError(f"{marker} not found under {INPUT}")


def ensure_packages() -> None:
    try:
        import sentencepiece  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.40", "sentencepiece"],
            check=True,
        )


def build_config(src_root: Path) -> dict:
    import yaml

    config = yaml.safe_load((src_root / "configs/experiment/exp13_mind_cog_news.yaml").read_text())
    config["data"]["cache_dir"] = str(SCRATCH / "cache")
    config["data"]["item_first_seen"] = str(src_root / "extra/item_first_seen.npy")
    config["output"] = {
        "checkpoint": str(WORK / "artifacts/checkpoints/exp13_mind_cog_news_cog_news.pkl"),
        "news_table": str(WORK / "artifacts/cog_news/exp13_news_table.npy"),
        "summary": str(WORK / "reports/metrics/exp13_mind_cog_news_training.json"),
    }
    if MODE == "smoke":
        config["experiment_name"] = "exp13_smoke"
        config["data"]["max_train_impressions"] = 3000
        config["data"]["max_val_impressions"] = 500
        config["train"].update(
            {
                "max_steps_per_epoch": 30,
                "max_steps_per_epoch_graph": 10,
                "epochs_text": 1,
                "epochs_graph": 1,
                "log_every": 10,
                # The full config reserves 15 min for evaluation: with a short smoke budget
                # that would skip every training step, which is exactly what must be tested.
                "time_budget_hours": 1.0,
                "eval_reserve_minutes": 1.0,
            }
        )
        config["news_encoder"].update({"cache_refresh_at": [15], "cache_refresh_steps": None})
    return config


def package_outputs() -> None:
    """List the saved outputs (``kaggle kernels output`` downloads them file by file)."""
    for path in sorted(WORK.rglob("*")):
        if path.is_file():
            log(f"output {path.relative_to(WORK)} ({path.stat().st_size / 1e6:.1f} MB)")


class _Tee:
    """Mirror stdout/stderr into kernel_log.txt so the log ships with the artifacts."""

    def __init__(self, stream, handle):
        self.stream, self.handle = stream, handle

    def write(self, text: str) -> int:
        self.handle.write(text)
        self.handle.flush()
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()
        self.handle.flush()

    def isatty(self) -> bool:  # tqdm / transformers progress bars probe this
        return False

    def __getattr__(self, name: str):  # fileno, encoding, ... -> the real stream
        return getattr(self.stream, name)


def main() -> None:
    handle = open(WORK / "kernel_log.txt", "a", encoding="utf-8")  # noqa: SIM115
    sys.stdout = _Tee(sys.stdout, handle)
    sys.stderr = _Tee(sys.stderr, handle)
    status: dict = {"mode": MODE, "ok": False}
    try:
        data_root = find_root("data/processed/mind_large/mappings/items")
        src_root = find_root("configs/experiment/exp13_mind_cog_news.yaml")
        log(f"data root: {data_root} | source root: {src_root}")

        repo = SCRATCH / "repo"
        if repo.exists():
            shutil.rmtree(repo)
        repo.mkdir(parents=True)
        shutil.copytree(src_root / "src", repo / "src")
        shutil.copytree(src_root / "configs", repo / "configs")
        (repo / "data").symlink_to(data_root / "data")
        os.chdir(repo)
        sys.path.insert(0, str(repo))
        ensure_packages()

        import torch

        log(
            f"torch {torch.__version__} cuda={torch.cuda.is_available()} "
            f"devices={[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}"
        )
        config = build_config(src_root)
        (WORK / "kernel_config.json").write_text(json.dumps(config, indent=2))

        from src.models.cog_news.train import train_cog_news

        recommender = train_cog_news(config)
        summary = recommender.training_summary
        status.update(
            ok=True,
            selected_stage=summary.get("selected_stage"),
            text_val=summary.get("stage_text", {}).get("best_val_ndcg@10"),
            graph_val=summary.get("stage_graph", {}).get("best_val_ndcg@10"),
            total_seconds=summary.get("total_seconds"),
            cache_stats=summary.get("cache_stats"),
        )
    except Exception:  # noqa: BLE001 - always leave a status + whatever was saved
        status["error"] = traceback.format_exc()
        log(status["error"])
    finally:
        status["wall_seconds"] = round(time.time() - STARTED, 1)
        (WORK / "kernel_status.json").write_text(json.dumps(status, indent=2, default=str))
        log(f"status: {json.dumps(status, default=str)[:2000]}")
        package_outputs()


if __name__ == "__main__":
    main()
