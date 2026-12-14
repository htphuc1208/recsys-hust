"""Continuous authenticated file-API monitor for the full NCB-V2 workflow."""

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.neural_content.watch_stage_2 import watch  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="ncb-t4")
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--no-download", action="store_true", help="Do not download the final verified ZIP"
    )
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    from colab_cli.common import state as cli_state
    from colab_cli.contents import ContentsClient

    cache = ROOT / "artifacts/neural_content/full_training/monitor"
    cache.mkdir(parents=True, exist_ok=True)

    def fetch():
        session = cli_state.get_session(args.session, ignore_missing_session=True)
        if session is None:
            raise FileNotFoundError("Session unavailable")
        client = ContentsClient(session)
        remote = "/content/recsys-hust/reports/neural_content/full_training"
        try:
            client.download(remote + "/background_status.json", str(cache / "status.json"))
        except FileNotFoundError:
            for fallback in [
                "/content/ncb_v2_full_bootstrap_status.json",
                "/content/ncb_v2_full_restore_status.json",
            ]:
                try:
                    client.download(fallback, str(cache / "status.json"))
                    break
                except FileNotFoundError:
                    continue
            else:
                raise FileNotFoundError("No status file on this runtime")
        state = json.loads((cache / "status.json").read_text(encoding="utf-8"))
        if (
            str(state.get("current_stage", "")).startswith("restore/")
            or state.get("current_stage") in ["ready_for_full_pipeline", "restore/source"]
            or state.get("status") in ["incomplete", "failed"]
        ):
            try:
                client.download(
                    "/content/ncb_v2_full_bootstrap_status.json",
                    str(cache / "bootstrap_status.json"),
                )
                bootstrap = json.loads((cache / "bootstrap_status.json").read_text())
                if (
                    bootstrap.get("status") == "running"
                    or str(state.get("current_stage", "")).startswith("restore/")
                    or state.get("current_stage")
                    in [
                        "ready_for_full_pipeline",
                        "restore/source",
                    ]
                ):
                    state = bootstrap
            except FileNotFoundError:
                pass
        info = {
            name: state[name]
            for name in [
                "classification",
                "model",
                "seed",
                "progress",
                "processed_files",
                "total_files",
                "training",
                "validation",
                "gpu_observation",
                "checkpoint",
                "error",
            ]
            if name in state
        }
        artifact = state.get("training_output_path")
        if artifact:
            info.pop("training", None)
            info.pop("validation", None)
            try:
                client.download(
                    artifact + "/training_state.json", str(cache / "training_state.json")
                )
                info["training"] = json.loads(
                    (cache / "training_state.json").read_text(encoding="utf-8")
                )
            except FileNotFoundError:
                pass
            try:
                client.download(
                    artifact + "/validation_history.csv", str(cache / "validation_history.csv")
                )
                with (cache / "validation_history.csv").open(encoding="utf-8") as stream:
                    history = list(csv.DictReader(stream))
                if history:
                    info["validation"] = history[-1]
            except FileNotFoundError:
                pass
        log = state.get("log_path", remote + "/execution_log.txt")
        try:
            client.download(log, str(cache / "execution_log.txt"))
        except FileNotFoundError:
            client.download("/content/ncb_v2_full_restore.log", str(cache / "execution_log.txt"))
        text = (
            json.dumps(info, indent=2, ensure_ascii=False)
            + "\n"
            + "\n".join(
                (cache / "execution_log.txt")
                .read_text(encoding="utf-8", errors="replace")
                .splitlines()[-15:]
            )
        )
        if state.get("status") == "completed" and not args.no_download:
            client.download(remote + "/archive_receipt.json", str(cache / "archive_receipt.json"))
            receipt = json.loads((cache / "archive_receipt.json").read_text())
            target = ROOT / "artifacts/neural_content/handover/ncb_v2_full_training_results.zip"
            target.parent.mkdir(parents=True, exist_ok=True)

            def sha(path):
                h = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(4 * 1024**2), b""):
                        h.update(block)
                return h.hexdigest()

            if not target.exists():
                temporary = target.with_suffix(".zip.tmp")
                with temporary.open("wb") as output:
                    for index, part in enumerate(receipt["download_parts"]):
                        local = cache / ("part_" + str(index))
                        client.download(part["path"], str(local))
                        assert (
                            local.stat().st_size == part["bytes"] and sha(local) == part["sha256"]
                        )
                        output.write(local.read_bytes())
                        local.unlink()
                        print(
                            f"Tai ZIP: {index + 1}/{len(receipt['download_parts'])} khoi",
                            flush=True,
                        )
                assert sha(temporary) == receipt["sha256"]
                with zipfile.ZipFile(temporary) as archive:
                    assert archive.testzip() is None
                temporary.replace(target)
            assert sha(target) == receipt["sha256"], "Existing local ZIP differs; preserving it"
            (target.parent / "ncb_v2_full_training_local_verification.json").write_text(
                json.dumps(
                    dict(receipt, local_path=str(target), local_sha256_verified=True), indent=2
                )
            )
            text += "\nZIP da tai va kiem SHA256/CRC: " + str(target)
        return state, text

    try:
        return watch(
            fetch,
            interval=args.interval,
            lines=100,
            once=args.once,
            max_failures=1 if args.once else 6,
        )
    except KeyboardInterrupt:
        print("\nDa dung theo doi; worker Colab tiep tuc chay.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
