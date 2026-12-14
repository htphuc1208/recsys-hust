"""Poll Stage 2 files without connecting to or executing code in the Jupyter kernel."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

TERMINAL = {"completed", "incomplete", "failed"}
REMOTE = "/content/recsys-hust/reports/neural_content/stage_2"


def watch(fetch, *, interval=15, lines=20, once=False, max_failures=6, sleep=time.sleep, emit=print):
    failures = 0
    previous_log = None
    while True:
        try:
            state, log = fetch()
        except Exception as error:
            failures += 1
            # HTTP exception strings may contain authenticated URLs. Never print them.
            emit(f"Khong doc duoc tien do ({type(error).__name__}); thu lai {failures}/{max_failures}.")
            if failures >= max_failures:
                emit("Dung theo doi sau nhieu lan mat ket noi. Dieu nay khong xac nhan job bi loi.")
                return 2
            sleep(interval)
            continue
        failures = 0
        status = state.get("status", "unknown")
        emit(f"\nTrang thai: {status} | Stage: {state.get('current_stage') or '-'}")
        emit("Da xong: " + ", ".join(state.get("completed", [])))
        if log != previous_log:
            emit("\n".join(log.splitlines()[-lines:]))
            previous_log = log
        if status in TERMINAL:
            emit("Job da ket thuc; tu dong dung theo doi.")
            return 0 if status == "completed" else 1
        if once:
            return 0
        sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="ncb-t4")
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("--lines", type=int, default=20)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval <= 0 or args.lines < 1:
        parser.error("--interval and --lines must be positive")
    # Use the project's isolated Colab CLI interpreter, which supplies these dependencies.
    from colab_cli.common import state as cli_state
    from colab_cli.contents import ContentsClient

    cache = Path(__file__).resolve().parents[2] / "artifacts/neural_content/stage_2/monitor"
    cache.mkdir(parents=True, exist_ok=True)

    def fetch():
        session = cli_state.get_session(args.session, ignore_missing_session=True)
        if session is None:
            raise FileNotFoundError("Colab session unavailable")
        client = ContentsClient(session)
        for remote, local in [("background_status.json", "status.json"), ("execution_log.txt", "execution_log.txt")]:
            temporary = cache / (local + ".tmp")
            client.download(REMOTE + "/" + remote, str(temporary))
            temporary.replace(cache / local)
        return json.loads((cache / "status.json").read_text(encoding="utf-8")), (cache / "execution_log.txt").read_text(encoding="utf-8", errors="replace")

    try:
        return watch(fetch, interval=args.interval, lines=args.lines, once=args.once)
    except KeyboardInterrupt:
        print("\nDa dung theo doi. Job Colab khong bi dung boi lenh nay.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
