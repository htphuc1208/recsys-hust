"""Local live progress display; uses the existing authenticated file monitor."""

from __future__ import annotations

import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def decode_snapshot(state, text):
    """Extract authoritative stage counters, avoiding stale counters from old stages."""
    try:
        info, end = json.JSONDecoder().raw_decode(text.lstrip())
        log = text.lstrip()[end:].strip()
    except (ValueError, TypeError):
        info, log = {}, text
    stage = state.get("current_stage") or "Đang chuẩn bị"
    progress = info.get("progress") or state.get("progress") or {}
    training = info.get("training") or {}
    label, done, total = None, None, None
    if "cache" in stage and "processed_impressions" in progress:
        label = "Chuẩn bị lexical cache"
        done, total = progress.get("processed_impressions"), progress.get("total_impressions")
    elif "boosting_iteration" in progress:
        label = "C07: vòng boosting / mức tối đa"
        done, total = progress.get("boosting_iteration"), progress.get("maximum")
    elif training and (stage.startswith("train/") or stage.endswith("/train") and "seed_" in stage):
        label = f"Train — epoch {training.get('epoch', '?')}"
        done, total = training.get("processed_impressions"), training.get("total_impressions")
    validation = list(re.finditer(r"Validation:\s*([\d,]+)\s*/\s*([\d,]+)\s+impressions", log))
    train_events = list(re.finditer(r"(?:epoch=\d+\s+step=|Epoch\s+\d+:)", log))
    if validation and (not train_events or validation[-1].start() > train_events[-1].start()):
        label = "Validation — toàn bộ candidates"
        done, total = (int(value.replace(",", "")) for value in validation[-1].groups())
    if label is None and stage.startswith("restore/"):
        label = "Khôi phục dữ liệu — số file của nhóm hiện tại"
        done, total = state.get("processed_files"), state.get("total_files")
    percent = None
    if done is not None and total is not None:
        try:
            done, total = float(done), float(total)
            if math.isfinite(done) and math.isfinite(total) and total > 0:
                percent = min(100.0, max(0.0, 100 * done / total))
        except (TypeError, ValueError):
            pass
    return {
        "stage": stage,
        "info": info,
        "log": log,
        "label": label,
        "done": done,
        "total": total,
        "percent": percent,
        "training": training,
    }


def render_snapshot(state, text, observed_at, connection_error=None):
    from rich.console import Group
    from rich.panel import Panel
    from rich.progress_bar import ProgressBar
    from rich.table import Table
    from rich.text import Text

    data = decode_snapshot(state, text)
    header = Table.grid(padding=(0, 2))
    header.add_row("Trạng thái", Text(str(state.get("status", "unknown")), style="bold cyan"))
    header.add_row("Bước hiện tại", Text(str(data["stage"]), style="bold"))
    header.add_row("Cập nhật lúc", observed_at or "Chưa đọc được dữ liệu")
    content = [header, Text("")]
    if connection_error:
        content.append(Text(connection_error, style="bold red"))
        content.append(Text("Thông tin bên dưới là lần đọc thành công gần nhất.", style="yellow"))
    if data["percent"] is not None:
        content.append(Text(data["label"] or "Tiến độ bước hiện tại", style="bold"))
        bar = Table.grid(padding=(0, 2))
        bar.add_row(
            ProgressBar(total=100, completed=data["percent"], width=36),
            Text(
                f"{data['percent']:6.2f}%   {data['done']:,.0f} / {data['total']:,.0f}",
                style="bold green",
            ),
        )
        content.append(bar)
        content.append(
            Text("Phần trăm của bước/epoch hiện tại; chưa phải toàn bộ pipeline.", style="dim")
        )
    else:
        content.append(Text("Đang thực hiện; bước này chưa cung cấp số đếm để tính %."))
    training = data["training"]
    if training:
        details = Table.grid(padding=(0, 2))
        for name, key in [
            ("Optimizer step", "global_step"),
            ("Train loss", "running_loss"),
            ("Impressions/giây", "impressions_per_second"),
            ("Learning rate", "learning_rate"),
        ]:
            value = training.get(key)
            if value is not None:
                details.add_row(
                    name, str(round(value, 6)) if isinstance(value, float) else str(value)
                )
        content.extend([Text(""), details])
    completed = state.get("completed", [])
    content.append(Text(f"Đã hoàn tất {len(completed)} bước: " + ", ".join(completed), style="dim"))
    gpu = data["info"].get("gpu_observation")
    if gpu:
        content.append(Text("GPU: " + str(gpu), style="dim"))
    if data["log"]:
        content.extend([Text(""), Text("\n".join(data["log"].splitlines()[-5:]))])
    content.extend(
        [Text(""), Text("Ctrl+C: dừng theo dõi; tác vụ Colab tiếp tục chạy.", style="dim")]
    )
    return Panel(Group(*content), title="NCB-V2 • Tiến độ trực tiếp", border_style="cyan")


def watch_progress(fetch, *, interval=15, lines=100, once=False, max_failures=6):
    from rich.console import Console
    from rich.live import Live

    failures, observed_at = 0, None
    previous = ({"status": "Đang kết nối"}, "")
    console = Console()
    with Live(console=console, auto_refresh=False) as live:
        while True:
            try:
                state, text = fetch()
            except Exception as error:
                failures += 1
                # Exception strings can contain authenticated URLs; expose only the type.
                message = f"Không đọc được tiến độ ({type(error).__name__}), thử lại {failures}/{max_failures}."
                live.update(
                    render_snapshot(*previous, observed_at, connection_error=message), refresh=True
                )
                if failures >= max_failures:
                    return 2
                time.sleep(interval)
                continue
            failures = 0
            observed_at = datetime.now().astimezone().strftime("%H:%M:%S")
            previous = state, text
            live.update(render_snapshot(state, text, observed_at), refresh=True)
            if state.get("status") in ["completed", "incomplete", "failed"]:
                return 0 if state["status"] == "completed" else 1
            if once:
                return 0
            time.sleep(interval)


def main():
    from scripts.neural_content import watch_full_training

    watch_full_training.watch = watch_progress
    return watch_full_training.main()


if __name__ == "__main__":
    raise SystemExit(main())
