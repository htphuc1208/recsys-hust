"""Run this file once with Colab CLI exec; subsequent work is detached."""

import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

ROOT = Path("/content/recsys-hust")
DRIVE = Path("/content/drive/MyDrive/RecSys-HUST/NCB_V2/full_training")
DELTA = Path("/content/ncb_v2_full_delta.zip")
STATE = Path("/content/ncb_v2_full_bootstrap_status.json")


def alive(pid, command):
    path = Path("/proc") / str(pid) / "cmdline"
    return path.exists() and command.encode() in path.read_bytes()


def worker():
    state = {
        "status": "running",
        "classification": "INCOMPLETE",
        "pid": os.getpid(),
        "current_stage": "bootstrap/verify_drive",
        "started_unix": time.time(),
        "log_path": "/content/ncb_v2_full_bootstrap.log",
    }

    def publish(stage):
        state.update(current_stage=stage, updated_unix=time.time())
        STATE.write_text(json.dumps(state, indent=2))
        print(stage, flush=True)

    try:
        assert (DRIVE.parent / "stage_2/semantic/qwen3_0_6b_full").exists(), (
            "Mount existing Drive before starting"
        )
        DRIVE.mkdir(parents=True, exist_ok=True)
        publish("bootstrap/restore_existing_data")
        verification = ROOT / "reports/neural_content/full_training/restoration_verification.json"
        if not verification.exists():
            with zipfile.ZipFile(DELTA) as z:
                code = z.read("scripts/neural_content/full_training/restore.py")
            script = Path("/content/ncb_v2_full_restore_worker.py")
            script.write_bytes(code)
            subprocess.run([sys.executable, "-u", str(script)], check=True)
        publish("bootstrap/apply_guarded_source")
        with zipfile.ZipFile(DELTA) as z:
            manifest = json.loads(z.read("full_delta_manifest.json"))
            for name, expected in manifest["files"].items():
                target = (ROOT / name).resolve()
                assert target.is_relative_to(ROOT)
                content = z.read(name)
                assert hashlib.sha256(content).hexdigest() == expected
                if target.exists():
                    actual = hashlib.sha256(target.read_bytes()).hexdigest()
                    assert actual in [expected, *manifest["before"][name]], "Source guard: " + name
            for name in manifest["files"]:
                target = ROOT / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
        for path in [DELTA, Path("/content/ncb_v2_full_source_v1.zip")]:
            target = DRIVE / "bootstrap" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            assert (
                hashlib.sha256(path.read_bytes()).digest()
                == hashlib.sha256(target.read_bytes()).digest()
            )
        publish("bootstrap/dependencies_preserve_cuda_torch")
        before = importlib.metadata.version("torch")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-q",
                "transformers==4.57.6",
                "lightgbm>=4.5,<5",
                "pytest",
                "psutil",
                "pyarrow",
                "pyyaml",
                "scikit-learn",
                "matplotlib",
            ],
            check=True,
        )
        assert before == importlib.metadata.version("torch"), "Unexpected Torch replacement"
        publish("bootstrap/regression_tests")
        report = ROOT / "reports/neural_content/full_training"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/unit/neural_content",
                "tests/integration/test_neural_content_pipeline.py",
                "tests/integration/test_neural_content_pre_gpu.py",
                "-q",
                "-p",
                "no:cacheprovider",
                "--basetemp",
                "/content/ncb_full_pytest_" + str(time.time_ns()),
                "--junitxml",
                str(report / "colab_regression_tests.xml"),
            ],
            cwd=ROOT,
            check=True,
        )
        publish("bootstrap/launch_full_pipeline")
        with (report / "execution_log.txt").open("a") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", "-m", "scripts.neural_content.full_training.driver"],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        time.sleep(3)
        assert child.poll() is None, "Full driver exited; inspect execution_log.txt"
        state.update(status="ready", current_stage="full_pipeline_launched", driver_pid=child.pid)
        STATE.write_text(json.dumps(state, indent=2))
        print("FULL_PIPELINE_BACKGROUND_STARTED pid=" + str(child.pid), flush=True)
    except BaseException as error:
        state.update(
            status="incomplete",
            classification="INCOMPLETE",
            error=str(error),
            traceback=traceback.format_exc(),
        )
        STATE.write_text(json.dumps(state, indent=2))
        if DRIVE.exists():
            (DRIVE / "bootstrap_failure.json").write_text(json.dumps(state, indent=2))
        traceback.print_exc()
        raise


def launch():
    status_path = ROOT / "reports/neural_content/full_training/background_status.json"
    if status_path.exists():
        state = json.loads(status_path.read_text())
        if state.get("status") == "running" and alive(state.get("pid"), "full_training.driver"):
            print("Full pipeline already running, PID=" + str(state["pid"]), flush=True)
            return
    if STATE.exists():
        state = json.loads(STATE.read_text())
        if state.get("status") == "running" and alive(state.get("pid"), "ncb_v2_full_bootstrap.py"):
            print("Bootstrap already running, PID=" + str(state["pid"]), flush=True)
            return
    assert (DRIVE.parent / "stage_2/semantic/qwen3_0_6b_full").exists(), (
        "Mount existing Google Drive first"
    )
    with zipfile.ZipFile(DELTA) as z:
        script = Path("/content/ncb_v2_full_bootstrap.py")
        script.write_bytes(z.read("scripts/neural_content/full_training/start.py"))
    env = dict(
        os.environ,
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        USE_TF="0",
        USE_FLAX="0",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        PYTHONHASHSEED="0",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    with Path("/content/ncb_v2_full_bootstrap.log").open("a") as log:
        child = subprocess.Popen(
            [sys.executable, "-u", str(script), "--worker"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    time.sleep(3)
    assert child.poll() is None
    print("FULL_BOOTSTRAP_STARTED pid=" + str(child.pid), flush=True)


if __name__ == "__main__":
    worker() if "--worker" in sys.argv else launch()
