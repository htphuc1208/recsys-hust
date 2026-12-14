"""Detached full NCB-V2 workflow. No quality pilot, CPU neural fallback or Dev tuning."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

from scripts.neural_content.full_training.audit import prepare_audit, verify_final  # noqa: E402
from scripts.neural_content.full_training.common import (  # noqa: E402
    ART,
    COUNTS,
    DRIVE,
    MODELS,
    REPORT,
    completed,
    copy_verified,
    locked,
    receipt,
    restore_tree,
    status,
    sync_small,
)
from src.models.neural_content.utils import file_hash, read_json, write_json  # noqa: E402


def heartbeat(stop):
    while not stop.wait(30):
        try:
            path = REPORT / "background_status.json"
            gpu = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            ).strip()
            state = read_json(path)
            state.update(pid=os.getpid(), heartbeat_unix=time.time(), gpu_observation=gpu)
            write_json(path, state)
            write_json(DRIVE / "background_status.json", state)
        except Exception as error:
            print("Heartbeat observation:", type(error).__name__, flush=True)


def main():
    os.chdir(ROOT)
    REPORT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    assert (DRIVE.parent / "stage_2").exists(), "Mounted existing Drive project required"
    restore_tree(DRIVE / "reports", REPORT)
    restore_tree(DRIVE / "configs", ART / "configs")
    if (DRIVE / "archive_receipt.json").exists():
        final = read_json(DRIVE / "archive_receipt.json")
        write_json(
            REPORT / "background_status.json",
            dict(final, current_stage="completed_existing_archive"),
        )
        return final
    prepare_audit()
    status(
        "full_pipeline_start",
        pid=os.getpid(),
        started_unix=time.time(),
        completed=[read_json(path)["phase"] for path in (REPORT / "receipts").rglob("*.json")],
        log_path=str(REPORT / "execution_log.txt"),
        training_output_path=None,
    )
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    registry_path = REPORT / "experiment_registry.json"
    registry = (
        read_json(registry_path)
        if registry_path.exists()
        else {
            "source_identity_sha256": file_hash(REPORT / "source_identity.json"),
            "phases": [],
            "protocol": {
                "counts": COUNTS,
                "seed_0_model_order": MODELS,
                "max_additional_quality_configs": 3,
                "actual_additional_quality_configs": 0,
            },
        }
    )

    def run(name, action, *, materialize=False, **options):
        identity = {
            "action": action,
            "options": options,
            "source_sha256": registry["source_identity_sha256"],
        }
        previous = completed(name, identity)
        if previous is not None and not materialize:
            print("Verified completed phase, skip:", name, flush=True)
            return previous
        result_path = ART / "phase_results" / (name.replace("/", "__") + ".json")
        if result_path.exists():
            result_path.replace(
                result_path.with_name(result_path.name + ".prior-" + str(time.time_ns()))
            )
        arguments = [
            sys.executable,
            "-u",
            "-m",
            "scripts.neural_content.full_training.phase",
            action,
            "--result",
            str(result_path),
        ]
        for key, value in options.items():
            arguments.extend(["--" + key, str(value)])
        log_path = REPORT / "execution_logs" / (name.replace("/", "__") + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "name": name,
            "action": action,
            "options": options,
            "started_unix": time.time(),
            "identity": identity,
            "log": str(log_path),
        }
        registry["phases"].append(record)
        write_json(registry_path, registry)
        status(
            name,
            log_path=str(log_path),
            training_output_path=None,
            model=options.get("model", action),
            seed=options.get("seed"),
        )
        with log_path.open("a", encoding="utf-8") as log:
            child = subprocess.Popen(
                arguments, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
            )
            record["pid"] = child.pid
            write_json(registry_path, registry)
            exit_code = child.wait()
        record.update(exit_code=exit_code, finished_unix=time.time())
        write_json(registry_path, registry)
        if exit_code != 0:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-30:])
            raise RuntimeError(f"Phase failed ({exit_code}): {name}\n{tail}")
        result = read_json(result_path)
        copy_verified(log_path, DRIVE / "reports/execution_logs" / log_path.name)
        receipt(name, identity, result)
        state = read_json(REPORT / "background_status.json")
        state["completed"] = list(dict.fromkeys([*state.get("completed", []), name]))
        write_json(REPORT / "background_status.json", state)
        write_json(DRIVE / "background_status.json", state)
        return result

    try:
        if not (REPORT / "locked_configuration.json").exists():
            run("prepare/internal", "prepare", scope="internal", materialize=True)
            run("gpu/readiness", "readiness")
            run("C00/internal/validation", "C00")
            for split in ["train", "validation"]:
                run(
                    "cache/internal/" + split,
                    "cache",
                    scope="internal",
                    split=split,
                    materialize=True,
                )
            run("C07/internal/train", "C07-train")
            run("C07/internal/validation", "C07-evaluate")
            for name in MODELS:
                run(f"{name}/internal/seed_0/train", "neural-train", model=name, seed=0)
                run(f"{name}/internal/seed_0/validation", "neural-evaluate", model=name, seed=0)
            run("NCB-Full/internal/diagnostics", "diagnostics")
            from scripts.neural_content.full_training.analysis import (
                internal_tables,
                lock_configuration,
                shortlist,
            )

            plan = shortlist()
            for name in plan["multi_seed_models"]:
                for seed in [1, 2]:
                    run(f"{name}/internal/seed_{seed}/train", "neural-train", model=name, seed=seed)
                    run(
                        f"{name}/internal/seed_{seed}/validation",
                        "neural-evaluate",
                        model=name,
                        seed=seed,
                    )
            internal_tables()
            lock_configuration()
            sync_small()
        lock = locked()
        run("prepare/official", "prepare", scope="official", materialize=True)
        run("cache/official/train", "cache", scope="official", split="train", materialize=True)
        run("C07/official/train", "C07-train", scope="official")
        # All train-scope models are fitted before the first final Dev evaluation.
        for name, seeds in lock["official_refits"].items():
            for seed in seeds:
                run(
                    f"{name}/official/seed_{seed}/train",
                    "neural-train",
                    model=name,
                    seed=seed,
                    scope="official",
                    epochs=lock["epoch_budgets"][name],
                )
        run("cache/official/dev", "cache", scope="official", split="dev", materialize=True)
        for name in ["Original-exp05", "C00"]:
            run(name + "/official/dev", name, scope="official", split="dev")
        run("C07/official/dev", "C07-evaluate", scope="official", split="dev")
        for name, seeds in lock["official_refits"].items():
            for seed in seeds:
                run(
                    f"{name}/official/seed_{seed}/dev",
                    "neural-evaluate",
                    model=name,
                    seed=seed,
                    scope="official",
                )
        status(
            "final_analysis_and_verification",
            log_path=str(REPORT / "execution_log.txt"),
            training_output_path=None,
        )
        from scripts.neural_content.full_training.analysis import (
            audit_tables,
            figures,
            final_documents,
            official_analysis,
        )
        from scripts.neural_content.full_training.package import (
            package_results,
            persist_predictions,
        )

        audit_tables()
        official_analysis()
        figures()
        final_documents()
        persist_predictions()
        verify_final()
        sync_small()
        final = package_results()
        stop.set()
        thread.join(timeout=12)
        state = dict(
            final,
            current_stage="completed",
            pid=os.getpid(),
            log_path=str(REPORT / "execution_log.txt"),
        )
        write_json(REPORT / "background_status.json", state)
        write_json(DRIVE / "background_status.json", state)
        print("FULL_TRAINING_COMPLETED", final, flush=True)
        return final
    except BaseException as error:
        stop.set()
        thread.join(timeout=12)
        path = REPORT / "background_status.json"
        state = read_json(path) if path.exists() else {}
        state.update(
            status="incomplete",
            classification="INCOMPLETE",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
            failed_unix=time.time(),
            pid=os.getpid(),
            resume="Relaunch the same guarded source on a mounted T4; completed phases are preserved and neural last.pt resumes the exact optimizer boundary.",
        )
        write_json(path, state)
        write_json(DRIVE / "background_status.json", state)
        if (REPORT / "execution_summary.json").exists():
            summary = read_json(REPORT / "execution_summary.json")
            summary["classification"] = "INCOMPLETE"
            write_json(REPORT / "execution_summary.json", summary)
        sync_small()
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
