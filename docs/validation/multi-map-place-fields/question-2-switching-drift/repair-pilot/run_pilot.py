"""Run the one frozen robust-repair candidate on its two declared saved fits."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def main():
    stage = Path(__file__).resolve().parent
    root = Path.cwd()
    protocol_path = stage / "stage-protocol.json"
    freeze_path = stage / "candidate-freeze.json"
    protocol = json.loads(protocol_path.read_text())
    freeze = json.loads(freeze_path.read_text())
    if freeze["stage_protocol_sha256"] != sha(protocol_path):
        raise ValueError("Stage protocol changed after source freeze")
    for name, expected in freeze["source_hashes"].items():
        if sha(name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    for case in protocol["cases"]:
        if sha(case["input"]) != case["input_sha256"]:
            raise ValueError("Saved scientific journal changed")
        for suffix in (".json", ".receipt.json", ".log"):
            if (stage / (case["name"] + suffix)).exists():
                raise ValueError("Preserve every prior attempt; no automatic retry")
    summary_path = stage / "resource-summary.json"
    if summary_path.exists():
        raise ValueError("Stage already has a resource summary")
    environment = os.environ | {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LOKY_MAX_CPU_COUNT": "4",
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
        "MPLCONFIGDIR": "/private/tmp/ssp-mpl",
        "PYTHONPATH": "src:notebooks",
    }
    receipts = []
    for case in protocol["cases"]:
        spent = sum(row["wall_seconds"] for row in receipts)
        remaining = protocol["active_run_wall_budget_seconds"] - spent
        if remaining <= 0:
            break
        output = stage / (case["name"] + ".json")
        command = [
            str(root / ".venv/bin/python"),
            "notebooks/multi_map_phase3_q2_repair_pilot.py",
            "--input",
            case["input"],
            "--family",
            case["family"],
            "--fold",
            str(case["fold"]),
            "--seeds",
            *map(str, case["mc_seeds"]),
            "--output",
            str(output),
            "--freeze",
            str(freeze_path),
        ]
        cap = min(protocol["per_case_process_cap_seconds"], remaining)
        usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        started_utc = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        capped = False
        with output.with_suffix(".log").open("w") as log:
            process = subprocess.Popen(
                command,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                process.wait(timeout=cap)
            except subprocess.TimeoutExpired:
                capped = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=protocol["graceful_kill_seconds"])
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        receipt = dict(
            case=case["name"],
            command=command,
            started_utc=started_utc,
            wall_seconds=time.monotonic() - started,
            cap_seconds=cap,
            capped=capped,
            exit_code=process.returncode,
            child_user_cpu_seconds=usage_after.ru_utime - usage_before.ru_utime,
            child_system_cpu_seconds=usage_after.ru_stime - usage_before.ru_stime,
            max_rss_bytes=usage_after.ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            rss_scope="Sequential-controller child high-water mark, not per-child peak",
            source_freeze_sha256=sha(freeze_path),
            input_sha256=sha(case["input"]),
            output_sha256=sha(output) if output.exists() else None,
            breeze_used=False,
        )
        receipts.append(receipt)
        write(output.with_suffix(".receipt.json"), receipt)
        write(
            summary_path,
            dict(
                schema="phase3-question2-repair-pilot-resources-v1",
                status="running",
                active_run_wall_seconds=sum(r["wall_seconds"] for r in receipts),
                receipts=receipts,
            ),
        )
        print(json.dumps(receipt), flush=True)
        if capped or process.returncode != 0:
            break
    spent = sum(row["wall_seconds"] for row in receipts)
    write(
        summary_path,
        dict(
            schema="phase3-question2-repair-pilot-resources-v1",
            status="stopped",
            active_run_wall_seconds=spent,
            stage_budget_seconds=protocol["active_run_wall_budget_seconds"],
            previous_campaign_active_seconds=protocol[
                "previous_campaign_active_seconds"
            ],
            combined_campaign_active_seconds=protocol[
                "previous_campaign_active_seconds"
            ]
            + spent,
            combined_campaign_budget_seconds=protocol[
                "combined_campaign_budget_seconds"
            ],
            completed_processes=sum(r["exit_code"] == 0 for r in receipts),
            cap_hits=sum(r["capped"] for r in receipts),
            breeze_dispatches=0,
            scope="Diagnostic subprocess wall time including cold setup and failures; design/tests/review/report excluded",
            receipts=receipts,
        ),
    )


if __name__ == "__main__":
    main()
