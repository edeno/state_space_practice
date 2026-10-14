"""Monitor one isolated fit process against owner-selected wall/RSS/GPU budgets."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--hours", type=float, default=4)
p.add_argument("--rss-gib", type=float, default=64)
p.add_argument("--gpu-gib", type=float, default=24)
p.add_argument(
    "--per-fit",
    action="store_true",
    help="Read an extended-runner attempt journal and enforce four hours for each fit",
)
p.add_argument("command", nargs=argparse.REMAINDER)
args = p.parse_args()
if sys.platform != "linux" or shutil.which("nvidia-smi") is None:
    raise SystemExit(
        "Resource monitor requires Linux with nvidia-smi; no child was started"
    )
args.out.mkdir(parents=True, exist_ok=True)
command = args.command[1:] if args.command[:1] == ["--"] else args.command
start = time.monotonic()
child = subprocess.Popen(command, start_new_session=True)
peak_rss = 0
peak_gpu = 0
reason = None
active_fit = None
fit_started = start
while child.poll() is None:
    members = set()
    rss = 0
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit():
            continue
        try:
            fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) == child.pid:
                members.add(int(directory.name))
                rows = dict(
                    line.split(":", 1)
                    for line in (directory / "status").read_text().splitlines()
                    if ":" in line
                )
                rss += int(rows.get("VmRSS", "0 kB").split()[0]) * 1024
        except (
            FileNotFoundError,
            ProcessLookupError,
            PermissionError,
            ValueError,
            IndexError,
        ):
            pass
    peak_rss = max(peak_rss, rss)
    try:
        devices = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        devices = subprocess.CompletedProcess(
            [], 1, stdout="", stderr="GPU query timed out"
        )
    if devices.returncode != 0:
        reason = "resource_sampling_failed"
    try:
        memory = sum(
            int(row.split(",")[1].strip())
            for row in devices.stdout.splitlines()
            if row.split(",")[0].strip() in {str(pid) for pid in members}
        )
    except (ValueError, IndexError):
        reason = "resource_sampling_failed"
        memory = 0
    peak_gpu = max(peak_gpu, memory * 1024**2)
    if reason is None:
        wall_start = start
        wall_reason = "wall_time_limit_exceeded"
        if args.per_fit:
            journal = args.out / "result.json"
            if journal.exists():
                try:
                    value = json.loads(journal.read_text())
                    current = next(
                        (
                            e
                            for e in reversed(value.get("attempts", []))
                            if e.get("status") == "running"
                        ),
                        None,
                    )
                    if current is not None:
                        identity = (current["name"], len(value["attempts"]))
                        if identity != active_fit:
                            active_fit, fit_started = identity, time.monotonic()
                    elif active_fit is not None:
                        # The final diagnostics get a separate bounded interval.
                        active_fit, fit_started = None, time.monotonic()
                except json.JSONDecodeError:
                    pass  # Atomic journal rename can race an open; retry next sample.
            wall_start, wall_reason = fit_started, "per_fit_wall_limit_exceeded"
        if time.monotonic() - wall_start > args.hours * 3600:
            reason = wall_reason
        elif peak_rss > args.rss_gib * 1024**3:
            reason = "host_rss_budget_exceeded"
        elif peak_gpu > args.gpu_gib * 1024**3:
            reason = "device_allocation_budget_exceeded"
    if reason:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        break
    time.sleep(2)
record = dict(
    command=command,
    exit_code=child.wait(),
    status=reason or ("completed" if child.returncode == 0 else "failed"),
    wall_seconds=time.monotonic() - start,
    host_peak_gib=peak_rss / 1024**3,
    sampled_gpu_peak_gib=peak_gpu / 1024**3,
    limits=dict(
        hours=args.hours, host_gib=args.rss_gib, allocated_gpu_gib=args.gpu_gib
    ),
    gpu_sampling_seconds=2,
    memory_scope="Sum RSS and allocated GPU memory across the owned process group; RSS shared pages can be counted twice",
    wall_scope="Each journaled fit; completed fits are restored on resume"
    if args.per_fit
    else "Whole process (one scale-family fit)",
)
(args.out / "resource.json").write_text(json.dumps(record, indent=2) + "\n")
result = args.out / "result.json"
if reason and result.exists():
    value = json.loads(result.read_text())
    value["status"] = reason
    for attempt in value.get("attempts", []):
        if attempt.get("status") == "running":
            attempt["status"] = reason
    result.write_text(json.dumps(value, indent=2) + "\n")
raise SystemExit(0 if child.returncode == 0 and reason is None else 1)
