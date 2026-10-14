"""Run frozen manifest jobs in isolated resource-monitored processes on breeze."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--manifest", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--gpus", default="0,2,3,4,5,6,7,8,9")
p.add_argument("--runner", default="notebooks/multi_map_phase3_scale.py")
a = p.parse_args()
manifest = json.loads(a.manifest.read_text())
jobs = manifest["jobs"]
a.out.mkdir(parents=True, exist_ok=True)
source = {}
for directory in ("src/state_space_practice", "notebooks", "scripts"):
    for file in sorted(Path(directory).rglob("*.py")):
        if "__pycache__" not in file.parts:
            source[str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
source_hash = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
receipt = dict(
    source_sha256=source_hash,
    files=source,
    manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
    started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    python=sys.executable,
)
(a.out / "execution-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def worker(gpu, assigned):
    for job in assigned:
        runner = job.get("runner", a.runner)
        folder = a.out / job["name"]
        folder.mkdir(exist_ok=True)
        record = dict(
            job=job,
            source_sha256=source_hash,
            manifest_sha256=receipt["manifest_sha256"],
            gpu=gpu,
            status="running",
        )
        (folder / "job-receipt.json").write_text(json.dumps(record, indent=2) + "\n")
        command = [
            sys.executable,
            "scripts/phase3_resource_monitor.py",
            "--out",
            str(folder),
            "--hours",
            str(job.get("hours", 4)),
            "--rss-gib",
            str(job.get("host_gib", 64)),
            "--gpu-gib",
            str(job.get("gpu_gib", 24)),
            "--",
            sys.executable,
            runner,
            "--out",
            str(folder if "scale" in runner else folder / "result.json"),
            *job["args"],
        ]
        env = os.environ | dict(
            CUDA_VISIBLE_DEVICES=str(gpu),
            XLA_PYTHON_CLIENT_PREALLOCATE="false",
            JAX_ENABLE_X64="true",
            PYTHONPATH="src:notebooks",
            LOKY_MAX_CPU_COUNT="8",
            JAX_COMPILATION_CACHE_DIR=str(a.out / "jax-compilation-cache"),
            JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
        )
        if "extended" in runner:
            command.insert(command.index("--"), "--per-fit")
        segments = []
        for segment in range(128):
            with (folder / f"run-{segment:03}.log").open("w") as log:
                completed = subprocess.run(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT
                )
            resource_file = folder / "resource.json"
            resource = (
                json.loads(resource_file.read_text()) if resource_file.exists() else {}
            )
            segments.append(resource)
            (folder / "resource-segments.json").write_text(
                json.dumps(segments, indent=2) + "\n"
            )
            if (
                resource.get("status") != "per_fit_wall_limit_exceeded"
                or "extended" not in runner
            ):
                break
            result_path = folder / "result.json"
            result = json.loads(result_path.read_text())
            if not any(
                e.get("status") == "per_fit_wall_limit_exceeded"
                for e in result.get("attempts", [])
            ):
                break
            result_path.write_text(json.dumps(result, indent=2) + "\n")
            if "--resume" not in command:
                command.append("--resume")
        else:
            raise RuntimeError(
                "Reference resume failed to make bounded progress after 128 segments"
            )
        record.update(
            status="completed"
            if completed.returncode == 0 and resource.get("status") == "completed"
            else "failed_or_capped",
            exit_code=completed.returncode,
        )
        result_path = folder / "result.json"
        if result_path.exists():
            record["result_sha256"] = hashlib.sha256(
                result_path.read_bytes()
            ).hexdigest()
        (folder / "job-receipt.json").write_text(json.dumps(record, indent=2) + "\n")


gpus = [int(x) for x in a.gpus.split(",")]
with ThreadPoolExecutor(len(gpus)) as executor:
    futures = [
        executor.submit(worker, gpu, jobs[i :: len(gpus)]) for i, gpu in enumerate(gpus)
    ]
    for future in futures:
        future.result()
