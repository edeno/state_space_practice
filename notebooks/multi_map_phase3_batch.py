"""Run the frozen bounded pilot in fresh processes; retain process failures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

from state_space_practice.simulate.recurrence_mechanisms import SCENARIOS


def tasks(role):
    if role == "final":
        return [(s, seed, []) for seed in range(1400, 1406) for s in SCENARIOS]
    if role == "validation":
        return [
            (s, 1300 + i, [])
            for i, s in enumerate(
                (
                    "static_directional",
                    "return",
                    "drift",
                    "directional_learning",
                    "local_independent",
                    "shared_noise",
                )
            )
        ]
    if role == "strict":
        return [
            ("registration_error", seed, ["--matching-threshold", "0.98"])
            for seed in range(1400, 1406)
        ]
    if role == "clean":
        return [
            ("markov_oracle", seed, ["--bins", "1000", "--clean-observations"])
            for seed in range(1400, 1406)
        ]
    return [
        ("return", 1400, []),
        ("markov_oracle", 1400, ["--bins", "1000", "--clean-observations"]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--role",
        choices=("final", "validation", "strict", "clean", "gpu"),
        required=True,
    )
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    specifications = tasks(args.role)
    sources = (
        sorted(Path("src").rglob("*.py"))
        + sorted(Path("notebooks").glob("multi_map_*calibration.py"))
        + [
            Path(__file__),
            Path("notebooks/multi_map_mechanism_validation.py"),
            Path("notebooks/multi_map_phase3_j16_smoke.py"),
        ]
    )
    manifest = dict(
        role=args.role,
        source_commit=Path("SOURCE_COMMIT").read_text().strip()
        if Path("SOURCE_COMMIT").exists()
        else None,
        worker=args.worker,
        workers=args.workers,
        tasks=specifications,
        host=platform.node(),
        python=sys.version,
        affinity=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        source_hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
        process_results=[],
        gpu_samples_mib=[],
    )
    path = args.output / f"{args.role}-worker-{args.worker}.json"

    def save():
        path.write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    for index, (scenario, seed, extra) in enumerate(specifications):
        if index % args.workers != args.worker:
            continue
        stem = f"{args.role}-{scenario}-{seed}"
        command = [
            sys.executable,
            "notebooks/multi_map_mechanism_validation.py",
            "--scenario",
            scenario,
            "--seed",
            str(seed),
            "--output",
            str(args.output / f"{stem}.json"),
            *extra,
        ]
        stop = threading.Event()
        readings = []

        def sample_gpu():
            while not stop.is_set():
                value = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={args.gpu_index}",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                )
                if value.returncode == 0:
                    readings.append(int(value.stdout.strip()))
                stop.wait(2)

        thread = threading.Thread(target=sample_gpu)
        if args.gpu_index is not None:
            thread.start()
        started = time.perf_counter()
        with (args.output / f"{stem}.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        stop.set()
        if args.gpu_index is not None:
            thread.join()
        entry = dict(
            scenario=scenario,
            seed=seed,
            returncode=result.returncode,
            seconds=time.perf_counter() - started,
            command=command,
            peak_gpu_mib=max(readings) if readings else None,
            gpu_budget_pass=max(readings) <= 24576 if readings else None,
        )
        manifest["process_results"].append(entry)
        save()
        print(json.dumps(entry), flush=True)
    manifest["source_changed_during_run"] = any(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest
        for p, digest in manifest["source_hashes"].items()
    )
    manifest["output_bytes"] = sum(p.stat().st_size for p in args.output.glob("*"))
    save()


if __name__ == "__main__":
    main()
