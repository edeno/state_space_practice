"""Run an explicitly bounded Phase 3 stage against an unchanged source freeze.

One monitored recording runs at a time. The old per-arm retry queue is deliberately
not used: a timeout preserves the journal and stops this stage.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_inventory(root):
    files = {}
    for directory in ("src/state_space_practice", "notebooks", "scripts"):
        for path in sorted((root / directory).rglob("*.py")):
            if "__pycache__" not in path.parts:
                files[str(path.relative_to(root))] = sha256(path)
    if not files:
        raise ValueError("The frozen source inventory is empty")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return digest, files


def resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def frozen_protocol(root):
    def literal(node):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dict"
            and not node.args
            and all(keyword.arg is not None for keyword in node.keywords)
        ):
            return {keyword.arg: literal(keyword.value) for keyword in node.keywords}
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            if node.func.id == "range":
                return range(*(ast.literal_eval(argument) for argument in node.args))
            if node.func.id == "list" and len(node.args) == 1:
                return list(literal(node.args[0]))
        return ast.literal_eval(node)

    tree = ast.parse((root / "notebooks/multi_map_phase3_extended.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "PROTOCOL"
            for target in node.targets
        ):
            return literal(node.value)
    raise ValueError("The frozen reference protocol declaration is missing")


def expected_arms(protocol):
    names = {
        f"static_k{k}_p{p}_start{s}"
        for k in protocol["k"]
        for p in protocol["penalties"]
        for s in protocol["starts"]
    }
    names.update(f"persistence_initialization_{p}" for p in (0.9, 0.999))
    names.update(f"selected_static_k{k}" for k in protocol["k"])
    names.update(f"visit_k{k}" for k in protocol["k"])
    names.update(
        f"static_heading_h2_p{p}_start{s}"
        for p in protocol["penalties"]
        for s in protocol["starts"]
    )
    names.update(
        (
            "nondirectional_static_diagnostic",
            "visit_initial_covariates",
            "local_independent",
            "local_learned_group",
            "local_history",
            "trial_patterns_count_adapter_k1",
            "trial_patterns_count_adapter_k2",
            "local_gamma_q0.0",
            "local_gamma_q0.1",
        )
    )
    names.update(f"uncertain_static_k{k}" for k in protocol["k"])
    names.update(
        f"joint_k{k}_{kind}_q{q}_{clock}"
        for k in protocol["k"]
        for kind in protocol["field_kinds"]
        for q in protocol["q"]
        for clock in protocol["clock"]
    )
    names.update(
        f"native_ou_gain_k{k}_tau{tau}_sigma{sigma}"
        for k in (1, 2)
        for tau, sigma in ((3.0, 0.3), (3.0, 0.6), (10.0, 0.3), (10.0, 0.6))
    )
    names.update(
        f"ou_shared_gain_k{k}_block{block}_tau{tau}_sigma{sigma}"
        for k in (1, 2)
        for block in (2.0, 8.0)
        for tau, sigma in ((3.0, 0.3), (3.0, 0.6), (10.0, 0.3), (10.0, 0.6))
    )
    return names


def validate_full_recording(path, config, protocol, *, allow_resume=False):
    result = json.loads(path.read_text())
    runtime_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    attempts = result.get("attempts", [])
    names = [attempt["name"] for attempt in attempts]
    latest = {attempt["name"]: attempt for attempt in attempts}
    terminal_statuses = {"fit", "qualified", "unresolved", "failed"}
    if allow_resume:
        terminal_statuses.add("per_fit_wall_limit_exceeded")
    fields = (
        "daily_decomposition",
        "retrospective_chronology",
        "filtered_chronology",
        "target_mutation_control",
        "selected_arms",
        "recording_decision",
        "selected_repertoire_seed_agreement",
    )
    ordinary_config = {
        key: value
        for key, value in config.items()
        if key
        not in (
            "evaluation_role",
            "case_name",
            "block_seconds",
            "registration_null",
            "matching_threshold",
            "disconnected_cells",
        )
    }
    if (
        result.get("status") != "executed"
        or result.get("evaluation_role") != config["evaluation_role"]
        or result.get("case_name") != config["case_name"]
        or result.get("runtime_config_sha256") != runtime_hash
        or result.get("jax_enable_x64") is not True
        or result.get("protocol") != protocol
        or result.get("requested_arms") is not None
        or set(names) != expected_arms(protocol)
        or (not allow_resume and len(names) != len(set(names)))
        or any(
            attempt.get("status") not in terminal_statuses
            for attempt in latest.values()
        )
        or any(
            result.get("config", {}).get(key) != value
            for key, value in ordinary_config.items()
        )
        or not all(field in result for field in fields)
    ):
        raise ValueError("The result is not a complete, matching frozen recording")
    return result


def load_manifest(path, root):
    manifest = json.loads(path.read_text())
    manifest["_manifest_directory"] = str(path.resolve().parent)
    manifest["_manifest_sha256"] = sha256(path)
    manifest["_protocol"] = frozen_protocol(root)
    digest, inventory = source_inventory(root)
    if digest != manifest["source_sha256"]:
        raise ValueError("The frozen source inventory differs from the declaration")
    parent_path = resolve(path.resolve().parent, manifest["parent_manifest_path"])
    if sha256(parent_path) != manifest["parent_manifest_sha256"]:
        raise ValueError("Parent manifest checksum mismatch")
    parent = json.loads(parent_path.read_text())
    names = [job["name"] for job in manifest["jobs"]]
    if len(names) != len(set(names)) or not names:
        raise ValueError("A stage must declare unique, nonempty job names")
    kind = manifest["kind"]
    for job in manifest["jobs"]:
        name = job["name"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Job names must be simple folder names")
        if job.get("runner", "notebooks/multi_map_phase3_extended.py") != (
            "notebooks/multi_map_phase3_extended.py"
        ):
            raise ValueError("Stages must use the full frozen reference runner")
        if len(job["args"]) != 2 or job["args"][0] != "--config":
            raise ValueError("Stage jobs must use the complete declared configuration")
        config_path = resolve(
            root if kind == "pilot" else path.resolve().parent, job["args"][1]
        )
        config = json.loads(config_path.read_text())
        if kind == "pilot":
            if job not in parent["jobs"]:
                raise ValueError("Pilot job differs from its original parent job")
            if config != job["config"]:
                raise ValueError("Pilot configuration differs from the parent job")
        elif kind == "canary":
            if (
                job.get("role") != "validation"
                or config.get("evaluation_role") != "validation"
                or config.get("seed") not in (2100, 2101)
                or config["seed"] != job["seed"]
                or sha256(config_path) != manifest["config_sha256"][name]
            ):
                raise ValueError(
                    "Canaries require pinned validation-role configurations"
                )
        else:
            raise ValueError("Stage kind must be canary or pilot")
    return manifest, inventory


def numerical_gate(manifest):
    base = Path(manifest["_manifest_directory"])
    path = resolve(base, manifest["numerical_gate_receipt_path"])
    if sha256(path) != manifest["numerical_gate_receipt_sha256"]:
        raise ValueError("Numerical gate receipt checksum mismatch")
    gate = json.loads(path.read_text())
    if (
        gate.get("schema") != "phase3-staged-numerical-gate-v1"
        or gate.get("evaluation_role") != "validation"
        or gate.get("seed") not in (2100, 2101)
        or gate.get("source_sha256") != manifest["source_sha256"]
    ):
        raise ValueError(
            "Numerical gate requires matching-source validation provenance"
        )
    result_path = resolve(path.parent, gate["result_path"])
    if sha256(result_path) != gate["result_sha256"]:
        raise ValueError("Numerical result checksum mismatch")
    result = json.loads(result_path.read_text())
    grid = {
        (entry.get("draws"), entry.get("mc_seed"), entry.get("fold"))
        for entry in result.get("attempts", [])
    }
    expected_grid = {
        (draws, seed, fold)
        for draws in (512, 2048, 8192)
        for seed in (71, 83)
        for fold in (0, 1)
    }
    expected_fixture = dict(
        neurons=6,
        spatial_rank=8,
        k=3,
        train_bins=9600,
        q=0.02,
        clock="elapsed",
        map_specific=True,
    )
    if (
        result.get("schema") != "phase3-largest-joint-budget-v3"
        or result.get("status") != "executed"
        or result.get("qualified") is not True
        or result.get("base_converged") is not True
        or result.get("expected_predictions") != 12
        or len(result.get("attempts", [])) != 12
        or grid != expected_grid
        or result.get("config") != expected_fixture
        or not all(
            a.get("status") == "executed" and a.get("resolved")
            for a in result.get("attempts", [])
        )
        or len(result.get("folds", [])) != 2
        or not all(f.get("qualified") for f in result.get("folds", []))
    ):
        raise ValueError("The largest joint numerical qualification remains unmet")
    return dict(receipt_sha256=sha256(path), result_sha256=sha256(result_path))


def pilot_projection(manifest):
    path = resolve(
        Path(manifest["_manifest_directory"]), manifest["timing_receipt_path"]
    )
    if sha256(path) != manifest["timing_receipt_sha256"]:
        raise ValueError("Canary timing receipt checksum mismatch")
    receipt = json.loads(path.read_text())
    if (
        receipt["status"] != "completed"
        or receipt["source_sha256"] != manifest["source_sha256"]
    ):
        raise ValueError(
            "Pilot timing requires a completed, matching-source canary stage"
        )
    timings = {}
    for job in receipt["jobs"]:
        group = job.get("timing_group")
        if group not in ("positive", "null"):
            continue
        seconds = job["wall_seconds"]
        if (
            job["status"] != "completed"
            or not job.get("whole_record_verified")
            or job.get("resumed_existing")
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError("Pilot timing cannot use failed or incomplete recordings")
        timings[group] = max(timings.get(group, 0), seconds)
    if set(timings) != {"positive", "null"}:
        raise ValueError("Both complete positive and null timing canaries are required")
    if (
        len(manifest["jobs"]) != 24
        or sum(job["case"] == "balanced-positive" for job in manifest["jobs"]) != 6
    ):
        raise ValueError(
            "The pilot projection covers exactly six positives and eighteen controls"
        )
    return dict(
        positive_seconds=timings["positive"],
        null_seconds=timings["null"],
        safety_factor=1.5,
        projected_seconds=1.5 * (6 * timings["positive"] + 18 * timings["null"]),
        scope="Sequential complete-record service time, including scoring and diagnostics",
    )


@contextmanager
def lease(path):
    """Hold one shared source-root lease; opening a contender never truncates it."""
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Another staged dispatcher holds the source-root lease"
            ) from error
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(dict(pid=os.getpid())) + "\n")
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def process_snapshot():
    rows = subprocess.check_output(
        ["ps", "-eo", "pid=,ppid=,pgid=,uid=,stat=,lstart="], text=True
    )
    return {
        int(values[0]): dict(
            parent=int(values[1]),
            group=int(values[2]),
            uid=int(values[3]),
            state=values[4],
            identity=values[5],
        )
        for row in rows.splitlines()
        if (values := row.split(maxsplit=5))
    }


def descendant_identities(processes, pid):
    """Kill owned descendants across sessions; verify live work did not survive."""
    owned = {pid}
    while True:
        expanded = owned | {
            child
            for child, value in processes.items()
            if value["parent"] in owned and value["uid"] == os.getuid()
        }
        if expanded == owned:
            break
        owned = expanded
    return {
        child: value["identity"]
        for child, value in processes.items()
        if child in owned and value["uid"] == os.getuid()
    }


def stop_owned_tree(pid, captured=None):
    """Terminate captured identities even after their session leader has exited."""
    identities = dict(captured or {})
    identities.update(descendant_identities(process_snapshot(), pid))
    for sig in (signal.SIGTERM, signal.SIGKILL):
        current = process_snapshot()
        targets = {
            child
            for child, value in current.items()
            if value["uid"] == os.getuid()
            and identities.get(child) == value["identity"]
        }
        # Signal exact descendant identities, including the monitor's separate
        # fit session; never sweep unrelated members of a process group.
        for child in sorted(targets, reverse=True):
            try:
                os.kill(child, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(0.1)
    deadline = time.monotonic() + 2
    while True:
        current = process_snapshot()
        live = [
            child
            for child, value in current.items()
            if value["uid"] == os.getuid()
            and identities.get(child) == value["identity"]
            and not value["state"].startswith("Z")
        ]
        if not live:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Owned descendants survived the deadline: {live}")
        time.sleep(0.05)


def enforce_thread_affinity(captured, cpus, snapshot, *, proc_root=Path("/proc")):
    """Reapply the CPU restriction to helper threads that widen inherited masks."""
    checked = adjusted = 0
    for pid, identity in captured.items():
        current = snapshot.get(pid, {})
        if current.get("uid") != os.getuid() or current.get("identity") != identity:
            continue
        try:
            tasks = list((proc_root / str(pid) / "task").iterdir())
        except (FileNotFoundError, ProcessLookupError):
            continue
        for task in tasks:
            try:
                tid = int(task.name)
                mask = os.sched_getaffinity(tid)
                checked += 1
                if not mask <= cpus:
                    os.sched_setaffinity(tid, cpus)
                    adjusted += 1
                    if not os.sched_getaffinity(tid) <= cpus:
                        raise RuntimeError(
                            f"Owned thread {tid} remains outside the CPU restriction"
                        )
            except (FileNotFoundError, ProcessLookupError):
                continue  # Threads can end between task enumeration and affinity calls.
    return checked, adjusted


def run_command(command, *, root, environment, cpus, seconds, log):
    """Set affinity before Python/JAX startup and enforce an outer hard deadline."""
    started = time.monotonic()
    subreaper = sys.platform == "linux"
    if subreaper and ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Could not enable owned orphan adoption")
    # A preexec_fn forks the (possibly multithreaded) controller; instead a
    # trampoline sets the mask and execs, so the worker starts restricted.
    launch = (
        [
            sys.executable,
            "-c",
            "import os, sys; os.sched_setaffinity(0, {int(c) for c in "
            "sys.argv[1].split(',')}); os.execvp(sys.argv[2], sys.argv[2:])",
            ",".join(str(c) for c in sorted(cpus)),
            *command,
        ]
        if sys.platform == "linux"
        else command  # Non-Linux runs are watchdog tests; the receipt records it.
    )
    with log.open("w") as handle:
        child = subprocess.Popen(
            launch,
            cwd=root,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        captured = {}
        affinity = dict(
            platform=sys.platform,
            cpu_list=sorted(cpus),
            checked_threads=0,
            adjusted_threads=0,
            maximum_poll_interval_seconds=0.5,
            scope="Periodic owned-thread enforcement; helper threads may widen masks between checks",
        )
        try:
            while True:
                snapshot = process_snapshot()
                captured.update(descendant_identities(snapshot, child.pid))
                if subreaper:
                    adopted = descendant_identities(snapshot, os.getpid())
                    adopted.pop(os.getpid(), None)
                    captured.update(adopted)
                    checked, adjusted = enforce_thread_affinity(
                        captured, cpus, snapshot
                    )
                    affinity["checked_threads"] += checked
                    affinity["adjusted_threads"] += adjusted
                code = child.poll()
                if code is not None:
                    stop_owned_tree(child.pid, captured)
                    return code, time.monotonic() - started, False
                remaining = seconds - (time.monotonic() - started)
                if remaining <= 0:
                    stop_owned_tree(child.pid, captured)
                    child.wait(timeout=10)
                    return child.returncode, time.monotonic() - started, True
                time.sleep(
                    min(0.05 if time.monotonic() - started < 1 else 0.5, remaining)
                )
        except BaseException:
            stop_owned_tree(child.pid, captured)
            child.wait(timeout=10)
            raise
        finally:
            write_receipt(log.with_name("thread-affinity.json"), affinity)


def write_receipt(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def execute_stage(
    manifest,
    *,
    root,
    out,
    stage_seconds,
    record_seconds,
    cpus,
    gpu,
    resume_existing=False,
    run=run_command,
):
    """Never dispatch another recording after a cap, failure or interruption."""
    stage_ceiling = (24 if manifest["kind"] == "pilot" else 4) * 3600
    if not 0 < stage_seconds <= stage_ceiling or not 0 < record_seconds <= 2 * 3600:
        raise ValueError("Stage/record budgets exceed the declared staged ceilings")
    if (out / "stage-receipt.json").exists():
        raise ValueError(
            "This stage already ran; its terminal receipt will not be overwritten"
        )
    gate = numerical_gate(manifest) if manifest["kind"] == "pilot" else None
    projection = pilot_projection(manifest) if manifest["kind"] == "pilot" else None
    if projection and projection["projected_seconds"] > stage_seconds:
        raise ValueError("Conservative pilot projection exceeds the total stage budget")
    out.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        stage_name=manifest["stage_name"],
        kind=manifest["kind"],
        source_sha256=manifest["source_sha256"],
        wrapper_sha256=sha256(__file__),
        manifest_sha256=manifest.get("_manifest_sha256"),
        parent_manifest_sha256=manifest["parent_manifest_sha256"],
        stage_limit_seconds=stage_seconds,
        record_limit_seconds=record_seconds,
        cpu_list=sorted(cpus),
        concurrent_fit_processes=1,
        gpu=gpu,
        projection=projection,
        numerical_gate=gate,
        status="running",
        jobs=[],
        reforecasts=[],
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    path = out / "stage-receipt.json"
    started = time.monotonic()
    environment = os.environ | dict(
        CUDA_VISIBLE_DEVICES=str(gpu),
        JAX_ENABLE_X64="true",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        LOKY_MAX_CPU_COUNT="8",
        PYTHONPATH="src:notebooks",
        JAX_COMPILATION_CACHE_DIR=str(out / "jax-compilation-cache"),
        JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
    )
    write_receipt(path, receipt)
    try:
        for job in manifest["jobs"]:
            remaining = stage_seconds - (time.monotonic() - started)
            if remaining <= 0:
                receipt["status"] = "stage_wall_budget_exceeded"
                break
            folder = out / job["name"]
            existing = (folder / "result.json").exists()
            if existing and manifest["kind"] == "canary":
                raise ValueError(
                    "Timing canaries must start cold without an existing journal"
                )
            if existing and not resume_existing:
                raise ValueError(
                    "An existing partial journal requires --resume-existing"
                )
            folder.mkdir(exist_ok=True)
            limit = min(record_seconds, remaining, job.get("hours", 4) * 3600)
            config_args = (
                job["args"]
                if manifest["kind"] == "pilot"
                else [
                    "--config",
                    str(resolve(Path(manifest["_manifest_directory"]), job["args"][1])),
                ]
            )
            command = [
                sys.executable,
                "scripts/phase3_resource_monitor.py",
                "--out",
                str(folder),
                "--hours",
                str(limit / 3600),
                "--rss-gib",
                str(min(64, job.get("host_gib", 64))),
                "--gpu-gib",
                str(job.get("gpu_gib", 24)),
                "--",
                sys.executable,
                "notebooks/multi_map_phase3_extended.py",
                "--out",
                str(folder / "result.json"),
                *config_args,
                *(["--resume"] if existing else []),
            ]
            record = dict(
                job=job,
                name=job["name"],
                status="running",
                command=command,
                timing_group=manifest.get("timing_groups", {}).get(job["name"]),
                source_sha256=manifest["source_sha256"],
                resumed_existing=existing,
                wall_scope="Whole recording, including every fit, score and diagnostics",
            )
            receipt["jobs"].append(record)
            write_receipt(path, receipt)
            code, elapsed, capped = run(
                command,
                root=root,
                environment=environment,
                cpus=cpus,
                seconds=limit,
                log=folder / "run.log",
            )
            resource_path = folder / "resource.json"
            resource = (
                json.loads(resource_path.read_text()) if resource_path.exists() else {}
            )
            if capped or resource.get("status") == "wall_time_limit_exceeded":
                status = (
                    "stage_wall_budget_exceeded"
                    if remaining <= record_seconds
                    else "record_wall_budget_exceeded"
                )
            else:
                status = (
                    "completed"
                    if code == 0 and resource.get("status") == "completed"
                    else "failed_or_capped"
                )
            if status == "completed":
                config_path = resolve(
                    root
                    if manifest["kind"] == "pilot"
                    else Path(manifest["_manifest_directory"]),
                    job["args"][1],
                )
                try:
                    validate_full_recording(
                        folder / "result.json",
                        json.loads(config_path.read_text()),
                        manifest["_protocol"],
                        allow_resume=existing,
                    )
                    record["whole_record_verified"] = True
                except (ValueError, KeyError, FileNotFoundError) as error:
                    status = "incomplete_or_mismatched_result"
                    record["error"] = str(error)
            record.update(
                status=status,
                wall_seconds=elapsed,
                exit_code=code,
                resource_status=resource.get("status"),
                operational_interruption=status.endswith("wall_budget_exceeded"),
            )
            affinity_path = folder / "thread-affinity.json"
            if affinity_path.exists():
                record["thread_affinity"] = json.loads(affinity_path.read_text())
            if (folder / "result.json").exists():
                record["result_sha256"] = sha256(folder / "result.json")
            write_receipt(folder / "staged-job-receipt.json", record)
            if status != "completed":
                receipt["status"] = status
                break
            if projection and len(receipt["jobs"]) % 2 == 0:
                observed = dict(
                    positive=projection["positive_seconds"],
                    null=projection["null_seconds"],
                )
                expected = 0
                for completed in receipt["jobs"]:
                    group = (
                        "positive"
                        if completed["job"]["case"] == "balanced-positive"
                        else "null"
                    )
                    expected += 1.5 * projection[f"{group}_seconds"]
                    observed[group] = max(observed[group], completed["wall_seconds"])
                unfinished = manifest["jobs"][len(receipt["jobs"]) :]
                remaining_projection = 1.5 * sum(
                    observed[
                        "positive" if pending["case"] == "balanced-positive" else "null"
                    ]
                    for pending in unfinished
                )
                elapsed_stage = time.monotonic() - started
                forecast = dict(
                    after_completed_records=len(receipt["jobs"]),
                    elapsed_seconds=elapsed_stage,
                    expected_elapsed_seconds=expected,
                    projected_total_seconds=elapsed_stage + remaining_projection,
                )
                receipt["reforecasts"].append(forecast)
                if elapsed_stage > 1.25 * expected:
                    receipt["status"] = "timing_projection_overrun"
                    break
                if forecast["projected_total_seconds"] > stage_seconds:
                    receipt["status"] = "timing_projection_exceeds_stage_budget"
                    break
                write_receipt(path, receipt)
        else:
            receipt["status"] = "completed"
    except BaseException:
        receipt["status"] = "administrative_interruption"
        if receipt["jobs"] and receipt["jobs"][-1]["status"] == "running":
            receipt["jobs"][-1].update(
                status="administrative_interruption", operational_interruption=True
            )
            write_receipt(
                out / receipt["jobs"][-1]["name"] / "staged-job-receipt.json",
                receipt["jobs"][-1],
            )
        raise
    finally:
        receipt["elapsed_seconds"] = time.monotonic() - started
        write_receipt(path, receipt)
    return receipt


def cpu_list(value):
    cpus = set()
    for item in value.split(","):
        bounds = item.split("-")
        cpus.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    if not cpus or len(cpus) > 8 or min(cpus) < 0:
        raise argparse.ArgumentTypeError(
            "Choose between one and eight nonnegative CPUs"
        )
    return cpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-list", type=cpu_list, default=cpu_list("88-95"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--stage-hours", type=float, required=True)
    parser.add_argument("--record-hours", type=float, default=2)
    parser.add_argument("--resume-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all(
        math.isfinite(v) and v > 0 for v in (args.stage_hours, args.record_hours)
    ):
        parser.error("Time budgets must be finite and positive")
    root = args.source_root.resolve()
    manifest, inventory = load_manifest(args.manifest, root)
    if args.dry_run:
        stage_ceiling = 24 if manifest["kind"] == "pilot" else 4
        if args.stage_hours > stage_ceiling or args.record_hours > 2:
            raise ValueError("Stage/record budgets exceed the declared staged ceilings")
        gate = numerical_gate(manifest) if manifest["kind"] == "pilot" else None
        projection = pilot_projection(manifest) if manifest["kind"] == "pilot" else None
        if projection and projection["projected_seconds"] > args.stage_hours * 3600:
            raise ValueError(
                "Conservative pilot projection exceeds the total stage budget"
            )
        print(
            json.dumps(
                dict(
                    stage=manifest["stage_name"],
                    jobs=len(manifest["jobs"]),
                    source_files=len(inventory),
                    concurrent_fit_processes=1,
                    cpu_list=sorted(args.cpu_list),
                    stage_hours=args.stage_hours,
                    record_hours=args.record_hours,
                    projection=projection,
                    numerical_gate=gate,
                ),
                indent=2,
            )
        )
        return
    if not hasattr(os, "sched_setaffinity"):
        parser.error(
            "Execution requires Linux CPU affinity; dry-run is read-only elsewhere"
        )
    if not args.cpu_list <= os.sched_getaffinity(0):
        parser.error("Requested CPUs are outside this process's allowed affinity")

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt("Administrative termination requested")

    signal.signal(signal.SIGTERM, interrupted)
    with lease(root.parent / f".phase3-staged-{root.name}.lock"):
        receipt = execute_stage(
            manifest,
            root=root,
            out=args.out.resolve(),
            stage_seconds=args.stage_hours * 3600,
            record_seconds=args.record_hours * 3600,
            cpus=args.cpu_list,
            gpu=args.gpu,
            resume_existing=args.resume_existing,
        )
    raise SystemExit(0 if receipt["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
