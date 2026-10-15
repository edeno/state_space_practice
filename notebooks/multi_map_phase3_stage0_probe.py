"""Bounded validation-only diagnosis; never dispatch the full numerical sweep.

The controller uses subprocess deadlines so a stalled JAX operation is interruptible.
Numerical workers call the existing fit/predict methods and instrument their helpers;
the objective, priors, likelihood, tolerances and acceptance rules are unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA = "phase3-stage0-training-diagnosis-v1"
LADDER = (150, 300, 600)
MAX_PROBE_SECONDS = 1200
MAX_TOTAL_SECONDS = 3600
RETAINED_FAILURE_SHA = (
    "47f11a69bd96465a7b182293f3db2403cd6e113115db0b70b392d1eaf05607cc"
)


def save(path: Path, result: dict[str, Any]) -> None:
    def finite(value):
        if isinstance(value, dict):
            return {key: finite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [finite(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(finite(result), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_hashes(root: Path) -> dict[str, str]:
    files = sorted((root / "src/state_space_practice").rglob("*.py"))
    files += [root / "notebooks/multi_map_mechanism_validation.py"]
    hashes = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    hashes["__stage0_tooling__/multi_map_phase3_stage0_probe.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return hashes


def stalled(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    """Operational stop only; it never converts a failed fit into a pass."""
    before, after = previous.get("optimizer"), current.get("optimizer")
    if not before or not after:
        return False
    keys = ("objective", "max_gradient")
    if any(row.get(key) is None for row in (before, after) for key in keys):
        return False
    relative_improvement = (before["objective"] - after["objective"]) / max(
        1.0, abs(before["objective"])
    )
    return bool(
        after["max_gradient"] >= 0.9 * before["max_gradient"]
        and relative_improvement <= 1e-8
    )


def run_capped(
    command: list[str], *, log: Path, seconds: float, env: dict[str, str]
) -> dict[str, Any]:
    """Keep workers visible to the outer monitor; clean only verified descendants."""
    if seconds <= 0:
        return {"status": "not_started", "reason": "total_wall_budget_exhausted"}
    process_table()  # Fail closed before launch when inspection is unavailable.
    started = time.monotonic()
    with log.open("wb") as stream:
        child = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            # The frozen monitor samples the controller's group. A new worker
            # session would hide its RSS/GPU allocations from that monitor.
            start_new_session=False,
        )
        owned = {}
        cleanup = None
        try:
            initial = process_table()
            if child.pid in initial:
                owned[child.pid] = initial[child.pid]
                refresh_descendants(owned, initial)
            while child.poll() is None:
                table = process_table()
                if not owned and child.pid in table:
                    owned[child.pid] = table[child.pid]
                refresh_descendants(owned, table)
                remaining = seconds - (time.monotonic() - started)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, seconds)
                try:
                    child.wait(timeout=min(0.25, remaining))
                except subprocess.TimeoutExpired:
                    continue
            exit_code = child.returncode
            status = "finished" if exit_code == 0 else "process_failed"
        except subprocess.TimeoutExpired:
            status = "wall_timeout"
        except BaseException as error:
            status = "controller_interrupted"
            interruption = f"{type(error).__name__}: {error}"
        finally:
            cleanup = cleanup_descendants(owned, child)
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                cleanup["remaining"] = sorted(set(cleanup["remaining"]) | {child.pid})
            exit_code = child.returncode
    if cleanup["remaining"]:
        status = "descendant_cleanup_failed"
    return dict(
        status=status,
        exit_code=exit_code,
        wall_seconds=time.monotonic() - started,
        wall_budget_seconds=seconds,
        log=str(log),
        cleanup=cleanup,
        interruption=interruption if status == "controller_interrupted" else None,
    )


def process_table() -> dict[int, dict[str, Any]]:
    """Snapshot only the current UID; PID-start identity prevents reused-PID kills."""
    table = {}
    if sys.platform == "linux":
        for directory in Path("/proc").iterdir():
            if not directory.name.isdigit():
                continue
            try:
                uid = directory.stat().st_uid
                if uid != os.getuid():
                    continue
                fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
                table[int(directory.name)] = dict(
                    uid=uid,
                    parent=int(fields[1]),
                    group=int(fields[2]),
                    start=fields[19],
                    zombie=fields[0] == "Z",
                )
            except (OSError, ValueError, IndexError):
                continue
    else:
        # macOS is used for cheap watchdog tests, never Breeze hardware evidence.
        rows = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid=,pgid=,uid=,stat=,lstart="],
            text=True,
            timeout=2,
        )
        for row in rows.splitlines():
            fields = row.split(None, 5)
            if len(fields) == 6 and int(fields[3]) == os.getuid():
                table[int(fields[0])] = dict(
                    uid=int(fields[3]),
                    parent=int(fields[1]),
                    group=int(fields[2]),
                    start=fields[5],
                    zombie=fields[4].startswith("Z"),
                )
    return table


def same_process(old: dict[str, Any], current: dict[str, Any] | None) -> bool:
    return current is not None and (old["uid"], old["start"]) == (
        current["uid"],
        current["start"],
    )


def verify_resource_monitor(source_root: Path, declared: bool) -> bool:
    """Linux launches require the frozen monitor around the inherited group."""
    if sys.platform != "linux":
        return False
    if not declared:
        raise ValueError(
            "Linux Stage0 requires --resource-monitored and the frozen resource monitor"
        )
    current = os.getpid()
    expected = (source_root / "scripts/phase3_resource_monitor.py").resolve()
    for _ in range(6):
        rows = process_table()
        identity = rows.get(current)
        if identity is None:
            break
        parent = identity["parent"]
        try:
            argv = [
                x.decode()
                for x in Path(f"/proc/{parent}/cmdline").read_bytes().split(b"\0")
                if x
            ]
        except OSError:
            break
        if any(
            Path(token).resolve() == expected
            for token in argv
            if "phase3_resource_monitor.py" in token
        ):
            options = argv[: argv.index("--")] if "--" in argv else argv

            def limit(name, default, options=options):
                if name in options:
                    return float(options[options.index(name) + 1])
                equal = next(
                    (item for item in options if item.startswith(name + "=")), None
                )
                return float(equal.split("=", 1)[1]) if equal else default

            if (
                "--per-fit" in options
                or not 0 < limit("--hours", 4) <= 1
                or not 0 < limit("--rss-gib", 64) <= 64
                or not 0 < limit("--gpu-gib", 24) <= 24
                or os.getpgrp() != current
                or parent not in rows
            ):
                raise ValueError(
                    "Monitor must own this inherited group and enforce whole-process <=1h/64GiB/24GiB"
                )
            return True
        current = parent
    raise ValueError(
        "Required frozen resource monitor not found in the owned ancestor chain"
    )


def refresh_descendants(owned: dict[int, Any], table: dict[int, Any]) -> None:
    changed = True
    while changed:
        changed = False
        for pid, row in table.items():
            parent = row["parent"]
            if (
                pid not in owned
                and parent in owned
                and same_process(owned[parent], table.get(parent))
            ):
                owned[pid] = row
                changed = True


def cleanup_descendants(
    owned: dict[int, Any], child: subprocess.Popen
) -> dict[str, Any]:
    """TERM, then KILL stubborn descendants even when the leader has exited."""
    signals = []
    if not owned and child.poll() is None:
        current = process_table().get(child.pid)
        if current is not None:
            owned[child.pid] = current

    def living():
        child.poll()  # Reap the direct child so its zombie is not an active fit.
        table = process_table()
        refresh_descendants(owned, table)
        return {
            pid: row
            for pid, row in owned.items()
            if same_process(row, table.get(pid)) and not table[pid]["zombie"]
        }

    def send(pid: int, identity: dict[str, Any], signum: int) -> None:
        # Refresh immediately before each signal: never signal a reused PID,
        # a different UID, or the supervising controller itself.
        current = process_table().get(pid)
        if pid == os.getpid() or not same_process(identity, current):
            return
        try:
            os.kill(pid, signum)
            signals.append(
                dict(
                    pid=pid,
                    signal=int(signum),
                    uid=identity["uid"],
                    start=identity["start"],
                )
            )
        except ProcessLookupError:
            pass

    def freeze() -> dict[int, Any]:
        # A stopped process cannot fork. Rescan until no unstopped descendant
        # remains, so a child spawned after the last poll is still owned
        # before its parent dies and it is reparented out of the tree.
        stopped: set[int] = set()
        while True:
            alive = living()
            pending = {pid: row for pid, row in alive.items() if pid not in stopped}
            if not pending:
                return alive
            for pid, identity in pending.items():
                send(pid, identity, signal.SIGSTOP)
                stopped.add(pid)

    for signum in (signal.SIGTERM, signal.SIGKILL):
        frozen = freeze()
        for pid, identity in frozen.items():
            send(pid, identity, signum)
        if signum == signal.SIGTERM:
            # Resume so TERM is delivered; survivors stay parents of anything
            # they spawn, so the KILL pass freezes and finds them again.
            for pid, identity in frozen.items():
                send(pid, identity, signal.SIGCONT)
        grace = time.monotonic() + 1
        while living() and time.monotonic() < grace:
            time.sleep(0.05)
    return dict(
        signals=signals,
        remaining=sorted(living()),
        scope="Verified current-UID descendant PID/start identities; includes detached descendants captured before leader exit",
    )


class Instrumentation:
    """Observe the existing helpers without adding objective evaluations."""

    def __init__(self, module: Any, result: dict[str, Any], path: Path):
        self.module, self.result, self.path = module, result, path
        self.originals: dict[str, Any] = {}
        self.last_optimizer: Any = None

    def __enter__(self):
        import numpy as np

        module, result = self.module, self.result
        for name in (
            "minimize",
            "checked_covariance",
            "_mode_value_grad",
            "_mode_hessian",
        ):
            self.originals[name] = getattr(module, name)

        def observed_minimize(fun, *args, **kwargs):
            entry: dict[str, Any] = {"evaluations": [], "accepted_iterations": 0}
            result.setdefault("optimizers", []).append(entry)
            original_callback = kwargs.get("callback")

            def observed_fun(x):
                start = time.monotonic()
                value, gradient = fun(x)
                entry["evaluations"].append(
                    dict(
                        objective=float(value) if np.isfinite(value) else None,
                        max_gradient=float(np.max(np.abs(gradient)))
                        if np.isfinite(gradient).all()
                        else None,
                        seconds=time.monotonic() - start,
                    )
                )
                return value, gradient

            def callback(x):
                entry["accepted_iterations"] += 1
                if entry["accepted_iterations"] % 10 == 0:
                    save(self.path, result)
                if original_callback is not None:
                    return original_callback(x)
                return None

            kwargs["callback"] = callback
            started = time.monotonic()
            answer = self.originals["minimize"](observed_fun, *args, **kwargs)
            self.last_optimizer = answer
            entry.update(
                seconds=time.monotonic() - started,
                success=bool(answer.success),
                status=int(answer.status),
                message=str(answer.message),
                iterations=int(answer.nit),
                function_evaluations=int(answer.nfev),
                objective=float(answer.fun) if np.isfinite(answer.fun) else None,
                max_gradient=float(np.max(np.abs(answer.jac)))
                if np.isfinite(answer.jac).all()
                else None,
            )
            result["optimizer"] = {k: v for k, v in entry.items() if k != "evaluations"}
            save(self.path, result)
            return answer

        def observed_covariance(hessian):
            finite = bool(np.isfinite(hessian).all())
            eigenvalues = (
                np.linalg.eigvalsh((hessian + hessian.T) / 2) if finite else None
            )
            entry = dict(
                coordinates=len(hessian),
                finite=finite,
                eigenvalue_min=float(eigenvalues[0]) if finite else None,
                eigenvalue_max=float(eigenvalues[-1]) if finite else None,
                condition_number=float(eigenvalues[-1] / eigenvalues[0])
                if finite and eigenvalues[0] > 0
                else None,
            )
            result.setdefault("curvature", []).append(entry)
            save(self.path, result)
            started = time.monotonic()
            try:
                covariance = self.originals["checked_covariance"](hessian)
            finally:
                entry["covariance_check_seconds"] = time.monotonic() - started
            if self.last_optimizer is not None:
                gradient = np.asarray(self.last_optimizer.jac)
                step = covariance @ gradient
                entry.update(
                    max_newton_step=float(np.max(np.abs(step))),
                    newton_decrement_squared=float(gradient @ step),
                )
            save(self.path, result)
            return covariance

        def timed(name):
            def evaluate(*args, **kwargs):
                import jax

                started = time.monotonic()
                answer = self.originals[name](*args, **kwargs)
                jax.block_until_ready(answer)
                result.setdefault("jit_helper_calls", {}).setdefault(name, []).append(
                    time.monotonic() - started
                )
                return answer

            return evaluate

        module.minimize = observed_minimize
        module.checked_covariance = observed_covariance
        module._mode_value_grad = timed("_mode_value_grad")
        module._mode_hessian = timed("_mode_hessian")
        return self

    def __exit__(self, *_):
        for name, value in self.originals.items():
            setattr(self.module, name, value)


def fixture():
    """Exactly the retained largest-K3 validation fixture, including its query."""
    from multi_map_mechanism_validation import measured_design

    from state_space_practice.simulate.recurrence_mechanisms import (
        MechanismConfig,
        simulate_mechanism,
    )

    obs = simulate_mechanism(
        MechanismConfig(
            scenario="balanced_return",
            seed=2101,
            n_neurons=6,
            bins_per_visit=2400,
            dt=0.2,
            spatial_rank=8,
            observation_corruption=False,
            remap_fraction=1,
        )
    ).observations
    data, heading, prior = measured_design(obs, 1, "elapsed")
    return (
        data,
        heading,
        prior,
        data.take_visits((0, 1, 2, 3)),
        data.take_visits((5, 6)),
    )


def data_hash(data) -> str:
    import numpy as np

    digest = hashlib.sha256()
    for array in (*data.design, *data.counts, *data.masks, data.clocks):
        values = np.ascontiguousarray(array)
        digest.update(str((values.shape, values.dtype.str)).encode())
        digest.update(values.tobytes())
    digest.update(str(data.dt).encode())
    return digest.hexdigest()


def worker(args):
    # Frozen numerical code takes precedence over the diagnostic tool's directory.
    sys.path[:0] = [str(args.source_root / "src"), str(args.source_root / "notebooks")]
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        JAX_ENABLE_X64="true",
    )
    if hasattr(os, "sched_setaffinity"):
        available = set(os.sched_getaffinity(0))
        requested = parse_cpus(args.cpus) if args.cpus else set(sorted(available)[:8])
        if not requested or len(requested) > 8 or not requested <= available:
            raise ValueError("CPU list must contain 1–8 available CPUs")
        os.sched_setaffinity(0, requested)
    import jax

    jax.config.update("jax_enable_x64", True)
    import numpy as np
    from multi_map_mechanism_validation import panels

    from state_space_practice import MultiMapPlaceFieldModel
    from state_space_practice import multi_map_field_uncertainty as uncertainty

    result: dict[str, Any] = dict(
        schema=SCHEMA,
        role="validation",
        seed=2101,
        operation=args.worker,
        status="running",
        source_root=str(args.source_root),
        source_hashes=source_hashes(args.source_root),
        affinity=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
        retained_failed_result_sha256=RETAINED_FAILURE_SHA,
        timing_scope="First JIT helper call includes compilation; later calls include execution/synchronization. No pure compile estimate. Instrumentation overhead included.",
    )
    save(args.out, result)
    started = time.monotonic()
    try:
        data, heading, prior, train, query = fixture()
        result.update(
            training_data_sha256=data_hash(train), query_data_sha256=data_hash(query)
        )
        if args.worker == "train":
            x, y, mask = train.dense_fit_inputs()
            fitted = time.monotonic()
            base = MultiMapPlaceFieldModel(
                3,
                data.dt,
                penalty=0.5 * prior,
                seed=0,
                init_window_bins=max(40, data.n_basis + 2),
            ).fit(x, y, obs_mask=mask, max_iter=60)
            result.update(
                base_seconds=time.monotonic() - fitted,
                base_converged=bool(base.converged_),
            )
            result["phase"] = "joint_training"
            save(args.out, result)
            if not base.converged_:
                raise ValueError(
                    "Static warm-start model did not converge; stop before joint fitting"
                )
            modes = uncertainty.drift_modes(
                np.asarray(base.weights_),
                kind="spatial",
                spatial_rank=heading.n_spatial_basis,
                map_specific=True,
            )
            result["max_iter"] = args.iterations
            with Instrumentation(uncertainty, result, args.out):
                reference = uncertainty.FieldDriftReference.fit(
                    train,
                    base,
                    precision=0.5 * prior,
                    modes=modes,
                    q=0.02,
                    max_iter=args.iterations,
                    max_parameters=768,
                )
            result.update(
                field_converged=bool(reference.converged),
                training_coordinates=len(reference.posterior_mean),
                query_coordinates=len(reference.posterior_mean)
                + modes.shape[-1] * len(query.clocks),
            )
            np.savez(
                args.checkpoint,
                weights=reference.model.weights_,
                transition=reference.model.transition_matrix_,
                initial=reference.model.init_map_prob_,
                modes=reference.modes,
                field_transform=reference.field_transform,
                training_clocks=reference.training_clocks,
                posterior_mean=reference.posterior_mean,
                posterior_covariance=reference.posterior_covariance,
                objective=reference.objective,
            )
            result.update(
                status="training_passed",
                checkpoint_sha256=hashlib.sha256(
                    args.checkpoint.read_bytes()
                ).hexdigest(),
            )
        else:
            training_result = json.loads(
                args.checkpoint.with_suffix(".json").read_text()
            )
            if (
                training_result.get("status") != "training_passed"
                or training_result.get("source_hashes") != result["source_hashes"]
                or training_result.get("training_data_sha256")
                != result["training_data_sha256"]
                or training_result.get("query_data_sha256")
                != result["query_data_sha256"]
                or training_result.get("checkpoint_sha256")
                != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
            ):
                raise ValueError("Training checkpoint source/data/hash/status mismatch")
            with np.load(args.checkpoint, allow_pickle=False) as checkpoint:
                base = MultiMapPlaceFieldModel.from_parameters(
                    checkpoint["weights"],
                    checkpoint["transition"],
                    checkpoint["initial"],
                    data.dt,
                    penalty=0.5 * prior,
                    transition_pseudocount=0.0,
                )
                reference = uncertainty.FieldDriftReference(
                    base,
                    checkpoint["modes"],
                    0.02,
                    checkpoint["field_transform"],
                    checkpoint["training_clocks"],
                    checkpoint["posterior_mean"],
                    checkpoint["posterior_covariance"],
                    float(checkpoint["objective"]),
                    True,
                    train,
                )
            conditioning, target = panels(6)[0]
            fitted = time.monotonic()
            with Instrumentation(uncertainty, result, args.out):
                prediction = reference.predict(
                    query,
                    conditioning,
                    target,
                    draws=512,
                    seed=71,
                    min_ess=16,
                    collect_state_probabilities=True,
                )
            result.update(
                status="prediction_executed",
                prediction_seconds=time.monotonic() - fitted,
                fold=0,
                draws=512,
                mc_seed=71,
                nats_per_entry=prediction.log_likelihood
                / prediction.observed_target_entries,
                mc_se_per_entry=prediction.monte_carlo_se
                / prediction.observed_target_entries,
                ess_a=prediction.ess_conditioning,
                ess_ab=prediction.ess_joint,
                ambiguous_label_mass=prediction.label_ambiguous_mass,
                resolved=bool(prediction.resolved),
                qualification_scope="One timing/eligibility probe; not the complete draw/seed/fold audit",
            )
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    if source_hashes(args.source_root) != result["source_hashes"]:
        result.update(
            status="failed",
            error="Numerical source or diagnostic tooling changed during the probe",
        )
    result["worker_seconds"] = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result["process_cpu_seconds"] = usage.ru_utime + usage.ru_stime
    result["peak_host_gib"] = (
        usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 2**30
    )
    result["resource_scope"] = (
        "Whole worker-process cumulative CPU/high-water RSS; import/setup included. No GPU-memory sampling; use the caller's monitor."
    )
    save(args.out, result)


def parse_cpus(value: str) -> set[int]:
    cpus: set[int] = set()
    for item in value.split(","):
        if "-" in item:
            first, last = (int(x) for x in item.split("-"))
            if first < 0 or last < first or last - first >= 8:
                raise ValueError("CPU ranges must be nonnegative and increasing")
            cpus.update(range(first, last + 1))
        else:
            cpus.add(int(item))
        if len(cpus) > 8:
            raise ValueError("At most eight CPUs are allowed")
    return cpus


def controller(args):
    artifacts = args.out.with_suffix(".artifacts")
    if args.out.exists():
        raise FileExistsError(f"Preserve existing evidence: {args.out}")
    artifacts.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        JAX_ENABLE_X64="true",
        CUDA_VISIBLE_DEVICES=str(args.gpu),
    )
    result: dict[str, Any] = dict(
        schema=SCHEMA,
        role="validation",
        seed=2101,
        status="running",
        source_root=str(args.source_root),
        source_hashes=source_hashes(args.source_root),
        retained_failed_result_sha256=RETAINED_FAILURE_SHA,
        ladder=list(LADDER),
        attempts=[],
        per_probe_seconds=args.per_probe_seconds,
        total_seconds=args.total_seconds,
        requested_cpus=args.cpus,
        gpu=args.gpu,
        resource_monitored=args.resource_monitored,
        affinity=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        scope="One retained training fixture; no final recording or full numerical sweep. CPU/RAM/GPU limits require the caller's resource wrapper.",
        stall_rule="Across failed ladder probes: max gradient improves <10% and relative objective improvement <=1e-8; operational stop only",
    )
    save(args.out, result)
    start = time.monotonic()
    previous = None
    checkpoint = None
    for iterations in LADDER:
        child_out = artifacts / f"train-{iterations}.json"
        candidate = child_out.with_suffix(".npz")
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "train",
            "--out",
            str(child_out),
            "--iterations",
            str(iterations),
            "--checkpoint",
            str(candidate),
            "--source-root",
            str(args.source_root),
            "--gpu",
            str(args.gpu),
        ]
        if args.cpus:
            command += ["--cpus", args.cpus]
        if args.resource_monitored:
            command += ["--resource-monitored"]
        receipt = run_capped(
            command,
            log=child_out.with_suffix(".log"),
            env=env,
            seconds=min(
                args.per_probe_seconds, args.total_seconds - (time.monotonic() - start)
            ),
        )
        current = json.loads(child_out.read_text()) if child_out.exists() else {}
        result["attempts"].append(
            dict(
                operation="train",
                max_iter=iterations,
                receipt=receipt,
                result=str(child_out),
                result_status=current.get("status"),
            )
        )
        save(args.out, result)
        if current and current.get("source_hashes") != result["source_hashes"]:
            result["stop_reason"] = "worker_source_mismatch"
            break
        if receipt["status"] != "finished":
            result["stop_reason"] = receipt["status"]
            break
        if current.get("base_converged") is False:
            result["stop_reason"] = "static_warm_start_nonconverged"
            break
        if current.get("status") == "training_passed":
            checkpoint = candidate
            break
        if previous is not None and stalled(previous, current):
            result["stop_reason"] = "training_stationarity_stalled"
            break
        if not current.get("optimizer"):
            result["stop_reason"] = "training_failed_before_joint_optimizer_completed"
            break
        if any(
            current["optimizer"].get(key) is None
            for key in ("objective", "max_gradient")
        ):
            result["stop_reason"] = "nonfinite_joint_optimization"
            break
        previous = current
    if checkpoint is not None:
        child_out = artifacts / "prediction-512-fold0-seed71.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "predict",
            "--out",
            str(child_out),
            "--checkpoint",
            str(checkpoint),
            "--source-root",
            str(args.source_root),
            "--gpu",
            str(args.gpu),
        ]
        if args.cpus:
            command += ["--cpus", args.cpus]
        if args.resource_monitored:
            command += ["--resource-monitored"]
        receipt = run_capped(
            command,
            log=child_out.with_suffix(".log"),
            env=env,
            seconds=min(
                args.per_probe_seconds, args.total_seconds - (time.monotonic() - start)
            ),
        )
        current = json.loads(child_out.read_text()) if child_out.exists() else {}
        result["attempts"].append(
            dict(
                operation="predict",
                receipt=receipt,
                result=str(child_out),
                result_status=current.get("status"),
            )
        )
        result["stop_reason"] = (
            "single_prediction_probe_finished"
            if receipt["status"] == "finished"
            else receipt["status"]
        )
        if current and current.get("source_hashes") != result["source_hashes"]:
            result["stop_reason"] = "worker_source_mismatch"
    result.setdefault("stop_reason", "optimizer_ladder_exhausted")
    if source_hashes(args.source_root) != result["source_hashes"]:
        result["stop_reason"] = "source_changed_during_controller"
    result.update(
        status="interrupted"
        if result["stop_reason"] == "controller_interrupted"
        else "diagnosis_finished",
        worker_wall_seconds=time.monotonic() - start,
        training_passed=checkpoint is not None,
        program_qualified=False,
        next_step="Inspect diagnostics and measured timing before any further validation/pilot dispatch; the full integration qualification remains required",
    )
    save(args.out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--source-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--cpus", help="Shared Linux CPU set, for example 88-95; at most 8"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--resource-monitored",
        action="store_true",
        help="Linux requires the frozen <=1h/64GiB/24GiB monitor as ancestor",
    )
    parser.add_argument("--per-probe-seconds", type=float, default=MAX_PROBE_SECONDS)
    parser.add_argument("--total-seconds", type=float, default=MAX_TOTAL_SECONDS)
    parser.add_argument(
        "--worker", choices=("train", "predict"), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--iterations", type=int, choices=LADDER, default=150, help=argparse.SUPPRESS
    )
    parser.add_argument("--checkpoint", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.source_root = args.source_root.resolve()
    args.out = args.out.resolve()
    if (
        not (args.source_root / "src/state_space_practice").is_dir()
        or not (
            args.source_root / "notebooks/multi_map_mechanism_validation.py"
        ).is_file()
    ):
        parser.error("--source-root must contain the frozen src and notebooks")
    if args.out.is_relative_to(args.source_root):
        parser.error("Output must be outside the read-only numerical --source-root")
    if args.gpu < 0:
        parser.error("GPU index must be nonnegative")
    if args.cpus:
        try:
            cpus = parse_cpus(args.cpus)
        except ValueError:
            parser.error("Invalid CPU list")
        if not cpus or min(cpus) < 0 or len(cpus) > 8:
            parser.error("CPU list must contain 1–8 nonnegative CPUs")
    try:
        args.resource_monitored = verify_resource_monitor(
            args.source_root, args.resource_monitored
        )
    except (OSError, ValueError, IndexError) as error:
        parser.error(str(error))
    if not (
        0 < args.per_probe_seconds <= MAX_PROBE_SECONDS
        and 0 < args.total_seconds <= MAX_TOTAL_SECONDS
    ):
        parser.error(
            "Per-probe budget must be <=1200 seconds; total budget must be <=3600 seconds"
        )
    if args.worker:
        if args.out.exists():
            parser.error("Worker output already exists; preserve prior evidence")
        if args.checkpoint is None:
            parser.error("Worker requires --checkpoint")
        args.checkpoint = args.checkpoint.resolve()
        if args.checkpoint.is_relative_to(args.source_root):
            parser.error(
                "Checkpoint must be outside the read-only numerical --source-root"
            )
        if args.worker == "train" and args.checkpoint.exists():
            parser.error("Training checkpoint already exists; preserve prior evidence")
        worker(args)
    else:

        def interrupted(signum, _frame):
            raise InterruptedError(f"Controller received signal {signum}")

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        controller(args)
        if json.loads(args.out.read_text()).get("status") == "interrupted":
            raise SystemExit(130)


if __name__ == "__main__":
    main()
