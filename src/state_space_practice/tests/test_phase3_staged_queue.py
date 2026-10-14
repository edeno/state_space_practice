"""Operational caps must stop full recordings, rather than endlessly retry arms."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "phase3_staged_queue.py"
spec = importlib.util.spec_from_file_location("phase3_staged_queue", SCRIPT)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def manifest(tmp_path, names=("positive", "null")):
    for name in names:
        (tmp_path / f"{name}.json").write_text(
            json.dumps(
                dict(
                    seed=2100,
                    scenario="drift",
                    evaluation_role="validation",
                    case_name=name,
                )
            )
        )
    return dict(
        stage_name="canary",
        kind="canary",
        source_sha256="frozen-source",
        parent_manifest_sha256="parent",
        _manifest_directory=str(tmp_path),
        _protocol=queue.frozen_protocol(SCRIPT.parent.parent),
        jobs=[
            dict(name=name, args=["--config", f"{name}.json"], hours=4)
            for name in names
        ],
        timing_groups=dict(zip(names, ("positive", "null"))),
    )


def completed_record(command, root=None):
    folder = Path(command[command.index("--out") + 1])
    config_path = Path(command[command.index("--config") + 1])
    if not config_path.is_absolute():
        config_path = root / config_path
    config = json.loads(config_path.read_text())
    protocol = queue.frozen_protocol(SCRIPT.parent.parent)
    result = dict(
        config={
            key: value
            for key, value in config.items()
            if key not in ("evaluation_role", "case_name")
        },
        status="executed",
        evaluation_role=config["evaluation_role"],
        case_name=config["case_name"],
        jax_enable_x64=True,
        requested_arms=None,
        protocol=protocol,
        runtime_config_sha256=queue.hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest(),
        attempts=[
            dict(name=name, status="failed") for name in queue.expected_arms(protocol)
        ],
    )
    for field in (
        "daily_decomposition",
        "retrospective_chronology",
        "filtered_chronology",
        "target_mutation_control",
        "selected_arms",
        "recording_decision",
        "selected_repertoire_seed_agreement",
    ):
        result[field] = {}
    (folder / "resource.json").write_text('{"status":"completed"}')
    (folder / "result.json").write_text(json.dumps(result))


def test_sequential_complete_record_dispatch_and_startup_settings(tmp_path):
    calls = []

    def run(command, **kwargs):
        folder = Path(command[command.index("--out") + 1])
        assert "--per-fit" not in command
        assert "--resume" not in command
        assert kwargs["cpus"] == {1, 2}
        assert all(
            kwargs["environment"][key] == "1"
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        )
        if calls:
            first = json.loads((calls[0] / "staged-job-receipt.json").read_text())
            assert first["status"] == "completed"
        calls.append(folder)
        completed_record(command)
        return 0, 3.0, False

    receipt = queue.execute_stage(
        manifest(tmp_path),
        root=tmp_path,
        out=tmp_path / "out",
        stage_seconds=20,
        record_seconds=10,
        cpus={1, 2},
        gpu=0,
        run=run,
    )
    assert receipt["status"] == "completed"
    assert [record["name"] for record in receipt["jobs"]] == ["positive", "null"]
    assert all(record["wall_seconds"] == 3 for record in receipt["jobs"])


def test_record_cap_stops_stage_without_retry_or_next_job(tmp_path):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["seconds"] <= 2
        return -15, 2.0, True

    arguments = dict(
        root=tmp_path,
        out=tmp_path / "out",
        stage_seconds=20,
        record_seconds=2,
        cpus={1},
        gpu=0,
        run=run,
    )
    receipt = queue.execute_stage(manifest(tmp_path), **arguments)
    assert len(calls) == 1
    assert receipt["status"] == "record_wall_budget_exceeded"
    assert receipt["jobs"][0]["operational_interruption"]
    with pytest.raises(ValueError, match="already ran"):
        queue.execute_stage(manifest(tmp_path), resume_existing=True, **arguments)
    assert len(calls) == 1


def test_remaining_stage_budget_limits_second_record(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(queue.time, "monotonic", lambda: now[0])
    limits = []

    def run(command, **kwargs):
        limits.append(kwargs["seconds"])
        if len(limits) == 1:
            now[0] += 4
            completed_record(command)
            return 0, 4, False
        now[0] += 2
        return -15, 2, True

    receipt = queue.execute_stage(
        manifest(tmp_path),
        root=tmp_path,
        out=tmp_path / "out",
        stage_seconds=6,
        record_seconds=5,
        cpus={1},
        gpu=0,
        run=run,
    )
    assert limits == [5, 2]
    assert receipt["status"] == "stage_wall_budget_exceeded"
    assert receipt["elapsed_seconds"] == 6


def test_partial_record_resume_requires_explicit_flag(tmp_path):
    out = tmp_path / "out"
    (out / "positive").mkdir(parents=True)
    (out / "positive" / "result.json").write_text('{"attempts":[]}')
    called = []

    def run(command, **kwargs):
        called.append(command)
        assert "--resume" in command
        return -15, 1, True

    pilot = pilot_with_passing_gate(tmp_path)
    pilot["jobs"][0]["name"] = "positive"
    arguments = dict(
        root=tmp_path, stage_seconds=2000, record_seconds=5, cpus={1}, gpu=0, run=run
    )
    with pytest.raises(ValueError, match="resume-existing"):
        queue.execute_stage(pilot, out=out, **arguments)
    assert not called
    # Preserve the failed preflight receipt, then explicitly import the partial
    # journal into a new stage output; completed attempts remain the runner's job.
    imported = tmp_path / "imported"
    (imported / "positive").mkdir(parents=True)
    (imported / "positive" / "result.json").write_text('{"attempts":[]}')
    queue.execute_stage(
        pilot,
        out=imported,
        resume_existing=True,
        **arguments,
    )
    assert len(called) == 1


def test_source_lease_excludes_another_stage_without_truncation(tmp_path):
    path = tmp_path / "lease"
    with queue.lease(path):
        original = path.read_text()
        with pytest.raises(RuntimeError, match="holds"):
            with queue.lease(path):
                pytest.fail("A competing dispatcher acquired the lease")
        assert path.read_text() == original
    with queue.lease(path):
        pass


def test_pilot_requires_complete_whole_record_timings(tmp_path):
    receipt_path = tmp_path / "canary.json"
    receipt = dict(
        status="completed",
        source_sha256="frozen-source",
        jobs=[
            dict(status="completed", timing_group="positive", wall_seconds=100),
            dict(status="completed", timing_group="null", wall_seconds=10),
        ],
    )
    for job in receipt["jobs"]:
        job["whole_record_verified"] = True
    receipt_path.write_text(json.dumps(receipt))
    pilot = manifest(tmp_path)
    pilot.update(
        timing_receipt_path="canary.json",
        timing_receipt_sha256=queue.sha256(receipt_path),
        jobs=[dict(case="balanced-positive") for _ in range(6)]
        + [dict(case="null") for _ in range(18)],
    )
    assert queue.pilot_projection(pilot)["projected_seconds"] == 1170
    receipt["jobs"][0]["status"] = "record_wall_budget_exceeded"
    receipt_path.write_text(json.dumps(receipt))
    pilot["timing_receipt_sha256"] = queue.sha256(receipt_path)
    with pytest.raises(ValueError, match="incomplete"):
        queue.pilot_projection(pilot)


def test_failed_largest_joint_gate_blocks_pilot(tmp_path):
    result_path = tmp_path / "numerical.json"
    result_path.write_text(
        '{"schema":"phase3-largest-joint-budget-v3",'
        '"status":"failed","qualified":false}'
    )
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps(
            dict(
                schema="phase3-staged-numerical-gate-v1",
                evaluation_role="validation",
                seed=2100,
                source_sha256="frozen-source",
                result_path="numerical.json",
                result_sha256=queue.sha256(result_path),
            )
        )
    )
    pilot = manifest(tmp_path)
    pilot.update(
        kind="pilot",
        numerical_gate_receipt_path="gate.json",
        numerical_gate_receipt_sha256=queue.sha256(gate_path),
    )
    with pytest.raises(ValueError, match="qualification remains unmet"):
        queue.execute_stage(
            pilot,
            root=tmp_path,
            out=tmp_path / "out",
            stage_seconds=24 * 3600,
            record_seconds=2 * 3600,
            cpus={1},
            gpu=0,
            run=lambda *args, **kwargs: pytest.fail("Fit dispatched"),
        )
    assert not (tmp_path / "out").exists()


def pilot_with_passing_gate(tmp_path):
    pilot = manifest(tmp_path)
    pilot.update(
        kind="pilot",
        jobs=[
            dict(
                name=f"positive{i}",
                case="balanced-positive",
                args=["--config", "positive.json"],
            )
            for i in range(6)
        ]
        + [
            dict(name=f"null{i}", case="null", args=["--config", "null.json"])
            for i in range(18)
        ],
    )
    result_path = tmp_path / "numerical.json"
    result_path.write_text(
        json.dumps(
            dict(
                schema="phase3-largest-joint-budget-v3",
                status="executed",
                qualified=True,
                base_converged=True,
                expected_predictions=12,
                config=dict(
                    neurons=6,
                    spatial_rank=8,
                    k=3,
                    train_bins=9600,
                    q=0.02,
                    clock="elapsed",
                    map_specific=True,
                ),
                attempts=[
                    dict(
                        status="executed",
                        resolved=True,
                        draws=draws,
                        mc_seed=seed,
                        fold=fold,
                    )
                    for draws in (512, 2048, 8192)
                    for seed in (71, 83)
                    for fold in (0, 1)
                ],
                folds=[dict(qualified=True), dict(qualified=True)],
            )
        )
    )
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps(
            dict(
                schema="phase3-staged-numerical-gate-v1",
                evaluation_role="validation",
                seed=2100,
                source_sha256="frozen-source",
                result_path="numerical.json",
                result_sha256=queue.sha256(result_path),
            )
        )
    )
    timing_path = tmp_path / "canary.json"
    timing_path.write_text(
        json.dumps(
            dict(
                status="completed",
                source_sha256="frozen-source",
                jobs=[
                    dict(
                        status="completed",
                        timing_group="positive",
                        wall_seconds=100,
                        whole_record_verified=True,
                    ),
                    dict(
                        status="completed",
                        timing_group="null",
                        wall_seconds=10,
                        whole_record_verified=True,
                    ),
                ],
            )
        )
    )
    pilot.update(
        numerical_gate_receipt_path="gate.json",
        numerical_gate_receipt_sha256=queue.sha256(gate_path),
        timing_receipt_path="canary.json",
        timing_receipt_sha256=queue.sha256(timing_path),
    )
    return pilot


def test_unaffordable_pilot_does_not_dispatch(tmp_path):
    with pytest.raises(ValueError, match="projection exceeds"):
        queue.execute_stage(
            pilot_with_passing_gate(tmp_path),
            root=tmp_path,
            out=tmp_path / "out",
            stage_seconds=1100,
            record_seconds=1000,
            cpus={1},
            gpu=0,
            run=lambda *_a, **_k: pytest.fail("Fit dispatched"),
        )
    assert not (tmp_path / "out").exists()


def test_pilot_reforecasts_after_two_records_and_stops_cost_overrun(
    tmp_path, monkeypatch
):
    now = [0.0]
    monkeypatch.setattr(queue.time, "monotonic", lambda: now[0])
    calls = []

    def run(command, **kwargs):
        folder = Path(command[command.index("--out") + 1])
        calls.append(folder)
        now[0] += 200
        completed_record(command, root=kwargs["root"])
        return 0, 200, False

    receipt = queue.execute_stage(
        pilot_with_passing_gate(tmp_path),
        root=tmp_path,
        out=tmp_path / "out",
        stage_seconds=2000,
        record_seconds=1000,
        cpus={1},
        gpu=0,
        run=run,
    )
    assert len(calls) == 2
    assert receipt["status"] == "timing_projection_overrun"
    assert receipt["reforecasts"][0]["after_completed_records"] == 2
    assert receipt["reforecasts"][0]["expected_elapsed_seconds"] == 300


def test_early_return_is_not_a_complete_timing_canary(tmp_path):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        folder = Path(command[command.index("--out") + 1])
        (folder / "resource.json").write_text('{"status":"completed"}')
        (folder / "result.json").write_text(
            '{"interpretation":"unresolved_missing_core_fit"}'
        )
        return 0, 1, False

    receipt = queue.execute_stage(
        manifest(tmp_path),
        root=tmp_path,
        out=tmp_path / "out",
        stage_seconds=20,
        record_seconds=10,
        cpus={1},
        gpu=0,
        run=run,
    )
    assert receipt["status"] == "incomplete_or_mismatched_result"
    assert len(calls) == 1
    assert not receipt["jobs"][0].get("whole_record_verified")


def test_duplicate_numerical_grid_cannot_pass_gate(tmp_path):
    pilot = pilot_with_passing_gate(tmp_path)
    result_path = tmp_path / "numerical.json"
    result = json.loads(result_path.read_text())
    result["attempts"][-1] = result["attempts"][0]
    result_path.write_text(json.dumps(result))
    gate_path = tmp_path / "gate.json"
    gate = json.loads(gate_path.read_text())
    gate["result_sha256"] = queue.sha256(result_path)
    gate_path.write_text(json.dumps(gate))
    pilot["numerical_gate_receipt_sha256"] = queue.sha256(gate_path)
    with pytest.raises(ValueError, match="qualification remains unmet"):
        queue.numerical_gate(pilot)


def test_only_explicit_pilot_resume_can_retain_abandoned_attempt_history(tmp_path):
    declared = manifest(tmp_path, ("positive",))
    folder = tmp_path / "result"
    folder.mkdir()
    command = ["--out", str(folder), "--config", str(tmp_path / "positive.json")]
    completed_record(command)
    path = folder / "result.json"
    result = json.loads(path.read_text())
    old = dict(result["attempts"][0], status="running")
    result["attempts"].insert(0, old)
    path.write_text(json.dumps(result))
    config = json.loads((tmp_path / "positive.json").read_text())
    with pytest.raises(ValueError, match="not a complete"):
        queue.validate_full_recording(path, config, declared["_protocol"])
    queue.validate_full_recording(
        path, config, declared["_protocol"], allow_resume=True
    )


def test_helper_threads_are_restricted_without_touching_unowned_or_reused_pids(
    tmp_path, monkeypatch
):
    uid = os.getuid()
    snapshots = {
        100: dict(uid=uid, identity="owned"),
        200: dict(uid=uid, identity="replacement"),
        300: dict(uid=uid + 1, identity="other-user"),
        400: dict(uid=uid, identity="unrelated"),
    }
    for pid, tids in (
        (100, (101, 102, 103)),
        (200, (201,)),
        (300, (301,)),
        (400, (401,)),
    ):
        for tid in tids:
            (tmp_path / str(pid) / "task" / str(tid)).mkdir(parents=True)
    masks = {101: {88, 89}, 102: set(range(96)), 103: {88}}
    changed = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda tid: masks[tid], raising=False)

    def restrict(tid, cpus):
        changed.append(tid)
        masks[tid] = set(cpus)

    monkeypatch.setattr(os, "sched_setaffinity", restrict, raising=False)
    checked, adjusted = queue.enforce_thread_affinity(
        {100: "owned", 200: "old-process", 300: "other-user"},
        {88, 89},
        snapshots,
        proc_root=tmp_path,
    )
    assert checked == 3 and adjusted == 1
    assert changed == [102]
    assert all(mask <= {88, 89} for mask in masks.values())


def test_helper_affinity_failure_is_not_silently_accepted(tmp_path, monkeypatch):
    (tmp_path / "100" / "task" / "101").mkdir(parents=True)
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda _: set(range(96)), raising=False
    )
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    with pytest.raises(RuntimeError, match="outside the CPU restriction"):
        queue.enforce_thread_affinity(
            {100: "owned"},
            {88, 89},
            {100: dict(uid=os.getuid(), identity="owned")},
            proc_root=tmp_path,
        )


@pytest.mark.parametrize("monitor_delay,expected_capped", [(30, True), (0.2, False)])
def test_outer_watchdog_stops_monitor_and_separate_fit_session(
    tmp_path, monkeypatch, monitor_delay, expected_capped
):
    # A real lightweight child launches its own fit session, just like the frozen
    # monitor. The outer deadline must remove that child too, not orphan its work.
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    code = (
        "import subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c','import signal,time; "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)'],"
        f"start_new_session=True); print(child.pid,flush=True); time.sleep({monitor_delay})"
    )
    log = tmp_path / "watchdog.log"
    _, elapsed, capped = queue.run_command(
        [sys.executable, "-c", code],
        root=tmp_path,
        environment=os.environ,
        cpus={0},
        seconds=0.5,
        log=log,
    )
    assert capped == expected_capped and elapsed < 5
    pid = int(log.read_text().strip())
    status = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    )
    assert not status.stdout.strip() or status.stdout.strip().startswith("Z")
