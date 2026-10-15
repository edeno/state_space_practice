"""Low-cost checks for diagnostic transparency and process-group wall limits."""

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize

RUNNER = (
    Path(__file__).resolve().parents[3] / "notebooks/multi_map_phase3_stage0_probe.py"
)
SPEC = importlib.util.spec_from_file_location("phase3_stage0_probe", RUNNER)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_optimizer_instrumentation_preserves_result_and_restores_helpers(tmp_path):
    precision = np.array([[3.0, 0.2], [0.2, 0.5]])
    target = np.array([0.7, -0.4])

    def objective(x):
        error = x - target
        return float(0.5 * error @ precision @ error), precision @ error

    def covariance(hessian):
        return np.linalg.inv(hessian)

    module = SimpleNamespace(
        minimize=minimize,
        checked_covariance=covariance,
        _mode_value_grad=objective,
        _mode_hessian=lambda x: precision,
    )
    original = vars(module).copy()
    options = dict(
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 150, "ftol": 1e-10, "gtol": 1e-6},
    )
    expected = minimize(objective, np.zeros(2), **options)
    result = {}
    with probe.Instrumentation(module, result, tmp_path / "instrumented.json"):
        actual = module.minimize(objective, np.zeros(2), **options)
        actual_covariance = module.checked_covariance(precision)
    assert_allclose(actual.x, expected.x, rtol=0, atol=0)
    assert_allclose(actual.jac, expected.jac, rtol=0, atol=0)
    assert actual.fun == expected.fun
    assert actual.nfev == expected.nfev
    assert actual.nit == expected.nit
    assert actual.success == expected.success
    assert_allclose(actual_covariance, np.linalg.inv(precision))
    assert len(result["optimizers"][0]["evaluations"]) == actual.nfev
    assert result["curvature"][0]["condition_number"] > 1
    for name, helper in original.items():
        assert getattr(module, name) is helper


def test_instrumentation_preserves_curvature_rejection_and_saves_eigenvalues(tmp_path):
    def reject(_):
        raise ValueError("Laplace mode has non-positive or unresolved curvature")

    module = SimpleNamespace(
        minimize=minimize,
        checked_covariance=reject,
        _mode_value_grad=None,
        _mode_hessian=None,
    )
    result = {}
    path = tmp_path / "failed.json"
    with pytest.raises(ValueError, match="non-positive"):
        with probe.Instrumentation(module, result, path):
            module.checked_covariance(np.diag([1.0, -0.01]))
    assert module.checked_covariance is reject
    assert json.loads(path.read_text())["curvature"][0]["eigenvalue_min"] == -0.01
    assert result["curvature"][0]["condition_number"] is None


def _running(pid):
    status = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(status) and not status.startswith("Z")


def _stubborn(path):
    # Ignores TERM and records its own PID, so survival is checked directly
    # instead of racing a wall-clock write under load.
    return (
        "import os, signal, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(path)!r}).open('a').write(f'{{os.getpid()}}\\n'); "
        "time.sleep(30)"
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX subprocess-group watchdog")
def test_watchdog_stops_child_group_and_preserves_progress(tmp_path):
    progress = tmp_path / "progress.json"
    pids = tmp_path / "descendant.pid"
    descendant = f"import os, time; from pathlib import Path; Path({str(pids)!r}).write_text(str(os.getpid())); time.sleep(30)"
    program = (
        "import subprocess, sys, time; from pathlib import Path; "
        f"subprocess.Popen([sys.executable, '-c', {descendant!r}]); "
        f'Path({str(progress)!r}).write_text(\'{{"status": "running"}}\'); '
        "time.sleep(30)"
    )
    receipt = probe.run_capped(
        [sys.executable, "-c", program],
        log=tmp_path / "worker.log",
        seconds=2,
        env=dict(os.environ),
    )
    assert receipt["status"] == "wall_timeout"
    assert json.loads(progress.read_text())["status"] == "running"
    assert not _running(int(pids.read_text()))


@pytest.mark.skipif(os.name != "posix", reason="POSIX descendant watchdog")
@pytest.mark.parametrize("detached", [False, True])
def test_watchdog_kills_stubborn_descendant_after_leader_exits(tmp_path, detached):
    pids = tmp_path / "descendant.pid"
    program = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {_stubborn(pids)!r}], start_new_session={detached!r}); "
        "time.sleep(30)"
    )
    receipt = probe.run_capped(
        [sys.executable, "-c", program],
        log=tmp_path / "worker.log",
        seconds=2,
        env=dict(os.environ),
    )
    assert receipt["status"] == "wall_timeout"
    assert receipt["cleanup"]["remaining"] == []
    assert any(row["signal"] == 9 for row in receipt["cleanup"]["signals"])
    assert not _running(int(pids.read_text()))


@pytest.mark.skipif(os.name != "posix", reason="POSIX descendant watchdog")
def test_watchdog_owns_descendants_spawned_between_scans(tmp_path):
    # Before the tree was frozen, a child spawned after the last scan was
    # orphaned when its parent died and silently survived cleanup.
    pids = tmp_path / "descendants.pid"
    program = (
        "import subprocess, sys, time\n"
        "for _ in range(60):\n"
        f"    subprocess.Popen([sys.executable, '-c', {_stubborn(pids)!r}])\n"
        "    time.sleep(0.02)\n"
        "time.sleep(30)"
    )
    receipt = probe.run_capped(
        [sys.executable, "-c", program],
        log=tmp_path / "worker.log",
        seconds=0.4,
        env=dict(os.environ),
    )
    time.sleep(0.5)  # Let any escaped, already-forked child record its PID.
    spawned = [int(pid) for pid in pids.read_text().split()]
    survivors = [pid for pid in spawned if _running(pid)]
    for pid in survivors:
        os.kill(pid, 9)
    assert receipt["status"] == "wall_timeout"
    assert len(spawned) >= 2
    assert survivors == []


def test_cleanup_never_signals_a_reused_pid(monkeypatch):
    pid = 999_999_999
    old = dict(uid=os.getuid(), start="old", parent=0, group=pid, zombie=False)
    current = dict(old, start="new")
    calls = []
    monkeypatch.setattr(probe, "process_table", lambda: {pid: current})
    monkeypatch.setattr(os, "kill", lambda *args: calls.append(args))
    child = SimpleNamespace(pid=pid, poll=lambda: 0)
    receipt = probe.cleanup_descendants({pid: old}, child)
    assert receipt["remaining"] == []
    assert calls == []


def test_stall_rule_requires_both_gradient_and_objective_stall():
    previous = {"optimizer": {"objective": 100.0, "max_gradient": 0.04}}
    assert probe.stalled(
        previous, {"optimizer": {"objective": 100.0, "max_gradient": 0.039}}
    )
    assert not probe.stalled(
        previous, {"optimizer": {"objective": 99.0, "max_gradient": 0.039}}
    )
    assert not probe.stalled(
        previous, {"optimizer": {"objective": 100.0, "max_gradient": 0.004}}
    )
    assert not probe.stalled(previous, {"error": "failed before optimizer"})
