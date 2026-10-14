"""Bounded independent checks for the unfrozen full Phase 3 runners.

Some checks verify caller source as well as a numerical counterexample. Results
are development evidence, not hardware qualification or ensemble evaluation.
"""

# ruff: noqa: E402 -- Configure JAX before importing package/notebook modules.
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
REVIEWED_RUNNERS = [
    "notebooks/multi_map_phase3_extended.py",
    "notebooks/multi_map_phase3_prediction.py",
    "notebooks/multi_map_phase3_resolution.py",
    "notebooks/multi_map_phase3_scale.py",
    "scripts/phase3_resource_monitor.py",
    "notebooks/multi_map_phase3_gaussian_forecast.py",
]
REVIEWED_SOURCES = REVIEWED_RUNNERS + sorted(
    str(p.relative_to(ROOT))
    for p in (ROOT / "src/state_space_practice").rglob("*.py")
    if "tests" not in p.parts
)
BEFORE_IMPORT_SHA = {
    p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in REVIEWED_SOURCES
}

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import logsumexp

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_diagnostics import chronological_state_summary
from state_space_practice.multi_map_field_uncertainty import (
    field_clocks,
    gaussian_importance_integral,
)
from state_space_practice.multi_map_local_fields import TrialPatternReference

sys.path.insert(0, str(ROOT / "notebooks"))

import multi_map_phase3_extended as extended
from multi_map_phase3_extended import daily_decomposition
from multi_map_phase3_prediction import prequential


def daily_weighting():
    design = np.eye(2)
    counts = np.array([[2, 1, 999], [2, 10, 10]])
    mask = np.array([[1, 1, 0], [1, 1, 1]], bool)
    weights = np.log(np.array([[2, 2], [1, 10], [3, 10]]))[:, :, None]
    model = MultiMapPlaceFieldModel.from_parameters(
        weights, np.ones((1, 1)), np.ones(1), 1.0
    )
    data = ComparisonVisits((design,), (counts,), (mask,), 1.0, np.array([0.0]))
    row = daily_decomposition(
        model, data, (np.array([[0], [1]]),), (mask,), (0,), (1, 2)
    )[0][0]
    assert_allclose(row["supported_within_map_residual"], 0.0, atol=1e-12)
    assert_allclose(row["position_direction_equal_context_mixture"], 5.5, atol=1e-12)
    return {k: v for k, v in row.items() if k != "occupancy"}


def chronology_visibility():
    masks = np.ones((6, 2), bool)
    masks[2:4, 0] = False
    data = ComparisonVisits(
        (np.ones((6, 1)),), (np.ones((6, 2), int),), (masks,), 1.0, np.array([0.0])
    )
    model = MultiMapPlaceFieldModel.from_parameters(
        np.zeros((2, 1, 1)), np.ones((1, 1)), np.ones(1), 1.0
    )
    _, probabilities, _ = daily_decomposition(
        model, data, (np.zeros((6, 1), int),), (masks,), (0,), (1,)
    )
    default = chronological_state_summary(data, probabilities)
    actual_a = chronological_state_summary(data, probabilities, observed=(masks[:, 0],))
    syntax = ast.parse((ROOT / "notebooks/multi_map_phase3_extended.py").read_text())
    callers = [
        n
        for n in ast.walk(syntax)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "chronological_state_summary"
    ]
    declared = [any(k.arg == "observed" for k in call.keywords) for call in callers]
    assert callers and all(declared), (
        "Extended runner does not pass conditioning-panel visibility to chronology"
    )
    return {
        "caller_explicit_visibility": declared,
        "full_neuron_dwell_seconds": sum(
            float(d["duration_seconds"]) for d in default["dwell_segments"]
        ),
        "conditioning_only_dwell_seconds": sum(
            float(d["duration_seconds"]) for d in actual_a["dwell_segments"]
        ),
    }


def saved_forecast_mutation():
    rows = prequential(2000, "proper_prior")
    changed = prequential(2000, "proper_prior", future_count_shift=100)
    different = {
        v: any(
            a["receipt"]["forecast_hash"] != b["receipt"]["forecast_hash"]
            for a, b in zip(rows, changed, strict=True)
            if a["visit"] == v
        )
        for v in (2, 3, 4)
    }
    assert different == {2: False, 3: True, 4: True}
    return {"forecast_hash_changes_after_count_mutation": different}


def direction_stratum():
    syntax = ast.parse((ROOT / "notebooks/multi_map_phase3_prediction.py").read_text())
    function = next(
        n
        for n in syntax.body
        if isinstance(n, ast.FunctionDef) and n.name == "prequential"
    )
    assignment = next(
        n
        for n in ast.walk(function)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "labels" for t in n.targets)
    )
    labels = eval(
        compile(ast.Expression(assignment.value), "<declared labels>", "eval"),
        {"np": np},
    )
    prior_positions = set(np.concatenate(labels[:2]).tolist())
    rows = prequential(2000, "proper_prior")
    new_direction = [
        r for r in rows if r["visit"] == 2 and r["support_stratum"] == "new_direction"
    ]
    assert new_direction, "No old-position/new-direction calibration target is executed"
    for row in new_direction:
        assert row["context"][0] in prior_positions, (
            f"New-direction position {row['context'][0]} was never previously visited: prior positions {sorted(prior_positions)}"
        )
    return {
        "previously_visited_positions": sorted(prior_positions),
        "new_direction_contexts": [r["context"] for r in new_direction],
    }


def linux_monitor_prelaunch_guard():
    if sys.platform == "linux":
        return {"status": "not_run_hardware_group_measurement_is_separate"}
    with tempfile.TemporaryDirectory(
        prefix="ssp-review-monitor-", dir="/private/tmp"
    ) as folder:
        marker = Path(folder) / "child-started"
        command = [
            sys.executable,
            str(ROOT / "scripts/phase3_resource_monitor.py"),
            "--out",
            str(Path(folder) / "result"),
            "--",
            sys.executable,
            "-c",
            f"from pathlib import Path;Path({str(marker)!r}).write_text('started')",
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        assert result.returncode != 0 and not marker.exists()
        assert "no child was started" in result.stderr
        return {
            "return_code": result.returncode,
            "child_started": marker.exists(),
            "diagnostic": result.stderr.strip(),
        }


def experience_blocks():
    meta = {
        "drift_blocks": [np.array([0, 1]), np.array([2, 3])],
        "drift_clocks": np.array([0.0, 0.2 / 86400, 5.0, 5.0 + 0.2 / 86400]),
    }
    data = ComparisonVisits(
        (np.ones((2, 1)),) * 2,
        (np.ones((2, 1), int),) * 2,
        (np.ones((2, 1), bool),) * 2,
        0.2,
        np.array([0.0, 5.0]),
        meta,
    )
    syntax = ast.parse((ROOT / "notebooks/multi_map_phase3_extended.py").read_text())
    loop = next(
        n
        for n in ast.walk(syntax)
        if isinstance(n, ast.For)
        and isinstance(n.target, ast.Name)
        and n.target.id == "clock"
    )
    prefix = []
    for statement in loop.body:
        if isinstance(statement, ast.Expr):
            break
        prefix.append(statement)
    namespace = vars(extended) | {
        "clock": "experience",
        "data": data,
        "obs": SimpleNamespace(experience=np.array([0.0, 1.0])),
        "block_seconds": 0.2,
    }
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=prefix, type_ignores=[])),
            "<actual clock variant>",
            "exec",
        ),
        namespace,
    )
    actual = field_clocks(namespace["variant"])
    assert_allclose(actual, [0.0, 0.5, 1.0, 1.5], atol=1e-14)
    assert not np.array_equal(actual, field_clocks(data))
    return {
        "elapsed_prior_clocks": field_clocks(data).tolist(),
        "experience_prior_clocks": actual.tolist(),
    }


def underflowed_posterior_score():
    integral = gaussian_importance_integral(
        lambda x: -2000 * (x[0] > 0.5), 1, draws=32, seed=241
    )
    query = np.where(integral.samples[:, 0] > 0.5, 0.0, -1000.0)
    stable = float(logsumexp(integral.log_normalized_weights + query))
    historical_floor = float(
        logsumexp(
            np.log(np.maximum(integral.normalized_weights, np.finfo(float).tiny))
            + query
        )
    )
    assert_allclose(stable, -1000.0, atol=1e-12)
    assert historical_floor - stable > 290
    source = (ROOT / "notebooks/multi_map_phase3_gaussian_forecast.py").read_text()
    assert "integral.log_normalized_weights + per_draw" in source
    assert "np.maximum(weights, np.finfo(float).tiny)" not in source
    return {
        "posterior_zero_weights": int((integral.normalized_weights == 0).sum()),
        "stable_score": stable,
        "historical_floored_score": historical_floor,
    }


def standalone_precision():
    actual = {}
    environment = os.environ.copy()
    environment.pop("JAX_ENABLE_X64", None)
    for module in ("multi_map_phase3_prediction", "multi_map_phase3_resolution"):
        command = [
            sys.executable,
            "-c",
            f"import sys;sys.path.insert(0,{str(ROOT / 'notebooks')!r});import {module};import jax;print(jax.config.read('jax_enable_x64'))",
        ]
        result = subprocess.run(
            command, env=environment, capture_output=True, text=True, timeout=30
        )
        actual[module] = result.returncode == 0 and result.stdout.strip() == "True"
    assert all(actual.values()), f"Standalone precision flags: {actual}"
    return actual


def resource_query_faults():
    class Child:
        pid = 8730
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = -15
            return self.returncode

    class SyntheticFile:
        def __init__(self, value):
            self.value = value

        def read_text(self):
            return self.value

    class Directory:
        name = "8731"  # A descendant, not the immediate child.

        def __truediv__(self, name):
            return SyntheticFile(
                "8731 (worker) S 8730 8730 8730 0\n"
                if name == "stat"
                else "VmRSS: 2048 kB\n"
            )

    class Proc:
        def iterdir(self):
            return iter([Directory()])

    source = (
        (ROOT / "scripts/phase3_resource_monitor.py")
        .read_text()
        .replace("from pathlib import Path\n", "")
    )
    results = []
    for failure in (False, True):
        with tempfile.TemporaryDirectory(
            prefix="ssp-review-fault-monitor-", dir="/private/tmp"
        ) as folder:
            out = Path(folder)
            args = SimpleNamespace(
                out=out, hours=4.0, rss_gib=64.0, gpu_gib=0.1, command=["dummy-fit"]
            )
            child = Child()
            device = subprocess.CompletedProcess(
                ["nvidia-smi"],
                1 if failure else 0,
                "" if failure else "8731, 300\n",
                "controlled query failure" if failure else "",
            )

            def path_factory(value):
                return Proc() if str(value) == "/proc" else Path(value)

            with (
                patch("argparse.ArgumentParser.parse_args", return_value=args),
                patch("sys.platform", "linux"),
                patch("shutil.which", return_value="/fake/nvidia-smi"),
                patch("subprocess.Popen", return_value=child),
                patch("subprocess.run", return_value=device),
                patch("os.killpg"),
                patch(
                    "time.sleep",
                    side_effect=lambda _, child=child: setattr(child, "returncode", 0),
                ),
            ):
                try:
                    exec(
                        compile(source, "<actual monitor, mocked OS>", "exec"),
                        {"Path": path_factory},
                    )
                except SystemExit:
                    pass
            receipt = json.loads((out / "resource.json").read_text())
            expected = (
                "resource_sampling_failed"
                if failure
                else "device_allocation_budget_exceeded"
            )
            assert receipt["status"] == expected, receipt
            results.append(
                {
                    "case": "failed_gpu_query"
                    if failure
                    else "owned_descendant_exceeds_budget",
                    "status": receipt["status"],
                    "sampled_gpu_peak_gib": receipt["sampled_gpu_peak_gib"],
                }
            )
    return {"mocked_os_only": True, "cases": results}


def pattern_low_rate():
    rng = np.random.default_rng(145)
    counts = tuple(
        rng.poisson(0.2 if v % 2 == 0 else 1.8, size=(30, 1)) for v in range(4)
    )
    data = ComparisonVisits(
        (np.ones((30, 1)),) * 4,
        counts,
        (np.ones((30, 1), bool),) * 4,
        1.0,
        np.arange(4.0),
    )
    base = MultiMapPlaceFieldModel.from_parameters(
        np.zeros((1, 1, 1)), np.ones((1, 1)), np.ones(1), 1.0
    )
    fitted = TrialPatternReference.fit(data, base)
    planted = TrialPatternReference(
        base,
        np.full((1, 1, 1), 0.5 * np.log(9)),
        np.array([np.log(0.6)]),
        np.array([0.5]),
        True,
    )
    score = float(fitted._log_probability(data, data.masks))
    control = float(planted._log_probability(data, data.masks))
    assert fitted.converged and np.abs(fitted.contrast).max() > 0.1
    assert score > control - 1
    return {
        "visit_counts": [int(y.sum()) for y in counts],
        "learned_contrast": np.asarray(fitted.contrast).tolist(),
        "fitted_log_likelihood": score,
        "feasible_planted_log_likelihood": control,
    }


def pattern_rotation():
    rng = np.random.default_rng(301)
    rows = np.tile(np.eye(3), (12, 1))
    weights = np.log(np.array([[0.5, 2.0, 5.0]]))
    rotation = np.diag([1.0, -1.0, 1.0])
    counts = tuple(
        rng.poisson(
            0.5
            * np.exp(
                rows @ weights.T
                + np.tile([0.8, -0.8, 0.0], 12)[:, None] * (1 if v % 2 else -1)
            )
        )
        for v in range(4)
    )
    data = ComparisonVisits(
        (rows,) * 4,
        counts,
        tuple(np.ones(c.shape, bool) for c in counts),
        0.5,
        np.arange(4.0),
    )
    other = ComparisonVisits(
        tuple(z @ rotation for z in data.design),
        counts,
        data.masks,
        data.dt,
        data.clocks,
    )
    base = MultiMapPlaceFieldModel.from_parameters(
        weights[:, :, None], np.ones((1, 1)), np.ones(1), 0.5
    )
    rotated = MultiMapPlaceFieldModel.from_parameters(
        (weights @ rotation)[:, :, None], np.ones((1, 1)), np.ones(1), 0.5
    )
    fitted = TrialPatternReference.fit(data, base)
    paired = TrialPatternReference.fit(other, rotated)
    y = rng.poisson(
        0.5 * np.exp(rows @ weights.T + np.tile([0.8, -0.8, 0.0], 12)[:, None])
    )
    query = ComparisonVisits(
        (rows,), (y,), (np.ones(y.shape, bool),), 0.5, np.array([5.0])
    )
    rq = ComparisonVisits(
        (rows @ rotation,), query.counts, query.masks, query.dt, query.clocks
    )
    a = fitted.predict(query, (), (0,)).log_likelihood
    b = paired.predict(rq, (), (0,)).log_likelihood
    assert fitted.converged and paired.converged
    assert_allclose(a, b, atol=1e-7)
    return {"score": a, "rotated_score": b, "difference": b - a}


def main():
    sources = REVIEWED_SOURCES
    before = BEFORE_IMPORT_SHA
    result = {
        "reviewer": "/root/phase2_independent_review",
        "source_sha256": before,
        "checks": {},
    }
    for check in (
        daily_weighting,
        chronology_visibility,
        saved_forecast_mutation,
        direction_stratum,
        linux_monitor_prelaunch_guard,
        experience_blocks,
        underflowed_posterior_score,
        standalone_precision,
        resource_query_faults,
        pattern_low_rate,
        pattern_rotation,
    ):
        try:
            result["checks"][check.__name__] = {"passed": True, "evidence": check()}
        except Exception as error:
            result["checks"][check.__name__] = {
                "passed": False,
                "error": f"{type(error).__name__}: {error}",
            }
    result["source_changed_during_checks"] = [
        p
        for p in sources
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != before[p]
    ]
    Path(__file__).with_name("development-runner-checks.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(
        json.dumps({k: v for k, v in result.items() if k != "source_sha256"}, indent=2)
    )


if __name__ == "__main__":
    main()
