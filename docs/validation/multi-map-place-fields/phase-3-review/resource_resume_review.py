"""Fault probes of the actual monitor and capped-core resume guard; no real fit."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
SOURCES = [
    "scripts/phase3_resource_monitor.py",
    "notebooks/multi_map_phase3_extended.py",
    "scripts/phase3_job_queue.py",
]
BEFORE = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES}


class Child:
    pid = 8730
    returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = -15 if self.returncode is None else self.returncode
        return self.returncode


class Proc:
    def iterdir(self):
        return []


def monitor_fault(*, child_exited=False, per_fit=False):
    source = ast.parse((ROOT / SOURCES[0]).read_text())
    source.body = [
        n
        for n in source.body
        if not (isinstance(n, ast.ImportFrom) and n.module == "pathlib")
    ]
    with tempfile.TemporaryDirectory(
        prefix="ssp-resource-review-", dir="/private/tmp"
    ) as folder:
        out = Path(folder)
        args = SimpleNamespace(
            out=out,
            hours=0.001,
            rss_gib=64.0,
            gpu_gib=24.0,
            per_fit=per_fit,
            command=["fake-fit"],
        )
        child = Child()
        (out / "result.json").write_text(
            json.dumps(dict(attempts=[dict(name="fit0", status="running")]))
        )

        def path_factory(value):
            return Proc() if str(value) == "/proc" else Path(value)

        def query(*args, **kwargs):
            assert kwargs["timeout"] == 10
            if per_fit:
                return subprocess.CompletedProcess([], 0, stdout="", stderr="")
            if child_exited:
                child.returncode = 0
            raise subprocess.TimeoutExpired("nvidia-smi", 10)

        ticks = iter([0.0, 0.0, 4.1, 4.1]) if per_fit else iter([0.0, 10.0])
        kill_error = (
            ProcessLookupError("child process group already exited")
            if child_exited
            else None
        )
        with (
            patch("argparse.ArgumentParser.parse_args", return_value=args),
            patch("sys.platform", "linux"),
            patch("shutil.which", return_value="/fake/nvidia-smi"),
            patch("subprocess.Popen", return_value=child),
            patch("subprocess.run", side_effect=query),
            patch("os.killpg", side_effect=kill_error),
            patch("time.monotonic", side_effect=lambda: next(ticks)),
            patch("time.sleep"),
        ):
            error = None
            try:
                exec(
                    compile(
                        ast.fix_missing_locations(source),
                        "<actual monitor fault>",
                        "exec",
                    ),
                    dict(Path=path_factory),
                )
            except SystemExit as e:
                monitor_exit_code = e.code
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
        receipt = out / "resource.json"
        value = json.loads(receipt.read_text()) if receipt.exists() else None
        return dict(
            child_exited_before_cleanup=child_exited,
            per_fit=per_fit,
            error=error,
            monitor_exit_code=locals().get("monitor_exit_code"),
            resource_receipt=value,
            journal=json.loads((out / "result.json").read_text()),
        )


def core_resume_guard():
    run = next(
        n
        for n in ast.parse((ROOT / SOURCES[1]).read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "run"
    )
    seed_loop = next(
        n
        for n in ast.walk(run)
        if isinstance(n, ast.For)
        and isinstance(n.target, ast.Name)
        and n.target.id == "seed"
    )
    prefix = []
    for statement in seed_loop.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "cached" for t in statement.targets
        ):
            break
        prefix.append(statement)
    sentinel = ast.parse("reached.append(entry['name'])").body[0]
    body = ast.For(
        target=ast.Name(id="seed", ctx=ast.Store()),
        iter=ast.Tuple(elts=[ast.Constant(0)], ctx=ast.Load()),
        body=prefix + [sentinel],
        orelse=[],
    )
    code = compile(
        ast.fix_missing_locations(ast.Module(body=[body], type_ignores=[])),
        "<actual core resume guard>",
        "exec",
    )
    results = []
    for status in ("failed", "per_fit_wall_limit_exceeded", None):
        attempts = (
            []
            if status is None
            else [dict(name="static_k3_p0.5_start0", status=status)]
        )
        ns = dict(k=3, penalty=0.5, attempts=attempts, reached=[], time=time)
        exec(code, ns)
        expected = ["static_k3_p0.5_start0"] if status is None else []
        assert ns["reached"] == expected
        results.append(dict(previous_status=status, reached_fit=bool(ns["reached"])))
    return results


def queue_failure_status():
    syntax = ast.parse((ROOT / SOURCES[2]).read_text())
    statement = next(
        n
        for n in ast.walk(syntax)
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "record.update"
    )
    ns = dict(
        record={},
        completed=SimpleNamespace(returncode=0),
        resource=dict(status="resource_sampling_failed"),
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[statement], type_ignores=[])),
            "<actual queue failure disposition>",
            "exec",
        ),
        ns,
    )
    assert ns["record"]["status"] == "failed_or_capped"
    return ns["record"]


def main():
    result = dict(
        reviewer="/root/phase2_independent_review",
        source_sha256=BEFORE,
        timeout=monitor_fault(),
        exited_child_timeout=monitor_fault(child_exited=True),
        per_fit=monitor_fault(per_fit=True),
        core_resume=core_resume_guard(),
        queue_sampling_failure=queue_failure_status(),
    )
    result["source_changed_during_checks"] = [
        p
        for p in SOURCES
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != BEFORE[p]
    ]
    destination = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_suffix(".json")
    )
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
