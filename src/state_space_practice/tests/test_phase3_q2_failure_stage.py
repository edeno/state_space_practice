"""Exercise the actual diagnostic watchdog with harmless stand-in subprocesses."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CONTROLLER = ROOT / (
    "docs/validation/multi-map-place-fields/question-2-switching-drift/"
    "failure-diagnosis/run_stage.py"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_stage(tmp_path, first_action):
    stage = tmp_path / "stage"
    stage.mkdir()
    controller = stage / "run_stage.py"
    controller.write_bytes(CONTROLLER.read_bytes())
    executable = tmp_path / ".venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    diagnostic = tmp_path / "notebooks/multi_map_phase3_q2_failure_diagnose.py"
    diagnostic.parent.mkdir()
    diagnostic.write_text(
        "import json, pathlib, sys, time\n"
        "a=sys.argv\n"
        "source=pathlib.Path(a[a.index('--input')+1])\n"
        "output=pathlib.Path(a[a.index('--output')+1])\n"
        "action=json.loads(source.read_text())['action']\n"
        "output.write_text(json.dumps({'action':action}))\n"
        "if action=='sleep': time.sleep(5)\n"
        "if action=='fail': sys.exit(2)\n"
    )
    cases = []
    for index, action in enumerate((first_action, "complete")):
        journal = tmp_path / f"input{index}.json"
        journal.write_text(json.dumps(dict(action=action)))
        cases.append(
            dict(
                name=f"case{index}",
                input=str(journal),
                input_sha256=sha(journal),
                family="drift_k2",
                fold=0,
                mc_seeds=[71],
            )
        )
    protocol = stage / "stage-protocol.json"
    protocol.write_text(
        json.dumps(
            dict(
                cases=cases,
                active_run_wall_budget_seconds=3,
                per_case_process_cap_seconds=0.1 if first_action == "sleep" else 1,
                graceful_kill_seconds=0.1,
                previous_campaign_active_seconds=534.4655156,
                combined_campaign_budget_seconds=900,
            )
        )
    )
    (stage / "diagnostic-source-freeze.json").write_text(
        json.dumps(
            dict(
                stage_protocol_sha256=sha(protocol),
                source_hashes={str(diagnostic): sha(diagnostic)},
            )
        )
    )
    return stage, controller, diagnostic


@pytest.mark.parametrize("action", ["complete", "fail", "sleep"])
def test_actual_watchdog_budget_stop_and_preservation(tmp_path, action):
    stage, controller, _ = setup_stage(tmp_path, action)
    run = subprocess.run(
        [sys.executable, str(controller)], cwd=tmp_path, capture_output=True, timeout=10
    )
    assert run.returncode == 0, run.stderr.decode()
    summary = json.loads((stage / "resource-summary.json").read_text())
    receipts = summary["receipts"]
    assert len(receipts) == (2 if action == "complete" else 1)
    assert summary["cap_hits"] == int(action == "sleep")
    if action == "sleep":
        assert receipts[0]["exit_code"] != 0
    else:
        assert receipts[0]["exit_code"] == (2 if action == "fail" else 0)
    assert summary["active_run_wall_seconds"] == sum(
        r["wall_seconds"] for r in receipts
    )
    assert summary["combined_campaign_active_seconds"] == pytest.approx(
        534.4655156 + summary["active_run_wall_seconds"]
    )
    assert summary["active_run_wall_seconds"] < 3
    assert (stage / "case0.json").exists()
    assert (stage / "case1.json").exists() == (action == "complete")
    before = (stage / "case0.json").read_bytes()
    repeat = subprocess.run(
        [sys.executable, str(controller)], cwd=tmp_path, capture_output=True, timeout=10
    )
    assert repeat.returncode != 0
    assert (stage / "case0.json").read_bytes() == before


def test_source_mutation_prevents_any_diagnostic_process(tmp_path):
    stage, controller, diagnostic = setup_stage(tmp_path, "complete")
    diagnostic.write_text(diagnostic.read_text() + "\n# changed after freeze\n")
    run = subprocess.run(
        [sys.executable, str(controller)], cwd=tmp_path, capture_output=True, timeout=10
    )
    assert run.returncode != 0
    assert b"Frozen source changed" in run.stderr
    assert not (stage / "case0.json").exists()
