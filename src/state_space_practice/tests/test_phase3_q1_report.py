"""Report receipts bind compressed bytes while preserving independent seed counts."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3] / "notebooks" / "multi_map_phase3_q1_report.py"
)
SPEC = importlib.util.spec_from_file_location("phase3_q1_report", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def bound_result(tmp_path, *, compressed, seed=3100, role="confirmation"):
    protocol = {"confidence": 0.8}
    sources = {"numeric.py": "frozen-source"}
    cfg = {"seed": seed, "role": role}
    result = dict(
        schema="phase3-question1-template-return-v1",
        config=cfg,
        protocol=protocol,
        source_hashes=sources,
        source_unchanged_during_run=True,
        ending_source_hashes=sources,
        identity_sha256=report.digest(
            dict(config=cfg, protocol=protocol, sources=sources)
        ),
        status="completed",
        attempts=[],
        arms={
            arm: {"decision": "unresolved_missing_converged_candidate"}
            for arm in report.ARMS
        },
    )
    payload = json.dumps(result).encode()
    suffix = ".json.gz" if compressed else ".json"
    path = tmp_path / f"seed-{seed}{suffix}"
    path.write_bytes(gzip.compress(payload, mtime=0) if compressed else payload)
    binding = dict(
        path=path.name,
        sha256=report.file_sha(path),
        seed=seed,
        role=role,
        config_sha256=report.digest(cfg),
    )
    return result, binding


def bound_manifest(tmp_path, results):
    stage_protocol = tmp_path / "protocol.md"
    stage_protocol.write_text("Frozen Question 1 pilot\n")
    manifest = dict(
        schema="phase3-q1-report-bindings-v1",
        stage_protocol_path=stage_protocol.name,
        stage_protocol_sha256=report.file_sha(stage_protocol),
        expected_confirmation_seeds=[
            row["seed"] for row in results if row["role"] == "confirmation"
        ],
        protocol_sha256=report.digest({"confidence": 0.8}),
        source_inventory_sha256=report.digest({"numeric.py": "frozen-source"}),
        results=results,
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


@pytest.mark.parametrize("compressed", [False, True])
def test_plain_and_gzip_results_keep_identical_numerical_identity(tmp_path, compressed):
    result, binding = bound_result(tmp_path, compressed=compressed)
    manifest = bound_manifest(tmp_path, [binding])
    _, rows = report.load_bound(manifest)
    assert rows[0]["result"] == result
    assert rows[0]["sha256"] == binding["sha256"]
    summary = report.summarize(rows)
    assert summary["confirmation_seed_count"] == 1
    assert (
        summary["arms"]["stable_sampling"]["observed_return_call_rate"]["applicable"]
        is False
    )
    assert (
        summary["arms"]["stable_sampling"]["observed_return_call_rate"]["interval_95"]
        is None
    )
    # Numerical failure remains a failed control, even though the detector abstains.
    assert (
        summary["arms"]["unsupported_domain"]["expected_outcome_rate"]["successes"] == 0
    )


def test_gzip_receipt_binds_on_disk_bytes_not_decompressed_json(tmp_path):
    result, binding = bound_result(tmp_path, compressed=True)
    binding["sha256"] = report.hashlib.sha256(json.dumps(result).encode()).hexdigest()
    manifest = bound_manifest(tmp_path, [binding])
    with pytest.raises(ValueError, match="checksum mismatch"):
        report.load_bound(manifest)


def test_updated_gzip_checksum_cannot_hide_role_mutation(tmp_path):
    result, binding = bound_result(tmp_path, compressed=True)
    result["config"]["role"] = "development"
    path = tmp_path / binding["path"]
    path.write_bytes(gzip.compress(json.dumps(result).encode(), mtime=0))
    binding["sha256"] = report.file_sha(path)
    manifest = bound_manifest(tmp_path, [binding])
    with pytest.raises(ValueError, match="seed/role"):
        report.load_bound(manifest)


def test_missing_confirmation_remains_denominator_and_development_is_excluded(tmp_path):
    _, first = bound_result(tmp_path, compressed=True, seed=3100)
    _, missing = bound_result(tmp_path, compressed=True, seed=3101)
    _, development = bound_result(
        tmp_path, compressed=False, seed=3000, role="development"
    )
    (tmp_path / missing["path"]).unlink()
    manifest = bound_manifest(tmp_path, [first, missing, development])
    _, rows = report.load_bound(manifest)
    summary = report.summarize(rows)
    assert summary["confirmation_seed_count"] == 2
    assert summary["completed_confirmation_seed_count"] == 1
    assert not summary["confirmation_aggregate_complete"]
    assert summary["arms"]["return"]["expected_outcome_rate"]["seeds"] == 2
    assert summary["arms"]["return"]["incomplete_or_missing_count"] == 1
    assert summary["arms"]["return"]["observed_return_call_rate"]["interval_95"] is None
    assert summary["arms"]["return"]["observed_return_call_rate"]["fraction"] is None
    assert summary["all_matched_controls_and_return_pass"]["interval_95"] is None


@pytest.mark.parametrize("mutation", ["false", "missing", "changed_inventory"])
def test_completed_result_requires_end_source_guard(tmp_path, mutation):
    result, binding = bound_result(tmp_path, compressed=True)
    if mutation == "false":
        result["source_unchanged_during_run"] = False
    elif mutation == "missing":
        del result["source_unchanged_during_run"]
    else:
        result["ending_source_hashes"] = {"numeric.py": "changed"}
    path = tmp_path / binding["path"]
    path.write_bytes(gzip.compress(json.dumps(result).encode(), mtime=0))
    binding["sha256"] = report.file_sha(path)
    manifest = bound_manifest(tmp_path, [binding])
    with pytest.raises(ValueError, match="start/end source"):
        report.load_bound(manifest)


@pytest.mark.parametrize("failed", [None, *report.EARLY_GATES])
def test_incoherent_cell_control_requires_sound_early_templates(failed):
    gates = {name: True for name in (*report.EARLY_GATES, "shared_training_support")}
    gates["heldout_template_contrast"] = False
    if failed is not None:
        gates[failed] = False
    outcome = dict(
        decision="unresolved_failed_gate",
        folds=[
            dict(
                gates=gates,
                failed_gates=[name for name, value in gates.items() if not value],
            )
        ]
        * 2,
    )
    assert report.outcome_success("cell_template_shuffle", outcome) == (failed is None)


def test_incoherent_cell_control_allows_recording_abstention_from_panel_disagreement():
    gates = {name: True for name in (*report.EARLY_GATES, "shared_training_support")}
    outcome = dict(
        decision="unresolved_panel_disagreement",
        folds=[
            dict(decision="no_observed_return_persistence", gates=gates),
            dict(decision="unresolved_failed_gate", gates=gates),
        ],
    )
    assert report.outcome_success("cell_template_shuffle", outcome)
