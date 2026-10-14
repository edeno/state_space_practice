"""Retain reporting-only auxiliary gate failures; no scientific data are used."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT / "notebooks/multi_map_phase3_evidence_report.py"
SOURCE = REPORT.read_text()
SHA = hashlib.sha256(SOURCE.encode()).hexdigest()
sys.path.insert(0, str(ROOT / "notebooks"))
NAMESPACE = dict(__name__="ssp_independent_auxiliary_report", __file__=str(REPORT))
exec(compile(SOURCE, str(REPORT), "exec"), NAMESPACE)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def fixture_rows():
    rows = []
    for seed in range(2200, 2206):
        gamma = []
        for stratum in (
            "unvisited_local",
            "new_direction",
            "disconnected_prior",
            "direct_revisit",
            "historical_dormant",
        ):
            gamma.append(
                dict(
                    seed=seed,
                    mechanism="proper_prior",
                    support_stratum=stratum,
                    field_coverage=0.95,
                    count_coverage=0.95,
                    field_width=1.0,
                    count_width=10.0,
                    deliberately_degraded_field_coverage=0.5,
                )
            )
        states = [
            dict(
                seed=seed,
                generator="proper_gaussian_field_prior_with_plug_in_transition_fit",
                neurons=4,
                noisy=False,
                field_scope="training-fitted proper-prior fields integrated with whole-sequence draws",
                accuracy=0.6,
                brier=0.4,
                confidence=0.6,
                credible_set_95_coverage=0.95,
                credible_set_95_size=1.9,
                deliberately_degraded_hard_assignment_coverage=0.6,
                state_numerically_qualified=True,
            )
        ]
        gaussian = [
            dict(
                seed=seed,
                mechanism=mechanism,
                q=q,
                support=support,
                field_coverage=0.95,
                field_width=1.0,
                count_coverage=0.95,
                count_width=10.0,
                resolved=True,
                forward_score_resolved=True,
            )
            for mechanism, q in (
                ("proper_static_prior", 0.0),
                ("proper_drift_prior", 0.02),
            )
            for support in (
                "unvisited_connected_interpolation",
                "new_direction_at_trained_position",
                "disconnected_prior",
                "direct_revisit",
                "historical_dormant",
            )
        ]
        for case, value in (
            ("prediction", dict(prequential=gamma, fitted_state_calibration=states)),
            ("gaussian", dict(records=gaussian)),
        ):
            rows.append(
                dict(
                    job=dict(name=f"fixture-{case}-{seed}", case=case, seed=seed),
                    status="completed",
                    value=value,
                    resource=dict(status="completed"),
                    result_sha256="fixture-only",
                )
            )
    rows.extend(
        [
            dict(
                job=dict(
                    name="fixture-information", case="information_controls", seed=2200
                ),
                status="completed",
                resource=dict(status="completed"),
                result_sha256="fixture-only",
                value={
                    name: dict(first_unchanged=True, first_forecasts=6)
                    for name in (
                        "gaussian_count_mutation",
                        "gaussian_trajectory_mutation",
                        "gamma_count_mutation",
                    )
                },
            ),
            dict(
                job=dict(name="fixture-audit", case="numerical_audit", seed=2100),
                status="completed",
                resource=dict(status="completed"),
                result_sha256="fixture-only",
                value=dict(qualified=True),
            ),
        ]
    )
    return rows


def gate_fault(case):
    rows = fixture_rows()
    for row in rows:
        value = row["value"]
        if case == "missing_gamma_stratum":
            value["prequential"] = [
                r
                for r in value.get("prequential", [])
                if r["support_stratum"] != "new_direction"
            ]
        elif case == "missing_gaussian_stratum":
            value["records"] = [
                r
                for r in value.get("records", [])
                if r["support"] != "disconnected_prior"
            ]
        elif (
            case == "zero_gamma_first_forecasts"
            and row["job"]["case"] == "information_controls"
        ):
            value["gamma_count_mutation"]["first_forecasts"] = 0
        elif (
            case == "partial_gaussian_first_forecasts"
            and row["job"]["case"] == "information_controls"
        ):
            value["gaussian_count_mutation"]["first_forecasts"] = 1
        elif (
            case == "false_nested_information_control"
            and row["job"]["case"] == "information_controls"
        ):
            value["gaussian_count_mutation"]["first_unchanged"] = False
    summary = NAMESPACE["calibration"](rows)
    validation = dict(qualified=True)
    if case == "foreign_validation_audit":
        validation.update(seed=2200, source_sha256="foreign", config=dict(k=1))
    elif case == "failed_retained_validation_audit":
        validation["qualified"] = False
    gates = NAMESPACE["program_gates"](rows, summary, validation)
    target = (
        "largest_joint_numerical_audit"
        if "validation_audit" in case
        else "information_controls"
        if "forecasts" in case or "information_control" in case
        else "count_field_calibration"
    )
    return dict(
        case=case,
        target_gate=target,
        expected_qualified=case == "baseline",
        actual_qualified=gates[target]["qualified"],
        raw_denominators=summary["raw_denominators"],
    )


def collect_foreign_top_seed(case):
    with tempfile.TemporaryDirectory(
        prefix="ssp-aux-foreign-fixture-", dir="/private/tmp"
    ) as directory:
        directory = Path(directory)
        job = dict(
            name="fixture",
            case=case,
            seed=2200 if case == "information_controls" else 2100,
        )
        manifest_path = directory / "manifest.json"
        write(manifest_path, dict(jobs=[job]))
        execution = dict(source_sha256="fixture", manifest_sha256=digest(manifest_path))
        write(directory / "execution-receipt.json", execution)
        folder = directory / "fixture"
        folder.mkdir()
        write(folder / "result.json", dict(seed=999, qualified=True, draws=1))
        write(
            folder / "job-receipt.json",
            execution
            | dict(
                job=job,
                status="completed",
                result_sha256=digest(folder / "result.json"),
            ),
        )
        write(folder / "resource.json", dict(status="completed"))
        error = None
        try:
            _, rows = NAMESPACE["collect"](manifest_path, directory)
            accepted = rows[0]["value"]["seed"] == 999
        except ValueError as exception:
            error = str(exception)
            accepted = False
        return dict(
            case=case, expected_accepted=False, actual_accepted=accepted, error=error
        )


def main():
    result = dict(
        reviewer="/root/phase2_independent_review",
        source_sha256=SHA,
        scope="Reporting fixtures only; arbitrary coverage values are not scientific calibration results",
        gate_controls=[
            gate_fault(case)
            for case in (
                "baseline",
                "missing_gamma_stratum",
                "missing_gaussian_stratum",
                "zero_gamma_first_forecasts",
                "partial_gaussian_first_forecasts",
                "foreign_validation_audit",
                "failed_retained_validation_audit",
                "false_nested_information_control",
            )
        ],
        foreign_seed_controls=[
            collect_foreign_top_seed(case)
            for case in ("information_controls", "numerical_audit")
        ],
        source_changed_during_checks=digest(REPORT) != SHA,
    )
    assert result["source_changed_during_checks"] is False
    write(
        Path(__file__).with_name("retained-aux-evidence-report-source.json"),
        dict(source_sha256=SHA, source=SOURCE),
    )
    write(Path(__file__).with_suffix(".json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
