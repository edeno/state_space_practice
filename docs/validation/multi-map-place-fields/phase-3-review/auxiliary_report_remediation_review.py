"""Complete auxiliary reporting fixtures, never fitted calibration evidence."""

from __future__ import annotations

import copy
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


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_rows():
    rows = []
    scopes = (
        "training-fitted MAP fields; field uncertainty not integrated in this arm",
        "training-fitted proper-prior fields integrated with whole-sequence draws",
    )
    for seed in range(2200, 2206):
        gamma = []
        for mechanism in ("proper_prior", "physical_mismatch", "shared_noise"):
            for visit, contexts in (
                (2, ((2, 0), (0, 1), (4, 0))),
                (3, ((2, 0), (0, 1), (4, 0))),
                (4, ((0, 0), (1, 0), (2, 0), (0, 1), (4, 0))),
            ):
                for context in contexts:
                    gamma.append(
                        dict(
                            seed=seed,
                            mechanism=mechanism,
                            visit=visit,
                            context=context,
                            support_stratum="historical_dormant"
                            if visit == 4
                            else "direct_revisit"
                            if visit == 3
                            else {
                                (2, 0): "unvisited_local",
                                (0, 1): "new_direction",
                                (4, 0): "disconnected_prior",
                            }[context],
                            field_coverage=0.95,
                            count_coverage=0.95,
                            field_width=1.0,
                            count_width=10.0,
                            deliberately_degraded_field_coverage=0.5,
                        )
                    )
        gaussian = []
        for mechanism in (
            "proper_static_prior",
            "proper_drift_prior",
            "physical_mismatch",
        ):
            for q in (0.0, 0.02):
                for visit, contexts in (
                    (2, (2, 3, 4)),
                    (3, (2, 3, 4)),
                    (4, (0, 1, 2, 3, 4)),
                ):
                    for context in contexts:
                        gaussian.append(
                            dict(
                                seed=seed,
                                mechanism=mechanism,
                                q=q,
                                visit=visit,
                                context=context,
                                support="historical_dormant"
                                if visit == 4
                                else "direct_revisit"
                                if visit == 3
                                else {
                                    2: "unvisited_connected_interpolation",
                                    3: "new_direction_at_trained_position",
                                    4: "disconnected_prior",
                                }[context],
                                field_coverage=0.95,
                                count_coverage=0.95,
                                field_width=1.0,
                                count_width=10.0,
                                resolved=True,
                                forward_score_resolved=True,
                            )
                        )
        states = []
        for generator in (
            "physical_fields",
            "proper_gaussian_field_prior_with_plug_in_transition_fit",
        ):
            for n in (4, 16, 32) if generator == "physical_fields" else (4,):
                for noisy in (
                    (False, True) if generator == "physical_fields" else (False,)
                ):
                    for scope in scopes if n == 4 else scopes[:1]:
                        for visit in (5, 6):
                            for fold in (0, 1):
                                states.append(
                                    dict(
                                        seed=seed,
                                        generator=generator,
                                        neurons=n,
                                        noisy=noisy,
                                        field_scope=scope,
                                        visit=visit,
                                        conditioning_cells=tuple(range(fold, n, 2)),
                                        accuracy=0.6,
                                        brier=0.4,
                                        confidence=0.6,
                                        credible_set_95_coverage=0.95,
                                        credible_set_95_size=1.9,
                                        deliberately_degraded_hard_assignment_coverage=0.6,
                                        state_numerically_qualified=True,
                                    )
                                )
        for case, value in (
            ("prediction", dict(prequential=gamma, fitted_state_calibration=states)),
            ("gaussian", dict(records=gaussian, draws=4096)),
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
                value=dict(seed=2200, draws=4096)
                | {
                    name: dict(
                        first_unchanged=True,
                        first_forecasts=3 if name == "gamma_count_mutation" else 6,
                    )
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


def gate_control(case):
    rows = fixture_rows()
    for row in rows:
        value, role = row["value"], row["job"]["case"]
        if case == "missing_gamma_stratum" and role == "prediction":
            value["prequential"] = [
                r
                for r in value["prequential"]
                if r["support_stratum"] != "new_direction"
            ]
        elif case == "missing_gaussian_stratum" and role == "gaussian":
            value["records"] = [
                r for r in value["records"] if r["support"] != "disconnected_prior"
            ]
        elif case == "duplicate_gamma_row" and role == "prediction":
            value["prequential"][0] = copy.deepcopy(value["prequential"][1])
        elif case == "missing_state_fold" and role == "prediction":
            value["fitted_state_calibration"] = [
                r
                for r in value["fitted_state_calibration"]
                if r["conditioning_cells"][0] != 1
            ]
        elif case == "zero_gamma_first_forecasts" and role == "information_controls":
            value["gamma_count_mutation"]["first_forecasts"] = 0
        elif (
            case == "partial_gaussian_first_forecasts"
            and role == "information_controls"
        ):
            value["gaussian_count_mutation"]["first_forecasts"] = 1
        elif (
            case == "false_nested_information_control"
            and role == "information_controls"
        ):
            value["gaussian_trajectory_mutation"]["first_unchanged"] = False
        elif case == "resource_failed" and role == "prediction":
            row["resource"]["status"] = "failed"
        elif case == "running_job" and role == "prediction":
            row["status"] = "running"
    validation = dict(identity_verified=True, value=dict(qualified=True))
    if case == "foreign_validation_audit":
        validation = dict(
            qualified=True, seed=2200, config=dict(k=1), source_sha256="wrong"
        )
    elif case == "failed_retained_validation_audit":
        validation["value"]["qualified"] = False
    summary = NAMESPACE["calibration"](rows)
    gates = NAMESPACE["program_gates"](rows, summary, validation)
    expected = {name: True for name in gates}
    if case in (
        "missing_gamma_stratum",
        "missing_gaussian_stratum",
        "duplicate_gamma_row",
    ):
        expected["count_field_calibration"] = False
    elif case == "missing_state_fold":
        expected["state_calibration"] = False
    elif "forecasts" in case or case == "false_nested_information_control":
        expected["information_controls"] = False
    elif "validation_audit" in case:
        expected["largest_joint_numerical_audit"] = False
    elif case in ("resource_failed", "running_job"):
        expected["count_field_calibration"] = False
        expected["state_calibration"] = False
    actual = {name: gate["qualified"] for name, gate in gates.items()}
    assert actual == expected, (case, expected, actual)
    return dict(
        case=case,
        expected=expected,
        actual=actual,
        raw_denominators=summary["raw_denominators"],
        passed=True,
    )


def identity_control(case):
    role = (
        "information_controls" if case.startswith("information") else "numerical_audit"
    )
    seed = 2200 if role == "information_controls" else 2100
    with tempfile.TemporaryDirectory(
        prefix="ssp-aux-identity-control-", dir="/private/tmp"
    ) as directory:
        directory = Path(directory)
        job = dict(name="fixture", case=role, seed=seed)
        manifest = directory / "manifest.json"
        write(manifest, dict(jobs=[job]))
        execution = dict(source_sha256="fixture", manifest_sha256=digest(manifest))
        write(directory / "execution-receipt.json", execution)
        folder = directory / "fixture"
        folder.mkdir()
        value = dict(
            seed=999 if case.endswith("foreign_seed") else seed,
            qualified=True,
            draws=1 if case.endswith("wrong_draws") else 4096,
        )
        write(folder / "result.json", value)
        write(
            folder / "job-receipt.json",
            execution
            | dict(
                job=job,
                status="completed",
                result_sha256="wrong"
                if case.endswith("wrong_hash")
                else digest(folder / "result.json"),
            ),
        )
        write(folder / "resource.json", dict(status="completed"))
        error = None
        try:
            NAMESPACE["collect"](manifest, directory)
        except ValueError as exception:
            error = str(exception)
        assert error is not None, case
        return dict(case=case, rejected=True, error=error)


def foreign_retained_audit():
    with tempfile.TemporaryDirectory(
        prefix="ssp-foreign-retained-audit-", dir="/private/tmp"
    ) as folder:
        path = Path(folder) / "result.json"
        write(path, dict(qualified=True, seed=2200))
        error = None
        try:
            NAMESPACE["retained_validation_audit"](path)
        except ValueError as exception:
            error = str(exception)
        assert error == "Retained validation audit checksum mismatch"
        return dict(rejected=True, error=error)


def main():
    result = dict(
        reviewer="/root/phase2_independent_review",
        source_sha256=SHA,
        scope="Complete reporting fixtures only; arbitrary coverage values do not evaluate scientific calibration",
        gate_controls=[
            gate_control(case)
            for case in (
                "baseline",
                "missing_gamma_stratum",
                "missing_gaussian_stratum",
                "duplicate_gamma_row",
                "missing_state_fold",
                "zero_gamma_first_forecasts",
                "partial_gaussian_first_forecasts",
                "false_nested_information_control",
                "foreign_validation_audit",
                "failed_retained_validation_audit",
                "resource_failed",
                "running_job",
            )
        ],
        identity_controls=[
            identity_control(case)
            for case in (
                "information_foreign_seed",
                "numerical_foreign_seed",
                "information_wrong_draws",
                "information_wrong_hash",
            )
        ],
        foreign_retained_audit=foreign_retained_audit(),
        source_changed_during_checks=digest(REPORT) != SHA,
    )
    assert result["source_changed_during_checks"] is False
    write(Path(__file__).with_suffix(".json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
