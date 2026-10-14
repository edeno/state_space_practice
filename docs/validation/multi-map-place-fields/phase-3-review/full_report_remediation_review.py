"""Bound reporting fixtures; these example scores are not scientific evidence."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT / "notebooks/multi_map_phase3_full_report.py"
SOURCE = REPORT.read_text()
SOURCE_SHA = hashlib.sha256(SOURCE.encode()).hexdigest()
NAMESPACE = dict(__name__="ssp_independent_full_report", __file__=str(REPORT))
exec(compile(SOURCE, str(REPORT), "exec"), NAMESPACE)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def fixture(case):
    with tempfile.TemporaryDirectory(
        prefix="ssp-full-report-remediation-", dir="/private/tmp"
    ) as directory:
        directory = Path(directory)
        root, out = directory / "results", directory / "report"
        root.mkdir()
        seeds = (2200,) if case == "singleton" else (2200, 2201)
        jobs = [
            dict(
                name=f"fixture-{seed}",
                case="fixture-only",
                role="final",
                seed=seed,
                config=dict(
                    seed=seed, evaluation_role="final", case_name="fixture-only"
                ),
                args=[],
            )
            for seed in seeds
        ]
        required = [
            "largest_joint_numerical_audit",
            "count_field_calibration",
            "state_calibration",
            "information_controls",
        ]
        protocol = dict(version="independent-report-fixture", score_margin=0.002)
        manifest_path = directory / "manifest.json"
        write(
            manifest_path,
            dict(jobs=jobs, program_requirements=required, protocol=protocol),
        )
        execution = dict(
            source_sha256=hashlib.sha256(b"fixture numerical source").hexdigest(),
            manifest_sha256=digest(manifest_path),
        )
        write(root / "execution-receipt.json", execution)
        write(root / "fixture-evidence.json", dict(scope="reporting fixture only"))
        qualification = execution | dict(
            gates={
                name: dict(
                    qualified=True,
                    evidence=[
                        dict(
                            path="fixture-evidence.json",
                            sha256=digest(root / "fixture-evidence.json"),
                        )
                    ],
                )
                for name in required
            }
        )
        if case == "failed_program_gate":
            qualification["gates"][required[0]]["qualified"] = False
        elif case == "unbound_program_evidence":
            qualification["gates"][required[0]]["evidence"][0]["sha256"] = "wrong"
        elif case == "missing_program_evidence":
            qualification["gates"][required[0]]["evidence"] = []
        elif case == "foreign_program_source":
            qualification["source_sha256"] = "wrong"
        if case != "missing_program_receipt":
            write(root / "program-qualification.json", qualification)
        for index, job in enumerate(jobs):
            folder = root / job["name"]
            folder.mkdir()
            if case == "not_started" and index == 1:
                continue
            value = dict(
                status="executed",
                config=dict(seed=job["seed"]),
                evaluation_role="final",
                case_name="fixture-only",
                runtime_config_sha256=hashlib.sha256(
                    json.dumps(job["config"], sort_keys=True).encode()
                ).hexdigest(),
                jax_enable_x64=True,
                protocol=protocol,
                planted_taxonomy="no_shared_recurrence_null"
                if case == "planted_null"
                else "shared_recurrence_alternative",
                interpretation="candidate_recurrence",
                recording_decision=dict(
                    procedure_flag=True,
                    gates=dict(missing_competitors=[]),
                    effects=[
                        dict(
                            competitor="static_k1",
                            nats_per_entry=0.02,
                            resolved=True,
                            numerical_lower_folds=[0.019, 0.019],
                        )
                    ],
                ),
            )
            if case == "foreign_result":
                value.update(
                    config=dict(seed=2000),
                    evaluation_role="development",
                    case_name="wrong-case",
                    runtime_config_sha256="wrong-runtime",
                    protocol=dict(version="wrong-protocol"),
                    jax_enable_x64=False,
                )
            elif case.startswith("foreign_"):
                field = case.removeprefix("foreign_")
                value[field] = {
                    "config": dict(seed=2000),
                    "evaluation_role": "development",
                    "case_name": "wrong-case",
                    "runtime_config_sha256": "wrong-runtime",
                    "protocol": dict(version="wrong-protocol"),
                    "jax_enable_x64": False,
                }.get(field, value.get(field))
            elif case == "missing_competitor":
                value["recording_decision"]["gates"]["missing_competitors"] = ["gain"]
            elif case == "numerical_lower_below_margin":
                value["recording_decision"]["effects"][0]["numerical_lower_folds"] = [
                    -0.001,
                    -0.001,
                ]
            write(folder / "result.json", value)
            job_receipt = execution | dict(
                job=job,
                status="running" if case == "running" else "completed",
                result_sha256=digest(folder / "result.json"),
            )
            if case == "result_hash_mismatch":
                job_receipt["result_sha256"] = "wrong"
            write(folder / "job-receipt.json", job_receipt)
            write(
                folder / "resource.json",
                dict(
                    status="failed" if case == "resource_failed" else "completed",
                    exit_code=1 if case == "resource_failed" else 0,
                ),
            )
        error, summary = None, None
        try:
            NAMESPACE["run"](manifest_path, root, out)
            summary = json.loads((out / "summary.json").read_text())
        except ValueError as exception:
            error = f"{type(exception).__name__}: {exception}"
        expected_rejection = case in {
            "foreign_result",
            "foreign_config",
            "foreign_evaluation_role",
            "foreign_case_name",
            "foreign_runtime_config_sha256",
            "foreign_protocol",
            "foreign_jax_enable_x64",
            "result_hash_mismatch",
        }
        if expected_rejection:
            assert error is not None, (case, summary)
        else:
            assert error is None, (case, error)
            row = summary["cases"][0]
            assert row["records"] == len(jobs)
            assert row["scientific_recurrence_supported"] is (case == "positive")
            if case == "planted_null":
                assert row["null_false_calls"] == len(jobs)
                assert row["positive_procedure_flags"] == len(jobs)
            if case == "singleton":
                assert row["raw_effects"]["static_k1"]["interval"] is None
            if case == "not_started":
                assert len(summary["pending"]) == 1
        return dict(
            case=case,
            expected_scientific_support=case == "positive",
            actual_scientific_support=None
            if summary is None
            else summary["cases"][0]["scientific_recurrence_supported"],
            rejected=error is not None,
            error=error,
            records=None if summary is None else summary["expected_records"],
            null_false_calls=None
            if summary is None
            else summary["cases"][0]["null_false_calls"],
            passed=True,
        )


def main():
    cases = [
        "positive",
        "failed_program_gate",
        "foreign_result",
        "planted_null",
        "unbound_program_evidence",
        "missing_program_evidence",
        "foreign_program_source",
        "missing_program_receipt",
        "foreign_config",
        "foreign_evaluation_role",
        "foreign_case_name",
        "foreign_runtime_config_sha256",
        "foreign_protocol",
        "foreign_jax_enable_x64",
        "result_hash_mismatch",
        "resource_failed",
        "not_started",
        "running",
        "missing_competitor",
        "numerical_lower_below_margin",
        "singleton",
    ]
    result = dict(
        reviewer="/root/phase2_independent_review",
        report_source_sha256=SOURCE_SHA,
        scope="Reporting fixtures only; arbitrary scores do not evaluate fitted models or scientific power",
        cases=[fixture(case) for case in cases],
        source_changed_during_checks=digest(REPORT) != SOURCE_SHA,
    )
    assert result["source_changed_during_checks"] is False
    write(Path(__file__).with_suffix(".json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
