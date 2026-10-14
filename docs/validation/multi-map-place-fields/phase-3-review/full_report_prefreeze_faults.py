"""Tiny reporting fixtures only: no fitted model and no final data are evaluated."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT / "notebooks/multi_map_phase3_full_report.py"
SOURCE = REPORT.read_text()
SHA = hashlib.sha256(SOURCE.encode()).hexdigest()


def fixture(case):
    with tempfile.TemporaryDirectory(
        prefix="ssp-report-prefreeze-fault-", dir="/private/tmp"
    ) as directory:
        folder = Path(directory)
        root, out = folder / "results", folder / "report"
        root.mkdir()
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
            for seed in (2200, 2201)
        ]
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps(dict(jobs=jobs)))
        manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
        source_sha = hashlib.sha256(
            b"Controlled reporting fixture, not a numerical source receipt"
        ).hexdigest()
        (root / "execution-receipt.json").write_text(
            json.dumps(dict(source_sha256=source_sha, manifest_sha256=manifest_sha))
        )
        if case == "failed_program_gate":
            (root / "program-qualification.json").write_text(
                json.dumps(dict(status="unmet", largest_dimension_audit="failed"))
            )
        for job in jobs:
            record = root / job["name"]
            record.mkdir()
            (record / "job-receipt.json").write_text(
                json.dumps(
                    dict(
                        job=job,
                        source_sha256=source_sha,
                        manifest_sha256=manifest_sha,
                        status="completed",
                    )
                )
            )
            value = dict(
                status="executed",
                config=dict(seed=job["seed"]),
                evaluation_role="final",
                case_name="fixture-only",
                jax_enable_x64=True,
                protocol=dict(version="fixture-only"),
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
                    jax_enable_x64=False,
                    runtime_config_sha256="wrong-runtime",
                    protocol=dict(version="wrong-protocol"),
                )
            (record / "result.json").write_text(json.dumps(value))
            (record / "resource.json").write_text(
                json.dumps(dict(status="completed", exit_code=0))
            )
        namespace = dict(__name__="ssp_independent_full_report", __file__=str(REPORT))
        exec(compile(SOURCE, str(REPORT), "exec"), namespace)
        error, scientific = None, None
        try:
            namespace["run"](manifest, root, out)
            summary = json.loads((out / "summary.json").read_text())
            scientific = summary["cases"][0]["scientific_recurrence_supported"]
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        return dict(
            case=case,
            expected_scientific_support=False,
            actual_scientific_support=scientific,
            rejected=error is not None,
            error=error,
        )


def main():
    result = dict(
        reviewer="/root/phase2_independent_review",
        report_source_sha256=SHA,
        scope="Reporting fault fixtures only; arbitrary example scores are not simulation/scientific results",
        cases=[
            fixture(case)
            for case in ("failed_program_gate", "foreign_result", "planted_null")
        ],
        source_changed_during_checks=hashlib.sha256(REPORT.read_bytes()).hexdigest()
        != SHA,
    )
    Path(__file__).with_name("retained-full-report-source.json").write_text(
        json.dumps(dict(source_sha256=SHA, source=SOURCE), indent=2) + "\n"
    )
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
