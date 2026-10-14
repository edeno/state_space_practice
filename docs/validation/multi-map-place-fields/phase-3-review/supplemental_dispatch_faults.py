"""Retained reporting fixtures for supplemental dispatch membership and duplicates."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
SNAPSHOT = Path(__file__).with_name("retained-dispatch-report-sources.json")
SOURCES = json.loads(SNAPSHOT.read_text())
sys.path.insert(0, str(ROOT / "notebooks"))


def namespace(file):
    value = SOURCES[file]
    assert hashlib.sha256(value["source"].encode()).hexdigest() == value["sha256"]
    ns = dict(__name__="ssp_independent_dispatch", __file__=str(ROOT / file))
    exec(compile(value["source"], str(ROOT / file), "exec"), ns)
    return ns


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def primary(case):
    with tempfile.TemporaryDirectory(
        prefix="ssp-primary-dispatch-fixture-", dir="/private/tmp"
    ) as directory:
        directory = Path(directory)
        root, extra, out = (
            directory / "original",
            directory / "extra",
            directory / "out",
        )
        root.mkdir()
        extra.mkdir()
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
        protocol = dict(version="reporting-fixture-only", score_margin=0.002)
        manifest = directory / "manifest.json"
        write(
            manifest,
            dict(jobs=jobs, protocol=protocol, program_requirements=["fixture-gate"]),
        )
        execution = dict(
            source_sha256="fixture-source", manifest_sha256=digest(manifest)
        )
        write(root / "execution-receipt.json", execution)
        write(root / "gate-evidence.json", dict(scope="reporting fixture only"))
        write(
            root / "program-qualification.json",
            execution
            | dict(
                gates={
                    "fixture-gate": dict(
                        qualified=True,
                        evidence=[
                            dict(
                                path="gate-evidence.json",
                                sha256=digest(root / "gate-evidence.json"),
                            )
                        ],
                    )
                }
            ),
        )
        extra_manifest = directory / "extra-manifest.json"
        listed = [jobs[1]]
        if case == "duplicate_supplemental_names":
            listed = [jobs[1], jobs[1]]
        write(
            extra_manifest,
            dict(
                jobs=listed,
                protocol=protocol,
                dispatch_parent_manifest_sha256=execution["manifest_sha256"],
            ),
        )
        extra_execution = dict(
            source_sha256="fixture-source", manifest_sha256=digest(extra_manifest)
        )
        if case == "changed_source":
            extra_execution["source_sha256"] = "foreign-source"
        write(extra / "execution-receipt.json", extra_execution)

        def artifact(folder_root, job, bound):
            folder = folder_root / job["name"]
            folder.mkdir(exist_ok=True)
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
                planted_taxonomy="shared_recurrence_alternative",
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
            write(folder / "result.json", value)
            write(folder / "resource.json", dict(status="completed", exit_code=0))
            write(
                folder / "job-receipt.json",
                bound
                | dict(
                    job=job,
                    status="completed",
                    result_sha256=digest(folder / "result.json"),
                ),
            )

        if case == "unlisted_supplemental_folder":
            artifact(extra, jobs[0], extra_execution)
        else:
            artifact(root, jobs[0], execution)
        artifact(extra, jobs[1], extra_execution)
        if case == "duplicate_original_and_supplemental":
            artifact(root, jobs[1], execution)
        error, summary = None, None
        try:
            namespace("notebooks/multi_map_phase3_full_report.py")["run"](
                manifest,
                root,
                out,
                supplemental_manifest=extra_manifest,
                supplemental_root=extra,
            )
            summary = json.loads((out / "summary.json").read_text())
        except ValueError as exception:
            error = str(exception)
        return dict(
            case=case,
            expected_rejected=case != "valid_disjoint",
            rejected=error is not None,
            error=error,
            expected_records=None if summary is None else summary["expected_records"],
            scientific_positive=None
            if summary is None
            else summary["cases"][0]["scientific_recurrence_supported"],
        )


def auxiliary_duplicate_pending():
    with tempfile.TemporaryDirectory(
        prefix="ssp-aux-dispatch-fixture-", dir="/private/tmp"
    ) as directory:
        directory = Path(directory)
        root, extra, reference, out = (
            directory / name for name in ("original", "extra", "reference", "out")
        )
        for path in (root, extra, reference):
            path.mkdir()
        job = dict(name="fixture-prediction", case="prediction", seed=2200)
        manifest = directory / "manifest.json"
        write(manifest, dict(jobs=[job]))
        execution = dict(
            source_sha256="fixture-source", manifest_sha256=digest(manifest)
        )
        write(root / "execution-receipt.json", execution)
        write(reference / "execution-receipt.json", execution)
        extra_manifest = directory / "extra-manifest.json"
        write(
            extra_manifest,
            dict(
                jobs=[job, copy.deepcopy(job)],
                dispatch_parent_manifest_sha256=execution["manifest_sha256"],
            ),
        )
        write(
            extra / "execution-receipt.json",
            dict(
                source_sha256="fixture-source", manifest_sha256=digest(extra_manifest)
            ),
        )
        error = None
        args = [
            "fixture",
            "--manifest",
            str(manifest),
            "--root",
            str(root),
            "--reference-root",
            str(reference),
            "--out",
            str(out),
            "--supplemental-manifest",
            str(extra_manifest),
            "--supplemental-root",
            str(extra),
        ]
        try:
            with patch.object(sys, "argv", args):
                namespace("notebooks/multi_map_phase3_evidence_report.py")["main"]()
        except ValueError as exception:
            error = str(exception)
        return dict(
            case="duplicate_not_started_supplemental_names",
            expected_rejected=True,
            rejected=error is not None,
            error=error,
        )


def main():
    result = dict(
        reviewer="/root/phase2_independent_review",
        source_sha256={file: source["sha256"] for file, source in SOURCES.items()},
        scope="Retained reporting fixtures only; arbitrary example scores are not final/scientific evidence",
        primary=[
            primary(case)
            for case in (
                "valid_disjoint",
                "unlisted_supplemental_folder",
                "duplicate_supplemental_names",
                "duplicate_original_and_supplemental",
                "changed_source",
            )
        ],
        auxiliary=auxiliary_duplicate_pending(),
    )
    write(Path(__file__).with_suffix(".json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
