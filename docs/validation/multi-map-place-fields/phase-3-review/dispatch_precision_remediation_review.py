"""Current reporting-only dispatch membership and precision/configuration guards."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import supplemental_dispatch_faults as retained

ROOT = Path(__file__).resolve().parents[4]
FILES = (
    "notebooks/multi_map_phase3_full_report.py",
    "notebooks/multi_map_phase3_evidence_report.py",
)


def hashes():
    return {
        file: hashlib.sha256((ROOT / file).read_bytes()).hexdigest() for file in FILES
    }


def binding_control(case):
    role = case.split("_", 1)[0]
    seed = 2100 if role == "numerical" else 2200
    job_case = (
        "numerical_audit"
        if role == "numerical"
        else "information_controls"
        if role == "information"
        else role
    )
    with tempfile.TemporaryDirectory(
        prefix="ssp-precision-binding-fixture-", dir="/private/tmp"
    ) as directory:
        directory = Path(directory)
        job = dict(name="fixture", case=job_case, seed=seed)
        manifest = directory / "manifest.json"
        retained.write(manifest, dict(jobs=[job]))
        execution = dict(
            source_sha256="fixture-source", manifest_sha256=retained.digest(manifest)
        )
        retained.write(directory / "execution-receipt.json", execution)
        folder = directory / "fixture"
        folder.mkdir()
        value = dict(seed=seed, jax_enable_x64=True, draws=4096)
        if role == "numerical":
            value.update(
                config=dict(
                    neurons=6,
                    spatial_rank=8,
                    k=3,
                    train_bins=9600,
                    q=0.02,
                    clock="elapsed",
                    map_specific=True,
                ),
                expected_predictions=12,
            )
        if case.endswith("precision_false"):
            value["jax_enable_x64"] = False
        elif case.endswith("precision_missing"):
            value.pop("jax_enable_x64")
        elif case.endswith("seed_missing"):
            value.pop("seed")
        elif case.endswith("seed_foreign"):
            value["seed"] = 999
        elif case.endswith("draws_foreign"):
            value["draws"] = 128
        elif case.endswith("k_foreign"):
            value["config"]["k"] = 1
        elif case.endswith("q_foreign"):
            value["config"]["q"] = 0.2
        elif case.endswith("rank_foreign"):
            value["config"]["spatial_rank"] = 4
        elif case.endswith("coupled_foreign"):
            value["config"]["map_specific"] = False
        elif case.endswith("predictions_foreign"):
            value["expected_predictions"] = 1
        retained.write(folder / "result.json", value)
        retained.write(
            folder / "job-receipt.json",
            execution
            | dict(
                job=job,
                status="completed",
                result_sha256=retained.digest(folder / "result.json"),
            ),
        )
        retained.write(folder / "resource.json", dict(status="completed"))
        error = None
        try:
            retained.namespace(FILES[1])["collect"](manifest, directory)
        except ValueError as exception:
            error = str(exception)
        expected_rejected = not case.endswith("valid")
        assert (error is not None) == expected_rejected, (case, error)
        return dict(case=case, rejected=error is not None, error=error, passed=True)


def auxiliary_disjoint():
    with tempfile.TemporaryDirectory(
        prefix="ssp-aux-disjoint-fixture-", dir="/private/tmp"
    ) as directory:
        directory = Path(directory)
        root, extra, reference, out = (
            directory / name for name in ("original", "extra", "reference", "out")
        )
        for folder in (root, extra, reference):
            folder.mkdir()
        jobs = [
            dict(name=f"fixture-{seed}", case="prediction", seed=seed)
            for seed in (2200, 2201)
        ]
        manifest = directory / "manifest.json"
        retained.write(manifest, dict(jobs=jobs))
        execution = dict(
            source_sha256="fixture-source", manifest_sha256=retained.digest(manifest)
        )
        retained.write(root / "execution-receipt.json", execution)
        retained.write(reference / "execution-receipt.json", execution)
        extra_manifest = directory / "extra-manifest.json"
        retained.write(
            extra_manifest,
            dict(
                jobs=jobs[1:],
                dispatch_parent_manifest_sha256=execution["manifest_sha256"],
            ),
        )
        extra_execution = dict(
            source_sha256="fixture-source",
            manifest_sha256=retained.digest(extra_manifest),
        )
        retained.write(extra / "execution-receipt.json", extra_execution)
        for job, artifact_root, bound in (
            (jobs[0], root, execution),
            (jobs[1], extra, extra_execution),
        ):
            folder = artifact_root / job["name"]
            folder.mkdir()
            retained.write(folder / "result.json", dict(jax_enable_x64=True))
            retained.write(
                folder / "job-receipt.json",
                bound
                | dict(
                    job=job,
                    status="completed",
                    result_sha256=retained.digest(folder / "result.json"),
                ),
            )
            retained.write(folder / "resource.json", dict(status="completed"))
        argv = [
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
        with patch.object(sys, "argv", argv):
            retained.namespace(FILES[1])["main"]()
        value = json.loads((out / "calibration.json").read_text())
        assert len(value["resources"]) == 2
        assert {row["job"]["name"] for row in value["resources"]} == {
            job["name"] for job in jobs
        }
        assert all(row["status"] == "completed" for row in value["resources"])
        for gate in value["gates"].values():
            assert gate["qualified"] is False  # No calibration rows in this fixture.
            for evidence in gate["evidence"]:
                file = reference / evidence["path"]
                assert file.exists() and retained.digest(file) == evidence["sha256"]
        return dict(
            original_records=1,
            supplemental_records=1,
            combined_resources=2,
            original_denominator_preserved=True,
            evidence_paths_and_hashes_verified=True,
            calibration_gates_unqualified=True,
            passed=True,
        )


def main():
    before = hashes()
    retained.SOURCES = {
        file: dict(source=(ROOT / file).read_text(), sha256=before[file])
        for file in FILES
    }
    primary = [
        retained.primary(case)
        for case in (
            "valid_disjoint",
            "unlisted_supplemental_folder",
            "duplicate_supplemental_names",
            "duplicate_original_and_supplemental",
            "changed_source",
        )
    ]
    for result in primary:
        assert result["rejected"] == result["expected_rejected"], result
    auxiliary = retained.auxiliary_duplicate_pending()
    assert auxiliary["rejected"] is True, auxiliary
    result = dict(
        reviewer="/root/phase2_independent_review",
        source_sha256=before,
        scope="Reporting-only fixtures; no fit, calibration, model selection or final data evaluated",
        supplemental_primary=primary,
        supplemental_auxiliary=auxiliary,
        valid_auxiliary_disjoint=auxiliary_disjoint(),
        binding=[
            binding_control(case)
            for case in (
                "prediction_valid",
                "prediction_precision_false",
                "prediction_precision_missing",
                "resolution_valid",
                "resolution_precision_false",
                "resolution_precision_missing",
                "gaussian_valid",
                "gaussian_draws_foreign",
                "information_valid",
                "information_seed_missing",
                "information_seed_foreign",
                "information_draws_foreign",
                "numerical_valid",
                "numerical_k_foreign",
                "numerical_q_foreign",
                "numerical_rank_foreign",
                "numerical_coupled_foreign",
                "numerical_predictions_foreign",
            )
        ],
        source_changed_during_checks=hashes() != before,
    )
    assert result["source_changed_during_checks"] is False
    retained.write(Path(__file__).with_suffix(".json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
