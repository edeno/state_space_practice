# ruff: noqa: E402
"""Fault-inject reporting provenance; never refit or alter numerical inputs.

Uses copied JSON fixtures outside the live result directory. Raw mutated values
are test fixtures, not additional recordings or scientific results. Reports remain
in the supplied private output directory; the summary retains failed guard checks.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
from copy import deepcopy
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
from scipy.stats import beta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--strict-record", type=Path)
    parser.add_argument("--report-source", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[4]
    report_path = args.report_source or root / "notebooks/multi_map_phase3_report.py"
    source = report_path.read_bytes()
    # Freeze the reporting source for this fault probe so concurrent drafting
    # cannot change the functions between independent checks.
    snapshot = args.output / "report-source-snapshot.py"
    snapshot.write_bytes(source)
    spec = importlib.util.spec_from_file_location("independent_report_probe", snapshot)
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    template = json.loads((args.input / "final-shared_noise-1400.json").read_text())
    freeze = json.loads((args.input / "hardware-qualification.json").read_text())
    checks = []

    def record_check(
        name,
        mutate,
        role="final",
        scenario="shared_noise",
        seed=1400,
        expected_rejected=True,
        fixture_source=None,
    ):
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        fixture = deepcopy(fixture_source if fixture_source is not None else template)
        fixture["extra_map_gain_over_competitors"] = 0.01
        mutate(fixture)
        path = folder / f"{role}-{scenario}-{seed}.json"
        path.write_text(json.dumps(fixture))
        row = report.record_summary(path, freeze=freeze)
        rejected = (
            row["status"] == "invalid" and row["call"] is None and row["gain"] is None
        )
        checks.append(
            dict(
                name=name,
                expected_rejected=expected_rejected,
                rejected=rejected,
                passed=rejected == expected_rejected,
                status=row["status"],
                errors=row.get("provenance_errors"),
                raw_gain=row.get("raw_gain"),
            )
        )
        return row

    record_check("valid_record", lambda _: None, expected_rejected=False)
    record_check("changed_source", lambda r: r.update(source_changed_during_run=True))
    record_check("unknown_source", lambda r: r.update(source_changed_during_run=None))
    record_check("wrong_seed", lambda r: r["config"].update(seed=1401))
    record_check("wrong_scenario", lambda r: r["config"].update(scenario="drift"))
    record_check(
        "old_protocol", lambda r: r["protocol"].update(version="mechanism-pilot-v1")
    )
    record_check(
        "wrong_threshold", lambda r: r["support"].update(matching_threshold=0.98)
    )
    for name, group, key, value in (
        ("wrong_primary_bins", "config", "bins_per_visit", 1000),
        ("wrong_primary_neurons", "config", "n_neurons", 16),
        ("wrong_primary_rank", "config", "spatial_rank", 6),
        ("wrong_primary_corruption", "config", "observation_corruption", False),
        ("wrong_draw_budget", "protocol", "draws", 1024),
        ("wrong_support_seconds", "protocol", "support_seconds", 0),
        ("wrong_parsimony_margin", "protocol", "parsimony_margin", 0),
        ("wrong_primary_threshold", "protocol", "matching_confidence", 0.98),
        ("wrong_precision", "software", "x64", False),
        ("wrong_matmul_precision", "software", "matmul_precision", "default"),
    ):
        record_check(name, lambda r, g=group, k=key, v=value: r[g].update({k: v}))
    if args.strict_record:
        strict_template = json.loads(args.strict_record.read_text())
        for name, mutate, expected_rejected in (
            ("valid_strict_runtime_mask", lambda _: None, False),
            (
                "wrong_strict_runtime_threshold",
                lambda r: r["protocol"].update(matching_confidence=0.9),
                True,
            ),
            (
                "wrong_strict_auxiliary_threshold",
                lambda r: r["strict_support"].update(matching_threshold=0.9),
                True,
            ),
        ):
            record_check(
                name,
                mutate,
                role="strict",
                scenario="registration_error",
                seed=strict_template["config"]["seed"],
                expected_rejected=expected_rejected,
                fixture_source=strict_template,
            )
    record_check("missing_provenance", lambda r: r.update(source_hashes={}))
    record_check(
        "wrong_clean_configuration",
        lambda r: r["config"].update(scenario="markov_oracle"),
        role="clean",
        scenario="markov_oracle",
    )
    partial_folder = args.output / "partial"
    partial_folder.mkdir(exist_ok=True)
    partial = deepcopy(template)
    partial["extra_map_gain_over_competitors"] = 20.0
    partial["interpretation"] = "pending"
    partial.pop("source_changed_during_run", None)
    partial_path = partial_folder / "final-shared_noise-1400.json"
    partial_path.write_text(json.dumps(partial))
    partial_row = report.record_summary(partial_path, freeze=freeze)
    checks.append(
        dict(
            name="partial_gain_excluded",
            passed=partial_row["gain"] is None and partial_row["call"] is None,
            raw_gain=partial_row.get("raw_gain"),
            status=partial_row["status"],
        )
    )
    duplicate_folder = args.output / "duplicate"
    duplicate_folder.mkdir(exist_ok=True)
    rows = []
    for seed in (1400, 1401):
        duplicate = deepcopy(template)
        duplicate["config"]["seed"] = seed
        duplicate["extra_map_gain_over_competitors"] = 0.01
        path = duplicate_folder / f"final-shared_noise-{seed}.json"
        path.write_text(json.dumps(duplicate))
        rows.append(report.record_summary(path, freeze=freeze))
    cohort = report.cohort(rows)
    checks.append(
        dict(
            name="duplicate_inputs_do_not_make_independent_replicates",
            passed=cohort["attempted"] == 2
            and cohort["calls"].get("unresolved") == 2
            and cohort["gain"]["n"] == 0,
            attempted=cohort["attempted"],
            calls=cohort["calls"],
            gain=cohort["gain"],
        )
    )
    interval = report.proportion_interval(0, 6)
    checks.append(
        dict(
            name="zero_of_six_keeps_loose_exact_interval",
            passed=bool(abs(interval[1] - beta.ppf(0.975, 1, 6)) < 1e-14),
            interval=interval,
        )
    )
    singleton = report.mean_interval([0.01])
    checks.append(
        dict(
            name="singleton_gain_has_no_recording_uncertainty_interval",
            passed=singleton == dict(n=1, mean=0.01, recording_bootstrap_95=None),
            summary=singleton,
        )
    )

    def main_check(
        name,
        mutate,
        expected_rejected,
        update_aux_receipt=False,
        expected_invalid_records=None,
    ):
        folder = args.output / name
        inputs, outputs = folder / "input", folder / "report"
        inputs.mkdir(parents=True, exist_ok=True)
        for path in args.input.glob("*.json"):
            shutil.copy2(path, inputs / path.name)
        mutate(inputs)
        if update_aux_receipt:
            receipt_path = inputs / "hardware-qualification.json"
            receipt = json.loads(receipt_path.read_text())
            for filename in (
                "field-calibration.json",
                "state-calibration.json",
                "j16-smoke.json",
            ):
                receipt["artifact_sha256"][filename] = hashlib.sha256(
                    (inputs / filename).read_bytes()
                ).hexdigest()
            receipt_path.write_text(json.dumps(receipt))
        previous = sys.argv
        sys.argv = [str(snapshot), "--input", str(inputs), "--output", str(outputs)]
        error = None
        try:
            report.main()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            sys.argv = previous
        rejected = error is not None
        check = dict(
            name=name,
            expected_rejected=expected_rejected,
            rejected=rejected,
            passed=rejected == expected_rejected,
            error=error,
        )
        if not rejected:
            results = json.loads((outputs / "results.json").read_text())
            check["planned_record_denominator"] = results["attempted_records"]
            check["dataset_status"] = results["dataset_status"]
            if expected_invalid_records is not None:
                check["expected_invalid_records"] = expected_invalid_records
                check["passed"] &= (
                    results["dataset_status"].get("invalid", 0)
                    == expected_invalid_records
                )
            with (outputs / "model-comparison.csv").open() as stream:
                check["csv_columns"] = next(csv.reader(stream))
        checks.append(check)

    main_check("valid_partial_collection", lambda _: None, False)

    def mutate_json(folder, filename, mutate):
        path = folder / filename
        value = json.loads(path.read_text())
        mutate(value)
        path.write_text(json.dumps(value))

    main_check(
        "changed_aux_receipt",
        lambda p: mutate_json(
            p, "field-calibration.json", lambda d: d["results"][0].update(seed=1200)
        ),
        True,
    )
    main_check(
        "wrong_field_seed_even_with_receipt",
        lambda p: mutate_json(
            p, "field-calibration.json", lambda d: d["results"][0].update(seed=1200)
        ),
        True,
        True,
    )
    main_check(
        "old_field_proposal_even_with_receipt",
        lambda p: mutate_json(
            p,
            "field-calibration.json",
            lambda d: d.update(defensive_proposal="standard-normal reference"),
        ),
        True,
        True,
    )
    main_check(
        "duplicate_state_seed_even_with_receipt",
        lambda p: mutate_json(
            p,
            "state-calibration.json",
            lambda d: d["results"][-1]["config"].update(seed=1400),
        ),
        True,
        True,
    )
    main_check(
        "unverified_J16_even_with_receipt",
        lambda p: mutate_json(
            p, "j16-smoke.json", lambda d: d.update(source_changed_during_run=None)
        ),
        True,
        True,
    )

    def wrong_numerical_hashes(folder):
        for filename in (
            "final-shared_noise-1400.json",
            "clean-markov_oracle-1400.json",
        ):
            mutate_json(
                folder,
                filename,
                lambda d: d["source_hashes"].update(
                    {
                        "src/state_space_practice/multi_map_field_uncertainty.py": "0"
                        * 64
                    }
                ),
            )

    main_check(
        "primary_source_mismatch_with_frozen_receipt",
        wrong_numerical_hashes,
        False,
        expected_invalid_records=2,
    )
    result = dict(
        reviewer="/root/phase2_independent_review",
        review_id="phase3-reporting-probe-20261014",
        report_source_sha256=hashlib.sha256(source).hexdigest(),
        numerical_source_edited=False,
        fixtures_only=True,
        checks=checks,
        all_checks_passed=all(r["passed"] for r in checks),
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                report_source_sha256=result["report_source_sha256"],
                checks=len(checks),
                all_checks_passed=result["all_checks_passed"],
                summary=str(args.summary),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
