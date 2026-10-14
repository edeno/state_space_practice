# ruff: noqa: E402
"""Independently verify final JSON summaries and strict masks, without refitting.

Regenerated observations test mask equivalence only. Their floating-point input
hash is not claimed to replay the native frozen Linux input on macOS.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import tarfile
from collections import Counter
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from scipy.stats import beta

from state_space_practice.simulate.recurrence_mechanisms import (
    SCENARIOS,
    MechanismConfig,
    simulate_mechanism,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_hashes(hashes):
    result = {}
    for name, digest in hashes.items():
        for prefix in ("src/state_space_practice/", "notebooks/"):
            if prefix in name:
                result[prefix + name.split(prefix, 1)[1]] = digest
                break
        else:
            raise AssertionError(f"Unknown numerical source path: {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    module_path = root / "notebooks/multi_map_mechanism_validation.py"
    spec = importlib.util.spec_from_file_location(
        "reviewed_mechanism_runner", module_path
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    frozen_protocol = dict(runner.PROTOCOL)
    receipt = json.loads((args.input / "hardware-qualification.json").read_text())
    report = json.loads(args.report.read_text())
    expected_hashes = {
        name: digest
        for name, digest in receipt["source_hashes"].items()
        if name.startswith("src/state_space_practice/")
        or name == "notebooks/multi_map_mechanism_validation.py"
    }
    cases = [
        ("final", scenario, seed)
        for scenario in SCENARIOS
        for seed in range(1400, 1406)
    ]
    cases += [("strict", "registration_error", seed) for seed in range(1400, 1406)]
    cases += [("clean", "markov_oracle", seed) for seed in range(1400, 1406)]
    cases += [
        ("validation", scenario, 1300 + i)
        for i, scenario in enumerate(
            (
                "static_directional",
                "return",
                "drift",
                "directional_learning",
                "local_independent",
                "shared_noise",
            )
        )
    ]
    assert len(cases) == 126
    actual = {}
    groups = {}
    for role, scenario, seed in cases:
        name = f"{role}-{scenario}-{seed}.json"
        path = args.input / name
        data = json.loads(path.read_text())
        actual[name] = data
        protocol = frozen_protocol.copy()
        protocol["matching_confidence"] = 0.98 if role == "strict" else 0.9
        assert data["protocol"] == protocol, name
        expected_config = dict(
            scenario=scenario,
            seed=seed,
            n_neurons=8,
            n_visits=7,
            bins_per_visit=1000 if role == "clean" else 600,
            dt=0.1,
            spatial_rank=4,
            field_width_cm=14.0,
            peak_rate_hz=18.0,
            remap_fraction=0.75,
            strength=1.0,
            tracking_gap_seconds=2.0,
            observation_corruption=role != "clean",
        )
        assert data["config"] == expected_config, name
        assert data["source_changed_during_run"] is False, name
        assert data["source_commit"] == receipt["source_commit"], name
        assert normalized_hashes(data["source_hashes"]) == expected_hashes, name
        assert data["software"]["x64"] is True, name
        assert data["software"]["matmul_precision"] == "highest", name
        assert data["interpretation"] != "pending", name
        assert report["input_artifact_hashes"][name] == sha(path), name
        diagnostics = data["return_diagnostics_by_fold"]
        resolved = len(diagnostics) == 2 and all(
            d["status"] == "resolved" for d in diagnostics
        )
        call = all(d["call"] for d in diagnostics) if resolved else None
        assert data["supported_recurrence_call"] is call, name
        for diagnostic in diagnostics:
            if diagnostic["status"] == "resolved":
                support = diagnostic["map_support"]
                assert (
                    support["fraction"] >= 0.8
                    and support["map_qualified_target_entries"] >= 100
                ), name
        competitors = [
            "static-h1-k1",
            "local-independent",
            "local-pairs",
            "continuous-static_uncertainty",
            "continuous-directional",
            "continuous-spatial",
            "continuous-gain",
            "continuous-within_gain",
            "covariate-experience_directional",
        ]
        if scenario in ("barrier_local", "barrier_sampling"):
            competitors.append("covariate-geometry_local")
        available = all(
            data["selected"][family]["status"] == "resolved"
            for family in competitors
            + ["continuous-joint", "continuous-map_uncertainty"]
        )
        expected_gain = None
        if available and data["validation_selected_k"] == 2:
            expected_gain = data["selected"]["continuous-map_uncertainty"][
                "prediction"
            ]["nats_per_entry"] - max(
                data["selected"][family]["prediction"]["nats_per_entry"]
                for family in competitors
            )
        assert data["extra_map_gain_over_competitors"] == expected_gain, name
        if call is True:
            assert (
                expected_gain - data["two_mc_se_margin"] > protocol["parsimony_margin"]
            ), name
        group_name = f"{role}-{scenario}"
        groups.setdefault(group_name, []).append(data)
    assert report["attempted_records"] == 126
    assert report["dataset_status"] == {"complete": 126}
    with (args.report.parent / "model-comparison.csv").open() as stream:
        comparator_rows = list(csv.DictReader(stream))
    assert len(comparator_rows) == sum(len(d["selected"]) for d in actual.values())
    for row in comparator_rows:
        model = actual[row["record"]]["selected"][row["family"]]
        prediction = model.get("prediction", {})
        assert row["record_status"] == "complete" and not row["provenance_errors"]
        assert row["status"] == model["status"]
        assert row["nats_per_entry"] == (
            str(prediction["nats_per_entry"])
            if prediction.get("nats_per_entry") is not None
            else ""
        )
    attempts = Counter(a["status"] for d in actual.values() for a in d["attempts"])
    summaries = {}
    for name, rows in groups.items():
        role, scenario = name.split("-")
        calls = Counter(
            "positive"
            if d["supported_recurrence_call"] is True
            else "negative"
            if d["supported_recurrence_call"] is False
            else "unresolved"
            for d in rows
        )
        gains = [
            d["extra_map_gain_over_competitors"]
            for d in rows
            if d["extra_map_gain_over_competitors"] is not None
        ]
        summaries[name] = dict(
            recordings=len(rows),
            calls=dict(calls),
            available_gains=len(gains),
            mean_gain=float(np.mean(gains)) if gains else None,
        )
        if role == "validation":
            continue
        group = (
            report["primary"][scenario]
            if role == "final"
            else report["sensitivity"][role]
        )
        assert group["attempted"] == len(rows) and group["calls"] == calls, name
        assert group["gain"]["n"] == len(gains), name
        if gains:
            assert group["gain"]["mean"] == float(np.mean(gains)), name
        total, positives = len(rows), calls["positive"]
        expected_interval = [
            float(beta.ppf(0.025, positives, total - positives + 1))
            if positives
            else 0,
            float(beta.ppf(0.975, positives + 1, total - positives))
            if positives < total
            else 1,
        ]
        assert group["positive_call_fraction_95"] == expected_interval, name
    strict_masks = []
    try:
        runner.PROTOCOL["matching_confidence"] = 0.98
        for seed in range(1400, 1406):
            name = f"strict-registration_error-{seed}.json"
            data = actual[name]
            obs = simulate_mechanism(MechanismConfig(**data["config"])).observations
            directional, _, _ = runner.measured_design(obs, 1, "elapsed")
            lower, lower_support = runner.support_masks(obs, directional.masks, 0.9)
            strict, strict_support = runner.support_masks(obs, directional.masks, 0.98)
            for v, (a, b) in enumerate(zip(lower, strict, strict=True)):
                np.testing.assert_array_equal(a, b)
                if v >= 5:
                    assert not a[:, :2].any()
                    assert not directional.masks[v][:, :2].any()
            for key in ("training_seconds", "independent_training_visits"):
                np.testing.assert_array_equal(lower_support[key], strict_support[key])
                np.testing.assert_array_equal(
                    data["support"][key], data["strict_support"][key]
                )
            for key in (
                "supported_cells",
                "total_cells",
                "final_observed_entries",
                "final_shared_entries",
            ):
                assert lower_support[key] == strict_support[key]
                assert data["support"][key] == data["strict_support"][key]
                assert data["support"][key] == lower_support[key]
            strict_masks.append(
                dict(
                    seed=seed,
                    masks_identical=True,
                    false_identity_cells_excluded=True,
                    exposure_and_visits_identical=True,
                    final_shared_entries=lower_support["final_shared_entries"],
                )
            )
    finally:
        runner.PROTOCOL.update(frozen_protocol)
    with tarfile.open(args.source_archive) as archive:
        archived_sources = {}
        for member in archive.getmembers():
            if member.isfile():
                for name in expected_hashes:
                    if member.name == name or member.name.endswith("/" + name):
                        archived_sources[name] = hashlib.sha256(
                            archive.extractfile(member).read()
                        ).hexdigest()
                        break
        assert archived_sources == expected_hashes
    with tarfile.open(args.archive) as archive:
        members = {m.name: m for m in archive.getmembers() if m.isfile()}
        for name in actual:
            contents = archive.extractfile(members["results/" + name]).read()
            assert (
                hashlib.sha256(contents).hexdigest()
                == report["input_artifact_hashes"][name]
            )
        early = archive.extractfile(
            members["results-early-audit/clean-markov_oracle-1400.json"]
        ).read()
        audit = json.loads((args.input / "selected-map-stability.json").read_text())
        # Native audit lineage belongs to this retained early input, not another seed.
        assert (
            hashlib.sha256(early).hexdigest()
            == audit["records"][0]["frozen_record_sha256"]
        )
        auxiliary_hashes = {}
        for filename in ("field-calibration.json", "state-calibration.json"):
            archived = archive.extractfile(members["results/" + filename]).read()
            digest = hashlib.sha256(archived).hexdigest()
            assert (
                digest
                == receipt["artifact_sha256"][filename]
                == sha(args.input / filename)
            )
            auxiliary_hashes[filename] = digest
        gpu_evidence = []
        for name, data in receipt["gpu_results"].items():
            archived = json.loads(
                archive.extractfile(members["results-gpu/" + name]).read()
            )
            assert archived == data
            assert (
                data["source_commit"] == receipt["source_commit"]
                and data["source_changed_during_run"] is False
            )
            assert normalized_hashes(data["source_hashes"]) == expected_hashes
            assert data["protocol"] == frozen_protocol
            assert (
                data["software"]["x64"] is True
                and data["software"]["matmul_precision"] == "highest"
            )
            assert data["timing"]["jax_backend"] == "gpu"
            process = next(
                p
                for p in receipt["gpu"]["process_results"]
                if p["scenario"] == data["config"]["scenario"]
                and p["seed"] == data["config"]["seed"]
            )
            assert process["returncode"] == 0 and process["gpu_budget_pass"] is True
            assert process["peak_gpu_mib"] <= receipt["sampled_gpu_budget_mib"]
            reference = actual[
                (
                    "clean-markov_oracle-1400.json"
                    if data["config"]["scenario"] == "markov_oracle"
                    else "final-return-1400.json"
                )
            ]
            assert (
                data["config"] == reference["config"]
                and data["input_sha256"] == reference["input_sha256"]
            )
            assert (
                data["supported_recurrence_call"]
                is reference["supported_recurrence_call"]
            )
            gpu_evidence.append(
                dict(
                    path=name,
                    process_seconds=process["seconds"],
                    sampled_peak_mib=process["peak_gpu_mib"],
                    source_config_precision_and_archive_verified=True,
                    call=data["supported_recurrence_call"],
                )
            )
    j16_digest = sha(args.input / "j16-smoke.json")
    assert j16_digest == receipt["artifact_sha256"]["j16-smoke.json"]
    assert report["j16-smoke"] == json.loads(
        (args.input / "j16-smoke.json").read_text()
    )
    assert sha(args.archive) == receipt["artifact_archive_sha256"]
    assert sha(args.source_archive) == receipt["source_archive_sha256"]
    result = dict(
        reviewer="/root/phase2_independent_review",
        review_id="phase3-final-artifact-review-20261014",
        source_commit=receipt["source_commit"],
        numerical_source_edited=False,
        candidate_selection_repeated=False,
        fitted_models_repeated=False,
        observations_regenerated_for_mask_check_only=True,
        report_sha256=sha(args.report),
        report_source_sha256=sha(root / "notebooks/multi_map_phase3_report.py"),
        result_archive_sha256=sha(args.archive),
        source_archive_sha256=sha(args.source_archive),
        frozen_configuration_and_source_verified_records=len(actual),
        cohort_summaries=summaries,
        raw_candidate_attempts=dict(attempts),
        comparator_rows_verified=len(comparator_rows),
        gpu=gpu_evidence,
        strict_masks=strict_masks,
        exact_intervals_and_gain_denominators_verified=True,
        native_map_audit_early_input_lineage_verified=True,
        auxiliary_archived_hashes=auxiliary_hashes,
        supplemental_artifact_hashes={
            "j16-smoke.json": j16_digest,
            "hardware-qualification.json": sha(
                args.input / "hardware-qualification.json"
            ),
        },
        all_checks_passed=True,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("cohort_summaries", "strict_masks")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
