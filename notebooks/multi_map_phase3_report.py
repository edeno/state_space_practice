"""Summarize recording-level pilot results without changing model decisions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

from state_space_practice.simulate.recurrence_mechanisms import (
    SCENARIOS,
    MechanismConfig,
)

PROTOCOL_VERSION = "mechanism-pilot-v2-proper-prior-shared-map-support"


def proportion_interval(successes, total):
    if not total:
        return None
    return [
        float(beta.ppf(0.025, successes, total - successes + 1)) if successes else 0,
        float(beta.ppf(0.975, successes + 1, total - successes))
        if successes < total
        else 1,
    ]


def mean_interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return dict(
            n=len(values),
            mean=float(values.mean()) if len(values) else None,
            recording_bootstrap_95=None,
        )
    rng = np.random.default_rng(710)
    means = rng.choice(values, (10000, len(values)), replace=True).mean(1)
    return dict(
        n=len(values),
        mean=float(values.mean()),
        recording_bootstrap_95=np.quantile(means, [0.025, 0.975]).tolist(),
    )


def record_summary(path, qualification=None, freeze=None):
    if not path.exists():
        return dict(status="missing", path=path.name, call=None)
    result = json.loads(path.read_text())
    qualification = (qualification or {}).get(path.name)
    if (
        qualification
        and qualification["frozen_record_sha256"]
        != hashlib.sha256(path.read_bytes()).hexdigest()
    ):
        raise ValueError(f"Support qualification hash mismatch: {path.name}")
    complete = (
        "source_changed_during_run" in result
        and result.get("interpretation") != "pending"
    )
    role, scenario, seed = path.stem.split("-")
    config = result.get("config", {})
    provenance_errors = []
    if config.get("scenario") != scenario or config.get("seed") != int(seed):
        provenance_errors.append("configuration does not match expected recording")
    if result.get("protocol", {}).get("version") != PROTOCOL_VERSION:
        provenance_errors.append("incompatible protocol")
    if result.get("source_changed_during_run") is not False:
        provenance_errors.append("source stability is not verified")
    if (
        not result.get("input_sha256")
        or not result.get("source_commit")
        or not result.get("source_hashes")
    ):
        provenance_errors.append("missing input/source provenance")
    freeze = freeze or {}
    expected_protocol = dict(freeze.get("protocol", {}))
    expected_protocol["matching_confidence"] = 0.98 if role == "strict" else 0.9
    if result.get("protocol") != expected_protocol:
        provenance_errors.append("runtime protocol does not match frozen receipt")
    expected_config = asdict(
        MechanismConfig(
            scenario=scenario,
            seed=int(seed),
            spatial_rank=4,
            bins_per_visit=1000 if role == "clean" else 600,
            observation_corruption=role != "clean",
        )
    )
    if config != expected_config:
        provenance_errors.append(
            "runtime configuration does not match planned recording"
        )
    software = result.get("software", {})
    if software.get("x64") is not True or software.get("matmul_precision") != "highest":
        provenance_errors.append("incorrect numerical precision")
    normalized_hashes = {}
    for name, digest in result.get("source_hashes", {}).items():
        for prefix in ("src/state_space_practice/", "notebooks/"):
            if prefix in name:
                normalized_hashes[prefix + name.split(prefix, 1)[1]] = digest
                break
        else:
            provenance_errors.append(f"unknown source path: {name}")
    expected_hashes = {
        name: digest
        for name, digest in freeze.get("source_hashes", {}).items()
        if name.startswith("src/state_space_practice/")
        or name == "notebooks/multi_map_mechanism_validation.py"
    }
    if (
        not expected_hashes
        or normalized_hashes != expected_hashes
        or result.get("source_commit") != freeze.get("source_commit")
    ):
        provenance_errors.append("numerical source does not match frozen receipt")
    if role == "clean" and (
        config.get("bins_per_visit") != 1000
        or config.get("observation_corruption") is not False
    ):
        provenance_errors.append("incorrect clean sensitivity configuration")
    # as_comparison applies the CLI threshold before support_masks adds its
    # default .9 screen. For strict records that additional screen is redundant.
    if (
        result.get("protocol", {}).get("matching_confidence")
        != (0.98 if role == "strict" else 0.9)
        or result.get("support", {}).get("matching_threshold") != 0.9
        or result.get("strict_support", {}).get("matching_threshold") != 0.98
    ):
        provenance_errors.append("incorrect registration threshold")
    eligible = complete and not provenance_errors
    states = {key: value["status"] for key, value in result.get("selected", {}).items()}
    scores = {
        key: value.get("prediction", {}).get("nats_per_entry")
        for key, value in result.get("selected", {}).items()
    }
    return dict(
        status="invalid"
        if provenance_errors
        else "complete"
        if complete
        else "incomplete",
        provenance_errors=provenance_errors,
        path=path.name,
        config=result.get("config"),
        source_commit=result.get("source_commit"),
        source_hashes=result.get("source_hashes"),
        protocol=result.get("protocol", {}).get("version"),
        software=result.get("software"),
        input_sha256=result.get("input_sha256"),
        source_changed=result.get("source_changed_during_run"),
        call=result.get("supported_recurrence_call") if eligible else None,
        raw_call=result.get("supported_recurrence_call") if complete else None,
        cross_map_qualification=qualification,
        interpretation=result.get("interpretation"),
        selected_k=result.get("validation_selected_k"),
        comparable_k=result.get("validation_comparable_k"),
        gain=result.get("extra_map_gain_over_competitors") if eligible else None,
        raw_gain=result.get("extra_map_gain_over_competitors"),
        two_mc_se_margin=result.get("two_mc_se_margin"),
        attempts=dict(Counter(a["status"] for a in result.get("attempts", []))),
        selected_status=states,
        selected_names={
            k: v.get("name") for k, v in result.get("selected", {}).items()
        },
        selected_predictions={
            k: {
                **{
                    name: value
                    for name, value in v.get("prediction", {}).items()
                    if name != "folds"
                },
                "folds": [
                    {
                        name: value
                        for name, value in fold.items()
                        if name != "conditioning_probabilities"
                    }
                    for fold in v.get("prediction", {}).get("folds", [])
                ],
            }
            for k, v in result.get("selected", {}).items()
        },
        map_separation={
            k: v.get("map_rms_log_rate_separation")
            for k, v in result.get("selected", {}).items()
        },
        a_only_occupancy={
            k: v.get("a_only_occupancy_by_visit")
            for k, v in result.get("selected", {}).items()
        },
        scores=scores,
        support=result.get("support"),
        return_diagnostics=result.get("return_diagnostics_by_fold"),
        amplitude_nrmse={
            key: value.get("target_amplitude_nrmse")
            for key, value in result.get("selected", {}).items()
            if "target_amplitude_nrmse" in value
        },
        timing=result.get("timing"),
        attempt_timing={
            metric: sum(a.get(metric, 0.0) for a in result.get("attempts", []))
            for metric in (
                "fit_seconds_including_compilation",
                "validation_score_seconds_including_compilation",
            )
        },
    )


def cohort(rows):
    hashes = Counter(row.get("input_sha256") for row in rows if row.get("input_sha256"))
    for row in rows:
        if row.get("input_sha256") and hashes[row["input_sha256"]] > 1:
            row["status"] = "invalid"
            row["provenance_errors"].append(
                "duplicate measured recording within cohort"
            )
            row["call"] = row["gain"] = None
    counts = Counter(
        "positive"
        if row["call"] is True
        else "negative"
        if row["call"] is False
        else "unresolved"
        for row in rows
    )
    return dict(
        records=rows,
        attempted=len(rows),
        calls=dict(counts),
        positive_call_fraction=counts["positive"] / len(rows),
        positive_call_fraction_95=proportion_interval(counts["positive"], len(rows)),
        gain=mean_interval(
            [row["gain"] for row in rows if row.get("gain") is not None]
        ),
        validation_selected_k=dict(Counter(str(row.get("selected_k")) for row in rows)),
        record_status=dict(Counter(row["status"] for row in rows)),
        attempt_status=dict(
            sum((Counter(row.get("attempts", {})) for row in rows), Counter())
        ),
        selected_family_status={
            family: dict(
                Counter(
                    row.get("selected_status", {}).get(family, "missing")
                    for row in rows
                )
            )
            for family in sorted(
                {f for row in rows for f in row.get("selected_status", {})}
            )
        },
    )


def resource_summary(rows):
    """Linux pilot RSS is KiB; keep native J16 macOS RSS separately."""
    timings = [row["timing"] for row in rows if row.get("timing")]
    return dict(
        records=len(timings),
        backend=dict(Counter(t["jax_backend"] for t in timings)),
        wall_seconds=mean_interval([t["total_seconds"] for t in timings]),
        wall_seconds_range=[
            min(t["total_seconds"] for t in timings),
            max(t["total_seconds"] for t in timings),
        ]
        if timings
        else None,
        peak_host_rss_gib=max(t["peak_host_rss_native"] for t in timings) / 1024**2
        if timings
        else None,
        rss_native_unit="KiB on breeze/Linux; per-process high-water mark",
        compilation_and_io_separately_profiled=False,
        fit_seconds_including_compilation=sum(
            row.get("attempt_timing", {}).get("fit_seconds_including_compilation", 0)
            for row in rows
        ),
        validation_score_seconds_including_compilation=sum(
            row.get("attempt_timing", {}).get(
                "validation_score_seconds_including_compilation", 0
            )
            for row in rows
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=1400)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    hardware_path = args.input / "hardware-qualification.json"
    freeze = json.loads(hardware_path.read_text()) if hardware_path.exists() else {}
    qualification_path = args.input / "shared-map-qualification.json"
    qualification = (
        json.loads(qualification_path.read_text())
        if qualification_path.exists()
        else dict(records={})
    )
    primary = {
        scenario: cohort(
            [
                record_summary(
                    args.input / f"final-{scenario}-{seed}.json",
                    qualification["records"],
                    freeze,
                )
                for seed in range(args.first_seed, args.first_seed + 6)
            ]
        )
        for scenario in SCENARIOS
    }
    sensitivity = {
        role: cohort(
            [
                record_summary(
                    args.input / f"{role}-{scenario}-{seed}.json",
                    qualification["records"],
                    freeze,
                )
                for seed in range(args.first_seed, args.first_seed + 6)
            ]
        )
        for role, scenario in (
            ("strict", "registration_error"),
            ("clean", "markov_oracle"),
        )
    }
    validation = cohort(
        [
            record_summary(
                args.input / f"validation-{scenario}-{1300 + i}.json", freeze=freeze
            )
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
    )
    all_rows = [
        row
        for group in (*primary.values(), *sensitivity.values(), validation)
        for row in group["records"]
    ]
    completed = [row for row in all_rows if row["status"] == "complete"]
    source_commits = sorted(
        {row.get("source_commit") or "missing" for row in completed}
    )
    if any(
        row.get("source_changed") or row.get("protocol") != PROTOCOL_VERSION
        for row in completed
    ):
        raise ValueError(
            "Final report contains changed source or an incompatible protocol"
        )
    source_hash_sets = {
        json.dumps(row.get("source_hashes"), sort_keys=True) for row in completed
    }
    if len(source_commits) > 1 or len(source_hash_sets) > 1:
        raise ValueError("Final report mixes numerical source snapshots")
    report = dict(
        replication="independent recording seed, never bins or neuron folds",
        source_commit=None,
        protocol=PROTOCOL_VERSION,
        support_correction_commit="1dff8b4",
        support_qualification=qualification,
        primary=primary,
        sensitivity=sensitivity,
        validation=validation,
        dataset_status=dict(Counter(row["status"] for row in all_rows)),
        attempted_records=len(all_rows),
        resources=resource_summary(completed),
        numerical_source_commits=source_commits,
        failures_remain_in_denominator=True,
        confidence_interval="Exact binomial interval for qualified positive-call rate including unresolved attempts; gain intervals bootstrap available recording gains and expose their denominator.",
        primary_records=108,
        archive_source_sha256=None,
    )
    for filename in (
        "state-calibration.json",
        "field-calibration.json",
        "j16-smoke.json",
        "hardware-qualification.json",
    ):
        path = args.input / filename
        if path.exists():
            report[filename.removesuffix(".json")] = json.loads(path.read_text())
    hardware = report.get("hardware-qualification", {})
    for filename in (
        "state-calibration.json",
        "field-calibration.json",
        "j16-smoke.json",
    ):
        path = args.input / filename
        if not path.exists():
            continue
        if (
            hardware.get("artifact_sha256", {}).get(filename)
            != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(
                f"Auxiliary artifact lacks a matching freeze receipt: {filename}"
            )
    if "field-calibration" in report:
        field = report["field-calibration"]
        expected = {
            (mechanism, seed)
            for mechanism in (
                "proper_prior_two_location_control",
                "physical_place_field_prior_mismatch",
            )
            for seed in range(args.first_seed, args.first_seed + 6)
        }
        actual = [(r["mechanism"], r["seed"]) for r in field["results"]]
        if (
            set(actual) != expected
            or len(actual) != len(expected)
            or field.get("defensive_proposal")
            != "original proper training prior in affine reference coordinates"
        ):
            raise ValueError(
                "Field calibration does not match the corrected frozen ensemble"
            )
    if "state-calibration" in report:
        actual = [
            (r["config"]["scenario"], r["config"]["n_neurons"], r["config"]["seed"])
            for r in report["state-calibration"]["results"]
        ]
        expected = {
            (scenario, n, seed)
            for scenario in ("markov_oracle", "markov_shared_noise")
            for n in (4, 16, 32)
            for seed in range(args.first_seed, args.first_seed + 6)
        }
        if set(actual) != expected or len(actual) != len(expected):
            raise ValueError(
                "State calibration does not match the frozen recording seeds"
            )
    if "j16-smoke" in report:
        smoke = report["j16-smoke"]
        if (
            smoke.get("source_changed_during_run") is not False
            or smoke.get("protocol") != freeze.get("protocol")
            or smoke.get("software", {}).get("x64") is not True
            or smoke.get("software", {}).get("matmul_precision") != "highest"
        ):
            raise ValueError("J16 smoke is unverified or uses an incompatible protocol")
    if "hardware-qualification" in report:
        report["source_commit"] = report["hardware-qualification"].get("source_commit")
        report["archive_source_sha256"] = report["hardware-qualification"].get(
            "source_archive_sha256"
        )
        if completed and source_commits != [report["source_commit"]]:
            raise ValueError("Hardware manifest and numerical source commit differ")
    if "field-calibration" in report:
        rows = report["field-calibration"]["results"]
        report["field_calibration_summary"] = {
            mechanism: {
                "attempted": sum(row["mechanism"] == mechanism for row in rows),
                "resolved": sum(
                    row["mechanism"] == mechanism and row["status"] == "resolved"
                    for row in rows
                ),
                **{
                    target: mean_interval(
                        [
                            row[target]["coverage"]
                            for row in rows
                            if row["mechanism"] == mechanism
                            and row["status"] == "resolved"
                        ]
                    )
                    for target in ("supported", "first_location")
                },
            }
            for mechanism in (
                "proper_prior_two_location_control",
                "physical_place_field_prior_mismatch",
            )
        }
    if "state-calibration" in report:
        rows = report["state-calibration"]["results"]
        report["state_calibration_summary"] = {
            f"{mechanism}-{n}": {
                metric: mean_interval(
                    [
                        row[metric]
                        for row in rows
                        if row["config"]["scenario"] == mechanism
                        and row["config"]["n_neurons"] == n
                    ]
                )
                for metric in (
                    "accuracy",
                    "confidence",
                    "overconfidence",
                    "credible_set_95_coverage",
                    "credible_set_mean_size",
                )
            }
            for mechanism in ("markov_oracle", "markov_shared_noise")
            for n in (4, 16, 32)
        }
    manifests = sorted(args.input.glob("*-worker-*.json"))
    report["execution_manifests"] = {
        path.name: json.loads(path.read_text()) for path in manifests
    }
    for filename in (
        "execution-manifest.json",
        "queue-complete.json",
        "selected-gain-stability.json",
        "selected-map-stability.json",
    ):
        path = args.input / filename
        if path.exists():
            report[filename.removesuffix(".json")] = json.loads(path.read_text())
    with (args.output / "model-comparison.csv").open("w", newline="") as stream:
        columns = (
            "record",
            "record_status",
            "provenance_errors",
            "scenario",
            "seed",
            "family",
            "selected_name",
            "status",
            "nats_per_entry",
            "mc_se_per_entry",
            "resolved",
            "selected_k",
            "return_flag",
        )
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in all_rows:
            for family, status in row.get("selected_status", {}).items():
                prediction = row["selected_predictions"].get(family) or {}
                writer.writerow(
                    dict(
                        record=row["path"],
                        record_status=row["status"],
                        provenance_errors="; ".join(row["provenance_errors"]),
                        scenario=row["config"]["scenario"],
                        seed=row["config"]["seed"],
                        family=family,
                        selected_name=row["selected_names"].get(family),
                        status=status,
                        nats_per_entry=prediction.get("nats_per_entry"),
                        mc_se_per_entry=prediction.get("mc_se_per_entry"),
                        resolved=prediction.get("resolved"),
                        selected_k=row["selected_k"],
                        return_flag=row["call"],
                    )
                )
    with (args.output / "cohort-summary.csv").open("w", newline="") as stream:
        columns = (
            "role",
            "scenario",
            "attempted",
            "positive",
            "negative",
            "unresolved",
            "positive_fraction",
            "exact_95_lower",
            "exact_95_upper",
            "available_gain_records",
            "mean_gain",
            "gain_bootstrap_95_lower",
            "gain_bootstrap_95_upper",
        )
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for role, groups in (("final", primary), ("sensitivity", sensitivity)):
            for scenario, group in groups.items():
                interval = group["gain"]["recording_bootstrap_95"] or [None, None]
                writer.writerow(
                    dict(
                        role=role,
                        scenario=scenario,
                        attempted=group["attempted"],
                        positive=group["calls"].get("positive", 0),
                        negative=group["calls"].get("negative", 0),
                        unresolved=group["calls"].get("unresolved", 0),
                        positive_fraction=group["positive_call_fraction"],
                        exact_95_lower=group["positive_call_fraction_95"][0],
                        exact_95_upper=group["positive_call_fraction_95"][1],
                        available_gain_records=group["gain"]["n"],
                        mean_gain=group["gain"]["mean"],
                        gain_bootstrap_95_lower=interval[0],
                        gain_bootstrap_95_upper=interval[1],
                    )
                )
    report["input_artifact_hashes"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(args.input.glob("*.json"))
    }
    # Full source inventories and exposure arrays remain in the raw archive.
    # Verify them above, then keep their identities and counts in this summary.
    for row in all_rows:
        source_hashes = row.pop("source_hashes", None)
        if source_hashes:
            row["source_hashes_sha256"] = hashlib.sha256(
                json.dumps(source_hashes, sort_keys=True).encode()
            ).hexdigest()
        if row.get("support"):
            row["support"] = {
                name: value
                for name, value in row["support"].items()
                if name not in ("training_seconds", "independent_training_visits")
            }
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(10, 7))
    left = np.zeros(len(primary))
    for label, color in (
        ("positive", "#287d54"),
        ("negative", "#4b82ad"),
        ("unresolved", "#d6a13e"),
    ):
        values = [primary[s]["calls"].get(label, 0) for s in primary]
        ax.barh(np.arange(len(primary)), values, left=left, color=color, label=label)
        left += values
    ax.set(
        yticks=np.arange(len(primary)),
        yticklabels=list(primary),
        xlim=(0, 6),
        xlabel="Independent recordings (all six attempted)",
        title="Procedure return flags retain unresolved comparisons",
    )
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(args.output / "return-calls.svg")
    fig.savefig(args.output / "return-calls.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    for index, scenario in enumerate(primary):
        rows = primary[scenario]["records"]
        values = [row["gain"] for row in rows if row.get("gain") is not None]
        ax.scatter(values, np.full(len(values), index), color="#43618b", s=20)
    ax.axvline(
        0.002,
        color="#bf603c",
        linestyle="--",
        label="Practical margin; MC error also subtracted",
    )
    ax.set(
        yticks=np.arange(len(primary)),
        yticklabels=list(primary),
        xlabel="Conditional nats/target entry: uncertain K=2 minus best declared competitor",
        title="Descriptive paired gains; support and numerical gates are separate",
    )
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "predictive-gains.svg")
    fig.savefig(args.output / "predictive-gains.png", dpi=140)
    plt.close(fig)

    if "state-calibration" in report:
        rows = report["state-calibration"]["results"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for noisy, color, label in (
            (False, "#287d54", "Matched Poisson"),
            (True, "#bf603c", "Omitted shared/count noise"),
        ):
            for ax, metric in zip(
                axes, ("overconfidence", "credible_set_95_coverage"), strict=True
            ):
                values = [
                    [
                        row[metric]
                        for row in rows
                        if row["config"]["n_neurons"] == n
                        and (row["config"]["scenario"] == "markov_shared_noise")
                        == noisy
                    ]
                    for n in (4, 16, 32)
                ]
                ax.plot(
                    (4, 16, 32), [np.mean(v) for v in values], color=color, label=label
                )
                for n, v in zip((4, 16, 32), values, strict=True):
                    ax.scatter(np.full(len(v), n), v, color=color, s=12)
                ax.set(xlabel="Neurons", ylabel=metric.replace("_", " "))
        axes[1].axhline(0.95, color="grey", linestyle="--")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(args.output / "state-calibration.svg")
        fig.savefig(args.output / "state-calibration.png", dpi=140)
        plt.close(fig)

    if "field-calibration" in report:
        rows = report["field-calibration"]["results"]
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = []
        for index, (mechanism, target) in enumerate(
            (mechanism, target)
            for mechanism in (
                "proper_prior_two_location_control",
                "physical_place_field_prior_mismatch",
            )
            for target in ("supported", "first_location")
        ):
            values = [
                row[target]["coverage"]
                for row in rows
                if row["mechanism"] == mechanism and row["status"] == "resolved"
            ]
            labels.append(
                (
                    "Matched prior"
                    if mechanism.startswith("proper")
                    else "Physical mismatch"
                )
                + "\n"
                + target.replace("_", " ")
            )
            ax.scatter(np.full(len(values), index), values, color="#43618b", alpha=0.65)
            if values:
                ax.scatter(
                    index,
                    np.mean(values),
                    marker="_",
                    s=300,
                    color="#bf603c",
                    label="Recording mean" if index == 0 else None,
                )
        ax.axhline(
            0.95, color="grey", linestyle="--", label="Nominal 95% field-rate interval"
        )
        ax.set(
            xticks=range(4),
            xticklabels=labels,
            ylabel="Field-rate interval coverage per recording",
            ylim=(-0.03, 1.05),
            title="First-location extrapolation fails under physical prior mismatch",
        )
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(args.output / "field-calibration.svg")
        fig.savefig(args.output / "field-calibration.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    main()
