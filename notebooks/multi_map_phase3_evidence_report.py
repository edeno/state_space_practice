"""Bind auxiliary evidence and aggregate recording-level calibration/resources."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from multi_map_phase3_full_report import paired_interval


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retained_validation_audit(path):
    """Bind the immutable, pre-freeze failed largest audit; accept no replacement."""
    expected = "47f11a69bd96465a7b182293f3db2403cd6e113115db0b70b392d1eaf05607cc"
    if digest(path) != expected:
        raise ValueError("Retained validation audit checksum mismatch")
    value = json.loads(path.read_text())
    receipt = json.loads(path.with_name("job-receipt.json").read_text())
    if (
        receipt["source_sha256"]
        != "7406bf75a7f156fdc0e83be89b34a0b3191d3c6749583a318f721b4ce95e42ab"
        or receipt["job"].get("role") != "validation"
        or receipt["job"].get("args") != ["--seed", "2101"]
    ):
        raise ValueError("Retained validation audit identity mismatch")
    return dict(
        value=value,
        identity_verified=True,
        seed=2101,
        source_sha256=receipt["source_sha256"],
        result_sha256=expected,
        scope="Immutable pre-freeze negative evidence; a later successful audit requires a distinct protocol rather than replacing this result",
    )


def collect(manifest_path, root):
    manifest = json.loads(manifest_path.read_text())
    if len({j["name"] for j in manifest["jobs"]}) != len(manifest["jobs"]):
        raise ValueError("Duplicate auxiliary job names")
    execution = json.loads((root / "execution-receipt.json").read_text())
    if execution["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Auxiliary manifest mismatch")
    rows = []
    for job in manifest["jobs"]:
        folder = root / job["name"]
        path = folder / "result.json"
        receipt_path = folder / "job-receipt.json"
        if not receipt_path.exists():
            rows.append(dict(job=job, status="not_started", value={}, resource={}))
            continue
        receipt = json.loads(receipt_path.read_text())
        if receipt["job"] != job or any(
            receipt[k] != execution[k] for k in ("source_sha256", "manifest_sha256")
        ):
            raise ValueError(f"Auxiliary receipt mismatch: {job['name']}")
        value = json.loads(path.read_text()) if path.exists() else {}
        if value.get("seed", job["seed"]) != job["seed"]:
            raise ValueError(f"Foreign top-level seed: {job['name']}")
        if (
            value
            and job["case"] == "information_controls"
            and value.get("seed") != job["seed"]
        ):
            raise ValueError(f"Missing information-control seed: {job['name']}")
        if (
            value
            and job["case"] in ("prediction", "resolution")
            and value.get("jax_enable_x64") is not True
        ):
            raise ValueError(f"Foreign auxiliary precision: {job['name']}")
        if (
            value
            and job["case"] == "numerical_audit"
            and (
                value.get("config")
                != dict(
                    neurons=6,
                    spatial_rank=8,
                    k=3,
                    train_bins=9600,
                    q=0.02,
                    clock="elapsed",
                    map_specific=True,
                )
                or value.get("expected_predictions") != 12
            )
        ):
            raise ValueError(f"Foreign numerical-audit configuration: {job['name']}")
        if (
            value
            and job["case"] in ("gaussian", "information_controls")
            and value.get("draws") != 4096
        ):
            raise ValueError(f"Foreign draw budget: {job['name']}")
        if (
            path.exists()
            and receipt["status"] != "running"
            and receipt.get("result_sha256") != digest(path)
        ):
            raise ValueError(f"Auxiliary result hash mismatch: {job['name']}")
        groups = ("records", "prequential", "fitted_state_calibration")
        for key in groups:
            if any(r["seed"] != job["seed"] for r in value.get(key, [])):
                raise ValueError(f"Foreign seed in auxiliary result: {job['name']}")
        resource_path = folder / "resource.json"
        resource = (
            json.loads(resource_path.read_text()) if resource_path.exists() else {}
        )
        rows.append(
            dict(job=job, status=receipt["status"], value=value, resource=resource)
        )
    return execution, rows


def recording_summaries(records, dimensions, metrics):
    """Average within recording before constructing cross-recording intervals."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        key = tuple(row.get(k) for k in dimensions)
        groups[key][row["seed"]].append(row)
    output = []
    for key, seeds in sorted(groups.items(), key=lambda x: str(x[0])):
        result = dict(zip(dimensions, key, strict=True))
        result["recordings"] = len(seeds)
        result["diagnostic_rows"] = sum(map(len, seeds.values()))
        for metric in metrics:
            per_seed = [
                float(np.mean([r[metric] for r in rows if r.get(metric) is not None]))
                for rows in seeds.values()
                if any(r.get(metric) is not None for r in rows)
            ]
            result[metric] = paired_interval(per_seed)
        output.append(result)
    return output


def calibration(rows):
    gamma, gaussian, states, resolution = [], [], [], []
    failures = []
    for r in rows:
        value, job = r["value"], r["job"]
        gamma.extend(value.get("prequential", []))
        states.extend(value.get("fitted_state_calibration", []))
        if job["case"] == "gaussian":
            gaussian.extend(value.get("records", []))
        if job["case"] == "resolution":
            for record in value.get("records", []):
                resolution.append(
                    record
                    | dict(
                        local_heldout_count_nats=record.get(
                            "local_heldout_count_prediction", {}
                        ).get("log_likelihood")
                    )
                )
        failures.extend(
            dict(job=job["name"], detail=f) for f in value.get("failures", [])
        )
        if r["status"] != "completed" or value.get("status") == "failed":
            failures.append(
                dict(job=job["name"], detail=value.get("error", r["status"]))
            )
    return dict(
        gamma=recording_summaries(
            gamma,
            ("mechanism", "support_stratum"),
            (
                "field_coverage",
                "field_width",
                "count_coverage",
                "count_width",
                "deliberately_degraded_field_coverage",
            ),
        ),
        gaussian=recording_summaries(
            gaussian,
            ("mechanism", "q", "support"),
            (
                "field_coverage",
                "field_width",
                "count_coverage",
                "count_width",
                "resolved",
                "forward_score_resolved",
            ),
        ),
        state=recording_summaries(
            states,
            ("generator", "neurons", "noisy", "field_scope"),
            (
                "accuracy",
                "brier",
                "confidence",
                "credible_set_95_coverage",
                "credible_set_95_size",
                "deliberately_degraded_hard_assignment_coverage",
                "state_numerically_qualified",
            ),
        ),
        resolution=recording_summaries(
            resolution,
            ("grid_nodes", "spatial_rank", "width_cm"),
            (
                "fit_seconds",
                "converged",
                "oracle_log_field_representation_rmse",
                "fitted_forward_log_field_rmse_all_physical_space",
                "spectral_heldout_count_nats",
                "local_heldout_count_nats",
            ),
        ),
        raw_denominators=dict(
            gamma=len(gamma),
            gaussian=len(gaussian),
            states=len(states),
            resolution=len(resolution),
        ),
        failures=failures,
        scope="All diagnostics retained. Intervals resample independent recording seeds; no bin/cell/visit pseudo-replication. Numerical eligibility and physical mismatch remain separate strata.",
    )


def program_gates(rows, summary, validation_audit=None):
    completed = {r["job"]["case"]: [] for r in rows}
    for row in rows:
        completed[row["job"]["case"]].append(row)

    def finished(case, expected):
        return len(completed.get(case, [])) == expected and all(
            r["status"] == "completed"
            and r["resource"].get("status") == "completed"
            and not r["value"].get("failures")
            for r in completed[case]
        )

    def complete_grid(case, field, expected):
        return all(
            len(r["value"].get(field, [])) == len(expected)
            and {tuple(x.get(k) for k in keys) for x in r["value"].get(field, [])}
            == expected
            for r in completed.get(case, [])
        )

    keys = ("mechanism", "q", "visit", "context")
    gaussian_expected = {
        (mechanism, q, visit, context)
        for mechanism in (
            "proper_static_prior",
            "proper_drift_prior",
            "physical_mismatch",
        )
        for q in (0.0, 0.02)
        for visit, contexts in ((2, (2, 3, 4)), (3, (2, 3, 4)), (4, (0, 1, 2, 3, 4)))
        for context in contexts
    }
    gaussian_complete = complete_grid("gaussian", "records", gaussian_expected)
    keys = ("mechanism", "visit", "context")
    gamma_expected = {
        (mechanism, visit, tuple(context))
        for mechanism in ("proper_prior", "physical_mismatch", "shared_noise")
        for visit, contexts in (
            (2, ((2, 0), (0, 1), (4, 0))),
            (3, ((2, 0), (0, 1), (4, 0))),
            (4, ((0, 0), (1, 0), (2, 0), (0, 1), (4, 0))),
        )
        for context in contexts
    }
    gamma_complete = all(
        len(r["value"].get("prequential", [])) == 33
        and {
            (x["mechanism"], x["visit"], tuple(x["context"]))
            for x in r["value"].get("prequential", [])
        }
        == gamma_expected
        for r in completed.get("prediction", [])
    )
    state_expected = {
        (generator, n, noisy, scope, visit, tuple(range(fold, n, 2)))
        for generator in (
            "physical_fields",
            "proper_gaussian_field_prior_with_plug_in_transition_fit",
        )
        for n in ((4, 16, 32) if generator == "physical_fields" else (4,))
        for noisy in ((False, True) if generator == "physical_fields" else (False,))
        for scope in (
            (
                "training-fitted MAP fields; field uncertainty not integrated in this arm",
                "training-fitted proper-prior fields integrated with whole-sequence draws",
            )
            if n == 4
            else (
                "training-fitted MAP fields; field uncertainty not integrated in this arm",
            )
        )
        for visit in (5, 6)
        for fold in (0, 1)
    }
    state_complete = all(
        len(r["value"].get("fitted_state_calibration", [])) == len(state_expected)
        and {
            (
                x["generator"],
                x["neurons"],
                x["noisy"],
                x["field_scope"],
                x["visit"],
                tuple(x["conditioning_cells"]),
            )
            for x in r["value"].get("fitted_state_calibration", [])
        }
        == state_expected
        for r in completed.get("prediction", [])
    )

    audit = completed.get("numerical_audit", [])
    numerical = (
        bool(
            validation_audit
            and validation_audit.get("identity_verified") is True
            and validation_audit.get("value", {}).get("qualified") is True
        )
        and finished("numerical_audit", 1)
        and all(r["value"].get("qualified") is True for r in audit)
    )
    gamma = [r for r in summary["gamma"] if r["mechanism"] == "proper_prior"]
    gaussian = [
        r
        for r in summary["gaussian"]
        if (r["mechanism"], r["q"])
        in (("proper_static_prior", 0), ("proper_drift_prior", 0.02))
    ]
    count_field = (
        finished("prediction", 6)
        and finished("gaussian", 6)
        and gamma_complete
        and gaussian_complete
        and bool(gamma and gaussian)
        and all(
            r["recordings"] == 6
            and r["field_coverage"]["mean"] >= 0.9
            and r["count_coverage"]["mean"] >= 0.9
            for r in gamma + gaussian
        )
        and all(
            r["resolved"]["mean"] == 1 and r["forward_score_resolved"]["mean"] == 1
            for r in gaussian
        )
        and all(
            r["field_coverage"]["mean"]
            - r["deliberately_degraded_field_coverage"]["mean"]
            >= 0.05
            for r in gamma
        )
    )
    matched = [
        r
        for r in summary["state"]
        if r["generator"] == "proper_gaussian_field_prior_with_plug_in_transition_fit"
        and r["field_scope"]
        == "training-fitted proper-prior fields integrated with whole-sequence draws"
    ]
    state = (
        finished("prediction", 6)
        and state_complete
        and len(matched) == 1
        and matched[0]["recordings"] == 6
        and matched[0]["credible_set_95_coverage"]["mean"] >= 0.9
        and matched[0]["state_numerically_qualified"]["mean"] == 1
        and matched[0]["credible_set_95_coverage"]["mean"]
        - matched[0]["deliberately_degraded_hard_assignment_coverage"]["mean"]
        >= 0.05
    )
    controls = completed.get("information_controls", [])
    information = finished("information_controls", 1) and all(
        r["value"].get(name, {}).get("first_unchanged") is True
        and (
            r["value"][name].get("first_forecasts", 0)
            == (3 if name == "gamma_count_mutation" else 6)
        )
        for r in controls
        for name in (
            "gaussian_count_mutation",
            "gaussian_trajectory_mutation",
            "gamma_count_mutation",
        )
    )
    decisions = dict(
        largest_joint_numerical_audit=numerical,
        count_field_calibration=count_field,
        state_calibration=state,
        information_controls=information,
    )
    return {
        name: dict(
            qualified=bool(qualified),
            evidence=[
                dict(
                    path=r.get(
                        "result_relative_path",
                        f"../qualification-results/{r['job']['name']}/result.json",
                    ),
                    sha256=r["result_sha256"],
                )
                for r in rows
                if r["job"]["case"]
                in {
                    "largest_joint_numerical_audit": {"numerical_audit"},
                    "count_field_calibration": {"prediction", "gaussian"},
                    "state_calibration": {"prediction"},
                    "information_controls": {"information_controls"},
                }[name]
                and "result_sha256" in r
            ],
        )
        for name, qualified in decisions.items()
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--reference-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--validation-audit", type=Path)
    p.add_argument("--gamma-information", type=Path)
    p.add_argument("--supplemental-manifest", type=Path)
    p.add_argument("--supplemental-root", type=Path)
    a = p.parse_args()
    execution, rows = collect(a.manifest, a.root)
    for row in rows:
        row["artifact_root"] = a.root
    if (a.supplemental_manifest is None) != (a.supplemental_root is None):
        raise ValueError("Supplemental manifest/root must be supplied together")
    supplemental_execution = None
    if a.supplemental_manifest:
        supplemental_execution, extra_rows = collect(
            a.supplemental_manifest, a.supplemental_root
        )
        extra_manifest = json.loads(a.supplemental_manifest.read_text())
        declared = {r["job"]["name"]: r for r in rows}
        if (
            supplemental_execution["source_sha256"] != execution["source_sha256"]
            or extra_manifest.get("dispatch_parent_manifest_sha256")
            != execution["manifest_sha256"]
        ):
            raise ValueError(
                "Supplemental qualification source/parent manifest mismatch"
            )
        for row in extra_rows:
            original = declared.get(row["job"]["name"])
            if (
                original is None
                or original["job"] != row["job"]
                or original["status"] != "not_started"
            ):
                raise ValueError(
                    "Supplemental qualification changed or duplicated jobs"
                )
            row["artifact_root"] = a.supplemental_root
            declared[row["job"]["name"]] = row
        rows = list(declared.values())
    if a.gamma_information:
        supplement = json.loads(a.gamma_information.read_text())
        if supplement.get("seed") != 2200 or supplement.get(
            "numerical_module_sha256"
        ) != execution["files"].get(supplement.get("numerical_module")):
            raise ValueError(
                "Gamma control supplement does not bind frozen source/seed"
            )
        first = supplement.get("first_hash_pairs", [])
        if (
            len(first) != 3
            or supplement.get("first_forecasts") != 3
            or supplement.get("first_unchanged") is not all(x == y for x, y in first)
        ):
            raise ValueError("Gamma control supplement denominator/hash mismatch")
        for row in rows:
            if row["job"]["case"] == "information_controls":
                original = row["value"].get("gamma_count_mutation", {})
                if original.get("first_unchanged") is None:
                    continue  # A supplement cannot replace a missing original control.
                if original.get("first_unchanged") is not supplement["first_unchanged"]:
                    raise ValueError("Gamma supplement and original control disagree")
                row["value"] = row["value"] | dict(
                    gamma_count_mutation=original | dict(first_forecasts=3)
                )
    for row in rows:
        path = row["artifact_root"] / row["job"]["name"] / "result.json"
        if path.exists():
            row["result_sha256"] = digest(path)
            row["result_relative_path"] = (
                str(path.relative_to(a.reference_root.parent))
                if path.is_relative_to(a.reference_root.parent)
                else str(path)
            )
            if not Path(row["result_relative_path"]).is_absolute():
                row["result_relative_path"] = "../" + row["result_relative_path"]
    summary = calibration(rows)
    reference_execution = json.loads(
        (a.reference_root / "execution-receipt.json").read_text()
    )
    if reference_execution["source_sha256"] != execution["source_sha256"]:
        raise ValueError("Qualification/reference source inventories differ")
    validation_audit = (
        retained_validation_audit(a.validation_audit) if a.validation_audit else None
    )
    gates = program_gates(rows, summary, validation_audit)
    if a.gamma_information:
        copied = a.reference_root / "gamma-information-denominators.json"
        copied.write_bytes(a.gamma_information.read_bytes())
        gates["information_controls"]["evidence"].append(
            dict(path=copied.name, sha256=digest(copied))
        )
    if a.validation_audit:
        copied = a.reference_root / "validation-largest-joint-seed2101.json"
        copied.write_bytes(a.validation_audit.read_bytes())
        gates["largest_joint_numerical_audit"]["evidence"].append(
            dict(path=copied.name, sha256=digest(copied))
        )
        provenance = a.reference_root / "validation-largest-joint-provenance.json"
        provenance.write_text(json.dumps(validation_audit, indent=2) + "\n")
        gates["largest_joint_numerical_audit"]["evidence"].append(
            dict(path=provenance.name, sha256=digest(provenance))
        )
    receipt = dict(
        schema="phase3-program-qualification-v3",
        source_sha256=execution["source_sha256"],
        manifest_sha256=reference_execution["manifest_sha256"],
        gates=gates,
        criteria="Fixed-budget largest audit; all six matched-prior recordings with >=.90 mean field/count/state coverage in every declared support stratum; all Gaussian field and integrated A-state numerical eligibility; first-forecast invariants. Failures withhold claims, never trigger final retuning.",
    )
    (a.reference_root / "program-qualification.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "calibration.json").write_text(
        json.dumps(
            dict(
                execution=execution,
                supplemental_execution=supplemental_execution,
                summary=summary,
                gates=gates,
                resources=[
                    dict(job=r["job"], resource=r["resource"], status=r["status"])
                    for r in rows
                ],
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(
        json.dumps(
            dict(
                denominators=summary["raw_denominators"],
                gates={name: r["qualified"] for name, r in gates.items()},
            )
        )
    )


if __name__ == "__main__":
    main()
