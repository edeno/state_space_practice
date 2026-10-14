"""Aggregate immutable task receipts without treating correlated bins as replicates."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta


def interval(success, total):
    if total == 0:
        return None
    return [
        0.0 if success == 0 else float(beta.ppf(0.025, success, total - success + 1)),
        1.0
        if success == total
        else float(beta.ppf(0.975, success + 1, total - success)),
    ]


def paired_interval(values, seed=17):
    values = np.asarray(values, float)
    if len(values) < 2:
        return dict(
            n=len(values),
            mean=float(values.mean()) if len(values) else None,
            interval=None,
        )
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(4096, len(values)))].mean(1)
    return dict(
        n=len(values),
        mean=float(values.mean()),
        interval=np.quantile(means, [0.025, 0.975]).tolist(),
        scope="Recording-level paired bootstrap; small replication budgets give coarse intervals",
    )


def qualification(root, manifest, execution):
    """Verify declared program gates and bind their evidence before any claim."""
    path = root / "program-qualification.json"
    required = manifest.get("program_requirements", [])
    if not path.exists():
        return dict(
            qualified=False, missing=required or ["program qualification"], gates={}
        )
    receipt = json.loads(path.read_text())
    errors = []
    for key in ("source_sha256", "manifest_sha256"):
        if receipt.get(key) != execution[key]:
            errors.append(f"Qualification {key} mismatch")
    gates = receipt.get("gates", {})
    for name in required:
        gate = gates.get(name, {})
        evidence = gate.get("evidence", [])
        if gate.get("qualified") is True and not evidence:
            errors.append(f"Qualified gate has no evidence: {name}")
        for item in evidence:
            file = root / item["path"]
            if (
                not file.exists()
                or hashlib.sha256(file.read_bytes()).hexdigest() != item["sha256"]
            ):
                errors.append(f"Qualification evidence mismatch: {name}/{item['path']}")
    return dict(
        qualified=bool(required)
        and not errors
        and all(gates.get(name, {}).get("qualified") is True for name in required),
        missing=[name for name in required if name not in gates],
        errors=errors,
        gates=gates,
    )


def bind_result(value, job, manifest, path, receipt):
    """A valid outer receipt cannot make a foreign numerical result eligible."""
    expected = hashlib.sha256(
        json.dumps(job["config"], sort_keys=True).encode()
    ).hexdigest()
    checks = (
        value.get("config", {}).get("seed") == job["seed"],
        value.get("evaluation_role") == job["role"],
        value.get("case_name") == job["case"],
        value.get("runtime_config_sha256") == expected,
        value.get("protocol") == manifest.get("protocol"),
        value.get("jax_enable_x64") is True,
        receipt.get("result_sha256") == hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if not all(checks):
        raise ValueError(
            f"Result/config/protocol/precision/hash mismatch: {job['name']}"
        )


def model_range(value):
    """Report near-tied finite repertoires from validation alone."""
    rows = [
        e
        for e in value.get("attempts", [])
        if e.get("converged")
        and e.get("validation", {}).get("resolved")
        and e.get("family")
        in {
            "static_k1",
            "static_k2",
            "static_k3",
            "integrated_static_k1",
            "integrated_static_k2",
            "integrated_static_k3",
        }
    ]
    if not rows:
        return dict(
            qualified_range=[], status="unresolved_no_validation_qualified_repertoire"
        )
    best = max(e["validation"]["nats_per_entry"] for e in rows)
    margin = value["protocol"]["score_margin"]
    tied = [e for e in rows if best - e["validation"]["nats_per_entry"] <= margin]
    return dict(
        qualified_range=sorted({int(e["family"].rsplit("k", 1)[1]) for e in tied}),
        validation_best_nats_per_entry=best,
        near_ties=[
            dict(
                name=e["name"],
                family=e["family"],
                validation_gap=best - e["validation"]["nats_per_entry"],
            )
            for e in tied
        ],
        scope="Validation-qualified finite K=1/2/3 alternatives within the declared practical margin; effective predictive complexity, not biological map count",
    )


def run(
    manifest_path, root, out, *, supplemental_manifest=None, supplemental_root=None
):
    manifest = json.loads(manifest_path.read_text())
    execution = json.loads((root / "execution-receipt.json").read_text())
    if (
        execution["manifest_sha256"]
        != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Manifest/execution receipt mismatch")
    program = qualification(root, manifest, execution)
    if len({j["name"] for j in manifest["jobs"]}) != len(manifest["jobs"]):
        raise ValueError("Duplicate original job names")
    extra_execution = None
    extra_names = set()
    if (supplemental_manifest is None) != (supplemental_root is None):
        raise ValueError("Supplemental manifest/root must be supplied together")
    if supplemental_manifest is not None:
        extra = json.loads(supplemental_manifest.read_text())
        extra_execution = json.loads(
            (supplemental_root / "execution-receipt.json").read_text()
        )
        declared = {j["name"]: j for j in manifest["jobs"]}
        extra_names = {j["name"] for j in extra["jobs"]}
        if (
            len(extra_names) != len(extra["jobs"])
            or extra.get("protocol") != manifest.get("protocol")
            or extra_execution["source_sha256"] != execution["source_sha256"]
            or extra_execution["manifest_sha256"]
            != hashlib.sha256(supplemental_manifest.read_bytes()).hexdigest()
            or extra.get("dispatch_parent_manifest_sha256")
            != execution["manifest_sha256"]
            or any(declared.get(j["name"]) != j for j in extra["jobs"])
        ):
            raise ValueError("Supplemental dispatch changed source or declared jobs")
    cases = defaultdict(list)
    attempts = Counter()
    failures = []
    records = []
    for job in manifest["jobs"]:
        folder = root / job["name"]
        bound_execution = execution
        if (
            supplemental_root is not None
            and (supplemental_root / job["name"] / "job-receipt.json").exists()
        ):
            if job["name"] not in extra_names:
                raise ValueError(f"Undeclared supplemental record: {job['name']}")
            if (folder / "job-receipt.json").exists():
                raise ValueError(f"Duplicate dispatched record: {job['name']}")
            folder = supplemental_root / job["name"]
            bound_execution = extra_execution
        receipt_path = folder / "job-receipt.json"
        if not receipt_path.exists():
            record = dict(
                name=job["name"],
                case=job["case"],
                role=job["role"],
                status="not_started",
            )
        else:
            receipt = json.loads(receipt_path.read_text())
            if (
                receipt["source_sha256"] != bound_execution["source_sha256"]
                or receipt["manifest_sha256"] != bound_execution["manifest_sha256"]
                or receipt["job"] != job
            ):
                raise ValueError(f"Incompatible job receipt: {job['name']}")
            path = folder / "result.json"
            value = json.loads(path.read_text()) if path.exists() else {}
            if value and receipt["status"] != "running":
                bind_result(value, job, manifest, path, receipt)
            resource = (
                json.loads((folder / "resource.json").read_text())
                if (folder / "resource.json").exists()
                else {}
            )
            record = dict(
                name=job["name"],
                dispatch=folder.parent.name,
                case=job["case"],
                role=job["role"],
                seed=job["seed"],
                status=value.get("status", receipt["status"]),
                resource=resource,
                taxonomy=value.get("planted_taxonomy", "unknown"),
                interpretation=value.get("interpretation", "unresolved"),
                decision=value.get("recording_decision", {}),
                domain=value.get("domain", {}),
                state_events=value.get("state_event_evaluation", []),
                fields=value.get("supported_field_evaluation", []),
                daily=value.get("daily_decomposition", []),
                events=value.get("event_aligned_response", []),
                interventions=value.get("intervention_effects", []),
                learning=value.get("future_learning", {}),
                target_mutation=value.get("target_mutation_control", []),
                seed_agreement=value.get("selected_repertoire_seed_agreement", []),
                repertoire=model_range(value),
                attempt_denominator=len(value.get("attempts", [])),
                execution_completed=receipt["status"] == "completed"
                and resource.get("status") == "completed"
                and value.get("status") == "executed",
            )
            for attempt in value.get("attempts", []):
                attempts[attempt["status"]] += 1
                if attempt["status"] in ("failed", "per_fit_wall_limit_exceeded"):
                    failures.append(
                        dict(
                            record=job["name"],
                            arm=attempt["name"],
                            status=attempt["status"],
                            error=attempt.get("error"),
                        )
                    )
        records.append(record)
        cases[record["case"]].append(record)
    summaries = []
    for name, rows in sorted(cases.items()):
        positives = sum(bool(r.get("decision", {}).get("procedure_flag")) for r in rows)
        abstentions = sum(
            r.get("interpretation", "unresolved").startswith("unresolved") for r in rows
        )
        qualified_effects = defaultdict(list)
        raw_effects = defaultdict(list)
        for row in rows:
            for effect in row.get("decision", {}).get("effects", []):
                if effect.get("nats_per_entry") is not None:
                    raw_effects[effect["competitor"]].append(effect["nats_per_entry"])
                if effect["resolved"]:
                    qualified_effects[effect["competitor"]].append(
                        float(np.mean(effect["numerical_lower_folds"]))
                    )
        effects = {
            key: paired_interval(values) for key, values in qualified_effects.items()
        }
        all_necessary = not any(
            row.get("decision", {})
            .get("gates", {})
            .get("missing_competitors", ["no decision"])
            for row in rows
        )
        scientific_positive = (
            program["qualified"]
            and all(r.get("execution_completed") for r in rows)
            and all(r.get("taxonomy") == "shared_recurrence_alternative" for r in rows)
            and positives == len(rows)
            and len(rows) >= 2
            and all_necessary
            and bool(effects)
            and all(
                effect["n"] == len(rows)
                and effect["interval"] is not None
                and effect["interval"][0] > 0.002
                for effect in effects.values()
            )
        )
        summaries.append(
            dict(
                case=name,
                records=len(rows),
                taxonomy=sorted({r.get("taxonomy", "unknown") for r in rows}),
                positive_procedure_flags=positives,
                positive_rate_interval=interval(positives, len(rows)),
                abstentions=abstentions,
                abstention_rate_interval=interval(abstentions, len(rows)),
                scientific_recurrence_supported=scientific_positive,
                null_false_calls=sum(
                    bool(r.get("decision", {}).get("procedure_flag"))
                    and r.get("taxonomy")
                    in ("no_shared_recurrence_null", "registration_only_null")
                    for r in rows
                ),
                qualified_numerical_lower_effects=effects,
                raw_effects={
                    key: paired_interval(values) for key, values in raw_effects.items()
                },
            )
        )
    pending = [
        r["name"]
        for r in records
        if r["status"] in ("not_started", "running")
        or r.get("interpretation") == "pending"
    ]
    summary = dict(
        schema="phase3-full-report-v3",
        execution=execution,
        supplemental_execution=extra_execution,
        program_qualification=program,
        expected_records=len(manifest["jobs"]),
        records=records,
        cases=summaries,
        attempt_statuses=dict(attempts),
        failures=failures,
        pending=pending,
        replication="Within each case the recording seeds are independent; same-seed cases are paired, not independent additional replicates",
        scientific_scope="A scientific positive requires a declared alternative, the procedure, paired recording intervals and bound numerical/calibration/information gates. Null positives are false calls. Execution completion is separate from scientific/resource success.",
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# Full Phase 3 execution",
        "",
        f"Expected recordings: {len(records)}. Pending: {len(pending)}.",
        f"Program qualification: {program['qualified']}. Missing gates: {program['missing']}. Evidence errors: {program.get('errors', [])}.",
        "",
        "Scientific success is evaluated separately from execution. Every failed fit and abstention remains in the denominator.",
        "",
        "| Case | Records | Positive procedure flags | Abstentions | Scientific recurrence support |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    lines += [
        f"| {r['case']} | {r['records']} | {r['positive_procedure_flags']} | {r['abstentions']} | {r['scientific_recurrence_supported']} |"
        for r in summaries
    ]
    lines += [
        "",
        f"Attempt outcomes: `{dict(attempts)}`.",
        "",
        "Six seeds are used for powered controls and held-out regimes; most broad/surface cells have two seeds. Their intervals do not qualify rare-error rates. No biological map-count, novelty, attractor or memory claim follows from selecting K.",
        "",
        "See summary.json for source/manifest receipts, paired effects and intervals, support denominators, chronology, field errors, event summaries and future-learning controls.",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--supplemental-manifest", type=Path)
    p.add_argument("--supplemental-root", type=Path)
    a = p.parse_args()
    run(
        a.manifest,
        a.root,
        a.out,
        supplemental_manifest=a.supplemental_manifest,
        supplemental_root=a.supplemental_root,
    )


if __name__ == "__main__":
    main()
