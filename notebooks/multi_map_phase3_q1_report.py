"""Bound recording-level report for the conditional Question 1 return pilot.

Reads frozen result JSON only: never fits a model, selects a configuration, or
uses evaluator truth to decide a return. Confirmation seeds are independent
units; matched arms and the two neuron folds are paired diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import beta

ARMS = (
    "return",
    "persistence",
    "cell_template_shuffle",
    "unsupported_domain",
    "stable_sampling",
)
EXPECTED = {
    "return": "observed_return",
    "persistence": "no_observed_return_persistence",
    "stable_sampling": "no_evidence_for_distinct_training_templates",
}
EARLY_GATES = (
    "learned_template_separation",
    "aligned_initializations",
    "confident_training_anchor",
    "validation_prediction",
)
SCOPE = (
    "Conditional prediction using frozen fitted fields; no integration of field "
    "uncertainty. This pilot does not establish discrimination from drift or "
    "local field changes. Independent unit = seed; arms and neuron folds are paired."
)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def interval(successes, total):
    """Clopper--Pearson interval across declared independent seeds, not folds."""
    if not total:
        return dict(successes=successes, seeds=total, fraction=None, interval_95=None)
    lo = (
        0.0
        if successes == 0
        else float(beta.ppf(0.025, successes, total - successes + 1))
    )
    hi = (
        1.0
        if successes == total
        else float(beta.ppf(0.975, successes + 1, total - successes))
    )
    return dict(
        successes=successes,
        seeds=total,
        fraction=successes / total,
        interval_95=[lo, hi],
        interval_method="exact binomial over independent seeds",
    )


def load_bound(manifest_path):
    """Reject wrong identities; retain missing/incomplete declared confirmations."""
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "phase3-q1-report-bindings-v1":
        raise ValueError("Known Q1 report binding schema required")
    root = manifest_path.parent
    protocol = resolve(root, manifest["stage_protocol_path"])
    if file_sha(protocol) != manifest["stage_protocol_sha256"]:
        raise ValueError("Stage protocol receipt does not match the bound file")
    expected = manifest["expected_confirmation_seeds"]
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Nonempty unique declared confirmation seeds required")
    rows, seen = [], set()
    for binding in manifest["results"]:
        seed, role = binding["seed"], binding["role"]
        if seed in seen or role not in ("confirmation", "validation", "development"):
            raise ValueError(
                "Unique seeds across all roles and known seed role required"
            )
        seen.add(seed)
        if role == "confirmation" and seed not in expected:
            raise ValueError("Undeclared confirmation seed")
        path = resolve(root, binding["path"])
        row = dict(seed=seed, role=role, path=str(path), status="missing", result=None)
        if path.exists():
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != binding["sha256"]:
                raise ValueError(f"Result checksum mismatch: {path}")
            if path.name.endswith(".json.gz"):
                payload = gzip.decompress(payload)
            result = json.loads(payload)
            cfg = result["config"]
            if cfg["seed"] != seed or cfg["role"] != role:
                raise ValueError("Result seed/role does not match its binding")
            if result["schema"] != "phase3-question1-template-return-v1":
                raise ValueError("Unexpected Q1 numerical result schema")
            if digest(cfg) != binding["config_sha256"]:
                raise ValueError("Bound configuration does not match result")
            if digest(result["protocol"]) != manifest["protocol_sha256"]:
                raise ValueError("Results must share the frozen numerical protocol")
            if digest(result["source_hashes"]) != manifest["source_inventory_sha256"]:
                raise ValueError("Results must share the frozen numerical source")
            identity = digest(
                dict(
                    config=cfg,
                    protocol=result["protocol"],
                    sources=result["source_hashes"],
                )
            )
            if result["identity_sha256"] != identity:
                raise ValueError("Numerical result identity is inconsistent")
            if result["status"] == "completed" and set(result["arms"]) != set(ARMS):
                raise ValueError("Completed result must retain every declared arm")
            if result["status"] == "completed" and (
                result.get("source_unchanged_during_run") is not True
                or result.get("ending_source_hashes") != result["source_hashes"]
            ):
                raise ValueError(
                    "Completed result requires matching start/end source inventories"
                )
            for arm, outcome in result.get("arms", {}).items():
                folds = outcome.get("folds", [])
                if folds:
                    if len(folds) != 2:
                        raise ValueError(
                            "Every evaluated arm must retain both neuron folds"
                        )
                    decisions = [fold["decision"] for fold in folds]
                    combined = (
                        decisions[0]
                        if decisions[0] == decisions[1]
                        else "unresolved_panel_disagreement"
                    )
                    if outcome["decision"] != combined:
                        raise ValueError(
                            "Recording decision does not match both fold decisions"
                        )
                    for fold in folds:
                        if (
                            arm != "stable_sampling"
                            and not fold["decision"].startswith("unresolved")
                            and not all(fold["gates"].values())
                        ):
                            raise ValueError(
                                "Resolved event cannot bypass a failed diagnostic gate"
                            )
            row.update(status=result["status"], result=result, sha256=binding["sha256"])
        rows.append(row)
    declared = {r["seed"] for r in rows if r["role"] == "confirmation"}
    if declared != set(expected):
        raise ValueError("Every expected confirmation seed needs a result binding")
    return manifest, rows


def parameters_for_family(result, family):
    selected = result["families"][family].get("selected")
    if selected is None:
        return None
    attempts = {row["name"]: row for row in result["attempts"]}
    return {k: attempts[name]["parameters"] for k, name in selected.items()}


def freeze_checks(result):
    checks = {}
    for name, family in result.get("families", {}).items():
        parameters = parameters_for_family(result, name)
        checks[name] = (
            None
            if parameters is None
            else digest(parameters) == family["frozen_parameters_sha256"]
        )
    arm_checks = {
        arm: row.get("frozen_parameters_unchanged")
        for arm, row in result.get("arms", {}).items()
    }
    return dict(
        saved_selected_parameters_match_training_digest=checks,
        query_evaluation_unchanged_checks=arm_checks,
        all_available_checks_pass=all(
            x is not False for x in (*checks.values(), *arm_checks.values())
        ),
        explicit_query_freeze_checks_complete=bool(arm_checks)
        and all(x is True for x in arm_checks.values()),
    )


def outcome_success(arm, outcome):
    decision = outcome["decision"]
    if arm in EXPECTED:
        return decision == EXPECTED[arm]
    folds = outcome.get("folds", [])
    if len(folds) != 2 or not decision.startswith("unresolved"):
        return False
    if not all(
        all(fold.get("gates", {}).get(gate) is True for gate in EARLY_GATES)
        for fold in folds
    ):
        return False
    if arm == "unsupported_domain":
        return all(
            "shared_training_support" in fold.get("failed_gates", []) for fold in folds
        )
    # An unsupported or numerically absent mixture cannot demonstrate rejection
    # of a fully observed but incoherent population template.
    return all(
        fold.get("gates", {}).get("shared_training_support") is True for fold in folds
    )


def compact_fold(fold):
    forced = fold.get("forced_endpoint_templates", {})
    return dict(
        decision=fold.get("decision"),
        gates=fold.get("gates", {}),
        failed_gates=[
            name for name, passed in fold.get("gates", {}).items() if not passed
        ],
        endpoint_event=fold.get("event"),
        query_coverage=fold.get("coverage_by_query_visit"),
        stable_query_coverage=fold.get("coverage_fraction"),
        stable_validation_k2_minus_k1_nats_per_entry=fold.get(
            "validation_k2_minus_k1_nats_per_entry"
        ),
        k2_minus_k1_nats_per_entry=fold.get(
            "k2_minus_k1_nats_per_entry", fold.get("query_k2_minus_k1_nats_per_entry")
        ),
        endpoint_anchor_minus_persistence_nats_per_entry=forced.get(
            "anchor_minus_other_nats_per_entry"
        ),
        movement_strata=fold.get("movement_strata", {}),
        supported_target_domain=fold.get("supported_target_domain"),
    )


def summarize(rows):
    recordings = []
    for row in rows:
        result = row["result"]
        record = {key: row[key] for key in ("seed", "role", "status", "path")}
        if result is None:
            record["arms"] = {arm: dict(decision="missing") for arm in ARMS}
            recordings.append(record)
            continue
        attempts = result.get("attempts", [])
        fully_eligible = [
            attempt
            for attempt in attempts
            if attempt["status"] == "fit"
            and attempt.get("converged")
            and np.all(attempt.get("glm_converged", False))
            and np.all(attempt.get("glm_supported", False))
        ]
        record.update(
            result_sha256=row["sha256"],
            config_sha256=digest(result["config"]),
            identity_sha256=result["identity_sha256"],
            timing=dict(
                final_session_seconds=result.get("total_seconds"),
                completed_session_seconds=result.get(
                    "cumulative_session_seconds",
                    sum(
                        x.get("wall_seconds", 0)
                        for x in result.get("execution_sessions", [])
                    ),
                ),
                completed_fit_seconds=sum(x.get("fit_seconds", 0) for x in attempts),
                completed_attempt_seconds=sum(
                    x.get("total_attempt_seconds", 0) for x in attempts
                ),
                timing_scope="Interrupted sessions without terminal wall time are not reconstructed",
            ),
            attempts=dict(
                declared=len(attempts),
                statuses=dict(Counter(x["status"] for x in attempts)),
                fit_converged=sum(
                    x.get("status") == "fit" and x.get("converged", False)
                    for x in attempts
                ),
                fully_eligible_for_selection=len(fully_eligible),
                converged_field_solutions_required=True,
                ineligible_fit_diagnostics=[
                    dict(
                        name=x["name"],
                        em_converged=x.get("converged"),
                        glm_converged=x.get("glm_converged"),
                        glm_supported=x.get("glm_supported"),
                        glm_stalled=x.get("glm_stalled"),
                    )
                    for x in attempts
                    if x["status"] == "fit" and x not in fully_eligible
                ],
                numerical_failures=[
                    dict(name=x["name"], status=x["status"], error=x.get("error"))
                    for x in attempts
                    if x["status"] == "failed"
                ],
            ),
            parameter_freeze=freeze_checks(result),
            arms={},
        )
        for arm in ARMS:
            outcome = result.get("arms", {}).get(arm, {})
            decision = (
                outcome.get("decision", "incomplete")
                if row["status"] == "completed"
                else "incomplete"
            )
            record["arms"][arm] = dict(
                decision=decision,
                evaluator_truth=outcome.get("evaluator_endpoint_truth"),
                evaluation_seconds=outcome.get("evaluation_seconds"),
                folds=[compact_fold(fold) for fold in outcome.get("folds", [])],
                pipeline_unit_check_only=arm == "unsupported_domain",
            )
            record["arms"][arm]["expected_outcome_met"] = outcome_success(
                arm, record["arms"][arm]
            )
        recordings.append(record)
    confirmation = [row for row in recordings if row["role"] == "confirmation"]
    complete = all(row["status"] == "completed" for row in confirmation)
    aggregates = {}
    for arm in ARMS:
        decisions = [row["arms"][arm]["decision"] for row in confirmation]
        successful = sum(outcome_success(arm, row["arms"][arm]) for row in confirmation)
        folds = [
            fold for row in confirmation for fold in row["arms"][arm].get("folds", [])
        ]
        call_rate = interval(
            sum(d == "observed_return" for d in decisions), len(confirmation)
        )
        if not complete:
            call_rate.update(fraction=None, interval_95=None)
        call_rate["interpretation"] = (
            "Complete declared confirmation cohort; unresolved completed runs stay in denominator"
            if complete
            else "Incomplete cohort: no scientific rate or interval estimated"
        )
        call_rate["applicable"] = arm != "stable_sampling"
        if arm == "stable_sampling":
            call_rate.update(
                fraction=None,
                interval_95=None,
                interpretation="Not applicable: stable-null branch tests distinct-template evidence and does not run the two-template return-event classifier",
            )
        operational_yield = interval(successful, len(confirmation))
        operational_yield["interpretation"] = (
            "Operational success yield over all declared seeds, not a scientific false-positive rate"
        )
        if not complete:
            operational_yield["interval_95"] = None
        aggregates[arm] = dict(
            decision_counts=dict(Counter(decisions)),
            expected_outcome=EXPECTED.get(
                arm, "abstain; do not call coherent population return"
            ),
            expected_outcome_rate=operational_yield,
            observed_return_call_rate=call_rate,
            unresolved_count=sum(d.startswith("unresolved") for d in decisions),
            unresolved_with_insufficient_support_count=sum(
                row["arms"][arm]["decision"].startswith("unresolved")
                and any(
                    "shared_training_support" in fold.get("failed_gates", [])
                    for fold in row["arms"][arm].get("folds", [])
                )
                for row in confirmation
            ),
            incomplete_or_missing_count=sum(
                d in ("incomplete", "missing") for d in decisions
            ),
            fold_failed_gate_counts=dict(
                Counter(gate for fold in folds for gate in fold.get("failed_gates", []))
            ),
            fold_diagnostic_count=len(folds),
            folds_are_independent_replicates=False,
            pipeline_unit_check_only=arm == "unsupported_domain",
        )
    paired = sum(
        all(outcome_success(arm, row["arms"][arm]) for arm in ARMS)
        for row in confirmation
    )
    paired_yield = interval(paired, len(confirmation))
    paired_yield["interpretation"] = (
        "Operational matched-control success yield, not independent arm replications"
    )
    if not complete:
        paired_yield["interval_95"] = None
    return dict(
        schema="phase3-question1-report-v1",
        scope=SCOPE,
        confirmation_seed_count=len(confirmation),
        completed_confirmation_seed_count=sum(
            row["status"] == "completed" for row in confirmation
        ),
        confirmation_aggregate_complete=complete,
        all_available_parameter_freeze_checks_pass=all(
            row.get("parameter_freeze", {}).get("all_available_checks_pass", True)
            for row in confirmation
        ),
        pilot_precision="Small-sample pilot; exact seed intervals remain broad and do not certify a population false-positive bound",
        arms=aggregates,
        all_matched_controls_and_return_pass=paired_yield,
        recordings=recordings,
    )


def write_csv(summary, path):
    fields = (
        "seed",
        "role",
        "status",
        "arm",
        "decision",
        "fold",
        "fold_decision",
        "k2_minus_k1_nats_per_entry",
        "endpoint_anchor_minus_persistence_nats_per_entry",
        "query_visit6_coverage",
        "query_visit7_coverage",
        "stable_query_coverage",
        "stable_validation_k2_minus_k1_nats_per_entry",
        "moving_coverage",
        "stationary_coverage",
        "moving_qualified_entries",
        "stationary_qualified_entries",
        "failed_gates",
        "evaluation_seconds",
    )
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for recording in summary["recordings"]:
            for arm, result in recording["arms"].items():
                folds = result.get("folds", []) or [{}]
                for number, fold in enumerate(folds):
                    strata = fold.get("movement_strata", {})
                    coverage = fold.get("query_coverage") or [None, None]
                    writer.writerow(
                        dict(
                            seed=recording["seed"],
                            role=recording["role"],
                            status=recording["status"],
                            arm=arm,
                            decision=result["decision"],
                            fold=number if fold else None,
                            fold_decision=fold.get("decision"),
                            k2_minus_k1_nats_per_entry=fold.get(
                                "k2_minus_k1_nats_per_entry"
                            ),
                            endpoint_anchor_minus_persistence_nats_per_entry=fold.get(
                                "endpoint_anchor_minus_persistence_nats_per_entry"
                            ),
                            query_visit6_coverage=coverage[0],
                            query_visit7_coverage=coverage[1],
                            stable_query_coverage=fold.get("stable_query_coverage"),
                            stable_validation_k2_minus_k1_nats_per_entry=fold.get(
                                "stable_validation_k2_minus_k1_nats_per_entry"
                            ),
                            moving_coverage=strata.get("moving", {}).get(
                                "coverage_fraction"
                            ),
                            stationary_coverage=strata.get("stationary", {}).get(
                                "coverage_fraction"
                            ),
                            moving_qualified_entries=strata.get("moving", {}).get(
                                "qualified_target_entries"
                            ),
                            stationary_qualified_entries=strata.get(
                                "stationary", {}
                            ).get("qualified_target_entries"),
                            failed_gates=";".join(fold.get("failed_gates", [])),
                            evaluation_seconds=result.get("evaluation_seconds"),
                        )
                    )


def plot(summary, bound_rows, output):
    eligible = [
        row
        for row in bound_rows
        if row["role"] == "confirmation"
        and row["status"] == "completed"
        and len(row["result"]["arms"]["return"].get("folds", [])) == 2
        and len(row["result"]["arms"]["persistence"].get("folds", [])) == 2
    ]
    if not eligible:
        return dict(
            status="unavailable",
            reason="No completed confirmation seed with two-fold posterior diagnostics",
        )
    example = min(eligible, key=lambda row: row["seed"])
    fig, axes = plt.subplots(
        3, 2, figsize=(13, 10), gridspec_kw=dict(height_ratios=[1, 1, 1.1])
    )
    for column, arm in enumerate(("return", "persistence")):
        for fold_number in (0, 1):
            ax = axes[fold_number, column]
            fold = example["result"]["arms"][arm]["folds"][fold_number]
            anchor = fold["event"]["anchor_state"]
            visits = {}
            train = fold.get("training_conditioning_probabilities")
            if train is not None:
                visits.update(enumerate(train))
            else:
                visits.update(
                    zip(
                        (0, 2),
                        fold.get("training_anchor_conditioning_probabilities", []),
                        strict=True,
                    )
                )
            visits.update(
                zip(
                    (4, 5),
                    fold.get("validation_conditioning_probabilities", []),
                    strict=False,
                )
            )
            visits.update(zip((6, 7), fold["conditioning_probabilities"], strict=True))
            for visit, probabilities in visits.items():
                p = np.asarray(probabilities)[:, anchor]
                x = visit + (np.arange(len(p)) + 0.5) / len(p) * 0.86
                ax.plot(x, p, lw=0.6, color="#176c9e")
                if visit >= 6 and "eligible_bins" in fold:
                    unsupported = ~np.asarray(fold["eligible_bins"][visit - 6], bool)
                    edges = np.flatnonzero(np.diff(np.r_[False, unsupported, False]))
                    for start, end in zip(edges[::2], edges[1::2], strict=True):
                        ax.axvspan(
                            visit + start / len(p) * 0.86,
                            visit + end / len(p) * 0.86,
                            color="0.65",
                            alpha=0.35,
                            lw=0,
                        )
            ax.axhline(0.8, color="0.45", ls=":", lw=0.8)
            ax.axvspan(3.9, 5.9, color="#c5dbe4", alpha=0.2)
            ax.axvspan(5.9, 7.9, color="#efdfc4", alpha=0.25)
            ax.set(
                xlim=(-0.1, 7.95),
                ylim=(-0.03, 1.03),
                ylabel=f"Fold {fold_number}: P(early template | A)",
                title=f"{arm}: {fold['decision']}",
            )
            ax.set_xticks(np.arange(8) + 0.43, [str(v) for v in range(8)])
            ax.set_xlabel("Observed visit: training 0–3; validation 4–5; query 6–7")
    contrast = axes[2, 0]
    colors = {
        "return": "#176c9e",
        "persistence": "#be672d",
        "cell_template_shuffle": "#81598f",
    }
    for index, (arm, color) in enumerate(colors.items()):
        values = [
            (
                row["seed"],
                f,
                fold.get("endpoint_anchor_minus_persistence_nats_per_entry"),
            )
            for row in summary["recordings"]
            if row["role"] == "confirmation" and row["status"] == "completed"
            for f, fold in enumerate(row["arms"][arm].get("folds", []))
        ]
        for seed, fold, value in values:
            if value is not None:
                offset = (fold - 0.5) * 0.09 + (seed % 7 - 3) * 0.015
                contrast.scatter(
                    index + offset,
                    value,
                    color=color,
                    marker="o" if fold == 0 else "x",
                    s=30,
                )
    contrast.axhline(0, color="black", lw=0.8)
    contrast.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=marker,
                color="0.3",
                linestyle="none",
                label=f"Fold {number}",
            )
            for number, marker in enumerate(("o", "x"))
        ],
        fontsize=8,
    )
    contrast.set_xticks(range(3), ["Return", "Persistence", "Cell mixture"])
    contrast.set(
        ylabel="Endpoint log score: early − intervening template\n(nats / held-out neuron-bin)",
        title="Frozen-template held-out contrast; paired folds",
    )
    support = axes[2, 1]
    for index, arm in enumerate(
        ("return", "persistence", "cell_template_shuffle", "unsupported_domain")
    ):
        for name, offset, marker, color in (
            ("moving", -0.11, "o", "#176c9e"),
            ("stationary", 0.11, "s", "#a86732"),
        ):
            values = [
                fold["movement_strata"].get(name, {}).get("coverage_fraction")
                for row in summary["recordings"]
                if row["role"] == "confirmation" and row["status"] == "completed"
                for fold in row["arms"][arm].get("folds", [])
            ]
            values = [value for value in values if value is not None]
            if values:
                support.scatter(
                    np.full(len(values), index + offset),
                    values,
                    marker=marker,
                    color=color,
                    s=24,
                    alpha=0.65,
                    label=name if index == 0 else None,
                )
    support.axhline(0.8, color="0.45", ls=":", lw=0.8)
    support.set_xticks(
        range(4), ["Return", "Persistence", "Cell mixture", "Unsupported"]
    )
    support.set(
        ylim=(-0.03, 1.03),
        ylabel="Training-qualified / observed target entries",
        title="Moving and stationary support; folds shown separately",
    )
    support.legend(fontsize=8)
    fig.suptitle(
        f"Question 1 conditional return pilot — confirmation seed {example['seed']}\nSeparate visit segments: transition times between visits are unobserved",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.012,
        "Posterior panels use all observed conditioning neurons; template labels are learned during training. Gray query spans lack target support.\nHeld-out scores condition on frozen fitted fields. Stationary conclusions remain unresolved when support <80%.\nTwo folds are paired diagnostics. Unsupported-domain arm is a pipeline check; stable null tests ordinary sampling variation.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.95))
    path = output / "question1-template-return.svg"
    fig.savefig(path, bbox_inches="tight", metadata={"Description": SCOPE})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    plt.close(fig)
    return dict(
        status="written",
        example_confirmation_seed=example["seed"],
        file=path.name,
        sha256=file_sha(path),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest, rows = load_bound(args.manifest)
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    summary["binding"] = dict(
        manifest_sha256=file_sha(args.manifest),
        stage_protocol_sha256=manifest["stage_protocol_sha256"],
        protocol_sha256=manifest["protocol_sha256"],
        source_inventory_sha256=manifest["source_inventory_sha256"],
    )
    summary["figure"] = plot(summary, rows, args.out)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    write_csv(summary, args.out / "recording-arm-folds.csv")


if __name__ == "__main__":
    main()
