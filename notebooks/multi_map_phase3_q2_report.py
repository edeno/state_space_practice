"""Read-only source-bound Q2 score matrix and qualified template diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from multi_map_mechanism_validation import measured_design, panels, save
from multi_map_phase3_q2 import (
    FAMILIES,
    PROTOCOL,
    SCENARIOS,
    SCHEMA,
    comparison_summary,
    digest,
    measured_hash,
    source_hashes,
)

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import score_static_panels
from state_space_practice.multi_map_diagnostics import (
    SharedMapSupport,
    measured_contexts,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(result, frozen, freeze_sha):
    sources = source_hashes()
    if (
        result.get("schema") != SCHEMA
        or digest(result.get("protocol")) != digest(PROTOCOL)
        or result.get("protocol_sha256") != digest(PROTOCOL)
        or result.get("source_hashes") != sources
        or result.get("source_inventory_sha256") != digest(sources)
    ):
        raise ValueError("Result schema/protocol/numerical source binding mismatch")
    if result.get("status") == "completed" and (
        result.get("ending_source_hashes") != sources
        or result.get("source_unchanged_during_run") is not True
    ):
        raise ValueError("Completed result lacks unchanged ending-source verification")
    if (
        result.get("status") == "invalid_mutating_source"
        or result.get("source_unchanged_during_run") is False
    ):
        raise ValueError("Result numerical source mutated during execution")
    scenario, seed, role = (result[key] for key in ("scenario", "seed", "role"))
    if (
        scenario not in SCENARIOS
        or role not in PROTOCOL["seed_roles"]
        or seed not in PROTOCOL["seed_roles"][role]
        or result["identity_sha256"]
        != digest(
            dict(
                scenario=scenario,
                seed=seed,
                role=role,
                protocol=PROTOCOL,
                sources=sources,
            )
        )
    ):
        raise ValueError("Result identity/seed role mismatch")
    if role == "confirmation":
        if (
            frozen is None
            or frozen.get("protocol_sha256") != digest(PROTOCOL)
            or frozen.get("source_inventory_sha256") != digest(sources)
            or seed not in frozen.get("confirmation_seeds", [])
            or result.get("freeze_sha256") != freeze_sha
        ):
            raise ValueError("Confirmation result is not bound to the supplied freeze")
    for family in result.get("families", {}).values():
        if "parameters" in family and (
            digest(family["parameters"]) != family["frozen_parameters_sha256"]
            or family.get("frozen_parameters_unchanged") is False
            or (
                family.get("status") == "completed"
                and family.get("frozen_parameters_unchanged") is not True
            )
        ):
            raise ValueError("Frozen fitted parameters changed or are unverified")


def regenerate(result):
    """Source-bound measured-data reconstruction; never fit a model or read truth."""
    from dataclasses import replace

    obs = simulate_mechanism(
        MechanismConfig(
            scenario=result["scenario"],
            seed=result["seed"],
            n_neurons=4,
            spatial_rank=4,
            bins_per_visit=1200,
            dt=0.2,
            n_visits=8,
            observation_corruption=False,
        )
    ).observations
    data, _, _ = measured_design(obs, 1, "elapsed")
    data = replace(
        data,
        metadata=data.metadata
        | {"field_probability_algorithm": PROTOCOL["field_probability_algorithm"]},
    )
    if (
        measured_hash(data.take_visits((0, 1, 2, 3)))
        != result["training_measured_sha256"]
        or measured_hash(data.take_visits((6, 7))) != result["query_measured_sha256"]
    ):
        raise ValueError("Regenerated measured-data checksum mismatch")
    behavior = digest(
        dict(
            position=obs.position,
            heading=obs.heading,
            stationary=obs.stationary,
            speed=obs.speed,
            valid=obs.valid_behavior,
            calendar=obs.calendar_days,
        )
    )
    return data, obs, behavior


def template_diagnostics(result, data, obs):
    """Recurrence labels need both trained maps; score comparisons do not."""
    output, train, query = {}, data.take_visits((0, 1, 2, 3)), data.take_visits((6, 7))
    contexts = measured_contexts(obs)
    for name in ("static_k2", "drift_k2"):
        family = result.get("families", {}).get(name, {})
        if family.get("status") != "completed":
            output[name] = dict(status="unqualified_missing_family")
            continue
        par = family["parameters"]["model"]
        model = MultiMapPlaceFieldModel.from_parameters(
            par["weights"], par["transition"], par["initial"], data.dt
        )
        full = tuple(
            np.asarray(model.predict_map_posterior(z, y, obs_mask=m).smoothed_prob)
            for z, y, m in zip(train.design, train.counts, train.masks, strict=True)
        )
        support = SharedMapSupport.fit(
            train, contexts[:4], full, seconds=1.0, visits=2, confidence=0.8
        )
        masks = support.target_masks(query, contexts[6:8])
        folds = []
        for index, (a, b) in enumerate(panels(data.n_neurons)):
            early = score_static_panels(model, train, a, b).conditioning_probabilities
            anchor = [int(g.mean(0).argmax()) for g in early]
            training_consistent = (
                anchor[0] == anchor[2]
                and anchor[1] == anchor[3]
                and anchor[0] != anchor[1]
            )
            anchor_fractions = [
                float(np.mean((g.argmax(1) == k) & (g.max(1) >= 0.8)))
                for g, k in zip(early, anchor, strict=True)
            ]
            row = family.get("folds", [])[index]
            repeat = row.get("repeats", [{}])[0]
            repeats = row.get("repeats", [])
            repeats_qualified = (
                len(repeats) == 2
                and row.get("repeat_agreement", {}).get("resolved") is True
                and all(
                    r.get("numerical_resolved") is True
                    and r.get("status") == "completed"
                    for r in repeats
                )
            )
            coverage = [
                float(m[:, b].sum() / max(1, raw[:, b].sum()))
                for m, raw in zip(masks, query.masks, strict=True)
            ]
            separation = support.separation(np.asarray(model.weights_), b)
            qualified = (
                repeat.get("training_label_alignment_qualified") is True
                and repeats_qualified
                and training_consistent
                and min(anchor_fractions) >= 0.8
                and min(coverage) >= 0.8
                and all(x is not None and x >= 0.25 for x in separation)
            )
            posterior = [
                np.asarray(g) for g in repeat.get("conditioning_probabilities", [])
            ]
            fractions = []
            if len(posterior) == 2:
                for g, mask, state in zip(posterior, masks, anchor[:2], strict=True):
                    visible = mask[:, b].any(1)
                    fractions.append(
                        float(
                            np.mean(
                                (g[visible].argmax(1) == state)
                                & (g[visible].max(1) >= 0.8)
                            )
                        )
                        if visible.any()
                        else 0.0
                    )
            recovered = qualified and len(fractions) == 2 and min(fractions) >= 0.8
            folds.append(
                dict(
                    qualified=qualified,
                    mc_repeats_qualified=repeats_qualified,
                    query_template_expression_fractions=fractions,
                    both_query_templates_recovered=bool(recovered),
                    shared_map_coverage=coverage,
                    training_anchor_confidence=anchor_fractions,
                    separation=separation,
                )
            )
        output[name] = dict(
            status="qualified"
            if all(f["qualified"] for f in folds)
            else "unqualified_recurrence_labels",
            folds=folds,
            planted_return_recovered=all(
                f["both_query_templates_recovered"] for f in folds
            )
            if result["scenario"] in ("return", "mixed")
            and all(f["qualified"] for f in folds)
            else None,
        )
    return output


def seed_block_counts(records):
    attempted = sorted({r["seed"] for r in records})
    completed, qualified = [], []
    for seed in attempted:
        block = [r for r in records if r["seed"] == seed]
        if set(r["scenario"] for r in block) == set(SCENARIOS) and all(
            r["input_status"] == "completed" for r in block
        ):
            completed.append(seed)
            if all(
                r["comparison"]["status"] == "resolved_predictive_comparison"
                for r in block
            ):
                qualified.append(seed)
    return dict(
        attempted_independent_seed_blocks=len(attempted),
        attempted_confirmation_seeds=attempted,
        completed_independent_seed_blocks=len(completed),
        completed_confirmation_seeds=completed,
        comparison_qualified_independent_seed_blocks=len(qualified),
        comparison_qualified_confirmation_seeds=qualified,
    )


def report(paths, output, freeze=None):
    initial_sources = source_hashes()
    freeze_bytes = freeze.read_bytes() if freeze else None
    frozen = json.loads(freeze_bytes) if freeze_bytes else None
    freeze_sha = hashlib.sha256(freeze_bytes).hexdigest() if freeze_bytes else None
    if frozen is not None and (
        frozen.get("protocol_sha256") != digest(PROTOCOL)
        or frozen.get("source_inventory_sha256") != digest(source_hashes())
        or not set(frozen.get("confirmation_seeds", []))
        <= set(PROTOCOL["seed_roles"]["confirmation"])
    ):
        raise ValueError("Preconfirmation freeze protocol/source/seed binding mismatch")
    records, seen, behavior_by_seed = [], set(), {}
    for path in paths:
        raw = path.read_bytes()
        result = json.loads(raw)
        validate(result, frozen, freeze_sha)
        key = result["role"], result["seed"], result["scenario"]
        if key in seen:
            raise ValueError("Duplicate role/seed/scenario recording")
        seen.add(key)
        diagnostics, behavior = {}, None
        if "training_measured_sha256" in result and "query_measured_sha256" in result:
            data, obs, behavior = regenerate(result)
            prior = behavior_by_seed.setdefault(result["seed"], behavior)
            if prior != behavior:
                raise ValueError(
                    "Matched same-seed truth cases have different measured behavior"
                )
            diagnostics = template_diagnostics(result, data, obs)
        comparison = comparison_summary(
            result.get("families", {}),
            result.get("query_target_coverage", [0]),
            result.get("target_entries_by_fold", [0, 0]),
        )
        if "comparison" in result and digest(comparison) != digest(
            result["comparison"]
        ):
            raise ValueError("Stored comparison disagrees with raw integration repeats")
        if result.get("status") != "completed":
            comparison.update(
                status="unresolved_incomplete_recording",
                best_predictive_family=None,
                competitive_families=[],
            )
        records.append(
            dict(
                role=result["role"],
                seed=result["seed"],
                scenario=result["scenario"],
                input_status=result.get("status"),
                input=str(path),
                input_sha256=hashlib.sha256(raw).hexdigest(),
                behavior_sha256=behavior,
                runtime_seconds=result.get("total_seconds"),
                comparison=comparison,
                template_diagnostics=diagnostics,
                family_failures={
                    name: {
                        "status": row.get("status"),
                        "error": row.get("error"),
                        "repeat_failures": [
                            r.get("error")
                            for fold in row.get("folds", [])
                            for r in fold.get("repeats", [])
                            if r.get("status") != "completed"
                        ],
                    }
                    for name in FAMILIES
                    for row in [
                        result.get("families", {}).get(name, {"status": "missing"})
                    ]
                },
            )
        )
    confirmation = [r for r in records if r["role"] == "confirmation"]
    admitted = frozen.get("confirmation_seeds", []) if frozen else []
    missing = [
        dict(seed=seed, scenario=scenario)
        for seed in admitted
        for scenario in SCENARIOS
        if ("confirmation", seed, scenario) not in seen
    ]
    if source_hashes() != initial_sources:
        raise ValueError("Numerical source changed during read-only report generation")
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(
        schema="phase3-question2-report-v2-block-denominators",
        protocol_sha256=digest(PROTOCOL),
        source_inventory_sha256=digest(source_hashes()),
        freeze_sha256=freeze_sha,
        **seed_block_counts(confirmation),
        missing_recordings=missing,
        records=records,
        uncertainty_scope="MC error is computational uncertainty; truth cases and folds sharing a seed are paired, not independent replicates",
        claim_scope="Predictive preferences among four fixed candidates; no certified false-positive rate or forced mechanism classification",
    )
    summary["false_discrete_preferences"] = [
        dict(
            seed=r["seed"],
            scenario=r["scenario"],
            family=r["comparison"]["best_predictive_family"],
        )
        for r in confirmation
        if r["scenario"] in ("drift", "directional_learning")
        and r["comparison"]["best_predictive_family"] in ("static_k2", "drift_k2")
    ]
    summary["ambiguous_or_unresolved"] = [
        dict(
            seed=r["seed"],
            scenario=r["scenario"],
            status=r["comparison"]["status"],
            competitive=r["comparison"]["competitive_families"],
        )
        for r in confirmation
        if r["comparison"]["best_predictive_family"] is None
    ]
    summary["missed_planted_returns"] = [
        dict(seed=r["seed"], scenario=r["scenario"], family=name)
        for r in confirmation
        if r["scenario"] in ("return", "mixed")
        for name, diagnostic in r["template_diagnostics"].items()
        if diagnostic.get("planted_return_recovered") is False
    ]
    summary["unqualified_planted_returns"] = [
        dict(seed=r["seed"], scenario=r["scenario"], family=name)
        for r in confirmation
        if r["scenario"] in ("return", "mixed")
        for name, diagnostic in r["template_diagnostics"].items()
        if diagnostic.get("planted_return_recovered") is None
    ]
    draw_matrix(records, output / "model-score-matrix.svg")
    summary["artifacts"] = {
        "model-score-matrix.svg": sha(output / "model-score-matrix.svg")
    }
    save(output / "summary.json", summary)
    save(
        output / "artifact-checksums.json",
        {
            name: sha(output / name)
            for name in ("summary.json", "model-score-matrix.svg")
        },
    )
    return summary


def draw_matrix(records, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(
        records, key=lambda r: (r["role"], r["seed"], SCENARIOS.index(r["scenario"]))
    )
    values = np.full((max(1, len(rows)), 4), np.nan)
    annotations = np.full(values.shape, "missing", object)
    for index, row in enumerate(rows):
        comparison = row["comparison"]
        scores, errors = (
            comparison["family_nats_per_entry"],
            comparison["family_mc_se_per_entry_upper_bound"],
        )
        best = max(scores.values()) if scores else 0
        for column, name in enumerate(FAMILIES):
            if name in scores:
                values[index, column] = scores[name] - best
                annotations[index, column] = (
                    f"{values[index, column]:+.3f}\n±{errors[name]:.1e} MC"
                )
            else:
                annotations[index, column] = "failed / incomplete"
    with plt.rc_context({"svg.hashsalt": "q2-score-matrix-v1", "font.size": 9}):
        figure, axis = plt.subplots(figsize=(9, max(2.5, len(rows) * 0.8)))
        palette = plt.get_cmap("RdYlGn").with_extremes(bad="#dddddd")
        picture = axis.imshow(
            np.ma.masked_invalid(values),
            cmap=palette,
            vmin=min(
                -0.01, float(np.nanmin(values)) if np.isfinite(values).any() else -1
            ),
            vmax=0,
            aspect="auto",
        )
        for (i, j), label in np.ndenumerate(annotations):
            axis.text(j, i, label, ha="center", va="center", fontsize=8)
        axis.set_xticks(range(4), list(FAMILIES))
        axis.set_yticks(
            range(len(rows)),
            [f"{r['role']} {r['seed']} · {r['scenario']}" for r in rows],
        )
        axis.set_title(
            "Held-out conditional prediction relative to best available family\nFailed families and MC ambiguity remain unresolved"
        )
        figure.colorbar(picture, ax=axis, label="nats per held-out count entry")
        figure.tight_layout()
        figure.savefig(path, metadata={"Date": None})
        plt.close(figure)
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report(args.results, args.output_dir, args.freeze)


if __name__ == "__main__":
    main()
