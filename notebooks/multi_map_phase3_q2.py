"""One bounded, source-bound Question 2 integrated mechanism comparison.

Four fixed model families, one recording, no grid dispatch. Transitions and
low-rank deformation directions are learned on training visits and then fixed.
Field uncertainty and future deformation amplitudes are integrated. Neither the
reserved visits nor evaluator truth enter fitting or model selection.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from multi_map_mechanism_validation import (
    finite_json,
    measured_design,
    panels,
    save,
    support_masks,
)
from scipy.special import logsumexp

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    drift_modes,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)

SCHEMA = "phase3-question2-integrated-four-family-v2-runtime-kernels"
SCENARIOS = ("return", "drift", "directional_learning", "mixed")
FAMILIES = {
    "static_k1": (1, 0.0),
    "static_k2": (2, 0.0),
    "drift_k1": (1, 0.2),
    "drift_k2": (2, 0.2),
}
PROTOCOL = dict(
    schema=SCHEMA,
    n_neurons=4,
    spatial_rank=4,
    bins_per_visit=1200,
    dt=0.2,
    n_visits=8,
    train_visits=[0, 1, 2, 3],
    reserved_unused_visits=[4, 5],
    query_visits=[6, 7],
    scenarios=SCENARIOS,
    seed_roles={"validation": [4201], "confirmation": [4300, 4301]},
    families=FAMILIES,
    penalty=0.5,
    starts=[0, 1],
    max_em_iter=100,
    max_newton_iter=150,
    max_field_iter=300,
    max_parameters=512,
    draws=512,
    mc_seeds=[71, 1071],
    min_ess=16,
    max_mc_se_per_entry=0.001,
    repeat_min_tolerance=0.001,
    repeat_se_multiplier=3.0,
    minimum_target_coverage=0.8,
    maximum_label_ambiguity=0.05,
    predictive_margin=0.002,
    support_seconds=1.0,
    support_visits=2,
    matching_confidence=0.9,
    field_probability_algorithm="parallel",
    warm_boundary_policy="Require EM and every supported GLM converged; unsupported fields retain proper prior uncertainty and cannot support recurrence labels",
    scope="Integrated fields and coordinated low-rank spatial/directional drift; conditional on training-learned transitions and deformation directions; fixed q and precision pilot",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            finite_json(value), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "src/state_space_practice").rglob("*.py"))
    files += [Path(__file__), root / "notebooks/multi_map_mechanism_validation.py"]
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if "/tests/" not in str(p)
    }


def validate_request(scenario, seed, role, sources, freeze=None):
    if (
        scenario not in SCENARIOS
        or role not in PROTOCOL["seed_roles"]
        or seed not in PROTOCOL["seed_roles"][role]
    ):
        raise ValueError("Declared scenario and disjoint seed role required")
    if role == "validation" and scenario != "mixed":
        raise ValueError("Only the one complete mixed validation canary is scheduled")
    if role == "confirmation":
        if freeze is None:
            raise ValueError("Confirmation requires an explicit preconfirmation freeze")
        frozen = json.loads(freeze.read_text())
        if frozen.get("protocol_sha256") != digest(PROTOCOL) or frozen.get(
            "source_inventory_sha256"
        ) != digest(sources):
            raise ValueError(
                "Confirmation freeze must bind the identical protocol and numerical source"
            )
        admitted = frozen.get("confirmation_seeds", [])
        if (
            not admitted
            or not set(admitted) <= set(PROTOCOL["seed_roles"]["confirmation"])
            or seed not in admitted
        ):
            raise ValueError(
                "Confirmation seed must belong to the runtime-admitted frozen seed blocks"
            )
        return hashlib.sha256(freeze.read_bytes()).hexdigest()
    return None


def measured_hash(data):
    return digest(
        dict(
            design=data.design,
            counts=data.counts,
            masks=data.masks,
            clocks=data.clocks,
            dt=data.dt,
            metadata=data.metadata,
        )
    )


def model_parameters(model):
    return dict(
        weights=np.asarray(model.weights_),
        transition=np.asarray(model.transition_matrix_),
        initial=np.asarray(model.init_map_prob_),
    )


def reference_parameters(reference):
    return dict(
        model=model_parameters(reference.model),
        posterior_mean=reference.posterior_mean,
        posterior_covariance=reference.posterior_covariance,
        modes=reference.modes,
        field_transform=reference.field_transform,
        training_clocks=reference.training_clocks,
        q=reference.q,
    )


def warm_eligible(row):
    supported, converged = (
        np.asarray(row.get("glm_supported")),
        np.asarray(row.get("glm_converged")),
    )
    valid = (
        supported.shape == converged.shape
        and supported.ndim > 0
        and supported.dtype == bool
        and converged.dtype == bool
        and supported.any()
    )
    return bool(
        valid
        and row.get("status") == "fit"
        and row.get("converged") is True
        and converged[supported].all()
        and np.isfinite(row["training_objective"])
    )


def boundary_diagnostics(model):
    supported = np.asarray(model.glm_supported_, bool)
    reachable = np.asarray(model.init_map_prob_) > 0
    transition = np.asarray(model.transition_matrix_)
    for _ in range(model.n_maps):
        reachable |= (reachable[:, None] & (transition > 0)).any(0)
    return dict(
        prior_only_field_count=int((~supported).sum()),
        prior_only_maps=np.flatnonzero(~supported.any(0)).tolist(),
        reachable_maps=reachable,
        effective_training_bins_by_map=np.asarray(model.smoothed_map_prob_)
        .reshape(-1, model.n_maps)
        .sum(0),
    )


def choose_warm(rows, k):
    eligible = [row for row in rows if row["k"] == k and warm_eligible(row)]
    return (
        max(eligible, key=lambda row: row["training_objective"]) if eligible else None
    )


def coordinated_modes(model, spatial_rank):
    """Two shared amplitudes per map: spatial deformation and heading change."""
    return np.concatenate(
        [
            drift_modes(
                np.asarray(model.weights_),
                kind=kind,
                spatial_rank=spatial_rank,
                shared=True,
                map_specific=model.n_maps == 2,
            )
            for kind in ("spatial", "directional")
        ],
        axis=-1,
    )


def training_objective(model, x, y, mask, precision):
    likelihood = float(model.score(x, y, obs_mask=mask))
    weights = np.asarray(model.weights_)
    penalty = float(0.5 * np.einsum("nbk,bc,nck->", weights, precision, weights))
    return likelihood, penalty, likelihood - penalty


def prediction_record(prediction, expected_entries):
    values = [
        prediction.log_likelihood,
        prediction.log_normalizer_conditioning,
        prediction.log_normalizer_joint,
        prediction.ess_conditioning,
        prediction.ess_joint,
        prediction.monte_carlo_se,
    ]
    entries = prediction.observed_target_entries
    normalizers_match = bool(
        np.isfinite(values).all()
        and np.isclose(
            prediction.log_likelihood,
            prediction.log_normalizer_joint - prediction.log_normalizer_conditioning,
            atol=1e-8,
            rtol=1e-10,
        )
    )
    numeric = bool(
        entries == expected_entries
        and entries > 0
        and normalizers_match
        and prediction.ess_conditioning >= PROTOCOL["min_ess"]
        and prediction.ess_joint >= PROTOCOL["min_ess"]
        and 0 <= prediction.monte_carlo_se / entries <= PROTOCOL["max_mc_se_per_entry"]
    )
    return dict(
        log_likelihood=prediction.log_likelihood,
        entries=entries,
        expected_entries=expected_entries,
        nats_per_entry=prediction.nats_per_entry,
        log_normalizer_conditioning=prediction.log_normalizer_conditioning,
        log_normalizer_joint=prediction.log_normalizer_joint,
        normalizers_match=normalizers_match,
        ess_conditioning=prediction.ess_conditioning,
        ess_joint=prediction.ess_joint,
        mc_se_nats=prediction.monte_carlo_se,
        api_resolved=prediction.resolved,
        numerical_resolved=numeric,
        proposal_modes_conditioning=prediction.proposal_modes_conditioning,
        proposal_modes_joint=prediction.proposal_modes_joint,
        conditioning_probabilities=prediction.conditioning_probabilities,
        label_ambiguous_mass=prediction.label_ambiguous_mass,
    )


def repeat_check(repeats):
    if len(repeats) != 2 or not all(row.get("numerical_resolved") for row in repeats):
        return dict(resolved=False, reason="missing_or_unresolved_mc_repeat")
    if repeats[0]["entries"] != repeats[1]["entries"]:
        return dict(resolved=False, reason="repeat_target_entry_mismatch")
    entries = repeats[0]["entries"]
    delta = abs(repeats[0]["log_likelihood"] - repeats[1]["log_likelihood"]) / entries
    tolerance = max(
        PROTOCOL["repeat_se_multiplier"]
        * np.hypot(*[row["mc_se_nats"] for row in repeats])
        / entries,
        PROTOCOL["repeat_min_tolerance"],
    )
    return dict(
        resolved=bool(delta <= tolerance),
        difference_nats_per_entry=delta,
        tolerance_nats_per_entry=float(tolerance),
    )


def combine_repeats(repeats):
    """Pool equal-draw independent estimates of each normalizer before division."""
    a = np.array([row["log_normalizer_conditioning"] for row in repeats])
    ab = np.array([row["log_normalizer_joint"] for row in repeats])
    log_a, log_ab = (
        float(logsumexp(a) - np.log(len(a))),
        float(logsumexp(ab) - np.log(len(ab))),
    )
    wa, wab = np.exp(a - logsumexp(a)), np.exp(ab - logsumexp(ab))
    error = float(np.sum(np.hypot(wa, wab) * [row["mc_se_nats"] for row in repeats]))
    entries = repeats[0]["entries"]
    return dict(
        log_normalizer_conditioning=log_a,
        log_normalizer_joint=log_ab,
        log_likelihood=log_ab - log_a,
        nats_per_entry=(log_ab - log_a) / entries,
        entries=entries,
        mc_se_nats_upper_bound=error,
    )


def comparison_summary(families, coverage, entries):
    scores, errors, failures = {}, {}, []
    for name in FAMILIES:
        row = families.get(name, {})
        folds = row.get("folds", [])
        if (
            row.get("status") != "completed"
            or len(folds) != 2
            or not all(fold["repeat_agreement"]["resolved"] for fold in folds)
        ):
            failures.append(name)
        else:
            pooled = [combine_repeats(fold["repeats"]) for fold in folds]
            scores[name] = float(np.mean([row["nats_per_entry"] for row in pooled]))
            errors[name] = float(
                np.mean(
                    [row["mc_se_nats_upper_bound"] / row["entries"] for row in pooled]
                )
            )
    supported = min(coverage) >= PROTOCOL["minimum_target_coverage"]
    identical = len(set(entries)) == 1 and min(entries) > 0
    qualified = not failures and supported and identical
    ordered = sorted(scores, key=scores.get, reverse=True)
    competitive = [
        name
        for name in ordered
        if scores[ordered[0]] - scores[name]
        <= PROTOCOL["predictive_margin"] + 3 * (errors[ordered[0]] + errors[name])
    ]
    best = ordered[0] if qualified and len(competitive) == 1 else None
    return dict(
        status="resolved_predictive_comparison" if qualified else "unresolved",
        failed_or_missing_families=failures,
        common_target_support_qualified=supported,
        identical_positive_target_entries=identical,
        family_nats_per_entry=scores,
        best_predictive_family=best,
        family_mc_se_per_entry_upper_bound=errors,
        competitive_families=competitive if qualified else [],
        comparison_error_scope="Repeat normalizers pooled with logmeanexp separately for A and AB; conservative propagated error bounds allow dependence; separation requires margin plus three summed error bounds",
        interpretation="Four fixed candidate models on one recording; no population-level mechanism or recurrence claim",
        contrasts={
            f"{a}_minus_{b}": scores[a] - scores[b]
            for a, b in (
                ("static_k2", "static_k1"),
                ("drift_k1", "static_k1"),
                ("drift_k2", "static_k2"),
                ("drift_k2", "drift_k1"),
            )
            if a in scores and b in scores
        },
    )


def run(scenario, seed, role, output, freeze=None):
    if output.exists():
        raise ValueError(
            "Output already exists; preserve prior attempts without retries"
        )
    started = time.perf_counter()
    sources = source_hashes()
    freeze_sha = validate_request(scenario, seed, role, sources, freeze)
    result = dict(
        schema=SCHEMA,
        scenario=scenario,
        seed=seed,
        role=role,
        protocol=PROTOCOL,
        protocol_sha256=digest(PROTOCOL),
        source_hashes=sources,
        source_inventory_sha256=digest(sources),
        freeze_sha256=freeze_sha,
        status="running",
        warm_attempts=[],
        families={},
    )
    result["identity_sha256"] = digest(
        dict(
            scenario=scenario, seed=seed, role=role, protocol=PROTOCOL, sources=sources
        )
    )
    save(output, result)
    fixture = simulate_mechanism(
        MechanismConfig(
            scenario=scenario,
            seed=seed,
            n_neurons=4,
            spatial_rank=4,
            bins_per_visit=1200,
            dt=0.2,
            n_visits=8,
            observation_corruption=False,
        )
    )
    data, heading, base_precision = measured_design(fixture.observations, 1, "elapsed")
    data = replace(
        data,
        metadata=dict(
            data.metadata,
            field_probability_algorithm=PROTOCOL["field_probability_algorithm"],
        ),
    )
    masks, support = support_masks(
        fixture.observations, data.masks, threshold=PROTOCOL["matching_confidence"]
    )
    train, query = data.take_visits((0, 1, 2, 3)), data.take_visits((6, 7))
    target_masks = tuple(masks[v] for v in (6, 7))
    coverage = [
        float(m.sum() / max(1, raw.sum()))
        for m, raw in zip(target_masks, query.masks, strict=True)
    ]
    expected_entries = [
        sum(int(m[:, b].sum()) for m in target_masks) for _, b in panels(data.n_neurons)
    ]
    support = {
        key: value for key, value in support.items() if not key.startswith("final_")
    }
    support.update(
        query_observed_entries=sum(int(m.sum()) for m in query.masks),
        query_shared_entries=sum(int(m.sum()) for m in target_masks),
    )
    precision = PROTOCOL["penalty"] * base_precision
    if np.linalg.eigvalsh(precision).min() <= 0:
        raise ValueError("Proper fixed field precision required")
    result.update(
        training_measured_sha256=measured_hash(train),
        query_measured_sha256=measured_hash(query),
        target_masks_sha256=digest(target_masks),
        query_target_coverage=coverage,
        target_entries_by_fold=expected_entries,
        support=support,
        reserved_visits_used=False,
        training_precision=precision,
    )
    x, y, mask = train.dense_fit_inputs()
    warm_models = {}
    for k in (1, 2):
        for start in PROTOCOL["starts"]:
            row = dict(k=k, start=start, status="running")
            result["warm_attempts"].append(row)
            save(output, result)
            tick = time.perf_counter()
            try:
                model = MultiMapPlaceFieldModel(
                    k,
                    train.dt,
                    penalty=precision,
                    seed=start,
                    init_window_bins=max(40, train.n_basis + 2),
                ).fit(
                    x,
                    y,
                    obs_mask=mask,
                    max_iter=PROTOCOL["max_em_iter"],
                    max_newton_iter=PROTOCOL["max_newton_iter"],
                )
                likelihood, regularizer, objective = training_objective(
                    model, x, y, mask, precision
                )
                row.update(
                    status="fit",
                    converged=bool(model.converged_),
                    glm_converged=np.asarray(model.glm_converged_),
                    glm_supported=np.asarray(model.glm_supported_),
                    glm_stalled=np.asarray(model.glm_stalled_),
                    training_objective=objective,
                    training_log_likelihood=likelihood,
                    training_quadratic_penalty=regularizer,
                    parameters=model_parameters(model),
                    boundary=boundary_diagnostics(model),
                )
                warm_models[k, start] = model
            except Exception as error:
                row.update(status="failed", error=f"{type(error).__name__}: {error}")
            row["seconds"] = time.perf_counter() - tick
            save(output, result)
    for name, (k, q) in FAMILIES.items():
        row = dict(k=k, q=q, status="running", folds=[])
        result["families"][name] = row
        save(output, result)
        chosen = choose_warm(result["warm_attempts"], k)
        if chosen is None:
            row.update(status="failed", error="No eligible training-only warm start")
            save(output, result)
            continue
        model = warm_models[k, chosen["start"]]
        row["warm_start"] = chosen["start"]
        row["warm_boundary"] = chosen["boundary"]
        tick = time.perf_counter()
        try:
            reference = FieldDriftReference.fit(
                train,
                model,
                precision=precision,
                q=q,
                modes=coordinated_modes(model, heading.n_spatial_basis) if q else None,
                max_iter=PROTOCOL["max_field_iter"],
                max_parameters=PROTOCOL["max_parameters"],
            )
            row.update(
                fit_seconds=time.perf_counter() - tick,
                training_objective=reference.objective,
                parameters=reference_parameters(reference),
                frozen_parameters_sha256=digest(reference_parameters(reference)),
            )
            save(output, result)
            for fold, (a, b) in enumerate(panels(data.n_neurons)):
                fold_row = dict(conditioning_neurons=a, target_neurons=b, repeats=[])
                row["folds"].append(fold_row)
                for repeat, mc_seed in enumerate(PROTOCOL["mc_seeds"]):
                    prediction_row = dict(seed=mc_seed, status="running")
                    fold_row["repeats"].append(prediction_row)
                    save(output, result)
                    pred_tick = time.perf_counter()
                    try:
                        prediction = reference.predict(
                            query,
                            a,
                            b,
                            draws=PROTOCOL["draws"],
                            seed=mc_seed,
                            min_ess=PROTOCOL["min_ess"],
                            collect_state_probabilities=k == 2 and repeat == 0,
                            target_masks=target_masks,
                        )
                        prediction_row.update(
                            status="completed",
                            **prediction_record(prediction, expected_entries[fold]),
                        )
                        prediction_row["training_label_alignment_qualified"] = (
                            k == 2
                            and repeat == 0
                            and prediction.label_ambiguous_mass
                            <= PROTOCOL["maximum_label_ambiguity"]
                            and prediction_row["numerical_resolved"]
                            and chosen["boundary"]["prior_only_field_count"] == 0
                        )
                        prediction_row.update(
                            recurrence_support_qualified=None,
                            recurrence_support_status="map_support_not_evaluated",
                        )
                    except Exception as error:
                        prediction_row.update(
                            status="failed",
                            numerical_resolved=False,
                            error=f"{type(error).__name__}: {error}",
                        )
                    prediction_row["seconds"] = time.perf_counter() - pred_tick
                    save(output, result)
                fold_row["repeat_agreement"] = repeat_check(fold_row["repeats"])
                if all(row.get("numerical_resolved") for row in fold_row["repeats"]):
                    fold_row["pooled_normalizers"] = combine_repeats(
                        fold_row["repeats"]
                    )
            row["frozen_parameters_unchanged"] = (
                digest(reference_parameters(reference))
                == row["frozen_parameters_sha256"]
            )
            row["status"] = (
                "completed" if row["frozen_parameters_unchanged"] else "failed"
            )
        except Exception as error:
            row.update(status="failed", error=f"{type(error).__name__}: {error}")
        row["total_seconds"] = time.perf_counter() - tick
        save(output, result)
    result["comparison"] = comparison_summary(
        result["families"], coverage, expected_entries
    )
    ending = source_hashes()
    result.update(
        status="completed" if ending == sources else "invalid_mutating_source",
        ending_source_hashes=ending,
        source_unchanged_during_run=ending == sources,
        total_seconds=time.perf_counter() - started,
    )
    if ending != sources:
        result["comparison"].update(status="unresolved", best_predictive_family=None)
    save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--role", choices=PROTOCOL["seed_roles"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    run(args.scenario, args.seed, args.role, args.output, args.freeze)


if __name__ == "__main__":
    main()
