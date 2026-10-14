"""Versioned full-plan small-reference comparisons, interventions and summaries.

This runner preserves every attempt and separates pooled scores from the fixed
training-qualified comparison domain. Its choices must be frozen on development
and validation records before final seeds/regimes are read.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from itertools import permutations
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from multi_map_mechanism_validation import (
    measured_design,
    measured_input_sha256,
    panels,
    save,
)
from scipy.optimize import linear_sum_assignment, minimize
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    VisitMapReference,
    score_static_panels,
)
from state_space_practice.multi_map_diagnostics import (
    SharedMapSupport,
    chronological_state_summary,
    learned_local_groups,
    measured_contexts,
)
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    drift_modes,
)
from state_space_practice.multi_map_gain_grid import GainGridReference, ou_grid
from state_space_practice.multi_map_gamma_fields import GammaFieldReference
from state_space_practice.multi_map_geometry_epochs import (
    epoch_field_precision,
    epoch_node_design,
)
from state_space_practice.multi_map_local_fields import (
    LearnedFieldSupports,
    LocalFieldReference,
    TrialPatternReference,
)
from state_space_practice.simulate.barrier_cycle import (
    BarrierCycleConfig,
    simulate_barrier_cycle,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    _graph,
    simulate_mechanism,
)

PROTOCOL = dict(
    version="full-phase3-v3-frozen-reference1",
    penalties=[0.5, 2.0],
    starts=[0, 1],
    k=[1, 2, 3],
    q=[0.02, 0.2],
    clock=["elapsed", "experience"],
    field_kinds=["spatial", "directional", "gain"],
    heading_harmonic_sensitivity=[1, 2],
    map_specific=True,
    draws=512,
    min_ess=16,
    score_margin=0.002,
    training_support_seconds=1.0,
    training_support_visits=2,
    training_map_confidence=0.8,
    local_group_cap=2,
    local_fields_per_cell=2,
    history_strengths=[0.0, 0.8],
    hmm_max_iter=60,
    field_max_iter=150,
    field_parameter_cap=768,
    seed_roles=dict(
        development=[2000, 2001],
        validation=[2100, 2101],
        final=list(range(2200, 2206)),
        heldout_regime=list(range(2300, 2306)),
    ),
)


def logistic_fit(x, y, penalty=1.0):
    mean = x.mean(0)
    scale = x.std(0)
    scale = np.where(scale > 1e-8, scale, 1)
    z = np.c_[np.ones(len(x)), (x - mean) / scale]

    def loss(w):
        eta = z @ w
        return float(
            np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * penalty * w @ w
        ), z.T @ (expit(eta) - y) + penalty * w

    fit = minimize(
        loss,
        np.zeros(z.shape[1]),
        jac=True,
        method="BFGS",
        options=dict(gtol=1e-8, maxiter=200),
    )
    p = expit(z @ fit.x)
    cov = np.linalg.inv(
        z.T @ ((p * (1 - p))[:, None] * z) + penalty * np.eye(len(fit.x))
    )
    return dict(
        weights=fit.x,
        mean=mean,
        scale=scale,
        covariance=cov,
        converged=bool(fit.success or np.linalg.norm(fit.jac) < 1e-6),
    )


def logistic_predict(model, x):
    return expit(
        np.c_[np.ones(len(x)), (x - model["mean"]) / model["scale"]] @ model["weights"]
    )


def behavioral_features(obs, filtered):
    events = obs.metadata.get("choices", [])
    past_rewards = 0
    past_errors = 0
    xs = []
    neural = []
    outcomes = []
    visits = []
    for event in events:
        v, t = event["visit"], event["bin"]
        xs.append(
            [
                np.log1p(event["past_encounters"]),
                past_rewards / (1 + past_rewards + past_errors),
                past_errors / (1 + past_rewards + past_errors),
                event["barrier"],
            ]
        )
        g = filtered[v]
        prior = (
            g[max(0, t - 10) : t].mean(0) if t else np.full(g.shape[1], 1 / g.shape[1])
        )
        neural.append(prior[:-1])
        outcomes.append(event["choice_correct"])
        visits.append(v)
        past_rewards += event["reward"]
        past_errors += event["error"]
    return (
        np.asarray(xs, float),
        np.asarray(neural),
        np.asarray(outcomes, float),
        np.asarray(visits),
    )


def flexible_behavior_features(obs, x):
    """Only present task and completed history; never the chosen future route."""
    rows, recent = [], []
    for event, restricted in zip(obs.metadata.get("choices", []), x, strict=True):
        v, t = event["visit"], event["bin"]
        ix = max(0, t - 1)
        available = np.asarray(obs.metadata["available_adjacencies"][v])
        pos = np.nan_to_num(obs.position[v][ix]) if t else np.zeros(2)
        head = np.nan_to_num(obs.heading[v][ix]) if t else 0.0
        speed = float(obs.speed[v][ix]) if t else 0.0
        route = float(obs.metadata["route_ids"][v][ix]) if t else -1.0
        encounters = float(event["past_encounters"])
        ability = 1 - np.exp(-encounters / 30)
        last = np.pad(np.asarray(recent[-8:], float), (max(0, 8 - len(recent)), 0))
        rows.append(
            np.r_[
                restricted,
                ability,
                ability * event["barrier"],
                encounters,
                np.sqrt(encounters),
                np.log1p(encounters) ** 2,
                pos,
                np.cos(head),
                np.sin(head),
                speed,
                route,
                available.sum(),
                obs.calendar_days[v],
                t * obs.metadata["bin_width_seconds"],
                last,
            ]
        )
        recent.append(event["choice_correct"])
    return np.asarray(rows, float)


def future_learning(obs, filtered, truth=None):
    x, neural, y, visits = behavioral_features(obs, filtered)
    if not len(y):
        return dict(status="not_applicable_no_behavior_target")
    fit = visits < 6
    validation = (visits >= 6) & (visits < 8)
    final = visits >= 8
    flex = flexible_behavior_features(obs, x)
    feature_sets = dict(
        behavior_restricted=x,
        behavior_flexible=flex,
        behavior_flexible_past_filtered_neural=np.c_[flex, neural],
        behavior_flexible_reversed_neural_negative_control=np.c_[flex, neural[::-1]],
    )
    rows = []
    for name, features in feature_sets.items():
        for penalty in (0.5, 2.0):
            model = logistic_fit(features[fit], y[fit], penalty)
            valp = logistic_predict(model, features[validation])
            validation_score = float(
                np.mean(
                    y[validation] * np.log(valp) + (1 - y[validation]) * np.log1p(-valp)
                )
            )
            rows.append(
                dict(
                    name=name,
                    penalty=penalty,
                    model=model,
                    validation_nats=validation_score,
                )
            )
    selected = []
    for name in sorted(set(r["name"] for r in rows)):
        row = max(
            (r for r in rows if r["name"] == name), key=lambda r: r["validation_nats"]
        )
        features = feature_sets[name]
        p = logistic_predict(row["model"], features[final])
        draws = np.random.default_rng(81).multivariate_normal(
            row["model"]["weights"], row["model"]["covariance"], 512
        )
        z = np.c_[
            np.ones(final.sum()),
            (features[final] - row["model"]["mean"]) / row["model"]["scale"],
        ]
        pred = expit(z @ draws.T)
        selected.append(
            dict(
                name=name,
                penalty=row["penalty"],
                validation_nats=row["validation_nats"],
                final_nats=float(
                    np.mean(y[final] * np.log(p) + (1 - y[final]) * np.log1p(-p))
                ),
                brier=float(np.mean((p - y[final]) ** 2)),
                probability_intervals=np.quantile(pred, [0.025, 0.975], axis=1),
                converged=row["model"]["converged"],
            )
        )
    oracle = (
        np.asarray(truth.choice_probabilities) if truth is not None else np.array([])
    )
    oracle_result = (
        dict(
            scope="evaluator-only generator oracle; no fitter access",
            final_nats=float(
                np.mean(
                    y[final] * np.log(oracle[final])
                    + (1 - y[final]) * np.log1p(-oracle[final])
                )
            ),
        )
        if len(oracle)
        else None
    )
    return dict(
        status="executed",
        generator_oracle=oracle_result,
        candidates=[{k: v for k, v in row.items() if k != "model"} for row in rows],
        selected=selected,
        neural_feature="filtered A-only probabilities from bins strictly before the choice",
        behavior="past completed reward/error/encounter histories and present task condition",
        negative_control="time reversal uses unavailable data intentionally and cannot be interpreted as precedence",
        replication="recording; trial scores are within-recording averages",
    )


def daily_decomposition(
    model, data, contexts, target_masks, a, b, training_visits=(0, 1, 2, 3)
):
    # Frozen physical reference distribution: equal qualified training contexts
    # and equal registered target cells, separately recorded from query sampling.
    reference_rows = {}
    for v in training_visits:
        for key in np.unique(contexts[v], axis=0):
            for cell in b:
                ix = np.all(contexts[v] == key, axis=1) & target_masks[v][:, cell]
                if ix.any():
                    reference_rows.setdefault((tuple(key), cell), []).extend(
                        data.design[v][ix]
                    )
    reference_cell_templates = {
        (key, cell): np.exp(np.asarray(z) @ np.asarray(model.weights_)[cell]).mean(0)
        for (key, cell), z in reference_rows.items()
    }
    reference_templates = {}
    for key in sorted(set(key for key, cell in reference_cell_templates)):
        reference_templates[key] = np.mean(
            [
                value
                for (ctx, cell), value in reference_cell_templates.items()
                if ctx == key
            ],
            axis=0,
        )
    common_templates = (
        np.mean(list(reference_templates.values()), axis=0)
        if reference_templates
        else None
    )
    rows = []
    smoothed = []
    filtered = []
    for visit, (z, y, m, ctx, tm) in enumerate(
        zip(data.design, data.counts, data.masks, contexts, target_masks, strict=True)
    ):
        ma = m.copy()
        ma[:, b] = False
        posterior = model.predict_map_posterior(z, y, obs_mask=ma)
        g = np.asarray(posterior.smoothed_prob)
        f = np.asarray(posterior.filtered_prob)
        smoothed.append(g)
        filtered.append(f)
        rates = np.exp(
            np.einsum(
                "tb,nbk->tnk",
                np.where(m.any(1)[:, None], z, 0),
                np.asarray(model.weights_),
            )
        )
        pred = np.einsum("tk,tnk->tn", g, rates)
        visible = tm[:, b]
        contexts_unique = np.unique(ctx[visible.any(1)], axis=0)
        mean = []
        fixed = []
        actual = []
        for key in contexts_unique:
            ix = np.all(ctx == key, axis=1)
            cells = np.array(b)
            observed = tm[ix][:, cells]
            seconds = observed.sum(0) * data.dt
            good = seconds > 0
            if good.any():
                actual.append(
                    (
                        np.where(observed, y[ix][:, cells], 0).sum(0)
                        / np.where(good, seconds, 1)
                    )[good].mean()
                )
                mean.append(
                    float(
                        (
                            np.where(observed, pred[ix][:, cells], 0).sum(0)[good]
                            / observed.sum(0)[good]
                        ).mean()
                    )
                )
                fixed.append(rates[ix][:, cells].mean(0)[good].mean(0))
        observed_mean = float(np.mean(mean)) if mean else None
        residual = float(np.mean(actual) - observed_mean) if actual else None
        occupancy = (
            g[ma.any(1)].mean(0)
            if ma.any()
            else np.full(model.n_maps, 1 / model.n_maps)
        )
        reference = float(np.mean(np.asarray(fixed) @ occupancy)) if fixed else None
        common = (
            float(common_templates @ occupancy)
            if common_templates is not None
            else None
        )
        directional = {}
        for direction in range(5):
            templates = [
                value
                for key, value in reference_templates.items()
                if key[1] == direction
            ]
            if templates:
                directional[str(direction)] = dict(
                    per_map_rates=np.mean(templates, axis=0),
                    occupancy_mixture=float(np.mean(templates, axis=0) @ occupancy),
                )
        rows.append(
            dict(
                visit=visit,
                frozen_training_reference_mixture=common,
                frozen_reference_contexts=len(reference_templates),
                frozen_reference_context_cell_pairs=len(reference_cell_templates),
                query_sampling_effect=reference - common
                if reference is not None and common is not None
                else None,
                reference_directional_trajectories=directional,
                fixed_reference_scope="Equal training-qualified physical/behavior contexts; point-field templates frozen, daily A-only occupancy varies",
                qualified_target_entries=int(visible.sum()),
                daily_count_rate=float(
                    np.where(visible, y[:, b], 0).sum()
                    / max(1e-30, visible.sum() * data.dt)
                )
                if visible.any()
                else None,
                position_direction_equal_context_mixture=observed_mean,
                global_occupancy_equal_context_mixture=reference,
                position_occupancy_interaction=observed_mean - reference
                if reference is not None
                else None,
                supported_within_map_residual=residual,
                occupancy=occupancy,
                unresolved_sampling=not bool(visible.any()),
            )
        )
    return rows, tuple(smoothed), tuple(filtered)


def run(config, out, *, core_only=False, resume=False, only_arms=None):
    config = dict(config)
    runtime_config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    role = config.pop("evaluation_role", "development")
    case_name = config.pop("case_name", "unnamed")
    if (
        role not in PROTOCOL["seed_roles"]
        or config["seed"] not in PROTOCOL["seed_roles"][role]
    ):
        raise ValueError(
            "Seed is not authorized for the declared frozen evaluation role"
        )
    if role in ("final", "heldout_regime") and (
        core_only
        or only_arms is not None
        or PROTOCOL["draws"] != 512
        or PROTOCOL["starts"] != [0, 1]
    ):
        raise ValueError(
            "Final roles require the complete frozen arm grid and numerical budget"
        )
    block_seconds = config.pop("block_seconds", None)
    registration_null = config.pop("registration_null", False)
    matching_threshold = config.pop("matching_threshold", 0.9)
    disconnected_cells = config.pop("disconnected_cells", False)
    started = time.perf_counter()
    barrier = "barrier_mechanism" in config
    if barrier:
        cfg = BarrierCycleConfig(
            **{k: v for k, v in config.items() if k != "barrier_mechanism"},
            mechanism=config["barrier_mechanism"],
        )
        obs, truth = simulate_barrier_cycle(cfg)
        split = ((0, 1, 2, 3, 4, 5), (6, 7), (8, 9, 10, 11))
    else:
        cfg = MechanismConfig(**config)
        exp = simulate_mechanism(cfg)
        obs, truth = exp.observations, exp.truth
        split = ((0, 1, 2, 3), (4,), (5, 6))
    if registration_null:
        changed = tuple(y.copy() for y in obs.counts)
        masked = tuple(m.copy() for m in obs.masks)
        realized = tuple(r.copy() for r in truth.realized_rates)
        for v in range(4, len(changed)):
            changed[v][:, :2] = changed[v][:, [1, 0]]
            masked[v][:, :2] = masked[v][:, [1, 0]]
            realized[v][:, :2] = realized[v][:, [1, 0]]
        obs = replace(
            obs,
            counts=changed,
            masks=masked,
            metadata=obs.metadata
            | dict(
                registration_sensitivity="stationary underlying fields; bijective swap of two later registered identities"
            ),
        )
        truth = replace(
            truth, realized_rates=realized, falsely_registered_neurons=(0, 1)
        )
    if disconnected_cells:
        changed_masks = tuple(m.copy() for m in obs.masks)
        for v in range(4):
            if v < 2:
                changed_masks[v][:, cfg.n_neurons // 2 :] = False
            else:
                changed_masks[v][:, : cfg.n_neurons // 2] = False
        obs = replace(
            obs,
            masks=changed_masks,
            metadata=obs.metadata
            | dict(
                identity_overlap_control="Disconnected early cell panels; no coobserved neural anchors"
            ),
        )
    data, heading, p = measured_design(obs, 1, "elapsed")
    data = ComparisonVisits(
        data.design, data.counts, data.masks, data.dt, data.clocks, dict(data.metadata)
    )
    data.metadata["expression_clocks"] = np.arange(len(data.design)).tolist()
    data.metadata["field_probability_algorithm"] = "sequential"
    if matching_threshold != 0.9:
        confidence = np.asarray(obs.metadata["matching_confidence"])
        data = ComparisonVisits(
            data.design,
            data.counts,
            tuple(
                m & (confidence[v] >= matching_threshold)[None]
                for v, m in enumerate(data.masks)
            ),
            data.dt,
            data.clocks,
            data.metadata,
        )
    data.metadata.setdefault(
        "visit_features",
        [
            [float(epoch), float(experience)]
            for epoch, experience in zip(
                obs.metadata.get("geometry_epochs", [0] * len(data.design)),
                obs.experience,
                strict=True,
            )
        ],
    )
    if block_seconds is not None:
        block_ids = []
        clocks = []
        offset = 0
        for z, day in zip(data.design, data.clocks, strict=True):
            local = np.arange(len(z)) // max(1, int(block_seconds / data.dt))
            block_ids.append(local + offset)
            clocks.extend(day + np.arange(int(local[-1]) + 1) * block_seconds / 86400)
            offset += int(local[-1]) + 1
        data.metadata["drift_blocks"] = block_ids
        data.metadata["drift_clocks"] = np.asarray(clocks)
    contexts = measured_contexts(obs)
    train = data.take_visits(split[0])
    val = data.take_visits(split[1])
    final = data.take_visits(split[2])
    trainctx = tuple(contexts[v] for v in split[0])
    valctx = tuple(contexts[v] for v in split[1])
    finalctx = tuple(contexts[v] for v in split[2])
    observed_train = np.concatenate(train.masks).astype(int)
    identity_components = int(
        connected_components(
            (observed_train.T @ observed_train) > 0, directed=False, return_labels=False
        )
    )
    previous = json.loads(out.read_text()) if resume and out.exists() else None
    attempts = [] if previous is None else previous["attempts"]
    result = dict(
        config=asdict(cfg),
        evaluation_role=role,
        case_name=case_name,
        matching_threshold=matching_threshold,
        training_identity_overlap_components=identity_components,
        protocol=PROTOCOL,
        split=split,
        input_sha256=measured_input_sha256(obs),
        metadata=obs.metadata,
        attempts=attempts,
        interpretation="pending",
        feature_sha256=hashlib.sha256(
            b"".join(z.tobytes() for z in data.design)
            + b"".join(m.tobytes() for m in data.masks)
            + p.tobytes()
            + data.clocks.tobytes()
            + json.dumps(
                {
                    k: data.metadata[k]
                    for k in (
                        "drift_blocks",
                        "drift_clocks",
                        "trial_blocks",
                        "expression_clocks",
                        "field_probability_algorithm",
                    )
                    if k in data.metadata
                },
                default=lambda x: np.asarray(x).tolist(),
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        jax_enable_x64=bool(jax.config.read("jax_enable_x64")),
        requested_arms=only_arms,
        runtime_config_sha256=runtime_config_sha256,
    )
    if previous is not None and (
        previous["input_sha256"] != result["input_sha256"]
        or previous["feature_sha256"] != result["feature_sha256"]
        or previous["protocol"] != result["protocol"]
        or previous.get("runtime_config_sha256") != runtime_config_sha256
    ):
        raise ValueError(
            "Resume requires identical measured input, features and frozen protocol"
        )
    save(out, result)
    x, y, m = train.dense_fit_inputs()
    statics = {}
    static_attempts = []
    for k in PROTOCOL["k"]:
        for penalty in PROTOCOL["penalties"]:
            for seed in PROTOCOL["starts"]:
                t = time.perf_counter()
                entry = dict(
                    name=f"static_k{k}_p{penalty}_start{seed}",
                    family=f"static_k{k}",
                    status="running",
                )
                terminal = next(
                    (
                        e
                        for e in reversed(attempts)
                        if e["name"] == entry["name"]
                        and e["status"] in ("failed", "per_fit_wall_limit_exceeded")
                    ),
                    None,
                )
                if terminal is not None:
                    continue
                cached = next(
                    (
                        e
                        for e in reversed(attempts)
                        if e["name"] == entry["name"] and "parameters" in e
                    ),
                    None,
                )
                if cached is not None:
                    par = cached["parameters"]
                    model = MultiMapPlaceFieldModel.from_parameters(
                        par["weights"], par["transition"], par["initial"], data.dt
                    )
                    model.converged_ = cached["converged"]
                    model.smoothed_map_prob_ = np.asarray(cached["training_smoothed"])
                    static_attempts.append((cached, model, penalty))
                    continue
                entry["started_elapsed_seconds"] = time.perf_counter() - started
                attempts.append(entry)
                save(out, result)
                try:
                    model = MultiMapPlaceFieldModel(
                        k,
                        data.dt,
                        penalty=penalty * p,
                        seed=seed,
                        init_window_bins=max(40, data.n_basis + 2),
                    ).fit(x, y, obs_mask=m, max_iter=PROTOCOL["hmm_max_iter"])
                    score = sum(
                        score_static_panels(model, val, a, b).log_likelihood
                        for a, b in panels(data.n_neurons)
                    )
                    entry.update(
                        status="fit",
                        converged=bool(model.converged_),
                        pooled_validation_nats=score,
                        fit_seconds=time.perf_counter() - t,
                        objectives=model.log_likelihood_history_,
                        parameters=dict(
                            weights=np.asarray(model.weights_),
                            transition=np.asarray(model.transition_matrix_),
                            initial=np.asarray(model.init_map_prob_),
                        ),
                        training_smoothed=np.asarray(model.smoothed_map_prob_),
                    )
                    static_attempts.append((entry, model, penalty))
                except Exception as error:
                    entry.update(
                        status="failed", error=f"{type(error).__name__}: {error}"
                    )
                save(out, result)
        candidates = [
            r for r in static_attempts if r[1].n_maps == k and r[0]["converged"]
        ]
        if not candidates:
            candidates = [r for r in static_attempts if r[1].n_maps == k]
        if candidates:
            statics[k] = max(candidates, key=lambda r: r[0]["pooled_validation_nats"])
    if 1 not in statics or 2 not in statics:
        result["interpretation"] = "unresolved_missing_core_fit"
        save(out, result)
        return
    reference = statics[2][1]
    train_g = tuple(
        np.asarray(reference.smoothed_map_prob_[v, : len(z)])
        for v, z in enumerate(train.design)
    )
    support = SharedMapSupport.fit(train, trainctx, train_g)
    vm = support.target_masks(val, valctx)
    fm = support.target_masks(final, finalctx)
    result["domain"] = dict(
        training_only=True,
        qualification_reference=statics[2][0]["name"],
        validation_entries=sum(int(z.sum()) for z in vm),
        final_entries=sum(int(z.sum()) for z in fm),
        pooled_final_entries=sum(int(z.sum()) for z in final.masks),
        separation_by_fold=[
            support.separation(np.asarray(reference.weights_), b)
            for a, b in panels(data.n_neurons)
        ],
    )
    if core_only:
        result.update(
            status="core_only_validation", total_seconds=time.perf_counter() - started
        )
        save(out, result)
        return
    final_models = {}
    val_models = {}

    def predict(model, query, masks, ctx, *, integrated=False, idx=None):
        predictions = []
        for fold, (a, b) in enumerate(panels(data.n_neurons)):
            kwargs = dict(target_masks=masks)
            if integrated:
                prediction = model.predict(
                    query,
                    a,
                    b,
                    draws=PROTOCOL["draws"],
                    seed=cfg.seed + 41 * fold,
                    min_ess=PROTOCOL["min_ess"],
                    **kwargs,
                )
            elif isinstance(model, GammaFieldReference):
                prediction = model.predict(query, a, b, contexts=ctx, **kwargs)
            elif isinstance(model, LocalFieldReference):
                prediction = model.predict(query, a, b, indices=idx, **kwargs)
            elif isinstance(model, VisitMapReference):
                prediction = model.predict(
                    query,
                    a,
                    b,
                    visit_features=np.asarray(query.metadata["visit_features"]),
                    **kwargs,
                )
            elif isinstance(model, (TrialPatternReference, GainGridReference)):
                prediction = model.predict(query, a, b, **kwargs)
            else:
                prediction = score_static_panels(model, query, a, b, **kwargs)
            predictions.append(
                dict(
                    nats=prediction.log_likelihood,
                    entries=prediction.observed_target_entries,
                    resolved=getattr(prediction, "resolved", True)
                    and prediction.observed_target_entries > 0
                    and (
                        getattr(prediction, "monte_carlo_se", 0.0)
                        / max(1, prediction.observed_target_entries)
                        <= PROTOCOL["score_margin"] / 2
                    ),
                    ess_a=getattr(prediction, "ess_conditioning", None),
                    ess_ab=getattr(prediction, "ess_joint", None),
                    mc_se=getattr(prediction, "monte_carlo_se", None),
                )
            )
        entries = sum(v["entries"] for v in predictions)
        return dict(
            folds=predictions,
            nats_per_entry=sum(v["nats"] for v in predictions) / entries
            if entries
            else None,
            resolved=all(v["resolved"] for v in predictions),
        )

    def attempt(name, factory, *, family=None, integrated=False, variant=None):
        if only_arms is not None and name not in only_arms:
            return
        cached = next(
            (
                e
                for e in reversed(attempts)
                if e["name"] == name
                and e["status"]
                in ("qualified", "unresolved", "failed", "per_fit_wall_limit_exceeded")
            ),
            None,
        )
        if cached is not None:
            return
        t = time.perf_counter()
        entry = dict(
            name=name,
            family=family or name,
            status="running",
            started_elapsed_seconds=t - started,
        )
        attempts.append(entry)
        save(out, result)
        try:
            model = factory()
            entry["fit_seconds"] = time.perf_counter() - t
            entry["converged"] = bool(
                getattr(model, "converged", getattr(model, "converged_", True))
            )
            vquery = val if variant is None else variant.take_visits(split[1])
            fquery = final if variant is None else variant.take_visits(split[2])
            entry["validation"] = predict(
                model,
                vquery,
                vm,
                valctx,
                integrated=integrated,
                idx=tuple(obs.location_bins[v] for v in split[1]),
            )
            entry["final"] = predict(
                model,
                fquery,
                fm,
                finalctx,
                integrated=integrated,
                idx=tuple(obs.location_bins[v] for v in split[2]),
            )
            if isinstance(model, GainGridReference):
                grid, gain_initial, gain_transition = ou_grid(
                    data.dt, model.tau, model.sigma, 128
                )
                fine = replace(
                    model,
                    grid=grid,
                    gain_initial=gain_initial,
                    gain_transition=gain_transition,
                )
                differences = {}
                for phase, query, masks, ctx, old in (
                    ("validation", vquery, vm, valctx, entry["validation"]),
                    ("final", fquery, fm, finalctx, entry["final"]),
                ):
                    checked = predict(fine, query, masks, ctx)
                    differences[phase] = max(
                        abs(a["nats"] - b["nats"]) / max(1, a["entries"])
                        for a, b in zip(checked["folds"], old["folds"], strict=True)
                    )
                    entry[phase]["resolved"] &= (
                        differences[phase] <= PROTOCOL["score_margin"] / 2
                    )
                entry["quadrature_error_per_entry_64_to128"] = differences
                entry["quadrature_scope"] = (
                    "Same fitted fields/native bins; each phase's grid convergence qualified independently; final outcomes do not alter validation selection."
                )
            entry["status"] = (
                "qualified"
                if entry["converged"]
                and entry["validation"]["resolved"]
                and entry["final"]["resolved"]
                else "unresolved"
            )
            val_models[name] = model
            final_models[name] = model
        except Exception as error:
            entry.update(status="failed", error=f"{type(error).__name__}: {error}")
        entry["total_seconds"] = time.perf_counter() - t
        save(out, result)

    for diagonal in (0.9, 0.999):
        attempt(
            f"persistence_initialization_{diagonal}",
            lambda diagonal=diagonal: MultiMapPlaceFieldModel(
                2,
                data.dt,
                penalty=statics[2][2] * p,
                seed=0,
                init_transition_diag=diagonal,
                init_window_bins=max(40, data.n_basis + 2),
            ).fit(x, y, obs_mask=m, max_iter=60),
            family="persistence_sensitivity",
        )
    result["training_seed_agreement"] = []
    for other, model, _ in static_attempts:
        if model.n_maps != 2:
            continue
        posterior = tuple(
            np.asarray(model.smoothed_map_prob_[v, : len(z)])
            for v, z in enumerate(train.design)
        )
        values = [
            sum(
                np.sum(np.asarray(order)[g.argmax(1)] == ref.argmax(1))
                for g, ref in zip(posterior, train_g, strict=True)
            )
            / sum(train.lengths)
            for order in permutations(range(2))
        ]
        result["training_seed_agreement"].append(
            dict(
                candidate=other["name"],
                aligned_training_assignment_agreement=max(values),
                final_targets_used=False,
            )
        )
    for k, (_entry, model, _penalty) in statics.items():
        attempt(
            f"selected_static_k{k}", lambda model=model: model, family=f"static_k{k}"
        )
    for k in PROTOCOL["k"]:
        attempt(
            f"visit_k{k}",
            lambda k=k: VisitMapReference.fit(train, k, penalty=p, max_iter=60),
            family="visit_maps",
        )
    base = statics[1][1]
    h2_data, _, h2_precision = measured_design(obs, 2, "elapsed")
    h2_data = ComparisonVisits(
        h2_data.design,
        h2_data.counts,
        data.masks,
        data.dt,
        data.clocks,
        dict(data.metadata),
    )
    h2x, h2y, h2m = h2_data.take_visits(split[0]).dense_fit_inputs()
    for penalty in PROTOCOL["penalties"]:
        for seed in PROTOCOL["starts"]:
            attempt(
                f"static_heading_h2_p{penalty}_start{seed}",
                lambda penalty=penalty, seed=seed: MultiMapPlaceFieldModel(
                    1,
                    data.dt,
                    penalty=penalty * h2_precision,
                    seed=seed,
                    init_window_bins=max(40, h2_data.n_basis + 2),
                ).fit(h2x, h2y, obs_mask=h2m, max_iter=60),
                family="static_heading_h2_k1",
                variant=h2_data,
            )
    spatial_columns = np.r_[
        np.arange(heading.n_spatial_basis),
        np.arange(3 * heading.n_spatial_basis, data.n_basis),
    ]
    spatial_data = ComparisonVisits(
        tuple(z[:, spatial_columns] for z in data.design),
        data.counts,
        data.masks,
        data.dt,
        data.clocks,
        data.metadata,
    )
    sx, sy, sm = spatial_data.take_visits(split[0]).dense_fit_inputs()
    attempt(
        "nondirectional_static_diagnostic",
        lambda: MultiMapPlaceFieldModel(
            1, data.dt, penalty=p[np.ix_(spatial_columns, spatial_columns)]
        ).fit(sx, sy, obs_mask=sm, max_iter=60),
        family="nondirectional_diagnostic",
        variant=spatial_data,
    )
    attempt(
        "visit_initial_covariates",
        lambda: VisitMapReference.fit(
            train,
            2,
            penalty=p,
            visit_features=np.asarray(train.metadata["visit_features"]),
            max_iter=60,
        ),
        family="visit_initial_covariates",
    )
    # Physical footprints are learned from training-only predictions and known geometry.
    if len(obs.grid_position) == 10:
        grid, adj = _graph()
    else:
        grid = obs.grid_position
        adj = np.zeros((len(grid), len(grid)))
        dist = np.linalg.norm(grid - np.roll(grid, 1, axis=0), axis=1)
        for i in range(len(grid)):
            adj[i, (i - 1) % len(grid)] = adj[(i - 1) % len(grid), i] = dist[i]
    gridrows, _ = heading.transform(
        obs.grid_design,
        np.zeros(len(grid)),
        np.zeros(len(grid), bool),
        np.full(len(grid), heading.speed_mean),
    )
    eta = gridrows @ np.asarray(base.weights_)[:, :, 0].T
    supports = LearnedFieldSupports.fit(grid, adj, eta, fields_per_neuron=2)
    residual = []
    residual_observed = []
    for z, y, m in zip(train.design, train.counts, train.masks, strict=True):
        expected = data.dt * np.exp(z @ np.asarray(base.weights_)[:, :, 0].T)
        for first in range(0, len(z), 50):
            mm = m[first : first + 50]
            residual_observed.append(mm.any(0))
            den = np.maximum(1, mm.sum(0))
            residual.append(
                np.where(
                    mm, y[first : first + 50] - expected[first : first + 50], 0
                ).sum(0)
                / np.sqrt(den)
            )
    groups = learned_local_groups(
        np.asarray(residual), max_group_size=2, observed=np.asarray(residual_observed)
    )
    result["learned_field_centers"] = supports.centers
    result["learned_groups"] = groups
    for name, partition, history in [
        ("local_independent", tuple((n,) for n in range(data.n_neurons)), 0.0),
        ("local_learned_group", groups, 0.0),
        ("local_history", groups, 0.8),
    ]:
        attempt(
            name,
            lambda partition=partition, history=history: LocalFieldReference.fit(
                train,
                base,
                supports,
                tuple(obs.location_bins[v] for v in split[0]),
                partition,
                history_strength=history,
            ),
            family="local_fields",
        )
    for trial_k in (1, 2):
        attempt(
            f"trial_patterns_count_adapter_k{trial_k}",
            lambda trial_k=trial_k: TrialPatternReference.fit(
                train, statics[trial_k][1], precision=statics[trial_k][2] * p
            ),
            family="trial_patterns_null"
            if trial_k == 1
            else "trial_patterns_augmentation",
        )
    for q in (0.0, 0.1):
        attempt(
            f"local_gamma_q{q}",
            lambda q=q: GammaFieldReference.fit(train, trainctx, discount_rate=q),
            family="gamma_local",
        )
    for k in PROTOCOL["k"]:
        if k not in statics:
            continue
        model = statics[k][1]
        prior = statics[k][2] * p
        attempt(
            f"uncertain_static_k{k}",
            lambda model=model, prior=prior: FieldDriftReference.fit(
                train, model, precision=prior, q=0, max_parameters=768
            ),
            family=f"integrated_static_k{k}",
            integrated=True,
        )
        for kind in ("spatial", "directional", "gain"):
            for q in PROTOCOL["q"]:
                modes = drift_modes(
                    np.asarray(model.weights_),
                    kind=kind,
                    spatial_rank=heading.n_spatial_basis,
                    map_specific=True,
                    constant_coefficients=np.linalg.lstsq(
                        obs.grid_design, np.ones(len(obs.grid_design)), rcond=None
                    )[0],
                    spatial_operator=obs.spatial_precision
                    - np.eye(heading.n_spatial_basis)
                    if len(obs.grid_position) == 10
                    else None,
                )
                for clock in PROTOCOL["clock"]:
                    variant = (
                        data
                        if clock == "elapsed"
                        else ComparisonVisits(
                            data.design,
                            data.counts,
                            data.masks,
                            data.dt,
                            obs.experience.copy(),
                            data.metadata,
                        )
                    )
                    if clock == "experience" and "drift_blocks" in variant.metadata:
                        meta = dict(variant.metadata)
                        within = []
                        for ids, day, z in zip(
                            meta["drift_blocks"],
                            obs.experience,
                            variant.design,
                            strict=True,
                        ):
                            local = np.unique(ids)
                            within.extend(
                                day
                                + np.arange(len(local))
                                * block_seconds
                                / (len(z) * variant.dt)
                            )
                        meta["drift_clocks"] = np.asarray(within)
                        variant = ComparisonVisits(
                            variant.design,
                            variant.counts,
                            variant.masks,
                            variant.dt,
                            variant.clocks,
                            meta,
                        )
                    attempt(
                        f"joint_k{k}_{kind}_q{q}_{clock}",
                        lambda model=model, prior=prior, modes=modes, q=q, variant=variant: (
                            FieldDriftReference.fit(
                                variant.take_visits(split[0]),
                                model,
                                precision=prior,
                                modes=modes,
                                q=q,
                                max_parameters=768,
                            )
                        ),
                        family=f"joint_k{k}_{kind}",
                        integrated=True,
                        variant=variant,
                    )
    # Native-bin quadrature is independently checked against continuous OU gain.
    for gain_k in (1, 2):
        for tau, sigma in ((3.0, 0.3), (3.0, 0.6), (10.0, 0.3), (10.0, 0.6)):
            attempt(
                f"native_ou_gain_k{gain_k}_tau{tau}_sigma{sigma}",
                lambda gain_k=gain_k, tau=tau, sigma=sigma: GainGridReference.fit(
                    train,
                    statics[gain_k][1],
                    precision=statics[gain_k][2] * p,
                    tau=tau,
                    sigma=sigma,
                    size=64,
                ),
                family=f"native_ou_gain_k{gain_k}",
            )
    # Matched residual shared gain evolves in seconds, not tiny day-clock increments.
    for gain_k in (1, 2):
        if gain_k not in statics:
            continue
        for seconds in (2.0, 8.0):
            blocks = []
            clock = []
            offset = 0
            for z, day in zip(data.design, data.clocks, strict=True):
                local = np.arange(len(z)) // max(1, int(seconds / data.dt))
                blocks.append(local + offset)
                clock.extend(day * 86400 + np.arange(int(local[-1]) + 1) * seconds)
                offset += int(local[-1]) + 1
            gain_data = ComparisonVisits(
                data.design,
                data.counts,
                data.masks,
                data.dt,
                data.clocks,
                data.metadata
                | dict(drift_blocks=blocks, drift_clocks=np.asarray(clock)),
            )
            model = statics[gain_k][1]
            prior = statics[gain_k][2] * p
            modes = drift_modes(
                np.asarray(model.weights_),
                kind="gain",
                spatial_rank=heading.n_spatial_basis,
                shared=True,
                constant_coefficients=np.linalg.lstsq(
                    obs.grid_design, np.ones(len(obs.grid_design)), rcond=None
                )[0],
            )
            for tau, sigma in ((3.0, 0.3), (3.0, 0.6), (10.0, 0.3), (10.0, 0.6)):
                attempt(
                    f"ou_shared_gain_k{gain_k}_block{seconds}_tau{tau}_sigma{sigma}",
                    lambda model=model, prior=prior, modes=modes, tau=tau, sigma=sigma, gain_data=gain_data: (
                        FieldDriftReference.fit(
                            gain_data.take_visits(split[0]),
                            model,
                            precision=prior,
                            modes=modes,
                            q=2 * sigma**2 / tau,
                            mean_reversion=1 / tau,
                            max_parameters=768,
                        )
                    ),
                    family=f"ou_shared_gain_k{gain_k}",
                    integrated=True,
                    variant=gain_data,
                )
    if barrier:
        # Learning is estimated from completed behavior history only; innovation Q stays constant.
        dummy = tuple(np.full((len(z), 2), 0.5) for z in data.design)
        bx, _, by, bv = behavioral_features(obs, dummy)
        flexible_bx = flexible_behavior_features(obs, bx)
        behavior_model = logistic_fit(flexible_bx[bv < 6], by[bv < 6])
        learning = logistic_predict(behavior_model, flexible_bx)
        traces = [np.zeros(len(z)) for z in data.design]
        for estimate, event in zip(learning, obs.metadata["choices"], strict=True):
            traces[event["visit"]][event["bin"] : event["reward_available_bin"] + 1] = (
                estimate
            )
        columns = heading.directional_indices
        mean_design = tuple(
            np.c_[z, z[:, columns] * trace[:, None]]
            for z, trace in zip(data.design, traces, strict=True)
        )
        mp = np.zeros((mean_design[0].shape[1],) * 2)
        mp[: len(p), : len(p)] = p
        mp[len(p) :, len(p) :] = p[np.ix_(columns, columns)]
        mean_data = ComparisonVisits(
            mean_design, data.counts, data.masks, data.dt, data.clocks, data.metadata
        )
        mt = mean_data.take_visits(split[0])
        mx, my, mm = mt.dense_fit_inputs()

        def gradual():
            warm = MultiMapPlaceFieldModel(1, data.dt, penalty=mp).fit(
                mx, my, obs_mask=mm, max_iter=60
            )
            modes = drift_modes(
                np.asarray(warm.weights_),
                kind="directional",
                spatial_rank=heading.n_spatial_basis,
            )
            return FieldDriftReference.fit(
                mt, warm, precision=mp, modes=modes, q=0.02, max_parameters=768
            )

        attempt(
            "behavior_estimated_gradual_mean_constant_q",
            gradual,
            family="behavior_gradual_mean",
            integrated=True,
            variant=mean_data,
        )
    if barrier:
        available = (adj > 0).astype(float)
        changed = available.copy()
        changed[1, 2] = changed[2, 1] = 0
        sp = epoch_field_precision((available, changed))
        rows = tuple(
            epoch_node_design(nodes, int(epoch), n_nodes=10, n_epochs=2)
            for nodes, epoch in zip(
                obs.location_bins, obs.metadata["geometry_epochs"], strict=True
            )
        )
        geometry_heading = type(heading).fit(
            tuple(rows[v] for v in split[0]),
            tuple(obs.speed[v] for v in split[0]),
            tuple(obs.valid_behavior[v] for v in split[0]),
            n_harmonics=1,
        )
        transformed = tuple(
            geometry_heading.transform(z, h, speed_stationary, speed, valid=valid)[0]
            for z, h, speed_stationary, speed, valid in zip(
                rows,
                obs.heading,
                obs.stationary,
                obs.speed,
                obs.valid_behavior,
                strict=True,
            )
        )
        sp = geometry_heading.precision(sp)
        variant = ComparisonVisits(
            transformed, data.counts, data.masks, data.dt, data.clocks, data.metadata
        )
        gt = variant.take_visits(split[0])
        gx, gy, gm = gt.dense_fit_inputs()
        attempt(
            "proper_geometry_epoch_fields",
            lambda: MultiMapPlaceFieldModel(1, data.dt, penalty=sp).fit(
                gx, gy, obs_mask=gm, max_iter=60
            ),
            family="geometry_epoch",
            variant=variant,
        )
    decomposed, smoothed, filtered = daily_decomposition(
        reference,
        data,
        contexts,
        support.target_masks(data, contexts),
        panels(data.n_neurons)[0][0],
        panels(data.n_neurons)[0][1],
        training_visits=split[0],
    )
    result["daily_decomposition"] = decomposed
    conditioning_visibility = tuple(
        np.asarray(m[:, panels(data.n_neurons)[0][0]].any(1), bool) for m in data.masks
    )
    result["retrospective_chronology"] = chronological_state_summary(
        data, smoothed, observed=conditioning_visibility
    )
    result["filtered_chronology"] = chronological_state_summary(
        data, filtered, observed=conditioning_visibility
    )
    mutation = []
    for a, b in panels(data.n_neurons):
        original = score_static_panels(reference, final, a, b, target_masks=fm)
        changed_counts = tuple(
            y + np.isin(np.arange(data.n_neurons), b)[None] * 100 for y in final.counts
        )
        changed = ComparisonVisits(
            final.design,
            changed_counts,
            final.masks,
            final.dt,
            final.clocks,
            final.metadata,
        )
        counterfactual = score_static_panels(reference, changed, a, b, target_masks=fm)
        mutation.append(
            dict(
                conditioning_cells=a,
                target_cells=b,
                max_probability_change=max(
                    float(np.max(np.abs(x - y)))
                    for x, y in zip(
                        original.conditioning_probabilities,
                        counterfactual.conditioning_probabilities,
                        strict=True,
                    )
                ),
                training_feature_sha256=result["feature_sha256"],
                target_counts_changed=True,
            )
        )
    result["target_mutation_control"] = mutation
    result["future_learning"] = future_learning(obs, filtered, truth)
    # Single training-derived label map, no per-query relabeling.
    has_shared_truth = (
        (
            (cfg.mechanism in ("return", "map_specific_drift"))
            if barrier
            else cfg.scenario
            in (
                "return",
                "mixed",
                "registration_error",
                "markov_oracle",
                "markov_shared_noise",
                "balanced_return",
                "later_distinct_map",
            )
        )
        and not registration_null
        and getattr(cfg, "map_separation_scale", 1) > 0
        and getattr(cfg, "remap_fraction", 1) > 0
    )
    result["planted_taxonomy"] = (
        "registration_only_null"
        if registration_null
        else "shared_recurrence_alternative"
        if has_shared_truth
        else "no_shared_recurrence_null"
    )
    if has_shared_truth:
        candidates = list(permutations(range(reference.n_maps)))
        alignment = min(
            candidates,
            key=lambda order: sum(
                np.sum(np.asarray(order)[g.argmax(1)] != truth.states[v])
                for v, g in zip(split[0], train_g, strict=True)
            ),
        )
        state_errors = []
        for visit in split[2]:
            g = smoothed[visit]
            path = np.asarray(alignment)[g.argmax(1)]
            true = truth.states[visit]
            visible = conditioning_visibility[visit]
            edge_visible = (
                visible[:-1]
                & visible[1:]
                & (g[:-1].max(1) >= 0.8)
                & (g[1:].max(1) >= 0.8)
            )
            switch = np.flatnonzero((path[1:] != path[:-1]) & edge_visible)
            actual = np.flatnonzero(
                (true[1:] != true[:-1]) & visible[:-1] & visible[1:]
            )
            tolerance = max(1, int(1 / data.dt))
            distance_matrix = np.abs(switch[:, None] - actual[None, :])
            priority = (min(len(switch), len(actual)) + 1) * (tolerance + 1)
            ii, jj = linear_sum_assignment(
                np.where(distance_matrix <= tolerance, distance_matrix, priority)
            )
            accepted = distance_matrix[ii, jj] <= tolerance
            inferred_used = set(ii[accepted])
            true_used = set(jj[accepted])
            timings = ((switch[ii[accepted]] - actual[jj[accepted]]) * data.dt).tolist()
            matched = len(inferred_used)
            recall = len(true_used)
            pair_visible = (
                np.convolve(visible.astype(int), np.ones(11, int), mode="valid") == 11
            )
            coassigned = (path[:-10] == path[10:]) == (true[:-10] == true[10:])
            state_errors.append(
                dict(
                    visit=visit,
                    accuracy=float(np.mean(path[visible] == true[visible])),
                    novel_untrained_map_visit=bool(np.any(true >= reference.n_maps)),
                    confident_assignment_to_training_map_fraction=float(
                        np.mean(g[visible].max(1) >= 0.8)
                    )
                    if visible.any()
                    else None,
                    switch_precision=matched / len(switch) if len(switch) else None,
                    switch_recall=recall / len(actual) if len(actual) else None,
                    tolerance_seconds=1.0,
                    matched_switch_timing_errors_seconds=timings,
                    unobserved_or_unconfident_edges_excluded=True,
                    sampled_pair_coassignment=float(np.mean(coassigned[pair_visible]))
                    if pair_visible.any()
                    else None,
                )
            )
        result["training_only_label_alignment"] = alignment
        result["state_event_evaluation"] = state_errors
    qualified = [
        e
        for e in attempts
        if e.get("converged", False) and e.get("validation", {}).get("resolved", False)
    ]
    selected = []
    for family in sorted(set(e["family"] for e in qualified)):
        group = [e for e in qualified if e["family"] == family]
        selected.append(max(group, key=lambda e: e["validation"]["nats_per_entry"]))
    result["selected_arms"] = [
        dict(
            name=e["name"],
            family=e["family"],
            final=e.get("final", dict(status="failed", error=e.get("error"))),
        )
        for e in selected
    ]
    null_families = {
        "static_k1",
        "static_heading_h2_k1",
        "local_fields",
        "trial_patterns_null",
        "gamma_local",
        "native_ou_gain_k1",
        "ou_shared_gain_k1",
        "integrated_static_k1",
        "joint_k1_spatial",
        "joint_k1_directional",
        "joint_k1_gain",
    }
    if barrier:
        null_families |= {"behavior_gradual_mean", "geometry_epoch"}
    by_family = {e["family"]: e for e in selected}
    shared = [
        e
        for e in selected
        if e["family"]
        in {"static_k2", "static_k3", "integrated_static_k2", "integrated_static_k3"}
    ]
    candidate = (
        max(shared, key=lambda e: e["validation"]["nats_per_entry"]) if shared else None
    )
    gates = dict(
        required_competitors=sorted(null_families),
        missing_competitors=sorted(null_families - set(by_family)),
        domain_fraction=result["domain"]["final_entries"]
        / max(1, result["domain"]["pooled_final_entries"]),
        minimum_domain_fraction=0.8,
        identity_overlap_connected=identity_components == 1,
        margin=PROTOCOL["score_margin"],
    )
    effects = []
    if candidate is not None:
        for family in sorted(null_families & set(by_family)):
            competitor = by_family[family]
            cf, nf = candidate["final"], competitor["final"]
            effects.append(
                dict(
                    competitor=family,
                    candidate=candidate["name"],
                    resolved=cf["resolved"] and nf["resolved"],
                    nats_per_entry=cf["nats_per_entry"] - nf["nats_per_entry"]
                    if cf["nats_per_entry"] is not None
                    and nf["nats_per_entry"] is not None
                    else None,
                    folds=[
                        (c["nats"] - n["nats"]) / max(1, c["entries"])
                        for c, n in zip(cf["folds"], nf["folds"], strict=True)
                    ],
                    numerical_lower_folds=[
                        (
                            c["nats"]
                            - n["nats"]
                            - 2 * ((c.get("mc_se") or 0) + (n.get("mc_se") or 0))
                        )
                        / max(1, c["entries"])
                        for c, n in zip(cf["folds"], nf["folds"], strict=True)
                    ],
                )
            )
        scientific_k = int(candidate["family"].split("k")[-1])
        scientific_model = statics[scientific_k][1]
        scientific_g = tuple(
            np.asarray(scientific_model.smoothed_map_prob_[v, : len(z)])
            for v, z in enumerate(train.design)
        )
        scientific_support = SharedMapSupport.fit(train, trainctx, scientific_g)
        scientific_masks = scientific_support.target_masks(final, finalctx)
        gates["selected_k"] = scientific_k
        gates["selected_model_supported_fraction"] = sum(
            m.sum() for m in scientific_masks
        ) / max(1, sum(m.sum() for m in final.masks))
        gates["selected_model_separation_by_fold"] = [
            scientific_support.separation(np.asarray(scientific_model.weights_), b)
            for a, b in panels(data.n_neurons)
        ]
        final_return_counts = []
        selected_all_masks = scientific_support.target_masks(data, contexts)
        for a, b in panels(data.n_neurons):
            probabilities = []
            visibility = []
            for z, y, m, tm in zip(
                data.design, data.counts, data.masks, selected_all_masks, strict=True
            ):
                ma = m.copy()
                ma[:, b] = False
                probability = np.asarray(
                    scientific_model.predict_map_posterior(
                        z, y, obs_mask=ma
                    ).smoothed_prob
                )
                probabilities.append(probability)
                visibility.append(m[:, a].any(1) & tm[:, b].any(1))
            chronology = chronological_state_summary(
                data, tuple(probabilities), observed=tuple(visibility)
            )
            final_intervals = []
            for event in chronology["returns"]:
                expressions = [
                    row
                    for row in chronology["expressions"]
                    if row["map"] == event["map"]
                    and row["first_observed_seconds"]
                    == event["return_expression_start_seconds"]
                ]
                if (
                    expressions
                    and expressions[0]["visit"] in split[2]
                    and expressions[0]["last_observed_seconds"]
                    - expressions[0]["first_observed_seconds"]
                    >= 1
                ):
                    final_intervals.append(event | dict(visit=expressions[0]["visit"]))
            final_return_counts.append(
                dict(
                    conditioning_cells=a,
                    target_cells=b,
                    confidence_qualified_final_returns=final_intervals,
                    returned_training_maps=len(
                        {event["map"] for event in final_intervals}
                    ),
                    scope="A previously trained, commonly supported map follows an observed intervening different state; persistent presence is not a return. No transition is timestamped in an overnight gap.",
                )
            )
        gates["final_return_diagnostics"] = final_return_counts
    selected_starts = []
    if candidate is not None:
        for other, model, penalty in static_attempts:
            if model.n_maps != scientific_k or penalty != statics[scientific_k][2]:
                continue
            posterior = tuple(
                np.asarray(model.smoothed_map_prob_[v, : len(z)])
                for v, z in enumerate(train.design)
            )
            agreement = max(
                sum(
                    np.sum(np.asarray(order)[g.argmax(1)] == ref.argmax(1))
                    for g, ref in zip(posterior, scientific_g, strict=True)
                )
                / sum(train.lengths)
                for order in permutations(range(scientific_k))
            )
            selected_starts.append(
                dict(
                    name=other["name"],
                    converged=other["converged"],
                    agreement=agreement,
                    k=scientific_k,
                    penalty=penalty,
                )
            )
    result["selected_repertoire_seed_agreement"] = selected_starts
    stable = [row["agreement"] for row in selected_starts if row["converged"]]
    gates["minimum_training_seed_agreement"] = min(stable) if stable else None
    separated = all(
        x is not None and x >= 0.25
        for row in gates.get("selected_model_separation_by_fold", [])
        for x in row
    )
    supported = (
        gates["domain_fraction"] >= 0.8
        and gates.get("selected_model_supported_fraction", 0) >= 0.8
    )
    qualified_call = (
        candidate is not None
        and not gates["missing_competitors"]
        and supported
        and gates["identity_overlap_connected"]
        and all(
            row["returned_training_maps"] >= 1
            for row in gates.get("final_return_diagnostics", [])
        )
        and separated
        and len(stable) == len(PROTOCOL["starts"])
        and min(stable) >= 0.9
        and all(e["resolved"] for e in effects)
    )
    flag = qualified_call and all(
        min(e["numerical_lower_folds"]) > PROTOCOL["score_margin"] for e in effects
    )
    result["recording_decision"] = dict(
        gates=gates,
        effects=effects,
        procedure_flag=bool(flag),
        scope="Per-recording procedure flag; scientific recurrence additionally requires recording-level paired intervals and qualified returns. Missing/numerically unresolved necessary competitors force abstention.",
    )
    result["interpretation"] = (
        "candidate_recurrence"
        if flag
        else "unresolved"
        if not qualified_call
        else "no_incremental_recurrence_at_declared_margin"
    )
    event_summaries = []
    for event in obs.metadata.get("events", []):
        v, t = event["visit"], event["bin"]
        before = filtered[v][max(0, t - int(5 / data.dt)) : t]
        after = filtered[v][t : min(len(filtered[v]), t + int(5 / data.dt))]
        event_summaries.append(
            dict(
                event=event,
                filtered_occupancy_before=before.mean(0) if len(before) else None,
                filtered_occupancy_after=after.mean(0) if len(after) else None,
                within_visit_window_seconds=5.0,
                boundary_censored=not bool(len(before)),
                scope="Descriptive A-only filtered response; no switch assigned during calendar gaps",
            )
        )
    result["event_aligned_response"] = event_summaries
    intervention_effects = []
    for event in obs.metadata.get("events", []):
        if event["type"] not in ("insertion", "removal", "delayed_reintroduction"):
            continue
        v = event["visit"]
        before = decomposed[v - 1] if v else None
        after = decomposed[v]
        keys = (
            "frozen_training_reference_mixture",
            "query_sampling_effect",
            "position_occupancy_interaction",
            "supported_within_map_residual",
        )
        differences = {
            key: after[key] - before[key]
            if before is not None
            and after.get(key) is not None
            and before.get(key) is not None
            else None
            for key in keys
        }
        intervention_effects.append(
            dict(
                event=event,
                previous_visit=v - 1 if v else None,
                matched_reference_changes=differences,
                scope="Within-recording adjacent-visit contrasts; sampling and occupancy separated on the frozen training reference. Calendar gap has no neural switch timestamp.",
            )
        )
    result["intervention_effects"] = intervention_effects
    if has_shared_truth:
        field_metrics = []
        for v in split[2]:
            predicted = np.exp(
                np.einsum(
                    "tb,nbk->tnk",
                    np.where(data.masks[v].any(1)[:, None], data.design[v], 0),
                    np.asarray(reference.weights_),
                )
            )[:, :, np.argsort(alignment)]
            good = fm[split[2].index(v)]
            planted = truth.map_rates[v]
            for k in range(2):
                error = np.log(predicted[:, :, k]) - np.log(planted[:, :, k])
                field_metrics.append(
                    dict(
                        visit=v,
                        map=k,
                        qualified_entries=int(good.sum()),
                        log_rate_rmse=float(np.sqrt(np.mean(error[good] ** 2)))
                        if good.any()
                        else None,
                        log_amplitude_bias=float(np.mean(error[good]))
                        if good.any()
                        else None,
                        physical_rate_correlation=float(
                            np.corrcoef(
                                predicted[:, :, k][good], planted[:, :, k][good]
                            )[0, 1]
                        )
                        if good.sum() > 2
                        else None,
                    )
                )
        result["supported_field_evaluation"] = field_metrics
    result["total_seconds"] = time.perf_counter() - started
    result["status"] = "executed" if only_arms is None else "validation_subset"
    save(out, result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--development-fast", action="store_true")
    p.add_argument("--core-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--arm", action="append")
    args = p.parse_args()
    if args.development_fast:
        PROTOCOL.update(
            k=[1, 2],
            penalties=[0.5],
            starts=[0],
            q=[0.02],
            clock=["elapsed"],
            draws=64,
            hmm_max_iter=5,
        )
    run(
        json.loads(args.config.read_text()),
        args.out,
        core_only=args.core_only,
        resume=args.resume,
        only_arms=args.arm,
    )


if __name__ == "__main__":
    main()
