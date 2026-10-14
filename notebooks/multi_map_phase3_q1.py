"""One bounded learned-template return experiment, conditional on fitted fields.

This answers an operational question about reuse of early templates. It does not
integrate field uncertainty or discriminate recurrence from drift/local changes.
Each invocation requires an explicit config and runs one recording, not a grid.
Truth is confined to the generator/evaluator; fit and decision functions accept
only measured visits, geometry precision and frozen, training-derived support.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from multi_map_mechanism_validation import measured_design, panels

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    score_static_panels,
)
from state_space_practice.multi_map_diagnostics import (
    SharedMapSupport,
    chronological_state_summary,
    measured_contexts,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MeasuredVisits,
    MechanismConfig,
    coordinate_poisson,
    simulate_mechanism,
)

SCHEMA = "phase3-question1-template-return-v1"
DEFAULTS = dict(
    schema=SCHEMA,
    role="development",
    n_neurons=16,
    bins_per_visit=2400,
    dt=0.2,
    spatial_rank=8,
    field_width_cm=14.0,
    peak_rate_hz=18.0,
    remap_fraction=0.75,
    max_iter=60,
    max_newton_iter=40,
)
PROTOCOL = dict(
    seed_roles=dict(
        development=[3100, 3101],
        validation=[3200, 3201],
        confirmation=[3300, 3301, 3302, 3303],
    ),
    train_visits=[0, 1, 2, 3],
    validation_visits=[4, 5],
    query_visits=[6, 7],
    endpoint_visit=7,
    k=[1, 2],
    penalties=[0.5, 2.0],
    starts=[0, 1],
    confidence=0.8,
    support_seconds=1.0,
    support_visits=2,
    minimum_target_coverage=0.8,
    minimum_expression_fraction=0.8,
    minimum_expression_seconds=3.0,
    minimum_separation=0.25,
    minimum_start_agreement=0.9,
    minimum_start_compared_fraction=0.8,
    minimum_predictive_advantage=0.002,
    position_bin_width=4,
    heading_harmonics=1,
    prediction="exact conditional on fitted fields; A-only smoothed states",
    uncertainty_scope="No integration of field-parameter uncertainty",
    query_adaptation=False,
    overnight_transition_times_imputed=False,
)
ARMS = (
    "return",
    "persistence",
    "cell_template_shuffle",
    "unsupported_domain",
    "stable_sampling",
)
FAMILIES = {arm: "early_abab" for arm in ARMS} | {"stable_sampling": "early_stable"}


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(
            clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def save(path: Path, value) -> None:
    if isinstance(value, dict) and value.get("execution_sessions"):
        session = value["execution_sessions"][-1]
        session["wall_seconds"] = time.time() - session["started_unix"]
        value["cumulative_session_seconds"] = sum(
            item.get("wall_seconds", 0.0) for item in value["execution_sessions"]
        )
        value["session_wall_scope"] = (
            "Observed through checkpoints; interrupted sessions retain a lower bound"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def config(raw: dict[str, Any]) -> dict[str, Any]:
    unknown = set(raw) - set(DEFAULTS) - {"seed"}
    if unknown or "seed" not in raw:
        raise ValueError(
            f"Explicit seed and known config keys required: {sorted(unknown)}"
        )
    result = DEFAULTS | raw
    if result["schema"] != SCHEMA or result["role"] not in (
        "development",
        "validation",
        "confirmation",
    ):
        raise ValueError("Known schema and explicit seed role required")
    for key in (
        "seed",
        "n_neurons",
        "bins_per_visit",
        "spatial_rank",
        "max_iter",
        "max_newton_iter",
    ):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Positive integer {key} required")
    if result["seed"] < 3000:
        raise ValueError(
            "Fresh Q1 seeds >=3000 required; earlier Phase3 seeds are reserved"
        )
    if result["seed"] not in PROTOCOL["seed_roles"][result["role"]]:
        raise ValueError(
            "Seed must belong to the declared frozen development/validation/confirmation role"
        )
    if result["n_neurons"] < 4 or result["n_neurons"] % 2:
        raise ValueError(
            "Even neuron count >=4 required for two nonempty matched panels"
        )
    if result["bins_per_visit"] < 32:
        raise ValueError("At least 32 bins per visit required")
    for key in ("dt", "field_width_cm", "peak_rate_hz"):
        if not np.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"Positive finite {key} required")
    if not 0 <= result["remap_fraction"] <= 1:
        raise ValueError("Remap fraction must lie in [0,1]")
    return result


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "src/state_space_practice").rglob("*.py"))
    paths += [Path(__file__), root / "notebooks/multi_map_mechanism_validation.py"]
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
        if "/tests/" not in str(path)
    }


def measured_hash(data: ComparisonVisits) -> str:
    return digest(
        dict(
            design=data.design,
            counts=data.counts,
            masks=data.masks,
            dt=data.dt,
            clocks=data.clocks,
            metadata=data.metadata,
        )
    )


def generate(cfg: dict[str, Any]) -> tuple[dict[str, MeasuredVisits], dict[str, Any]]:
    """Matched physical visits and coordinate-keyed spikes; all early data identical.

    Training has two real visits per map, independent of trajectory. Validation
    has one pure visit per template. Query visit6 is B; visit7 is A, B, or an incoherent
    cellwise template mixture. Unsupported query7 has a declared unseen geometry
    label. That arm checks abstention and is not a physical barrier experiment.
    """
    base = simulate_mechanism(
        MechanismConfig(
            scenario="balanced_return",
            seed=cfg["seed"],
            n_neurons=cfg["n_neurons"],
            n_visits=8,
            bins_per_visit=cfg["bins_per_visit"],
            dt=cfg["dt"],
            spatial_rank=cfg["spatial_rank"],
            field_width_cm=cfg["field_width_cm"],
            peak_rate_hz=cfg["peak_rate_hz"],
            remap_fraction=cfg["remap_fraction"],
            observation_corruption=False,
        )
    )
    nt, nn = cfg["bins_per_visit"], cfg["n_neurons"]
    early_states = [np.full((nt, nn), v % 2, int) for v in range(4)]
    early_states.extend([np.zeros((nt, nn), int), np.ones((nt, nn), int)])
    observations, truth = {}, {}
    for arm in ARMS:
        states = early_states + [np.ones((nt, nn), int), np.zeros((nt, nn), int)]
        if arm == "persistence":
            states[-1] = np.ones((nt, nn), int)
        elif arm == "cell_template_shuffle":
            # Exactly half of *each* held-out panel expresses each template.
            cell_labels = (np.arange(nn) // 2) % 2
            states[-1] = np.broadcast_to(cell_labels, (nt, nn)).copy()
        elif arm == "stable_sampling":
            states = [np.zeros((nt, nn), int) for _ in range(8)]
        counts, rates = [], []
        for visit, state in enumerate(states):
            rate = np.take_along_axis(
                base.truth.map_rates[visit], state[..., None], axis=2
            )[..., 0]
            rates.append(rate)
            counts.append(
                coordinate_poisson(cfg["dt"] * rate, cfg["seed"], visit).astype(float)
            )
        metadata = dict(base.observations.metadata)
        metadata.update(
            generator_version=SCHEMA,
            position_bin_width=PROTOCOL["position_bin_width"],
            # All arm names/truth are omitted from the measured interface.
            geometry_epochs=[0] * 7 + [int(arm == "unsupported_domain")],
        )
        observations[arm] = replace(
            base.observations, counts=tuple(counts), metadata=metadata
        )
        truth[arm] = dict(
            cell_states=states,
            realized_rates=rates,
            endpoint_truth="return"
            if arm in ("return", "unsupported_domain")
            else "persistence"
            if arm == "persistence"
            else "stable_single_template"
            if arm == "stable_sampling"
            else "no_coherent_population_template",
            observation_model="independent conditional Poisson; no shared noise",
        )
    return observations, truth


def fit_candidate(
    train: ComparisonVisits,
    precision: np.ndarray,
    *,
    k: int,
    penalty: float,
    start: int,
    cfg: dict[str, Any],
) -> MultiMapPlaceFieldModel:
    """Measured-only fitting boundary: neither observations' truth nor query enters."""
    x, y, mask = train.dense_fit_inputs()
    return MultiMapPlaceFieldModel(
        k,
        train.dt,
        penalty=penalty * precision,
        seed=start,
        init_window_bins=max(40, train.n_basis + 2),
    ).fit(
        x,
        y,
        obs_mask=mask,
        max_iter=cfg["max_iter"],
        max_newton_iter=cfg["max_newton_iter"],
    )


def training_probabilities(model, train: ComparisonVisits) -> tuple[np.ndarray, ...]:
    return tuple(
        np.asarray(model.predict_map_posterior(z, y, obs_mask=m).smoothed_prob)
        for z, y, m in zip(train.design, train.counts, train.masks, strict=True)
    )


def parameters(model) -> dict[str, Any]:
    return dict(
        weights=np.asarray(model.weights_),
        transition=np.asarray(model.transition_matrix_),
        initial=np.asarray(model.init_map_prob_),
    )


def restore(row, dt):
    par = row["parameters"]
    return MultiMapPlaceFieldModel.from_parameters(
        par["weights"], par["transition"], par["initial"], dt
    )


def alignment_agreement(
    first: tuple[np.ndarray, ...], second: tuple[np.ndarray, ...]
) -> dict[str, Any]:
    a, b = np.concatenate(first), np.concatenate(second)
    visible = (a.max(1) >= PROTOCOL["confidence"]) & (
        b.max(1) >= PROTOCOL["confidence"]
    )
    if not visible.any():
        return dict(
            agreement=0.0, compared_bins=0, compared_fraction=0.0, permutation=[0, 1]
        )
    direct = np.mean(a[visible].argmax(1) == b[visible].argmax(1))
    reverse = np.mean(a[visible].argmax(1) == 1 - b[visible].argmax(1))
    return dict(
        agreement=float(max(direct, reverse)),
        compared_bins=int(visible.sum()),
        compared_fraction=float(visible.mean()),
        permutation=[0, 1] if direct >= reverse else [1, 0],
    )


def score(model, data, target_masks):
    return [
        score_static_panels(model, data, a, b, target_masks=target_masks)
        for a, b in panels(data.n_neurons)
    ]


def expression(probabilities, visible, state):
    if not np.any(visible):
        return 0.0
    g = probabilities[np.asarray(visible, bool)]
    return float(np.mean((g.argmax(1) == state) & (g.max(1) >= PROTOCOL["confidence"])))


def longest_expression_seconds(probabilities, visible, state, dt):
    """A gap, uncertain bin or other state breaks a sustained observed segment."""
    qualifies = (
        np.asarray(visible, bool)
        & (probabilities.argmax(1) == state)
        & (probabilities.max(1) >= PROTOCOL["confidence"])
    )
    boundaries = np.flatnonzero(np.diff(np.r_[False, qualifies, False]))
    lengths = boundaries[1::2] - boundaries[::2]
    return float(lengths.max() * dt) if len(lengths) else 0.0


def endpoint_return(
    anchor_state: int,
    probabilities: tuple[np.ndarray, ...],
    visible: tuple[np.ndarray, ...],
    dt: float = 1.0,
) -> dict[str, Any]:
    """Only query visit7 can satisfy the endpoint event; visit6 must observe B."""
    if len(probabilities) != 2 or len(visible) != 2 or anchor_state not in (0, 1):
        raise ValueError(
            "Two chronological query visits and a learned binary anchor required"
        )
    other = 1 - anchor_state
    intervening = expression(probabilities[0], visible[0], other)
    returned = expression(probabilities[1], visible[1], anchor_state)
    persisted = expression(probabilities[1], visible[1], other)
    sustained_intervening = longest_expression_seconds(
        probabilities[0], visible[0], other, dt
    )
    sustained_returned = longest_expression_seconds(
        probabilities[1], visible[1], anchor_state, dt
    )
    sustained_persisted = longest_expression_seconds(
        probabilities[1], visible[1], other, dt
    )
    threshold = PROTOCOL["minimum_expression_fraction"]
    duration = PROTOCOL["minimum_expression_seconds"]
    if intervening < threshold or sustained_intervening < duration:
        status = "unresolved_no_observed_intervening_template"
    elif returned >= threshold and sustained_returned >= duration:
        status = "observed_return"
    elif persisted >= threshold and sustained_persisted >= duration:
        status = "no_observed_return_persistence"
    else:
        status = "unresolved_endpoint_expression"
    return dict(
        status=status,
        anchor_state=anchor_state,
        intervening_state=other,
        intervening_expression_fraction=intervening,
        endpoint_anchor_expression_fraction=returned,
        endpoint_other_expression_fraction=persisted,
        longest_intervening_expression_seconds=sustained_intervening,
        longest_endpoint_anchor_expression_seconds=sustained_returned,
        longest_endpoint_other_expression_seconds=sustained_persisted,
        event_window="visit7 only; visit6 must observe the different template",
        transition_time_in_gap=None,
    )


def forced_template_scores(model, query, masks, anchor, target):
    """Same frozen fitted fields, force A or B; no refitting and no target-state inference."""
    values = {}
    endpoint = query.take_visits((1,))
    target_mask = (masks[1],)
    for name, state in (("anchor", anchor), ("other", 1 - anchor)):
        forced = MultiMapPlaceFieldModel.from_parameters(
            np.asarray(model.weights_)[:, :, state : state + 1],
            np.ones((1, 1)),
            np.ones(1),
            query.dt,
        )
        prediction = score_static_panels(
            forced, endpoint, (), target, target_masks=target_mask
        )
        values[name] = dict(
            log_likelihood=prediction.log_likelihood,
            entries=prediction.observed_target_entries,
        )
    entries = values["anchor"]["entries"]
    values["anchor_minus_other_nats_per_entry"] = (
        (values["anchor"]["log_likelihood"] - values["other"]["log_likelihood"])
        / entries
        if entries
        else None
    )
    return values


def evaluate_arm(
    data: ComparisonVisits,
    contexts,
    train: ComparisonVisits,
    train_probabilities,
    selected: dict[int, Any],
    support: SharedMapSupport,
    validation_advantage,
    start_agreement,
    stationary,
) -> dict[str, Any]:
    """Measured-only frozen-query evaluator; truth cannot affect the decision."""
    query = data.take_visits((6, 7))
    query_contexts = tuple(contexts[v] for v in (6, 7))
    masks = support.target_masks(query, query_contexts)
    predictions = {k: score(model, query, masks) for k, model in selected.items()}
    fold_results = []
    for fold, (a, b) in enumerate(panels(data.n_neurons)):
        early_conditioning = score_static_panels(
            selected[2], train, a, b
        ).conditioning_probabilities
        validation_conditioning = score_static_panels(
            selected[2], data.take_visits((4, 5)), a, b
        ).conditioning_probabilities
        anchor = int(np.mean(early_conditioning[0], axis=0).argmax())
        posterior = predictions[2][fold].conditioning_probabilities
        visible = tuple(
            m[:, b].any(1) & raw[:, a].any(1)
            for m, raw in zip(masks, query.masks, strict=True)
        )
        event = endpoint_return(anchor, posterior, visible, data.dt)
        coverage = [
            float(m[:, b].sum() / max(1, raw[:, b].sum()))
            for m, raw in zip(masks, query.masks, strict=True)
        ]
        separations = support.separation(np.asarray(selected[2].weights_), b)
        delta = (
            (predictions[2][fold].log_likelihood - predictions[1][fold].log_likelihood)
            / predictions[2][fold].observed_target_entries
            if predictions[2][fold].observed_target_entries
            else None
        )
        anchor_fractions = [
            expression(early_conditioning[v], train.masks[v][:, a].any(1), anchor)
            for v in (0, 2)
        ]
        anchor_durations = [
            longest_expression_seconds(
                early_conditioning[v], train.masks[v][:, a].any(1), anchor, train.dt
            )
            for v in (0, 2)
        ]
        forced = forced_template_scores(selected[2], query, masks, anchor, b)
        reinstatement = forced["anchor_minus_other_nats_per_entry"]
        signed_prediction = bool(
            reinstatement is not None
            and (
                (
                    event["status"] == "observed_return"
                    and reinstatement >= PROTOCOL["minimum_predictive_advantage"]
                )
                or (
                    event["status"] == "no_observed_return_persistence"
                    and reinstatement <= -PROTOCOL["minimum_predictive_advantage"]
                )
            )
        )
        gates = dict(
            shared_training_support=min(coverage)
            >= PROTOCOL["minimum_target_coverage"],
            learned_template_separation=all(
                x is not None and x >= PROTOCOL["minimum_separation"]
                for x in separations
            ),
            aligned_initializations=start_agreement["agreement"]
            >= PROTOCOL["minimum_start_agreement"]
            and start_agreement.get("compared_fraction", 0.0)
            >= PROTOCOL["minimum_start_compared_fraction"],
            confident_training_anchor=min(anchor_fractions)
            >= PROTOCOL["minimum_expression_fraction"]
            and min(anchor_durations) >= PROTOCOL["minimum_expression_seconds"],
            validation_prediction=validation_advantage[fold] is not None
            and validation_advantage[fold] >= PROTOCOL["minimum_predictive_advantage"],
            query_prediction=delta is not None
            and delta >= PROTOCOL["minimum_predictive_advantage"],
            heldout_template_contrast=signed_prediction,
        )
        strata = {}
        for name, is_stationary in (("moving", False), ("stationary", True)):
            rows = tuple(np.asarray(stationary[v]) == is_stationary for v in (6, 7))
            stratum_masks = tuple(
                m & row[:, None] for m, row in zip(masks, rows, strict=True)
            )
            denominator = sum(
                int((raw[:, b] & row[:, None]).sum())
                for raw, row in zip(query.masks, rows, strict=True)
            )
            numerator = sum(int(m[:, b].sum()) for m in stratum_masks)
            scores_by_k = {
                k: score_static_panels(model, query, a, b, target_masks=stratum_masks)
                for k, model in selected.items()
            }
            entries = scores_by_k[2].observed_target_entries
            strata[name] = dict(
                observed_target_entries=denominator,
                qualified_target_entries=numerator,
                coverage_fraction=numerator / denominator if denominator else None,
                interpretation="supported"
                if denominator
                and numerator / denominator >= PROTOCOL["minimum_target_coverage"]
                else "unresolved_insufficient_training_support",
                k2_minus_k1_nats_per_entry=(
                    scores_by_k[2].log_likelihood - scores_by_k[1].log_likelihood
                )
                / entries
                if entries
                else None,
            )
        fold_results.append(
            dict(
                conditioning_neurons=a,
                target_neurons=b,
                gates=gates,
                decision=event["status"]
                if all(gates.values())
                else "unresolved_failed_gate",
                event=event,
                coverage_by_query_visit=coverage,
                separation=separations,
                training_anchor_expression_fraction=anchor_fractions,
                training_anchor_longest_expression_seconds=anchor_durations,
                training_anchor_conditioning_probabilities=[
                    early_conditioning[v] for v in (0, 2)
                ],
                training_conditioning_probabilities=early_conditioning,
                validation_conditioning_probabilities=validation_conditioning,
                forced_endpoint_templates=forced,
                movement_strata=strata,
                k2_minus_k1_nats_per_entry=delta,
                scores={
                    str(k): dict(
                        log_likelihood=predictions[k][fold].log_likelihood,
                        entries=predictions[k][fold].observed_target_entries,
                        spikes=predictions[k][fold].target_spikes,
                    )
                    for k in (1, 2)
                },
                conditioning_probabilities=posterior,
                eligible_bins=visible,
                chronology=chronological_state_summary(
                    query,
                    posterior,
                    observed=visible,
                    confidence=PROTOCOL["confidence"],
                ),
            )
        )
    decisions = [fold["decision"] for fold in fold_results]
    decision = (
        decisions[0]
        if decisions[0] == decisions[1]
        else "unresolved_panel_disagreement"
    )
    return dict(
        decision=decision,
        folds=fold_results,
        query_measured_sha256=measured_hash(query),
        qualified_target_entries=sum(int(m.sum()) for m in masks),
    )


def design_summary(cfg):
    observations, truth = generate(cfg)
    first = observations["return"]
    data, _, _ = measured_design(first, 1, "elapsed")
    contexts = measured_contexts(first)
    train = data.take_visits((0, 1, 2, 3))
    labels = truth["return"]["cell_states"]
    # Oracle exposure is a fit-free design check, never the fitted decision mask.
    oracle = tuple(np.eye(2)[s[:, 0]] for s in labels[:4])
    support = SharedMapSupport.fit(
        train,
        contexts[:4],
        oracle,
        seconds=PROTOCOL["support_seconds"],
        visits=2,
        confidence=PROTOCOL["confidence"],
    )
    stable_support = SharedMapSupport.fit(
        train,
        contexts[:4],
        tuple(np.ones((len(x), 1)) for x in train.design),
        seconds=PROTOCOL["support_seconds"],
        visits=2,
        confidence=PROTOCOL["confidence"],
    )
    rows = {}
    for name, obs in observations.items():
        measured, _, _ = measured_design(obs, 1, "elapsed")
        query = measured.take_visits((6, 7))
        ctx = measured_contexts(obs)
        qualified = (
            stable_support if name == "stable_sampling" else support
        ).target_masks(query, ctx[6:8])
        strata = {}
        for label, paused in (("moving", False), ("stationary", True)):
            observed = sum(
                int((m & (np.asarray(obs.stationary[v]) == paused)[:, None]).sum())
                for m, v in zip(query.masks, (6, 7), strict=True)
            )
            supported = sum(
                int((m & (np.asarray(obs.stationary[v]) == paused)[:, None]).sum())
                for m, v in zip(qualified, (6, 7), strict=True)
            )
            strata[label] = dict(
                observed_entries=observed,
                qualified_entries=supported,
                oracle_support_fraction=supported / observed if observed else None,
            )
        rows[name] = dict(
            fit_family=FAMILIES[name],
            early_measured_sha256=measured_hash(
                measured.take_visits((0, 1, 2, 3, 4, 5))
            ),
            oracle_support_fraction=[
                float(m.sum() / raw.sum())
                for m, raw in zip(qualified, query.masks, strict=True)
            ],
            movement_strata=strata,
            evaluator_endpoint_truth=truth[name]["endpoint_truth"],
        )
    return dict(
        config=cfg,
        protocol=PROTOCOL,
        arms=rows,
        measured_design_rank=data.n_basis,
        fit_count=16,
        purpose="fit-free simulator/support audit; oracle support never qualifies fitted results",
    )


def fit_family(data, precision, cfg, result, output, family):
    train, validation = data.take_visits((0, 1, 2, 3)), data.take_visits((4, 5))
    result.setdefault("families", {})[family] = dict(
        training_sha256=measured_hash(train),
        validation_sha256=measured_hash(validation),
    )
    candidates = []
    for k in PROTOCOL["k"]:
        for penalty in PROTOCOL["penalties"]:
            for start in PROTOCOL["starts"]:
                name = f"{family}_k{k}_p{penalty}_start{start}"
                row = next((r for r in result["attempts"] if r["name"] == name), None)
                if row is not None and row["status"] in ("fit", "failed"):
                    if row["status"] == "fit":
                        candidates.append((row, restore(row, train.dt)))
                    continue
                if row is None:
                    row = dict(
                        name=name, family=family, k=k, penalty=penalty, start=start
                    )
                    result["attempts"].append(row)
                else:
                    snapshot = {
                        key: value
                        for key, value in row.items()
                        if key != "interrupted_attempts"
                    }
                    row.setdefault("interrupted_attempts", []).append(snapshot)
                row.update(status="running", started_unix=time.time())
                save(output, result)
                tick = time.perf_counter()
                try:
                    model = fit_candidate(
                        train, precision, k=k, penalty=penalty, start=start, cfg=cfg
                    )
                    fit_seconds = time.perf_counter() - tick
                    pred = score(model, validation, validation.masks)
                    row.update(
                        status="fit",
                        fit_seconds=fit_seconds,
                        total_attempt_seconds=time.perf_counter() - tick,
                        converged=bool(model.converged_),
                        glm_converged=np.asarray(model.glm_converged_),
                        glm_supported=np.asarray(model.glm_supported_),
                        glm_stalled=np.asarray(model.glm_stalled_),
                        validation_nats=sum(p.log_likelihood for p in pred),
                        validation_entries=sum(p.observed_target_entries for p in pred),
                        objectives=np.asarray(model.log_likelihood_history_),
                        parameters=parameters(model),
                        training_probabilities=training_probabilities(model, train),
                    )
                    candidates.append((row, model))
                except Exception as error:
                    row.update(
                        status="failed",
                        error=f"{type(error).__name__}: {error}",
                        total_attempt_seconds=time.perf_counter() - tick,
                    )
                save(output, result)
    selected = {}
    for k in (1, 2):
        valid = [
            (r, model)
            for r, model in candidates
            if r["k"] == k
            and r["converged"]
            and np.all(r["glm_converged"])
            and np.all(r["glm_supported"])
        ]
        if valid:
            selected[k] = max(valid, key=lambda pair: pair[0]["validation_nats"])
    if set(selected) != {1, 2}:
        result["families"][family].update(
            decision="unresolved_missing_converged_candidate"
        )
        return None
    chosen, reference = selected[2]
    probabilities = tuple(np.asarray(x) for x in chosen["training_probabilities"])
    alternatives = [
        r
        for r, _ in candidates
        if r["k"] == 2
        and r["penalty"] == chosen["penalty"]
        and r["start"] != chosen["start"]
        and r["converged"]
    ]
    agreement = (
        alignment_agreement(
            probabilities,
            tuple(np.asarray(x) for x in alternatives[0]["training_probabilities"]),
        )
        if alternatives
        else dict(
            agreement=0.0, compared_bins=0, compared_fraction=0.0, permutation=None
        )
    )
    models = {k: selected[k][1] for k in (1, 2)}
    result["families"][family].update(
        selected={str(k): pair[0]["name"] for k, pair in selected.items()},
        initializations_agreement=agreement,
        frozen_parameters_sha256=digest({k: parameters(v) for k, v in models.items()}),
    )
    return dict(
        models=models,
        train=train,
        validation=validation,
        probabilities=probabilities,
        agreement=agreement,
    )


def stable_evaluation(fitted, data, contexts, stationary):
    """A genuine stable null gets an explicit negative only with supported prediction.

    Lack of identifiable second-map support is expected under a stable null. Its
    target domain is consequently qualified under the selected K1 training fit.
    This null check is reported separately from the two-template return detector.
    """
    train, models = fitted["train"], fitted["models"]
    support = SharedMapSupport.fit(
        train,
        contexts[:4],
        tuple(np.ones((len(x), 1)) for x in train.design),
        seconds=PROTOCOL["support_seconds"],
        visits=2,
        confidence=PROTOCOL["confidence"],
    )
    validation, query = data.take_visits((4, 5)), data.take_visits((6, 7))
    vm = support.target_masks(validation, contexts[4:6])
    qm = support.target_masks(query, contexts[6:8])
    vs, qs = (
        {k: score(model, visits, masks) for k, model in models.items()}
        for visits, masks in ((validation, vm), (query, qm))
    )
    folds = []
    for fold, (a, b) in enumerate(panels(data.n_neurons)):
        coverage = sum(int(m[:, b].sum()) for m in qm) / max(
            1, sum(int(m[:, b].sum()) for m in query.masks)
        )
        val_entries, query_entries = (
            vs[2][fold].observed_target_entries,
            qs[2][fold].observed_target_entries,
        )
        val_delta = (
            (vs[2][fold].log_likelihood - vs[1][fold].log_likelihood) / val_entries
            if val_entries
            else None
        )
        query_delta = (
            (qs[2][fold].log_likelihood - qs[1][fold].log_likelihood) / query_entries
            if query_entries
            else None
        )
        supported = coverage >= PROTOCOL["minimum_target_coverage"]
        no_advantage = (
            val_delta is not None
            and query_delta is not None
            and max(val_delta, query_delta) < PROTOCOL["minimum_predictive_advantage"]
        )
        folds.append(
            dict(
                conditioning_neurons=a,
                target_neurons=b,
                coverage_fraction=coverage,
                validation_k2_minus_k1_nats_per_entry=val_delta,
                query_k2_minus_k1_nats_per_entry=query_delta,
                decision="no_evidence_for_distinct_training_templates"
                if supported and no_advantage
                else "unresolved_stable_null",
                supported_target_domain=supported,
            )
        )
    decisions = [x["decision"] for x in folds]
    return dict(
        decision=decisions[0]
        if decisions[0] == decisions[1]
        else "unresolved_panel_disagreement",
        folds=folds,
        target_domain="training-qualified K1; stable null has no known distinct templates",
        negative_control_pass=all(
            x == "no_evidence_for_distinct_training_templates" for x in decisions
        ),
    )


def run(cfg, output: Path):
    started = time.perf_counter()
    sources = source_hashes()
    identity = digest(dict(config=cfg, protocol=PROTOCOL, sources=sources))
    previous = json.loads(output.read_text()) if output.exists() else None
    if previous is not None and previous.get("identity_sha256") != identity:
        raise ValueError(
            "Resume requires identical config, protocol and numerical source"
        )
    if previous is not None and previous.get("status") == "completed":
        return previous
    result = previous or dict(
        schema=SCHEMA,
        config=cfg,
        protocol=PROTOCOL,
        source_hashes=sources,
        identity_sha256=identity,
        attempts=[],
        arms={},
        status="running",
    )
    result.setdefault("execution_sessions", []).append(dict(started_unix=time.time()))
    save(output, result)
    observations, truth = generate(cfg)
    for family, representative in (
        ("early_abab", "return"),
        ("early_stable", "stable_sampling"),
    ):
        data, _, precision = measured_design(observations[representative], 1, "elapsed")
        fitted = fit_family(data, precision, cfg, result, output, family)
        if fitted is None:
            for arm in ARMS:
                if FAMILIES[arm] == family:
                    result["arms"][arm] = dict(
                        decision="unresolved_missing_converged_candidate",
                        evaluator_endpoint_truth=truth[arm]["endpoint_truth"],
                    )
            continue
        train, models = fitted["train"], fitted["models"]
        contexts = measured_contexts(observations[representative])
        support = SharedMapSupport.fit(
            train,
            contexts[:4],
            fitted["probabilities"],
            seconds=PROTOCOL["support_seconds"],
            visits=2,
            confidence=PROTOCOL["confidence"],
        )
        vm = support.target_masks(fitted["validation"], contexts[4:6])
        validation_scores = {
            k: score(model, fitted["validation"], vm) for k, model in models.items()
        }
        advantage = [
            (
                (
                    validation_scores[2][f].log_likelihood
                    - validation_scores[1][f].log_likelihood
                )
                / validation_scores[2][f].observed_target_entries
                if validation_scores[2][f].observed_target_entries
                else None
            )
            for f in (0, 1)
        ]
        result["families"][family]["validation_common_target_advantage"] = advantage
        for arm, obs in observations.items():
            if FAMILIES[arm] != family:
                continue
            measured, _, _ = measured_design(obs, 1, "elapsed")
            if measured_hash(measured.take_visits((0, 1, 2, 3, 4, 5))) != measured_hash(
                data.take_visits((0, 1, 2, 3, 4, 5))
            ):
                raise ValueError(
                    "Matched arms within a family must share bit-identical measured early data"
                )
            tick = time.perf_counter()
            if arm == "stable_sampling":
                outcome = stable_evaluation(
                    fitted, measured, measured_contexts(obs), obs.stationary
                )
            else:
                outcome = evaluate_arm(
                    measured,
                    measured_contexts(obs),
                    train,
                    fitted["probabilities"],
                    models,
                    support,
                    advantage,
                    fitted["agreement"],
                    obs.stationary,
                )
            outcome.update(
                evaluation_seconds=time.perf_counter() - tick,
                fit_family=family,
                evaluator_endpoint_truth=truth[arm]["endpoint_truth"],
                pipeline_unit_check_only=arm == "unsupported_domain",
            )
            result["arms"][arm] = outcome
            if (
                digest({k: parameters(v) for k, v in models.items()})
                != result["families"][family]["frozen_parameters_sha256"]
            ):
                raise ValueError("Frozen query evaluation mutated parameters")
            outcome["frozen_parameters_unchanged"] = True
            save(output, result)
    ending_sources = source_hashes()
    unchanged = ending_sources == sources
    result.update(
        status="completed" if unchanged else "invalid_mutating_source",
        source_unchanged_during_run=unchanged,
        ending_source_hashes=ending_sources,
        total_seconds=time.perf_counter() - started,
        inference_scope=PROTOCOL["prediction"],
    )
    result["execution_sessions"][-1]["wall_seconds"] = time.perf_counter() - started
    save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--design-only",
        action="store_true",
        help="Generate/support audit; never fit a model",
    )
    args = parser.parse_args()
    cfg = config(json.loads(args.config.read_text()))
    if args.design_only:
        save(args.output, design_summary(cfg))
    else:
        run(cfg, args.output)


if __name__ == "__main__":
    main()
