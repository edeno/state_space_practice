"""Saved score-before-update forecasts and fitted-field A-only state calibration."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import numpy as np
from multi_map_mechanism_validation import measured_design, save
from scipy.stats import nbinom

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    score_static_panels,
)
from state_space_practice.multi_map_field_uncertainty import FieldDriftReference
from state_space_practice.multi_map_gamma_fields import GammaFieldReference
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    coordinate_poisson,
    simulate_mechanism,
)


def hash_forecast(model, distribution):
    h = hashlib.sha256()
    for key in sorted(model.parameters):
        h.update(str(key).encode())
        for v in model.parameters[key]:
            h.update(v.tobytes())
    for key in sorted(distribution):
        h.update(str((key, distribution[key])).encode())
    return h.hexdigest()


def prequential(seed, mechanism, *, future_count_shift=0):
    rng = np.random.default_rng(seed)
    n = 8
    rate = rng.gamma(0.5, 1 / 0.1, (5, n))
    if mechanism == "physical_mismatch":
        rate = 0.15 + 18 * np.exp(
            -0.5 * ((np.arange(5)[:, None] - np.linspace(0, 4, n)[None]) / 1.1) ** 2
        )
        rate[3] = rate[0] * np.exp(0.5)
        rate[-1] = (
            40  # isolated unseen component, not spatially interpolated by local prior
        )
    labels = [
        np.array([0, 1, 0, 1, 0, 1]),
        np.array([0, 1, 0, 1, 1, 0]),
        np.array([2, 3, 4, 2, 3, 4]),
        np.array([2, 3, 4, 2, 3, 4]),
        np.array([0, 1, 2, 3, 4, 0]),
    ]
    y = []
    for _v, lab in enumerate(labels):
        gain = rng.gamma(2, 0.5, (len(lab), 1)) if mechanism == "shared_noise" else 1
        y.append(rng.poisson(0.5 * rate[lab] * gain))
    y[2] = y[2] + future_count_shift
    data = ComparisonVisits(
        tuple(np.ones((len(lab), 1)) for lab in labels),
        tuple(y),
        tuple(np.ones(c.shape, bool) for c in y),
        0.5,
        np.array([0.0, 1.0, 5.0, 6.0, 30.0]),
    )
    ctx = tuple(
        np.column_stack([np.where(lab == 3, 0, lab), np.where(lab == 3, 1, 0)])
        for lab in labels
    )  # new direction is distinct from old position
    model = GammaFieldReference.fit(data.take_visits((0, 1)), ctx[:2])
    records = []
    for visit in (2, 3, 4):
        query = data.take_visits((visit,))
        distributions = {}
        for key in np.unique(ctx[visit], axis=0):
            key = tuple(map(int, key))
            d = model.predictive_distribution(key, 0.5, clock=float(data.clocks[visit]))
            distributions[str(key)] = {
                name: np.asarray(value).tolist() for name, value in d.items()
            }
            select = np.all(ctx[visit] == key, axis=1)
            lab = int(labels[visit][select][0])
            p = d["rate"] / (d["rate"] + 0.5)
            observed = y[visit][select]
            count_covered = (observed >= d["count_lower"]) & (
                observed <= d["count_upper"]
            )
            truth = rate[lab]
            cdf_before = nbinom.cdf(observed - 1, d["shape"], p)
            pit = cdf_before + rng.random(observed.shape) * nbinom.pmf(
                observed, d["shape"], p
            )
            records.append(
                dict(
                    seed=seed,
                    mechanism=mechanism,
                    visit=visit,
                    context=key,
                    support_stratum="historical_dormant"
                    if visit == 4 and d["directly_supported"].all()
                    else "direct_revisit"
                    if d["directly_supported"].all()
                    else "new_direction"
                    if lab == 3
                    else "disconnected_prior"
                    if lab == 4
                    else "unvisited_local",
                    field_coverage=float(
                        np.mean(
                            (truth >= d["field_lower"]) & (truth <= d["field_upper"])
                        )
                    ),
                    field_width=float(np.mean(d["field_upper"] - d["field_lower"])),
                    count_coverage=float(count_covered.mean()),
                    count_width=float(np.mean(d["count_upper"] - d["count_lower"])),
                    pit=pit.ravel().tolist(),
                    deliberately_degraded_field_coverage=float(
                        np.mean(np.abs(truth - d["field_mean"]) < 0.05)
                    ),
                    forecast=d,
                )
            )
        before = hash_forecast(model, distributions)
        score = model.predict(
            query, tuple(range(4)), tuple(range(4, 8)), contexts=(ctx[visit],)
        )
        receipt = dict(
            visit=visit,
            forecast_hash=before,
            score=score.log_likelihood,
            update_begins_after_forecast=True,
            adaptation="all available neurons in the completed real visit",
        )
        for row in records:
            if row["visit"] == visit:
                row["receipt"] = receipt
        model = model.adapt(query, (ctx[visit],))
    return records


def state_calibration(seed, n, noisy, *, matched_field_prior=False):
    exp = simulate_mechanism(
        MechanismConfig(
            scenario="markov_shared_noise" if noisy else "markov_oracle",
            seed=seed,
            n_neurons=n,
            bins_per_visit=800,
            spatial_rank=4,
        )
    )
    data, _, p = measured_design(exp.observations, 1, "elapsed")
    data.metadata["field_probability_algorithm"] = "sequential"
    if matched_field_prior:
        rng = np.random.default_rng(seed + 901)
        transform = np.linalg.inv(np.linalg.cholesky(0.5 * p).T)
        weights = np.einsum("bc,nck->nbk", transform, rng.normal(size=(n, len(p), 2)))
        generated = []
        for v, (z, states, mask) in enumerate(
            zip(data.design, exp.truth.states, data.masks, strict=True)
        ):
            rates = np.exp(np.einsum("tb,nbk->tnk", z, weights))[
                np.arange(len(z)), :, states
            ]
            counts = coordinate_poisson(data.dt * rates, seed + 902, v).astype(float)
            counts[~mask] = np.nan
            generated.append(counts)
        data = ComparisonVisits(
            data.design,
            tuple(generated),
            data.masks,
            data.dt,
            data.clocks,
            data.metadata,
        )
    train = data.take_visits((0, 1, 2, 3))
    x, y, m = train.dense_fit_inputs()
    model = MultiMapPlaceFieldModel(
        2, data.dt, penalty=0.5 * p, seed=0, init_window_bins=40
    ).fit(x, y, obs_mask=m, max_iter=60)
    # A single train-derived label permutation is reused for every final visit.
    states = exp.truth.states
    train_g = tuple(
        np.asarray(model.smoothed_map_prob_[v, : len(z)])
        for v, z in enumerate(train.design)
    )
    score_identity = sum(
        np.sum(g[np.arange(len(g)), states[v]]) for v, g in enumerate(train_g)
    )
    score_swap = sum(
        np.sum(g[np.arange(len(g)), 1 - states[v]]) for v, g in enumerate(train_g)
    )
    order = np.array([0, 1]) if score_identity >= score_swap else np.array([1, 0])
    rows = []
    for a, b in (
        (tuple(range(0, n, 2)), tuple(range(1, n, 2))),
        (tuple(range(1, n, 2)), tuple(range(0, n, 2))),
    ):
        query = data.take_visits((5, 6))
        prediction = score_static_panels(model, query, a, b)
        for visit, g in zip((5, 6), prediction.conditioning_probabilities, strict=True):
            g = g[:, order]
            visible = data.masks[visit][:, a].any(1)
            g = g[visible]
            truth = states[visit][visible]
            onehot = np.eye(2)[truth]
            confidence = g.max(1)
            correct = g.argmax(1) == truth
            reliability = []
            for lo, hi in zip(
                np.linspace(0.5, 1, 6)[:-1], np.linspace(0.5, 1, 6)[1:], strict=True
            ):
                chosen = (confidence >= lo) & (
                    confidence <= hi if hi == 1 else confidence < hi
                )
                reliability.append(
                    dict(
                        lower=float(lo),
                        upper=float(hi),
                        count=int(chosen.sum()),
                        confidence=float(confidence[chosen].mean())
                        if chosen.any()
                        else None,
                        accuracy=float(correct[chosen].mean())
                        if chosen.any()
                        else None,
                    )
                )
            rows.append(
                dict(
                    seed=seed,
                    generator="proper_gaussian_field_prior_with_plug_in_transition_fit"
                    if matched_field_prior
                    else "physical_fields",
                    neurons=n,
                    noisy=noisy,
                    visit=visit,
                    conditioning_cells=a,
                    converged=bool(model.converged_),
                    brier=float(np.mean(np.sum((g - onehot) ** 2, 1))),
                    accuracy=float(correct.mean()),
                    confidence=float(confidence.mean()),
                    credible_set_95_size=float(
                        np.mean(np.where(confidence >= 0.95, 1, 2))
                    ),
                    credible_set_95_coverage=float(
                        np.mean((confidence < 0.95) | correct)
                    ),
                    deliberately_degraded_hard_assignment_coverage=float(
                        correct.mean()
                    ),
                    reliability=reliability,
                    field_scope="training-fitted MAP fields; field uncertainty not integrated in this arm",
                    target_counts_excluded_from_state_assignment=True,
                )
            )
    if n == 4:
        ref = FieldDriftReference.fit(
            train, model, precision=0.5 * p, q=0, max_parameters=768
        )
        for a, b in (
            (tuple(range(0, n, 2)), tuple(range(1, n, 2))),
            (tuple(range(1, n, 2)), tuple(range(0, n, 2))),
        ):
            prediction = ref.predict(
                data.take_visits((5, 6)),
                a,
                b,
                draws=512,
                seed=seed + 701,
                min_ess=16,
                collect_state_probabilities=True,
            )
            for visit, g in zip(
                (5, 6), prediction.conditioning_probabilities, strict=True
            ):
                visible = data.masks[visit][:, a].any(1)
                g = g[:, order][visible]
                truth = states[visit][visible]
                rows.append(
                    dict(
                        seed=seed,
                        generator="proper_gaussian_field_prior_with_plug_in_transition_fit"
                        if matched_field_prior
                        else "physical_fields",
                        neurons=n,
                        noisy=noisy,
                        visit=visit,
                        conditioning_cells=a,
                        converged=ref.converged,
                        base_transition_fit_converged=bool(model.converged_),
                        state_numerically_qualified=bool(
                            ref.converged
                            and model.converged_
                            and prediction.ess_conditioning >= 256
                            and (prediction.label_ambiguous_mass or 0) <= 0.05
                        ),
                        conditional_score_resolved=prediction.resolved,
                        ess_a=prediction.ess_conditioning,
                        label_ambiguous_mass=prediction.label_ambiguous_mass,
                        brier=float(np.mean(np.sum((g - np.eye(2)[truth]) ** 2, 1))),
                        accuracy=float(np.mean(g.argmax(1) == truth)),
                        confidence=float(g.max(1).mean()),
                        credible_set_95_size=float(
                            np.mean(np.where(g.max(1) >= 0.95, 1, 2))
                        ),
                        credible_set_95_coverage=float(
                            np.mean((g.max(1) < 0.95) | (g.argmax(1) == truth))
                        ),
                        deliberately_degraded_hard_assignment_coverage=float(
                            np.mean(g.argmax(1) == truth)
                        ),
                        field_scope="training-fitted proper-prior fields integrated with whole-sequence draws",
                        target_counts_excluded_from_state_assignment=True,
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first-seed", type=int, default=2000)
    p.add_argument("--seeds", type=int, default=2)
    args = p.parse_args()
    results = []
    states = []
    failures = []
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        for mechanism in ("proper_prior", "physical_mismatch", "shared_noise"):
            results.extend(prequential(seed, mechanism))
        for n in (4, 16, 32):
            for noisy in (False, True):
                try:
                    states.extend(state_calibration(seed, n, noisy))
                except Exception as error:
                    failures.append(
                        dict(
                            seed=seed,
                            neurons=n,
                            noisy=noisy,
                            error=f"{type(error).__name__}: {error}",
                        )
                    )
        try:
            states.extend(state_calibration(seed, 4, False, matched_field_prior=True))
        except Exception as error:
            failures.append(
                dict(
                    seed=seed,
                    neurons=4,
                    generator="proper_gaussian_field_prior",
                    error=f"{type(error).__name__}: {error}",
                )
            )
        save(
            args.out,
            dict(
                prequential=results,
                fitted_state_calibration=states,
                failures=failures,
                independent_replication="recording seed; visits/cells/bins are within-recording diagnostics",
                prediction_scope="whole-visit Gamma integrated count distributions saved before adaptation; fitted-state HMM is separately a conditional MAP arm",
                interpolation_gate="local model uses explicit independent prior in unvisited contexts; no calibrated spatial interpolation claim",
                schema="phase3-prediction-v3",
                jax_enable_x64=bool(jax.config.read("jax_enable_x64")),
            ),
        )


if __name__ == "__main__":
    main()
