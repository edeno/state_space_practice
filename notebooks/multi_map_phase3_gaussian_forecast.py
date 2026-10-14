"""Proper-prior correlated-space forecasts saved before any new activity update."""

# ruff: noqa: E402, B023
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from multi_map_field_calibration import quantile
from multi_map_mechanism_validation import save
from scipy.special import logsumexp
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    affine_prior_proposal,
    gaussian_importance_integral,
    sequence_log_probability,
)


def mixture_count_quantile(mu, weights, probability):
    lower = np.full(mu.shape[1], -1, int)
    upper = np.ones(mu.shape[1], int)
    for _ in range(30):
        increase = weights @ poisson.cdf(upper[None], mu) < probability
        if not increase.any():
            break
        upper[increase] *= 2
    else:
        raise ValueError("Predictive count tail did not bracket")
    while np.any(upper - lower > 1):
        middle = (lower + upper) // 2
        cdf = weights @ poisson.cdf(middle[None], mu)
        high = cdf >= probability
        upper = np.where(high, middle, upper)
        lower = np.where(high, lower, middle)
    return upper


def experiment(seed, mechanism):
    rng = np.random.default_rng(seed)
    p = 0.5 * np.eye(5)
    for a, b in ((0, 1), (1, 2), (0, 3)):
        scale = 0.5 if b == 3 else 1.0
        p[a, a] += scale
        p[b, b] += scale
        p[a, b] -= scale
        p[b, a] -= scale
    n = 4
    clocks = np.array([0.0, 1.0, 5.0, 6.0, 30.0])
    labels = [
        np.array([0, 1, 0, 1] * 4),
        np.array([0, 1, 0, 1] * 4),
        np.array([2, 3, 4, 2, 3, 4]),
        np.array([2, 3, 4, 2, 3, 4]),
        np.array([0, 1, 2, 3, 4, 0]),
    ]
    baseline = rng.multivariate_normal(np.zeros(5), np.linalg.inv(p), n)
    if mechanism == "physical_mismatch":
        baseline = np.log(
            0.15
            + 18
            * np.exp(
                -0.5 * ((np.arange(5)[None] - np.linspace(0, 2, n)[:, None]) / 1.1) ** 2
            )
        )
        baseline[:, 3] = baseline[:, 0] + 0.5
        baseline[:, 4] = np.log(40)
    q = 0.02 if mechanism == "proper_drift_prior" else 0.0
    history = [baseline]
    for elapsed in np.diff(clocks):
        history.append(
            history[-1] + np.sqrt(q * elapsed) * rng.standard_normal(baseline.shape)
        )
    y = tuple(
        rng.poisson(0.5 * np.exp(w[:, lab].T))
        for lab, w in zip(labels, history, strict=True)
    )
    data = ComparisonVisits(
        tuple(np.eye(5)[lab] for lab in labels),
        y,
        tuple(np.ones(c.shape, bool) for c in y),
        0.5,
        clocks,
    )
    return data, labels, history, p


def forecast(seed, mechanism, draws=4096, future_shift=0, future_trajectory=False):
    data, labels, truth, p = experiment(seed, mechanism)
    if future_shift:
        counts = list(data.counts)
        counts[2] = counts[2] + future_shift
        data = ComparisonVisits(
            data.design, tuple(counts), data.masks, data.dt, data.clocks
        )
    if future_trajectory:
        labels[2] = np.roll(labels[2], 1)
        designs = list(data.design)
        designs[2] = np.eye(5)[labels[2]]
        data = ComparisonVisits(
            tuple(designs), data.counts, data.masks, data.dt, data.clocks
        )
    records = []
    for q in (0.0, 0.02):
        for visit in (2, 3, 4):
            train = data.take_visits(tuple(range(visit)))
            x, y, m = train.dense_fit_inputs()
            warm = MultiMapPlaceFieldModel(1, data.dt, penalty=p).fit(
                x, y, obs_mask=m, max_iter=20
            )
            modes = np.eye(data.n_neurons * 5).reshape(
                data.n_neurons, 5, 1, data.n_neurons * 5
            )
            ref = FieldDriftReference.fit(
                train, warm, precision=p, modes=modes, q=q, max_parameters=768
            )
            query = data.take_visits((visit,))
            size = len(ref.posterior_mean)
            factor = np.linalg.cholesky(ref.posterior_covariance)
            dimension = size + ref.modes.shape[-1]
            jacobian = float(np.log(np.diag(factor)).sum())

            def correction(whitened):
                theta = (
                    jnp.asarray(ref.posterior_mean)
                    + jnp.asarray(factor) @ whitened[:size]
                )
                return (
                    sequence_log_probability(
                        train,
                        ref.training_draw_weights(whitened[:size]),
                        [[1.0]],
                        [1.0],
                    )
                    - 0.5 * jnp.sum(theta**2)
                    + 0.5 * jnp.sum(whitened[:size] ** 2)
                    + jacobian
                )

            dm, df = affine_prior_proposal(ref.posterior_mean, factor, dimension)
            integral = gaussian_importance_integral(
                correction,
                dimension,
                draws=draws,
                seed=seed + 990 + visit,
                defensive_mean=dm,
                defensive_cholesky=df,
            )
            fields = np.asarray(
                jax.jit(jax.vmap(lambda w: ref.query_weights(query, w)[0, :, :, 0]))(
                    jnp.asarray(integral.samples)
                )
            )
            rates = np.exp(fields)
            weights = integral.normalized_weights
            # This hash contains only the past posterior and predictive draws, never query counts.
            receipt = hashlib.sha256(fields.tobytes() + weights.tobytes()).hexdigest()
            per_draw = poisson.logpmf(
                data.counts[visit][None],
                data.dt * rates[:, :, labels[visit]].transpose(0, 2, 1),
            ).sum((1, 2))
            forward_score = float(logsumexp(integral.log_normalized_weights + per_draw))
            log_joint = integral.log_normalized_weights + per_draw
            joint_weights = np.exp(log_joint - logsumexp(log_joint))
            joint_ess = float(1 / np.sum(joint_weights**2))
            score_mc_se = float(np.sqrt(np.sum((joint_weights - weights) ** 2)))
            score_resolved = (
                joint_ess >= 16 and score_mc_se / data.counts[visit].size <= 0.001
            )
            for label in np.unique(labels[visit]):
                field = rates[:, :, label]
                lower = np.array(
                    [
                        quantile(field[:, n], weights, 0.025)
                        for n in range(data.n_neurons)
                    ]
                )
                upper = np.array(
                    [
                        quantile(field[:, n], weights, 0.975)
                        for n in range(data.n_neurons)
                    ]
                )
                count_lower = mixture_count_quantile(0.5 * field, weights, 0.025)
                count_upper = mixture_count_quantile(0.5 * field, weights, 0.975)
                actual = data.counts[visit][labels[visit] == label]
                realized = np.exp(truth[visit][:, label])
                support = (
                    "historical_dormant"
                    if visit == 4
                    else "direct_revisit"
                    if visit == 3
                    else {
                        2: "unvisited_connected_interpolation",
                        3: "new_direction_at_trained_position",
                        4: "disconnected_prior",
                    }[int(label)]
                )
                records.append(
                    dict(
                        seed=seed,
                        mechanism=mechanism,
                        q=q,
                        visit=visit,
                        context=int(label),
                        support=support,
                        converged=ref.converged,
                        ess=integral.ess,
                        resolved=ref.converged and integral.ess >= 256,
                        field_coverage=float(
                            np.mean((realized >= lower) & (realized <= upper))
                        ),
                        field_width=float(np.mean(upper - lower)),
                        count_coverage=float(
                            np.mean((actual >= count_lower) & (actual <= count_upper))
                        ),
                        count_width=float(np.mean(count_upper - count_lower)),
                        field_lower=lower,
                        field_upper=upper,
                        count_lower=count_lower,
                        count_upper=count_upper,
                        forward_sequence_nats=forward_score,
                        joint_score_ess=joint_ess,
                        forward_log_score_mc_se=score_mc_se,
                        forward_score_resolved=score_resolved,
                        score_mc_scope="Self-normalized importance ratio delta approximation, shared training proposal; low-ESS scores abstain",
                        forecast_hash=receipt,
                        past_visits=list(range(visit)),
                        adaptation="refit proper posterior on completed real visits only, after saved forecasts",
                    )
                )
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--draws", type=int, default=4096)
    a = p.parse_args()
    rows = []
    failures = []
    for mechanism in ("proper_static_prior", "proper_drift_prior", "physical_mismatch"):
        try:
            rows.extend(forecast(a.seed, mechanism, a.draws))
        except Exception as error:
            failures.append(
                dict(
                    seed=a.seed,
                    mechanism=mechanism,
                    error=f"{type(error).__name__}: {error}",
                )
            )
        save(
            a.out,
            dict(
                schema="phase3-gaussian-prequential-v3",
                records=rows,
                failures=failures,
                draws=a.draws,
                nominal=0.95,
                replication="independent recording seed; contexts/cells/visits are diagnostics",
                context_registry=[
                    dict(id=i, position=pos, condition=condition, component=component)
                    for i, (pos, condition, component) in enumerate(
                        [
                            (0, "forward", 0),
                            (1, "forward", 0),
                            (2, "forward", 0),
                            (0, "reverse", 0),
                            (100, "forward", 1),
                        ]
                    )
                ],
                forecast_scope="correlated physical fields and entire future sequence, predicted before adaptation; matched Gaussian prior and physical mismatch retained",
            ),
        )


if __name__ == "__main__":
    main()
