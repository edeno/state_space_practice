"""Per-bin count prediction with Gaussian field uncertainty."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import FieldDriftReference
from state_space_practice.multi_map_place_field import weighted_poisson_derivatives
from state_space_practice.multi_map_pointwise_prediction import (
    FieldPosterior,
    field_posterior,
    interval_coverage,
    pointwise_predictive,
)


def ring_design(position, n_basis=4):
    """Normalized Gaussian bumps on a unit ring, shape (n_time, n_basis)."""
    centers = np.arange(n_basis) / n_basis
    distance = np.abs(position[:, None] - centers[None])
    distance = np.minimum(distance, 1 - distance)
    rows = np.exp(-0.5 * (distance / (0.75 / n_basis)) ** 2)
    return rows / rows.sum(1, keepdims=True)


def one_map_visits(weights, positions, dt, seed):
    """Poisson counts from known one-map fields, one visit per position array."""
    rng = np.random.default_rng(seed)
    design = tuple(ring_design(p) for p in positions)
    counts = tuple(rng.poisson(dt * np.exp(z @ weights[..., 0].T)) for z in design)
    return ComparisonVisits(
        design,
        counts,
        tuple(np.ones(y.shape, bool) for y in counts),
        dt,
        np.arange(len(positions), dtype=float),
    )


def known_one_map(weights, dt):
    return MultiMapPlaceFieldModel.from_parameters(
        weights, np.ones((1, 1)), np.ones(1), dt
    )


@pytest.mark.slow
def test_one_map_posterior_matches_dense_reference_laplace():
    rng = np.random.default_rng(0)
    weights = rng.normal(0, 0.5, (3, 4, 1))
    positions = (rng.uniform(0, 1, 200), rng.uniform(0, 1, 150))
    train = one_map_visits(weights, positions, 0.5, seed=1)
    precision = 0.7 * np.eye(4)
    model = known_one_map(np.zeros_like(weights), 0.5)
    posterior = field_posterior(model, train, precision)
    reference = FieldDriftReference.fit(train, model, precision=precision, q=0.0)
    design, counts = np.concatenate(train.design), np.concatenate(train.counts)
    transform = reference.field_transform
    blocks = reference.posterior_covariance.reshape(3, 4, 3, 4)
    for n in range(3):
        gradient, _ = weighted_poisson_derivatives(
            posterior.mean[n, :, 0],
            design,
            counts[:, n].astype(float),
            np.ones(len(design)),
            precision,
            0.5,
        )
        assert np.max(np.abs(gradient)) < 1e-6
        # The reference stops at a looser gradient (about 3e-4 here).
        assert_allclose(
            posterior.mean[n, :, 0],
            transform @ reference.posterior_mean.reshape(3, 4)[n],
            atol=1e-3,
        )
        assert_allclose(
            posterior.covariance[n, 0],
            transform @ blocks[n, :, n, :] @ transform.T,
            rtol=1e-3,
        )
    # Neurons are independent a posteriori with one map.
    assert np.max(np.abs(blocks[0, :, 1, :])) < 1e-10


def test_quadrature_matches_monte_carlo_lognormal_poisson():
    rng = np.random.default_rng(2)
    mean = rng.normal(0, 0.5, (1, 2, 2))
    factor = rng.normal(0, 0.6, (1, 2, 2, 2))
    covariance = factor @ np.swapaxes(factor, -1, -2)
    posterior = FieldPosterior(mean, covariance)
    design = np.array([[1.0, 0.3], [0.2, 1.5]])
    counts = np.array([[0], [4]])
    map_prob = np.array([[0.3, 0.7], [0.9, 0.1]])
    result = pointwise_predictive(
        posterior, design, counts, np.ones((2, 1), bool), map_prob, 1.0
    )
    draws = 400_000
    for t in range(2):
        mixture = 0.0
        for k in range(2):
            m = design[t] @ mean[0, :, k]
            s = np.sqrt(design[t] @ covariance[0, k] @ design[t])
            eta = rng.normal(m, s, draws)
            mixture += (
                map_prob[t, k] * stats.poisson.pmf(counts[t, 0], np.exp(eta)).mean()
            )
        assert_allclose(result.log_predictive[t, 0], np.log(mixture), rtol=2e-3)


def test_fixed_fields_give_poisson_scores_and_bracketed_transforms():
    mean = np.array([[[0.2], [-0.4]]])
    posterior = FieldPosterior(mean, np.zeros((1, 1, 2, 2)))
    design = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    counts = np.array([[0], [2], [1]])
    target = np.array([[True], [True], [False]])
    result = pointwise_predictive(
        posterior, design, counts, target, np.ones((3, 1)), 0.4
    )
    rate = 0.4 * np.exp(design @ mean[0, :, 0])
    expected = stats.poisson.logpmf(counts[:, 0], rate)
    assert_allclose(result.log_predictive[:2, 0], expected[:2], rtol=1e-10)
    assert_allclose(result.plug_in_log_predictive[:2, 0], expected[:2], rtol=1e-10)
    low = stats.poisson.cdf(counts[:2, 0] - 1, rate[:2])
    high = stats.poisson.cdf(counts[:2, 0], rate[:2])
    assert np.all((result.pit[:2, 0] >= low) & (result.pit[:2, 0] <= high))
    assert np.isnan(result.log_predictive[2, 0]) and np.isnan(result.pit[2, 0])
    assert_allclose(result.log_rate_sd[:2, 0], 0.0, atol=1e-12)


def test_intervals_are_calibrated_at_unvisited_positions_under_the_prior():
    """Fields drawn from the prior: integrated intervals cover; fixed ones do not.

    About 12 counts per row, so field uncertainty dominates Poisson noise.
    """
    rng = np.random.default_rng(3)
    n_neurons, prior_sd, dt = 400, 1.0, 10.0
    precision = np.eye(4) / prior_sd**2
    weights = rng.normal(0, prior_sd, (n_neurons, 4, 1))
    # Training covers only the first quarter of the ring; the query is the rest.
    train = one_map_visits(weights, (rng.uniform(0, 0.15, 300),), dt, seed=4)
    query = one_map_visits(weights, (rng.uniform(0.4, 0.85, 30),), dt, seed=5)
    posterior = field_posterior(
        known_one_map(np.zeros_like(weights), dt), train, precision
    )
    result = pointwise_predictive(
        posterior,
        query.design[0],
        query.counts[0],
        np.ones(query.counts[0].shape, bool),
        np.ones((30, 1)),
        dt,
    )
    assert interval_coverage(result.pit) == pytest.approx(0.9, abs=0.03)
    assert interval_coverage(result.plug_in_pit) < 0.75
    assert np.nanmean(result.log_predictive) > np.nanmean(result.plug_in_log_predictive)
    # Uncertainty is larger away from the trained quarter.
    trained = pointwise_predictive(
        posterior,
        train.design[0][:30],
        train.counts[0][:30],
        np.ones((30, n_neurons), bool),
        np.ones((30, 1)),
        dt,
    )
    assert np.nanmedian(result.log_rate_sd) > 2 * np.nanmedian(trained.log_rate_sd)


def test_window_exposure_matches_summed_constant_rate_bins():
    posterior = FieldPosterior(np.array([[[0.3]]]), np.array([[[[0.2]]]]))
    design = np.ones((2, 1))
    window = pointwise_predictive(
        posterior,
        design,
        np.array([[3], [3]]),
        np.ones((2, 1), bool),
        np.ones((2, 1)),
        np.array([0.5, 2.0]),
    )
    single = pointwise_predictive(
        posterior,
        design[:1],
        np.array([[3]]),
        np.ones((1, 1), bool),
        np.ones((1, 1)),
        2.0,
    )
    assert_allclose(window.log_predictive[1], single.log_predictive[0], rtol=1e-12)
    assert window.log_predictive[0, 0] != pytest.approx(window.log_predictive[1, 0])


def test_interval_coverage_counts_central_transforms():
    pit = np.array([0.01, 0.05, 0.5, 0.95, 0.99, np.nan])
    assert interval_coverage(pit) == pytest.approx(3 / 5)
    assert np.isnan(interval_coverage(np.array([np.nan])))
