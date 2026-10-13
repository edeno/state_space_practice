"""Independent population-state calibration and stationary spatial-fit checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel, PlaceFieldModel
from state_space_practice.place_field_model import evaluate_basis
from state_space_practice.simulate.multi_map_evaluation import field_center_support
from state_space_practice.simulate_data import (
    gaussian_place_field_rate,
    simulate_2d_moving_place_field,
    simulate_multi_map_session,
)
from state_space_practice.utils import find_permutation


def test_field_support_distinguishes_unvisited_map_from_pooled_coverage():
    position = np.repeat([[0, 0], [10, 0], [0, 0], [10, 0]], 2, axis=0)
    states = np.repeat([0, 1, 0, 1], 2)
    seconds, visits = field_center_support(position, states, np.zeros((1, 2, 2)), 1, 1)
    assert_allclose(seconds, [[4, 0]])
    np.testing.assert_array_equal(visits, [[2, 0]])
    assert np.count_nonzero(np.linalg.norm(position, axis=1) < 1) == 4


@pytest.mark.slow
def test_spline_population_recovers_states_and_supported_gaussian_fields():
    session = simulate_multi_map_session(
        n_neurons=8,
        total_time=300.0,
        dt=0.02,
        dwell_time=20.0,
        map_separation=1.0,
        rng=np.random.default_rng(0),
    )
    model = MultiMapPlaceFieldModel(2, session["dt"]).fit(
        session["design_matrix"], session["spikes"], max_iter=50
    )
    path = np.asarray(model.viterbi_path())
    permutation = np.asarray(find_permutation(session["states"], path))
    assert np.mean(np.argsort(permutation)[path] == session["states"]) >= 0.95
    assert_allclose(
        np.diag(model.transition_matrix_)[permutation],
        np.diag(session["transition_matrix"]),
        atol=0.02,
    )
    assert np.all(np.diff(model.smoothed_map_prob_.sum(0)) <= 0)
    x, y = np.meshgrid(np.linspace(0, 80, 20), np.linspace(0, 80, 20), indexing="ij")
    grid = np.column_stack([x.ravel(), y.ravel()])
    prediction = np.asarray(
        model.predict_rate_map(evaluate_basis(grid, session["basis_info"]))
    )
    prediction = prediction[:, :, permutation]
    truth = np.stack(
        [
            gaussian_place_field_rate(grid, session["centers"][:, :, k], 30, 1, 10)
            for k in range(2)
        ],
        axis=-1,
    )
    correlation = np.array(
        [
            [np.corrcoef(prediction[:, n, k], truth[:, n, k])[0, 1] for k in range(2)]
            for n in range(8)
        ]
    )
    seconds, visits = field_center_support(
        session["position"], session["states"], session["centers"], session["dt"], 10
    )
    # Declared evaluator-only screen: >=1 second and >=2 separated passes within sigma.
    supported = (seconds >= 1.0) & (visits >= 2)
    assert np.all(supported.sum(0) >= 5)  # recovery cannot pass on an empty subset
    assert supported.sum() == 13
    assert np.all(correlation[supported] >= 0.9)
    # Pooled occupancy cannot confer support on the unvisited map's fields.
    assert not np.any(supported[[3, 5, 7], 0])
    assert np.all(visits[[3, 5], 0] == 0)


@pytest.fixture(scope="module")
def stationary_spatial_session():
    return simulate_2d_moving_place_field(
        total_time=30.0,
        dt=0.02,
        arena_size=80.0,
        peak_rate=25.0,
        background_rate=1.0,
        drift_speed=0.0,
        n_interior_knots=3,
        rng=np.random.default_rng(42),
    )


@pytest.mark.slow
def test_stationary_spline_fit_matches_legacy_glm_and_independent_optimizer(
    stationary_spatial_session,
):
    session = stationary_spatial_session
    z, y, dt = session["design_matrix"], session["spikes"], session["dt"]
    model = MultiMapPlaceFieldModel(1, dt, penalty=1.0).fit(
        z, y[:, None], max_iter=3, max_newton_iter=15
    )
    legacy = PlaceFieldModel(dt=dt, n_interior_knots=3)
    legacy.n_basis_per_neuron = z.shape[1]
    reference, _ = legacy._fit_stationary_glm(z, y, prior_precision=1.0)

    def objective(w):
        eta = z @ w + np.log(dt)
        return np.sum(np.exp(eta) - y * eta) + 0.5 * w @ w

    def gradient(w):
        return z.T @ (np.exp(z @ w) * dt - y) + w

    independent = minimize(
        objective,
        np.zeros(z.shape[1]),
        jac=gradient,
        method="L-BFGS-B",
        options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 1000},
    )
    assert independent.success
    weights = np.asarray(model.weights_[0, :, 0])
    # This comparison is restricted to ordinary rates where clipping is inactive.
    assert np.max(z @ np.asarray(reference) + np.log(dt)) < legacy._max_log_count
    assert_allclose(weights, reference, rtol=1e-6, atol=1e-8)
    assert_allclose(weights, independent.x, atol=1e-4, rtol=0)
    assert_allclose(
        model.log_likelihood_,
        poisson.logpmf(y, np.exp(z @ weights) * dt).sum(),
        atol=1e-10,
        rtol=1e-12,
    )
    assert model.n_free_params == z.shape[1]


@pytest.mark.slow
def test_graph_spatial_fit_and_physical_rates_match_independent_reference():
    pytest.importorskip("neurospatial")
    from state_space_practice.graph_place_field import graph_design_matrix
    from state_space_practice.simulate.multi_map import (
        ScenarioConfig,
        make_complex_geometry,
    )
    from state_space_practice.simulate.multi_map import (
        simulate_multi_map_session as simulate_graph_session,
    )

    geometry = make_complex_geometry(rank=6)
    session = simulate_graph_session(
        ScenarioConfig(n_neurons=2, n_time=2000), geometry=geometry
    )
    observations = session.observations
    design, valid = graph_design_matrix(
        geometry.env, geometry.basis, observations.time, observations.position
    )
    assert np.all(valid)  # pass the original contiguous interval; no row compression
    design = np.asarray(design)
    grid = geometry.basis.eigvecs
    rng = np.random.default_rng(650)
    constant = np.linalg.lstsq(grid, np.ones(len(grid)), rcond=None)[0]
    weights = np.log(15) * constant + rng.normal(0, 2, (2, 6))
    grid_rates = np.exp(grid @ weights.T)
    assert np.ptp(grid_rates) > 5
    counts = rng.poisson(np.exp(design @ weights.T) * observations.dt)
    known = MultiMapPlaceFieldModel.from_parameters(
        weights[:, :, None], [[1]], [1], observations.dt
    )
    assert_allclose(known.predict_rate_map(grid)[:, :, 0], grid_rates, atol=1e-12)
    assert_allclose(
        known.score(design, counts),
        poisson.logpmf(counts, np.exp(design @ weights.T) * observations.dt).sum(),
        atol=1e-10,
    )
    penalty = np.diag(0.3 + 0.2 * geometry.basis.eigvals)
    model = MultiMapPlaceFieldModel(1, observations.dt, penalty=penalty).fit(
        design, counts, max_iter=3
    )
    reference = []
    for neuron in range(2):

        def objective(w, neuron=neuron):
            eta = design @ w + np.log(observations.dt)
            return np.sum(np.exp(eta) - counts[:, neuron] * eta) + 0.5 * w @ penalty @ w

        def gradient(w, neuron=neuron):
            return (
                design.T @ (np.exp(design @ w) * observations.dt - counts[:, neuron])
                + penalty @ w
            )

        optimum = minimize(
            objective,
            np.zeros(6),
            jac=gradient,
            method="L-BFGS-B",
            options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 1000},
        )
        assert optimum.success
        reference.append(optimum.x)
    reference = np.asarray(reference)
    assert_allclose(model.weights_[:, :, 0], reference, atol=1e-5, rtol=0)
    assert_allclose(
        model.predict_rate_map(grid)[:, :, 0], np.exp(grid @ reference.T), rtol=1e-5
    )
    assert_allclose(
        model.log_likelihood_,
        poisson.logpmf(counts, np.exp(design @ reference.T) * observations.dt).sum(),
        atol=1e-6,
    )


@pytest.fixture(scope="module")
def matched_population_posteriors():
    """Known-parameter diagnostic: 20 independent, moderately informative sessions."""
    dt, n_time = 0.02, 3000  # 60 seconds in each independent recording
    weights = np.random.default_rng(620).normal(0, 0.3, (6, 3, 2))
    weights[:, 0, :] += np.log(8.0)
    transition = np.array([[0.98, 0.02], [0.025, 0.975]])
    model = MultiMapPlaceFieldModel.from_parameters(weights, transition, [0.5, 0.5], dt)
    posteriors, states = [], []
    for seed in range(630, 650):
        rng = np.random.default_rng(seed)
        design = np.column_stack([np.ones(n_time), rng.uniform(-1, 1, (n_time, 2))])
        path = np.empty(n_time, dtype=int)
        path[0] = rng.integers(2)
        for t, draw in enumerate(rng.random(n_time - 1), start=1):
            path[t] = int(draw >= transition[path[t - 1], 0])
        rates = np.exp(np.einsum("tb,nbk->tnk", design, weights))
        counts = rng.poisson(rates[np.arange(n_time), :, path] * dt)
        posterior = model.predict_map_posterior(design, counts)
        posteriors.append(np.asarray(posterior.smoothed_prob[:, 1]))
        states.append(path)
    return np.concatenate(posteriors), np.concatenate(states)


def reliability_errors(probabilities, states):
    bins = np.minimum((probabilities * 10).astype(int), 9)
    errors, counts = [], []
    for index in range(10):
        selected = bins == index
        count = selected.sum()
        if count >= 200:
            errors.append(abs(states[selected].mean() - probabilities[selected].mean()))
            counts.append(count)
    return np.asarray(errors), np.asarray(counts)


@pytest.mark.slow
def test_known_parameter_smoothed_states_are_calibrated_with_power_control(
    matched_population_posteriors,
):
    probabilities, states = matched_population_posteriors
    errors, counts = reliability_errors(probabilities, states)
    # All deciles are exercised; confidence is not inferred from correlated-bin CIs.
    assert len(counts) == 10
    assert np.all(counts >= 200)
    assert np.max(errors) < 0.05
    overconfident = probabilities**3 / (probabilities**3 + (1 - probabilities) ** 3)
    negative_errors, negative_counts = reliability_errors(overconfident, states)
    assert len(negative_counts) == 10
    assert np.max(negative_errors) > 0.1
