"""Independent numerical checks and behavioral contracts for fixed-K fields."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.exceptions import NotFittedError
from state_space_practice.multi_map_place_field import (
    _weighted_poisson_glm_newton,
    per_map_log_likelihoods,
    update_map_weights,
    weighted_poisson_derivatives,
    weighted_poisson_objective,
)
from state_space_practice.tests.oracles import enumerate_hmm_posterior
from state_space_practice.utils import hmm_filter, hmm_forward_backward, hmm_viterbi


@pytest.fixture
def tiny_hmm():
    rng = np.random.default_rng(10)
    pi = rng.dirichlet(np.ones(3))
    trans = rng.dirichlet(np.ones(3), size=3)
    ll = rng.normal(size=(6, 3))
    return rng, pi, trans, ll


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("zeros", [False, True])
def test_hmm_matches_independent_enumeration(tiny_hmm, stacked, zeros):
    rng, pi, trans, ll = tiny_hmm
    if stacked:
        trans = rng.dirichlet(np.ones(3), size=(5, 3))
    if zeros:
        pi[1] = 0
        pi /= pi.sum()
        trans[..., 0, 2] = 0
        trans /= trans.sum(-1, keepdims=True)
    reference = enumerate_hmm_posterior(pi, trans, ll)
    result = hmm_forward_backward(pi, trans, ll)
    for name in result._fields:
        assert_allclose(getattr(result, name), reference[name], rtol=1e-10, atol=1e-12)
    assert_allclose(result.pairwise_prob.sum(2), result.smoothed_prob[:-1], atol=1e-12)
    assert_allclose(result.pairwise_prob.sum(1), result.smoothed_prob[1:], atol=1e-12)
    filtered, evidence = hmm_filter(pi, trans, ll)
    np.testing.assert_array_equal(filtered, result.filtered_prob)
    np.testing.assert_array_equal(evidence, result.log_likelihood)
    if not stacked:
        assert reference["viterbi_score_gap"] > 1e-6
        np.testing.assert_array_equal(hmm_viterbi(pi, trans, ll), reference["viterbi"])
    if zeros:
        assert np.all(np.asarray(result.pairwise_prob)[:, 0, 2] == 0)
        assert result.smoothed_prob[0, 1] == 0


def test_hmm_constant_emissions_single_bin_impossible_and_gradients():
    pi = jnp.array([1.0, 0.0, 0.0])
    trans = jnp.array([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 1.0]])
    ll = jnp.zeros((5, 3))
    reference = np.stack(
        [np.asarray(pi) @ np.linalg.matrix_power(trans, t) for t in range(5)]
    )
    assert_allclose(
        hmm_forward_backward(pi, trans, ll).smoothed_prob, reference, atol=1e-12
    )
    derivative = jax.grad(lambda x: hmm_filter(pi, trans, x)[1])(ll)
    assert_allclose(derivative, reference, atol=1e-12)
    single = hmm_forward_backward(pi, np.empty((0, 3, 3)), np.array([[1.0, 2.0, 3.0]]))
    assert_allclose(single.smoothed_prob[0], pi)
    assert single.log_likelihood == 1
    impossible = hmm_forward_backward(pi, trans, np.full((1, 3), -np.inf))
    assert np.isnan(impossible.smoothed_prob).all()
    assert not np.isfinite(impossible.log_likelihood)
    with pytest.raises(ValueError, match="T-1"):
        hmm_filter(pi, np.broadcast_to(trans, (5, 3, 3)), ll)


def test_hmm_positive_parameter_gradients_match_finite_difference(tiny_hmm):
    _, pi, transition, ll = tiny_hmm

    def score(x):
        p = jax.nn.softmax(x[:3])
        t = jax.nn.softmax(x[3:].reshape(3, 3), axis=1)
        return hmm_filter(p, t, ll)[1]

    x = jnp.asarray(np.r_[np.log(pi), np.log(transition).ravel()])
    gradient = np.asarray(jax.grad(score)(x))
    finite = np.array(
        [
            (float(score(x.at[i].add(1e-5))) - float(score(x.at[i].add(-1e-5)))) / 2e-5
            for i in range(len(x))
        ]
    )
    assert_allclose(gradient, finite, rtol=1e-6, atol=1e-9)


@pytest.fixture
def glm_problem():
    rng = np.random.default_rng(13)
    z = np.c_[np.ones(80), rng.normal(size=(80, 2))]
    w = np.array([1.5, 0.2, -0.4])
    dt = 0.15
    y = rng.poisson(np.exp(z @ w) * dt).astype(float)
    gamma = rng.uniform(size=80)
    gamma[::7] = 0
    penalty = np.diag([0.1, 0.8, 0.5])
    return z, y, gamma, penalty, dt


@pytest.mark.parametrize("log_rate", [0.0, 40.0, -800.0])
def test_glm_objective_gradient_curvature_independent_and_extreme(log_rate):
    z = np.array([[1.0, 0.2], [1.0, -0.3], [1.0, 0.5]])
    w = np.array([log_rate, 0.1])
    y, gamma, p, dt = (
        np.array([3.0, 0.0, 2.0]),
        np.array([0.7, 0.0, 0.2]),
        np.diag([0.2, 0.8]),
        0.02,
    )
    eta = z @ w + np.log(dt)
    mu = np.exp(eta)
    expected = np.sum(gamma * (mu - y * eta)) + 0.5 * w @ p @ w
    grad = z.T @ (gamma * (mu - y)) + p @ w
    hess = z.T @ ((gamma * mu)[:, None] * z) + p
    args = tuple(map(jnp.asarray, (z, y, gamma, p))) + (dt,)
    assert_allclose(weighted_poisson_objective(w, *args), expected, rtol=1e-12)
    g, h = weighted_poisson_derivatives(w, *args)
    assert_allclose(g, grad, rtol=1e-12)
    assert_allclose(h, hess, rtol=1e-12)
    assert_allclose(jax.grad(weighted_poisson_objective)(w, *args), grad, rtol=1e-12)
    assert_allclose(jax.hessian(weighted_poisson_objective)(w, *args), hess, rtol=1e-12)
    # Independent centered differences of gradient, no autodiff reference.
    step = 1e-4
    columns = []
    for i in range(2):
        delta = np.eye(2)[i] * step

        def numpy_grad(v):
            return z.T @ (gamma * (np.exp(z @ v) * dt - y)) + p @ v

        columns.append((numpy_grad(w + delta) - numpy_grad(w - delta)) / (2 * step))
    assert_allclose(h, np.stack(columns, axis=1), rtol=2e-8, atol=1e-9)


def test_weighted_glm_matches_scipy_and_zero_responsibilities(glm_problem):
    z, y, gamma, p, dt = glm_problem

    def objective(w):
        eta = z @ w + np.log(dt)
        return np.sum(gamma * (np.exp(eta) - y * eta)) + 0.5 * w @ p @ w

    def gradient(w):
        return z.T @ (gamma * (np.exp(z @ w) * dt - y)) + p @ w

    ref = minimize(
        objective, np.zeros(3), jac=gradient, method="BFGS", options={"gtol": 1e-9}
    )
    assert np.max(np.abs(gradient(ref.x))) < 1e-6
    args = tuple(map(jnp.asarray, (z, y, gamma, p, np.zeros(3)))) + (dt,)
    result = _weighted_poisson_glm_newton(*args)
    assert result.converged
    assert_allclose(result.weights, ref.x, atol=1e-7)
    changed = y.copy()
    changed[gamma == 0] = 1e20
    result2 = _weighted_poisson_glm_newton(
        jnp.asarray(z), jnp.asarray(changed), *args[2:]
    )
    assert_allclose(result2.weights, result.weights, atol=1e-12)
    # Overflow trials have inf loss and cannot alter the exact objective.
    overflow_w = np.array([1000.0, 0.0, 0.0])
    assert np.isinf(weighted_poisson_objective(overflow_w, *args[:4], dt))
    finite = _weighted_poisson_glm_newton(
        *args[:4], jnp.array([30.0, 0.0, 0.0]), dt, max_iter=80
    )
    assert finite.converged
    assert_allclose(finite.weights, ref.x, atol=1e-7)


def test_batched_likelihood_matches_scipy_and_underflow():
    rng = np.random.default_rng(2)
    z, w = rng.normal(size=(19, 3)), rng.normal(size=(7, 3, 2))
    y = rng.poisson(0.5, size=(19, 7))
    mu = np.exp(np.einsum("tb,nbk->tnk", z, w)) * 0.02
    ref = poisson.logpmf(y[:, :, None], mu).sum(1)
    for time_batch, neuron_batch in [(1, 1), (7, 3), (64, 64)]:
        result = per_map_log_likelihoods(
            z, y, w, 0.02, batch_size=time_batch, neuron_batch_size=neuron_batch
        )
        assert_allclose(result, ref, rtol=1e-12, atol=1e-12)
    assert_allclose(
        per_map_log_likelihoods(
            np.ones((1, 1)), np.array([[2]]), np.array([[[-800.0]]]), 1.0
        ),
        [[-1600 - np.log(2)]],
    )


@pytest.mark.slow
def test_k1_matches_independent_optimizer_and_aggregation(glm_problem, caplog):
    z, y, _, p, dt = glm_problem
    # Repeat complete design rows, exercising exact weighted-exposure aggregation.
    z, y = np.repeat(z[:15], 6, axis=0), np.tile(y[:15], 6)[:, None]
    model = MultiMapPlaceFieldModel(1, dt, penalty=p).fit(z, y, max_iter=3)

    def objective(w):
        mu = np.exp(z @ w) * dt
        return np.sum(mu - y[:, 0] * (z @ w + np.log(dt))) + 0.5 * w @ p @ w

    def jac(w):
        return z.T @ (np.exp(z @ w) * dt - y[:, 0]) + p @ w

    ref = minimize(
        objective, np.zeros(3), jac=jac, method="BFGS", options={"gtol": 1e-9}
    )
    assert_allclose(model.weights_[0, :, 0], ref.x, atol=1e-6)
    assert_allclose(
        model.score(z, y),
        poisson.logpmf(y[:, 0], np.exp(z @ ref.x) * dt).sum(),
        atol=1e-9,
    )
    assert_allclose(model.score(z, y), model.log_likelihood_, atol=1e-12)
    assert np.all(model.smoothed_map_prob_ == 1)
    assert_allclose(model.switch_probability_, 0.0, atol=1e-15)
    assert np.all(model.viterbi_path() == 0)
    assert "rolling back" not in caplog.text  # run_em pops any decrease


@pytest.mark.slow
def test_two_maps_recovery_em_objective_and_label_order(caplog):
    rng = np.random.default_rng(42)
    z = np.tile(np.eye(3), (400, 1))
    states = np.repeat([0, 1, 0], 400)
    weights = np.log(
        np.array(
            [
                [[12.0, 1.0], [1.0, 14.0], [8.0, 2.0]],
                [[1.0, 13.0], [10.0, 1.0], [2.0, 9.0]],
            ]
        )
    )
    means = np.exp(np.einsum("tb,nbk->tnk", z, weights)) * 0.2
    y = rng.poisson(means[np.arange(1200), :, states])
    model = MultiMapPlaceFieldModel(2, 0.2, penalty=0.1, init_window_bins=100).fit(
        z, y, max_iter=30
    )
    path = np.asarray(model.viterbi_path())
    accuracy = max(np.mean(path == states), np.mean(1 - path == states))
    assert accuracy > 0.97
    assert model.smoothed_map_prob_.sum(0)[0] >= model.smoothed_map_prob_.sum(0)[1]
    assert "rolling back" not in caplog.text  # run_em pops any decrease
    k1 = MultiMapPlaceFieldModel(1, 0.2, penalty=0.1).fit(z, y, max_iter=3)
    assert model.log_likelihood_ > k1.log_likelihood_ + 100


def test_validation_and_fitted_state():
    model = MultiMapPlaceFieldModel(1, 0.02)
    with pytest.raises(NotFittedError):
        _ = model.weights_
    with pytest.raises(NotFittedError, match="Call model.fit"):
        model.score(np.ones((2, 1)), np.zeros((2, 1)))
    with pytest.raises(NotFittedError, match="Call model.fit"):
        model.predict_rate_map(np.ones((2, 1)))
    with pytest.raises(NotFittedError, match="Call model.fit"):
        model.viterbi_path()
    with pytest.raises(ValueError):
        model.fit(np.ones((2, 1)), np.zeros((3, 1)))
    with pytest.raises(ValueError):
        model.fit(np.ones((2, 1)), np.array([[-1.0], [0.0]]))
    with pytest.raises(ValueError):
        MultiMapPlaceFieldModel(0, 0.02)
    with pytest.raises(ValueError):
        MultiMapPlaceFieldModel(1, 0.02, penalty=[[1, 2], [0, 1]]).fit(
            np.ones((2, 2)), np.zeros((2, 1))
        )
    with pytest.raises(ValueError, match="sum to one"):
        MultiMapPlaceFieldModel(2, 0.02).fit(
            np.ones((2, 1)),
            np.zeros((2, 1)),
            initial_responsibilities=np.full((2, 2), 0.8),
        )
    known = MultiMapPlaceFieldModel.from_parameters(
        np.zeros((1, 1, 1)), [[1]], [1], 0.02
    )
    with pytest.raises(NotFittedError):
        known.viterbi_path()
    with pytest.raises(ValueError):
        known.fit(np.ones((2, 2)), np.zeros((2, 1)))


def test_map_neuron_and_basis_relabeling(tiny_hmm):
    rng, pi, transition, _ = tiny_hmm
    z, weights = rng.normal(size=(10, 3)), rng.normal(size=(4, 3, 3))
    y = rng.poisson(0.5, size=(10, 4))
    original = MultiMapPlaceFieldModel.from_parameters(
        weights, transition, pi, 0.1
    ).predict_map_posterior(z, y)
    perm = [2, 0, 1]
    relabeled = MultiMapPlaceFieldModel.from_parameters(
        weights[:, :, perm], transition[perm][:, perm], pi[perm], 0.1
    ).predict_map_posterior(z, y)
    assert_allclose(original.log_likelihood, relabeled.log_likelihood, atol=1e-12)
    assert_allclose(
        original.smoothed_prob[:, perm], relabeled.smoothed_prob, atol=1e-12
    )
    assert_allclose(
        original.filtered_prob[:, perm], relabeled.filtered_prob, atol=1e-12
    )
    assert_allclose(
        original.pairwise_prob[:, perm][:, :, perm], relabeled.pairwise_prob, atol=1e-12
    )
    wrong = MultiMapPlaceFieldModel.from_parameters(
        weights[:, :, perm], transition, pi, 0.1
    ).score(z, y)
    assert abs(wrong - float(original.log_likelihood)) > 1e-3
    neuron_perm = [3, 1, 0, 2]
    neuron_result = MultiMapPlaceFieldModel.from_parameters(
        weights[neuron_perm], transition, pi, 0.1
    ).predict_map_posterior(z, y[:, neuron_perm])
    matrix = rng.normal(size=(3, 3)) + 3 * np.eye(3)
    changed_w = np.stack(
        [np.linalg.solve(matrix, weights[:, :, k].T).T for k in range(3)], axis=-1
    )
    changed = MultiMapPlaceFieldModel.from_parameters(
        changed_w, transition, pi, 0.1
    ).predict_map_posterior(z @ matrix, y)
    for result in (neuron_result, changed):
        for name in original._fields:
            assert_allclose(getattr(result, name), getattr(original, name), atol=1e-11)


def test_glm_batches_and_repeated_design_aggregation(glm_problem):
    z, y, gamma, p, dt = map(jnp.asarray, glm_problem)
    counts = jnp.stack([y, y + 1, y + 2], axis=1)
    responsibilities = jnp.stack([gamma, 1 - gamma], axis=1)
    start = jnp.zeros((3, 3, 2))
    one = update_map_weights(
        z, counts, responsibilities, p, start, float(dt), neuron_batch_size=1
    )
    many = update_map_weights(
        z, counts, responsibilities, p, start, float(dt), neuron_batch_size=2
    )
    assert np.all(one.converged)
    assert_allclose(one.weights, many.weights, atol=1e-10)
    # Independently combine exact repeated design rows with weighted exposure.
    zr = np.repeat(np.asarray(z[:8]), 5, axis=0)
    yr = np.asarray(y[:40])
    gr = np.asarray(gamma[:40])
    exposure = gr.reshape(8, 5).sum(1)
    averages = (gr * yr).reshape(8, 5).sum(1) / exposure
    w = np.array([1.0, 0.2, -0.1])
    dense = weighted_poisson_objective(w, zr, yr, gr, p, float(dt))
    aggregate = weighted_poisson_objective(w, z[:8], averages, exposure, p, float(dt))
    assert_allclose(dense, aggregate, atol=1e-12)
    for a, b in zip(
        weighted_poisson_derivatives(w, zr, yr, gr, p, float(dt)),
        weighted_poisson_derivatives(w, z[:8], averages, exposure, p, float(dt)),
    ):
        assert_allclose(a, b, atol=1e-12)


def test_continuation_score_matches_unsplit_sequence_and_identical_maps(tiny_hmm):
    rng, pi, transition, _ = tiny_hmm
    z = rng.normal(size=(8, 2))
    weights = rng.normal(size=(2, 2, 3))
    y = rng.poisson(0.5, size=(8, 2))
    model = MultiMapPlaceFieldModel.from_parameters(weights, transition, pi, 0.1)
    first = model.predict_map_posterior(z[:3], y[:3])
    second_score = model.score(
        z[3:], y[3:], initial_probs=first.filtered_prob[-1] @ transition
    )
    assert_allclose(
        float(first.log_likelihood) + second_score, model.score(z, y), atol=1e-12
    )
    same_weights = np.repeat(weights[:, :, :1], 3, axis=2)
    neutral = MultiMapPlaceFieldModel.from_parameters(
        same_weights, transition, pi, 0.1
    ).predict_map_posterior(z, y)
    reference = np.stack(
        [pi @ np.linalg.matrix_power(transition, t) for t in range(len(z))]
    )
    assert_allclose(neutral.smoothed_prob, reference, atol=1e-12)
    # Informative fields change assignments; guards the identical-field control.
    assert (
        np.max(np.abs(model.predict_map_posterior(z, y).smoothed_prob - reference))
        > 0.01
    )
    assert np.isfinite(
        hmm_filter([1.0, 0.0], [[0.9, 0.1], [0.2, 0.8]], [[0.0, 1.0]])[1]
    )


@pytest.mark.slow
def test_refit_failure_restores_previous_fitted_state(glm_problem, monkeypatch):
    from state_space_practice import multi_map_place_field as module

    z, y, _, p, dt = glm_problem
    model = MultiMapPlaceFieldModel(1, dt, penalty=p).fit(z, y[:, None], max_iter=2)
    old_weights = np.asarray(model.weights_).copy()
    old_prob = np.asarray(model.smoothed_map_prob_).copy()
    old_history = model.log_likelihood_history_.copy()

    def fail(*args, **kwargs):
        raise RuntimeError("injected solve failure")

    monkeypatch.setattr(module, "update_map_weights", fail)
    with pytest.raises(RuntimeError, match="injected solve failure"):
        model.fit(z, (y + 2)[:, None], max_iter=2)
    np.testing.assert_array_equal(model.weights_, old_weights)
    np.testing.assert_array_equal(model.smoothed_map_prob_, old_prob)
    assert model.log_likelihood_history_ == old_history


@pytest.mark.slow
def test_low_occupancy_and_transition_prior(glm_problem, caplog, monkeypatch):
    from state_space_practice import multi_map_place_field as module

    z, y, _, p, dt = glm_problem
    gamma = np.ones((len(z), 2)) * np.array([1 - 1e-6, 1e-6])
    model = MultiMapPlaceFieldModel(2, dt, penalty=p, transition_pseudocount=2.0)
    initialization, candidates, emission_weights = [], [], []
    initialize = model._initialize_parameters
    update = module.update_map_weights
    emissions = model._emissions

    def record_initialization(*args, **kwargs):
        initialize(*args, **kwargs)
        initialization.append(np.asarray(model.weights_).copy())

    kept = []

    def record_candidate(*args, **kwargs):
        result = update(*args, **kwargs)
        candidates.append(np.asarray(result.weights).copy())
        kept.append(np.asarray(args[2]).sum(0) >= z.shape[1] + 1)
        # Report every solve as stalled: only refit maps may keep the flag.
        return result._replace(stalled=jnp.ones_like(result.stalled))

    def record_emissions(*args, **kwargs):
        emission_weights.append(np.asarray(model.weights_).copy())
        return emissions(*args, **kwargs)

    monkeypatch.setattr(model, "_initialize_parameters", record_initialization)
    monkeypatch.setattr(module, "update_map_weights", record_candidate)
    monkeypatch.setattr(model, "_emissions", record_emissions)
    model.fit(z, y[:, None], initial_responsibilities=gamma, max_iter=2)
    # The real Newton solve proposes an update; the occupancy gate rejects it.
    assert np.max(np.abs(candidates[0][:, :, 1] - initialization[0][:, :, 1])) > 1e-3
    np.testing.assert_array_equal(
        emission_weights[0][:, :, 1], initialization[0][:, :, 1]
    )
    assert (
        np.max(np.abs(emission_weights[0][:, :, 0] - initialization[0][:, :, 0])) > 1e-3
    )
    assert_allclose(emission_weights[0][:, :, 0], candidates[0][:, :, 0], atol=1e-12)
    assert "Low occupancy" in caplog.text
    assert not kept[-1].all()
    assert_array_equal(
        model.glm_stalled_, np.broadcast_to(kept[-1], model.glm_stalled_.shape)
    )
    assert np.all(np.diag(model.transition_matrix_) > 0)
    assert np.all(np.isfinite(model.weights_))
    assert "rolling back" not in caplog.text  # run_em pops any decrease


def test_indexed_emissions_match_dense_and_scipy_with_batch_remainders():
    from state_space_practice.multi_map_place_field import (
        indexed_per_map_log_likelihoods,
    )

    rng = np.random.default_rng(93)
    grid = rng.normal(size=(6, 3))
    indices = np.array([0, 3, 2, 5, 3, 1, 0, 1, 4, 5, 1, 2, 0, 3, 3, 0, 5])
    weights = rng.normal(size=(7, 3, 2))
    counts = rng.poisson(0.3, size=(len(indices), 7))
    expected = poisson.logpmf(
        counts[:, :, None],
        np.exp(np.einsum("tb,nbk->tnk", grid[indices], weights)) * 0.02,
    ).sum(1)
    for time_batch, neuron_batch in ((1, 1), (5, 3), (64, 64)):
        actual = indexed_per_map_log_likelihoods(
            grid,
            indices,
            counts,
            weights,
            0.02,
            batch_size=time_batch,
            neuron_batch_size=neuron_batch,
        )
        dense = per_map_log_likelihoods(
            grid[indices],
            counts,
            weights,
            0.02,
            batch_size=time_batch,
            neuron_batch_size=neuron_batch,
        )
        assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        assert_allclose(actual, dense, atol=1e-12, rtol=1e-12)


def test_indexed_emissions_ignore_unvisited_rates_and_have_correct_gradients():
    from state_space_practice.multi_map_place_field import (
        indexed_per_map_log_likelihoods,
    )

    grid = jnp.array([[1.0, 0.0], [1.0, 1000.0], [1.0, 0.2]])
    indices = jnp.array([0, 2, 0, 2])
    y = jnp.array([[1.0], [0.0], [0.0], [2.0]])
    w = jnp.array([[[1.0], [1.0]]])

    def indexed(weights):
        return indexed_per_map_log_likelihoods(grid, indices, y, weights, 0.02).sum()

    def dense(weights):
        return per_map_log_likelihoods(grid[indices], y, weights, 0.02).sum()

    assert_allclose(indexed(w), dense(w), atol=1e-12)
    assert_allclose(jax.grad(indexed)(w), jax.grad(dense)(w), atol=1e-12)
    assert_allclose(jax.hessian(indexed)(w), jax.hessian(dense)(w), atol=1e-12)
    assert_allclose(
        indexed_per_map_log_likelihoods(
            jnp.ones((1, 1)),
            jnp.array([0]),
            jnp.array([[2]]),
            jnp.array([[[-800.0]]]),
            1.0,
        ),
        [[-1600 - np.log(2)]],
    )
    with pytest.raises(ValueError):
        indexed_per_map_log_likelihoods(grid, indices.astype(float), y, w, 0.02)
    # Invalid IDs must fail loudly instead of JAX's usual clamped gather.
    assert not np.isfinite(
        indexed_per_map_log_likelihoods(grid, jnp.array([0, -1, 0, 2]), y, w, 0.02)
    ).all()


@pytest.mark.slow
def test_cached_em_parity_and_refit_refresh():
    rng = np.random.default_rng(94)
    z = np.tile(np.eye(3), (100, 1))
    y = rng.poisson(0.2, size=(300, 2))
    gamma = np.tile([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]], (100, 1))
    cached = MultiMapPlaceFieldModel(
        2, 0.1, penalty=0.2, cache_spatial_design=True
    ).fit(z, y, initial_responsibilities=gamma, max_iter=4)
    dense = MultiMapPlaceFieldModel(
        2, 0.1, penalty=0.2, cache_spatial_design=False
    ).fit(z, y, initial_responsibilities=gamma, max_iter=4)
    assert_allclose(cached.weights_, dense.weights_, atol=1e-8)
    assert_allclose(
        cached.log_likelihood_history_, dense.log_likelihood_history_, atol=1e-8
    )
    assert_allclose(cached.smoothed_map_prob_, dense.smoothed_map_prob_, atol=1e-8)
    before = cached.score(z, y)
    cached.fit(z, y + 2, initial_responsibilities=gamma, max_iter=4)
    assert abs(before - cached.score(z, y)) > 1.0
    assert_allclose(cached.score(z, y), per_map_score(cached, z, y), atol=1e-10)


def per_map_score(model, z, y):
    return float(
        hmm_filter(
            model.init_map_prob_,
            model.transition_matrix_,
            per_map_log_likelihoods(z, y, model.weights_, model.dt),
        )[1]
    )
