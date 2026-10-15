"""Static population-map fitting, selection, and behavioral analysis API checks."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from numpy.testing import assert_allclose

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.exceptions import NonFiniteLikelihoodError, NotFittedError
from state_space_practice.multi_map_place_field import (
    _transition_matrix_map_estimate,
    circular_shift_null,
    covariate_by_map,
    fit_over_n_maps,
    kmeans_map_initialization,
    lagged_correlation,
    select_n_maps,
    switch_probability,
    tensor_spline_difference_penalty,
)


@pytest.fixture
def population():
    rng = np.random.default_rng(51)
    z = np.eye(3)[rng.integers(3, size=2400)]
    states = (np.arange(len(z)) // 200) % 2
    rates = np.array(
        [
            [[22, 1], [2, 19], [3, 6]],
            [[1, 24], [20, 2], [5, 3]],
            [[16, 2], [4, 23], [2, 4]],
            [[2, 17], [24, 1], [4, 2]],
        ]
    )
    rates_at_position = np.einsum("tb,nbk->tnk", z, rates)
    y = rng.poisson(rates_at_position[np.arange(len(z)), :, states] * 0.1)
    return z, y


def test_spline_penalty_preserves_affine_fields_and_penalizes_curvature():
    n = 6
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    penalty = tensor_spline_difference_penalty(n)
    ramp = (2 * x + 3 * y + 1).ravel()
    bump = np.exp(-((x - 2) ** 2 + (y - 3) ** 2)).ravel()
    assert_allclose(ramp @ penalty @ ramp, 0, atol=1e-10)
    assert bump @ penalty @ bump > 1
    assert_allclose(penalty, penalty.T)
    assert np.linalg.eigvalsh(penalty).min() > -1e-12
    transposed = bump.reshape(n, n).T.ravel()
    assert_allclose(bump @ penalty @ bump, transposed @ penalty @ transposed)
    with pytest.raises(ValueError):
        tensor_spline_difference_penalty(n, order=n)


def test_behavior_helpers_alignment_null_and_weighted_moments():
    pairwise = np.array([[[0.4, 0.1], [0.2, 0.3]], [[0.1, 0.4], [0.3, 0.2]]])
    assert_allclose(switch_probability(pairwise), [0.3, 0.7])
    rng = np.random.default_rng(52)
    x = rng.normal(size=2000)
    lags, correlations = lagged_correlation(x, np.roll(x, 3), 5)
    assert lags[np.nanargmax(correlations)] == 3
    assert correlations.max() > 0.999
    null = circular_shift_null(x, np.roll(x, 3), 100, rng, 50)
    assert abs(null.mean()) < 0.03
    assert np.max(null) < 0.15
    mean, std = covariate_by_map([[1, 0, 0], [0.5, 0.5, 0], [0, 1, 0]], [0, 2, 4])
    assert_allclose(mean[:2], [2 / 3, 10 / 3])
    assert_allclose(std[:2], np.sqrt([8 / 9, 8 / 9]))
    assert np.isnan(mean[2]) and np.isnan(std[2])
    assert np.isnan(lagged_correlation(np.ones(5), np.arange(5), 2)[1]).all()
    with pytest.raises(ValueError):
        circular_shift_null(x[:10], x[:10], 2, rng, 6)


def test_transition_prior_and_empty_rows():
    old = np.array([[0.6, 0.4], [0.2, 0.8]])
    pairwise = np.array([[[1, 3], [0, 0]]])
    assert_allclose(
        _transition_matrix_map_estimate(pairwise, old, 0), [[0.25, 0.75], old[1]]
    )
    result = _transition_matrix_map_estimate(pairwise, old, 2)
    assert_allclose(result, [[0.5, 0.5], [0, 1]])


def test_selection_parsimony_and_invalid_scores():
    rows = [
        dict(n_maps=3, bic=10, held_out_log_likelihood=-10),
        dict(n_maps=1, bic=12, held_out_log_likelihood=-12),
        dict(n_maps=2, bic=10.5, held_out_log_likelihood=-10.5),
    ]
    assert select_n_maps(rows) == 2
    assert select_n_maps(rows, "held_out") == 2
    assert select_n_maps(rows, tolerance_nats=0) == 3
    with pytest.raises(ValueError):
        select_n_maps([dict(n_maps=1, bic=float("nan"))])
    with pytest.raises(ValueError):
        select_n_maps(rows, "unsupported")


def test_unfitted_diagnostics_and_parameter_only_bic():
    model = MultiMapPlaceFieldModel(2, 0.1)
    for method in (model.bic, model.aic):
        with pytest.raises(NotFittedError, match="Call model.fit"):
            method()
    known = model.from_parameters(
        np.zeros((2, 3, 2)), np.full((2, 2), 0.5), [0.5, 0.5], 0.1
    )
    assert known.n_free_params == 15
    with pytest.raises(NotFittedError):
        known.bic()
    assert "n_maps=2" in repr(known) and "n_neurons=2" in repr(known)
    assert_allclose(
        known.predict_rate_map(np.eye(3), map_index=0, neuron_index=1), np.ones(3)
    )


@pytest.mark.slow
def test_grid_fitting_and_nominal_information_criteria(population):
    z, y = population
    rows = fit_over_n_maps(
        z[:1600],
        y[:1600],
        0.1,
        [1, 2, 3],
        held_out=(z[1600:], y[1600:]),
        penalty=0.1,
        init_window_bins=100,
        fit_kwargs=dict(max_iter=30),
    )
    assert select_n_maps(rows, "bic") == 2
    assert select_n_maps(rows, "held_out") == 2
    assert rows[1]["held_out_log_likelihood"] > rows[0]["held_out_log_likelihood"] + 200
    assert rows[1]["log_likelihood"] - rows[0]["log_likelihood"] > (
        2 * y.shape[1] * z.shape[1] * np.log(1600)
    )
    fitted = rows[1]["model"]
    assert_allclose(
        fitted.score(z[:1600], y[:1600]), fitted.log_likelihood_, atol=1e-10
    )
    assert fitted.n_free_params == 2 * 4 * 3 + 2 + 1
    assert_allclose(
        fitted.bic(), -2 * fitted.log_likelihood_ + fitted.n_free_params * np.log(1600)
    )
    assert_allclose(
        fitted.aic(), -2 * fitted.log_likelihood_ + 2 * fitted.n_free_params
    )


@pytest.mark.slow
def test_sgd_improves_and_agrees_with_em(population):
    z, y = population
    z, y = z[:600], y[:600]  # four neurons and 60 s of recording
    em = MultiMapPlaceFieldModel(2, 0.1, penalty=0.1, init_window_bins=100).fit(
        z, y, max_iter=30
    )
    model = MultiMapPlaceFieldModel(2, 0.1, penalty=0.1, init_window_bins=100)
    history = model.fit_sgd(z, y, num_steps=300)
    assert history[-1] > history[0] + 1
    assert abs(history[-1] - em.log_likelihood_history_[-1]) < 1e-3 * abs(
        em.log_likelihood_history_[-1]
    )
    assert_allclose(model.score(z, y), model.log_likelihood_, atol=1e-9)
    assert model.n_iter_ is None
    assert np.all(np.diff(model.smoothed_map_prob_.sum(0)) <= 0)
    before = em.log_likelihood_history_[-1]
    em.fit_sgd(z, y, num_steps=20, optimizer=optax.adam(1e-5))
    assert em.log_likelihood_history_[-1] >= before - 1e-6 * abs(before)


@pytest.mark.slow
def test_em_initial_map_permutation_has_same_occupancy_ordered_fit(population):
    z, y = population
    z, y = z[:600], y[:600]
    gamma = kmeans_map_initialization(z, y, 2, 100, np.eye(3) * 0.1, 0)
    models = [
        MultiMapPlaceFieldModel(2, 0.1, penalty=0.1).fit(
            z, y, initial_responsibilities=start, max_iter=30
        )
        for start in (gamma, gamma[:, ::-1])
    ]
    first, second = models
    for model in models:
        occupancy = np.asarray(model.smoothed_map_prob_.sum(0))
        assert occupancy[0] > occupancy[1] + 1
    for attribute in (
        "weights_",
        "transition_matrix_",
        "init_map_prob_",
        "smoothed_map_prob_",
        "filtered_map_prob_",
        "pairwise_map_prob_",
    ):
        assert_allclose(
            getattr(first, attribute), getattr(second, attribute), atol=1e-8
        )


@pytest.mark.slow
def test_em_more_iterations_improve_same_initialization(population, caplog):
    z, y = population
    gamma = kmeans_map_initialization(z, y, 2, 100, np.eye(3) * 0.1, 0)
    models = [
        MultiMapPlaceFieldModel(2, 0.1, penalty=0.1).fit(
            z, y, initial_responsibilities=gamma, max_iter=limit
        )
        for limit in (1, 30)
    ]
    assert models[1].log_likelihood_ > models[0].log_likelihood_ + 1e-8 * abs(
        models[0].log_likelihood_
    )
    for model, limit in zip(models, (1, 30)):
        history = np.asarray(model.log_likelihood_history_)
        assert len(history) <= limit + 1
    assert "rolling back" not in caplog.text  # run_em pops any decrease


@pytest.mark.slow
def test_sgd_zero_support_prior_loss_and_invalid_refit():
    z, y = np.ones((100, 1)), np.full((100, 2), 2)
    model = MultiMapPlaceFieldModel.from_parameters(
        np.full((2, 1, 2), np.log(20)),
        [[1, 0], [0, 1]],
        [1, 0],
        0.1,
        penalty=0.2,
        transition_pseudocount=0.5,
    )
    model.fit_sgd(z, y, num_steps=3)
    assert_allclose(model.transition_matrix_, np.eye(2), atol=0)
    assert_allclose(model.init_map_prob_, [1, 0], atol=0)
    prior = -0.1 * np.square(model.weights_).sum()
    assert_allclose(
        model.log_likelihood_history_[-1], model.log_likelihood_ + prior, atol=1e-9
    )
    previous = np.array(model.weights_)
    with pytest.raises(ValueError):
        model.fit_sgd(z, y, num_steps=-1)
    assert_allclose(model.weights_, previous)
    with pytest.raises(ValueError):
        model.fit_sgd(z, -y)
    assert_allclose(model.weights_, previous)


def test_sgd_likelihood_gradient_matches_finite_differences():
    rng = np.random.default_rng(53)
    z = rng.normal(size=(6, 2))
    y = rng.poisson(0.5, size=(6, 2))
    model = MultiMapPlaceFieldModel.from_parameters(
        rng.normal(size=(2, 2, 2)),
        [[0.8, 0.2], [0.3, 0.7]],
        [0.6, 0.4],
        0.1,
        penalty=0.2,
    )
    args, _ = model._prepare_sgd_data(z, y)
    params, _ = model._build_param_spec()

    def objective(w):
        return model._sgd_loss_fn({**params, "weights": w}, *args)

    gradient = jax.grad(objective)(params["weights"])
    index = (0, 1, 0)
    plus = params["weights"].at[index].add(1e-5)
    minus = params["weights"].at[index].add(-1e-5)
    assert_allclose(
        gradient[index], (objective(plus) - objective(minus)) / 2e-5, rtol=1e-7
    )


def test_intercept_start_matches_map_weighted_count_means():
    z = jnp.column_stack([jnp.ones(40), jnp.linspace(-1, 1, 40)])
    y = jnp.array(np.tile([[2, 5], [4, 3]], (20, 1)))
    gamma = jnp.array(np.tile([[0.8, 0.2], [0.3, 0.7]], (20, 1)))
    model = MultiMapPlaceFieldModel(2, 0.1)
    model._initialize_parameters(z, y, gamma)
    rates = np.exp(np.einsum("tb,nbk->tnk", z, model.weights_))
    expected = np.asarray(gamma.T @ y / gamma.sum(0)[:, None] / 0.1).T
    assert_allclose(rates.mean(0), expected, rtol=0.05)


def test_population_window_clustering_separates_known_patterns():
    z = np.tile(np.eye(2), (200, 1))
    states = (np.arange(400) // 100) % 2
    y = np.where(states[:, None] == 0, np.array([20, 2]), np.array([2, 20]))
    gamma = np.asarray(kmeans_map_initialization(z, y, 2, 100, np.eye(2), 0))
    assigned = gamma.argmax(1)
    assert np.array_equal(assigned, states) or np.array_equal(assigned, 1 - states)
    assert_allclose(gamma.sum(1), 1)
    assert_allclose(gamma.min(), 0.025)
    with pytest.raises(ValueError, match="windows"):
        kmeans_map_initialization(z[:100], y[:100], 2, 100, np.eye(2), 0)


@pytest.mark.slow
def test_grid_start_selection_never_uses_held_out_spikes(population):
    z, y = population
    settings = dict(
        initialization_seeds=[0, 1],
        penalty=0.1,
        init_window_bins=100,
        fit_kwargs=dict(max_iter=10),
    )
    a = fit_over_n_maps(
        z[:1600], y[:1600], 0.1, [2], held_out=(z[1600:], y[1600:]), **settings
    )[0]
    b = fit_over_n_maps(
        z[:1600], y[:1600], 0.1, [2], held_out=(z[1600:], y[1600:] + 10), **settings
    )[0]
    assert_allclose(a["model"].weights_, b["model"].weights_, atol=1e-10)
    assert_allclose(
        a["initialization_objectives"], b["initialization_objectives"], atol=1e-10
    )
    assert a["held_out_log_likelihood"] > b["held_out_log_likelihood"] + 1000


@pytest.mark.slow
def test_nonfinite_sgd_clears_unusable_fitted_outputs():
    model = MultiMapPlaceFieldModel.from_parameters(
        np.full((1, 1, 1), 1000), [[1]], [1], 0.1
    )
    with pytest.raises(NonFiniteLikelihoodError):
        model.fit_sgd(np.ones((10, 1)), np.ones((10, 1)), num_steps=0)
    with pytest.raises(NotFittedError):
        model.predict_rate_map(np.ones((1, 1)))


@pytest.mark.slow
def test_unrepresentable_cold_sgd_initialization_leaves_model_unfitted():
    model = MultiMapPlaceFieldModel(1, 0.1)
    with pytest.raises(ValueError, match="initial weights"):
        model.fit_sgd(np.ones((100, 1)), np.full((100, 1), 1e308), num_steps=0)
    with pytest.raises(NotFittedError):
        model.predict_rate_map(np.ones((1, 1)))
