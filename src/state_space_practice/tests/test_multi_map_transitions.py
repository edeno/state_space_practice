"""Conditional transition timing, fitting, rollback and predictive contracts."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from numpy.testing import assert_allclose

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.discrete_transitions import transition_matrix_stack
from state_space_practice.multi_map_place_field import fit_over_n_maps
from state_space_practice.simulate.transition_multi_map import (
    simulate_transition_session,
)
from state_space_practice.tests.oracles import enumerate_hmm_posterior
from state_space_practice.transition_covariates import (
    TransitionCovariateScaling,
    fit_reward_history_discount,
    lagged_reward_history,
)


@pytest.fixture
def known_problem():
    rng = np.random.default_rng(17)
    return (
        dict(
            weights=rng.normal(size=(3, 2, 3)),
            transition_matrix=rng.dirichlet(np.ones(3), size=3),
            init_map_prob=np.array([0.3, 0.2, 0.5]),
            dt=0.1,
        ),
        rng.normal(size=(6, 2)),
        rng.poisson(0.5, size=(6, 3)),
        rng.normal(size=(6, 2)),
    )


def test_zero_transition_weights_match_static_and_none_is_identical(known_problem):
    parameters, z, y, u = known_problem
    static = MultiMapPlaceFieldModel.from_parameters(**parameters)
    covariate = MultiMapPlaceFieldModel.from_parameters(
        **parameters, transition_weights=np.zeros((2, 3, 2))
    )
    expected = static.predict_map_posterior(z, y)
    explicit_none = static.predict_map_posterior(z, y, transition_covariates=None)
    actual = covariate.predict_map_posterior(z, y, transition_covariates=u)
    for name in expected._fields:
        np.testing.assert_array_equal(
            getattr(expected, name), getattr(explicit_none, name)
        )
        assert_allclose(getattr(actual, name), getattr(expected, name), atol=1e-12)
    assert_allclose(
        covariate.score(z, y, transition_covariates=u), static.score(z, y), atol=1e-12
    )
    assert covariate.n_free_params == static.n_free_params + 12


def test_covariate_pairing_uses_destination_bin_and_matches_enumeration():
    u = np.zeros((7, 1))
    u[4] = 1
    model = MultiMapPlaceFieldModel.from_parameters(
        np.zeros((2, 1, 2)),
        [[0.999999, 0.000001], [0.000001, 0.999999]],
        [1, 0],
        0.1,
        transition_weights=np.array([[[-40.0], [-40.0]]]),
    )
    z, y = np.ones((7, 1)), np.zeros((7, 2))
    posterior = model.predict_map_posterior(z, y, transition_covariates=u)
    hazard = 1 - np.trace(posterior.pairwise_prob, axis1=1, axis2=2)
    assert hazard[3] > 0.999
    assert np.argmax(hazard) == 3
    assert posterior.filtered_prob[3, 1] < 0.01
    assert posterior.filtered_prob[4, 1] > 0.999
    edges = transition_matrix_stack(
        model.transition_matrix_, u, model.transition_weights_
    )[1:]
    reference = enumerate_hmm_posterior(
        model.init_map_prob_, edges, model._emissions(jnp.asarray(z), jnp.asarray(y))
    )
    for name in posterior._fields:
        assert_allclose(getattr(posterior, name), reference[name], atol=1e-12)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.zeros((5, 2)),
        np.zeros(6),
        np.zeros((6, 1)),
        np.full((6, 2), np.nan),
        0.0,
    ],
)
def test_prediction_requires_matching_finite_covariates(known_problem, bad):
    parameters, z, y, _ = known_problem
    model = MultiMapPlaceFieldModel.from_parameters(
        **parameters, transition_weights=np.zeros((2, 3, 2))
    )
    for method in (model.score, model.predict_map_posterior):
        with pytest.raises(ValueError):
            method(z, y, transition_covariates=bad)


def test_covariate_path_rejects_structural_zeros_and_negative_regularization():
    with pytest.raises(ValueError, match="strictly positive"):
        MultiMapPlaceFieldModel.from_parameters(
            np.zeros((2, 1, 2)),
            np.eye(2),
            [1, 0],
            0.1,
            transition_weights=np.zeros((1, 2, 1)),
        )
    with pytest.raises(ValueError):
        MultiMapPlaceFieldModel(2, 0.1, transition_regularization=-1)


def test_nonzero_regularizers_match_independent_em_and_sgd_objective(known_problem):
    parameters, z, y, u = known_problem
    g = np.random.default_rng(8).normal(size=(2, 3, 2))
    model = MultiMapPlaceFieldModel.from_parameters(
        **parameters,
        transition_weights=g,
        transition_pseudocount=4,
        transition_regularization=0.2,
    )
    model._bind_transition_covariates(u, len(u), reset=False)
    p = model._resolve_penalty(z.shape[1])
    posterior = model.predict_map_posterior(z, y, transition_covariates=u)
    edges = np.asarray(transition_matrix_stack(model.transition_matrix_, u, g))[1:]
    expected_prior = (
        -0.5 * np.einsum("nbk,bc,nck->", model.weights_, p, model.weights_)
        + 4 * np.trace(np.log(edges).mean(0))
        - len(edges) * 0.2 * np.sum(g * g)
    )
    assert_allclose(model._log_prior(p), expected_prior, rtol=0, atol=1e-12)
    params, _ = model._build_param_spec()
    assert_allclose(
        -model._sgd_loss_fn(params, jnp.asarray(z), jnp.asarray(y), p, None),
        float(posterior.log_likelihood) + expected_prior,
        rtol=0,
        atol=1e-12,
    )


def test_occupancy_relabeling_preserves_transitions_and_penalty_reference(
    known_problem,
):
    parameters, z, y, u = known_problem
    g = np.random.default_rng(8).normal(size=(2, 3, 2))
    model = MultiMapPlaceFieldModel.from_parameters(
        **parameters,
        transition_weights=g,
        transition_pseudocount=3,
        transition_regularization=0.2,
    )
    model._bind_transition_covariates(u, len(u), reset=False)
    posterior = model.predict_map_posterior(z, y, transition_covariates=u)
    model.smoothed_map_prob_ = jnp.tile(jnp.array([0.1, 0.3, 0.6]), (len(u), 1))
    model.filtered_map_prob_ = posterior.filtered_prob
    model.pairwise_map_prob_ = posterior.pairwise_prob
    model._training_log_emissions = model._emissions(jnp.asarray(z), jnp.asarray(y))
    p = model._resolve_penalty(z.shape[1])
    before = float(model._log_prior(p))
    edges = np.asarray(model._transitions(u))
    model._finalize_fit()
    assert model._transition_penalty_reference == 0
    assert_allclose(model._log_prior(p), before, rtol=0, atol=1e-12)
    perm = [2, 1, 0]
    assert_allclose(
        model._transitions(u), edges[:, perm][:, :, perm], rtol=0, atol=1e-12
    )


def test_history_availability_and_training_only_scaling():
    rng = np.random.default_rng(6)
    rewards = rng.integers(0, 2, 500).astype(float)
    changed = rewards.copy()
    changed[300:] = 1 - changed[300:]
    discount = fit_reward_history_discount(rewards, 250)
    assert discount == fit_reward_history_discount(changed, 250)
    original = lagged_reward_history(rewards, discount=discount)
    perturbed = lagged_reward_history(changed, discount=discount)
    np.testing.assert_array_equal(original[:301], perturbed[:301])
    assert np.linalg.norm(original[301:] - perturbed[301:]) > 1
    np.testing.assert_array_equal(original[1:, 0], rewards[:-1])
    scaler = TransitionCovariateScaling.fit(original, 250)
    second = TransitionCovariateScaling.fit(perturbed, 250)
    np.testing.assert_array_equal(scaler.mean, second.mean)
    np.testing.assert_array_equal(scaler.scale, second.scale)
    assert_allclose(scaler.transform(original)[1:250].mean(0), 0, atol=1e-12)
    low = lagged_reward_history(rewards, discount=discount, quantile=0.1)[:, 1]
    high = lagged_reward_history(rewards, discount=discount, quantile=0.9)[:, 1]
    assert np.all(low < original[:, 1]) and np.all(original[:, 1] < high)
    parameters = dict(
        weights=np.zeros((2, 1, 2)),
        transition_matrix=np.array([[0.9, 0.1], [0.1, 0.9]]),
        init_map_prob=[0.5, 0.5],
        dt=0.1,
        transition_weights=np.array([[[-0.3], [0.3]], [[0.5], [-0.5]]]),
    )
    model = MultiMapPlaceFieldModel.from_parameters(**parameters)
    z = np.ones((500, 1))
    y = rng.poisson(0.1, size=(500, 2))
    first = model.predict_map_posterior(
        z, y, transition_covariates=scaler.transform(original)
    )
    second = model.predict_map_posterior(
        z, y, transition_covariates=scaler.transform(perturbed)
    )
    np.testing.assert_array_equal(first.filtered_prob[:301], second.filtered_prob[:301])


def test_transition_fixture_keeps_pauses_and_separates_event_onsets():
    obs, truth = simulate_transition_session(
        "encounter", 10, n_time=500, training_stop=250
    )
    assert np.mean(obs.movement == 0) > 0.25
    names = list(obs.names)
    insertion = obs.covariates[:, names.index("insertion")]
    encounter = obs.covariates[:, names.index("encounter")]
    assert np.sum(insertion * encounter) == 0
    assert np.sum(encounter) == 3 * np.sum(insertion)
    assert obs.covariates[-1, names.index("experience")] == np.sum(insertion)
    assert truth.mechanism == "encounter"
    assert not hasattr(obs, "states")
    stable, stable_truth = simulate_transition_session(
        "coverage", 10, n_time=500, training_stop=250
    )
    assert np.all(stable_truth.states == 0) and np.all(stable_truth.hazard == 0)
    assert not np.array_equal(stable.position[:250], stable.position[250:])


@pytest.fixture
def speed_population():
    rng = np.random.default_rng(67)
    t = 7000
    speed = np.empty(t)
    speed[0] = rng.normal()
    for i in range(1, t):
        speed[i] = 0.97 * speed[i - 1] + np.sqrt(1 - 0.97**2) * rng.normal()
    speed = (speed - speed[:5000].mean()) / speed[:5000].std()
    z = np.eye(3)[rng.integers(3, size=t)]
    rates = np.empty((8, 3, 2))
    for n in range(8):
        rates[n] = (
            [[40, 2], [28, 1], [10, 1]] if n % 2 == 0 else [[2, 40], [1, 28], [1, 10]]
        )

    def generate(gain):
        hazard = 1 / (1 + np.exp(3 - gain * speed))
        states = np.zeros(t, dtype=int)
        switches = rng.random(t) < hazard
        for i in range(1, t):
            states[i] = states[i - 1] ^ switches[i]
        eta = np.einsum("tb,nbk->tnk", z, rates)
        y = rng.poisson(eta[np.arange(t), :, states] * 0.1)
        return z, y, speed[:, None], states

    return generate


@pytest.fixture
def fit_options():
    return dict(
        penalty=0.01,
        init_window_bins=12,
        init_transition_diag=0.95,
        transition_regularization=1e-5,
    )


@pytest.mark.slow
def test_speed_gated_fit_recovers_effect_and_held_out_gain(
    speed_population, fit_options
):
    z, y, u, states = speed_population(1.0)
    model = MultiMapPlaceFieldModel(2, 0.1, **fit_options).fit(
        z[:5000], y[:5000], transition_covariates=u[:5000], max_iter=50
    )
    static = MultiMapPlaceFieldModel(2, 0.1, **fit_options).fit(
        z[:5000], y[:5000], max_iter=50
    )
    weights = np.asarray(model.transition_weights_)[0, :, 0]
    assert weights[0] < -0.3 and weights[1] > 0.3
    hazard = np.asarray(model.switch_hazard([[-1], [0], [1]]))
    assert np.all(np.diff(hazard, axis=0) > 0)
    path = np.asarray(model.viterbi_path())
    assert (
        max(np.mean(path == states[:5000]), np.mean(1 - path == states[:5000])) >= 0.9
    )
    assert (
        model.score(z[5000:], y[5000:], transition_covariates=u[5000:])
        > static.score(z[5000:], y[5000:]) + 10
    )
    history = np.asarray(model.log_likelihood_history_)
    assert history[-1] > history[0] + 1
    assert np.all(np.diff(history) >= -1e-6 * abs(history[0]))
    assert_allclose(
        model.score(z[:5000], y[:5000], transition_covariates=u[:5000]),
        model.log_likelihood_,
        atol=1e-9,
    )


@pytest.mark.slow
def test_no_effect_fit_stays_small_and_does_not_gain_spuriously(
    speed_population, fit_options
):
    z, y, u, _ = speed_population(0.0)
    cov = MultiMapPlaceFieldModel(2, 0.1, **fit_options).fit(
        z[:5000], y[:5000], transition_covariates=u[:5000], max_iter=50
    )
    static = MultiMapPlaceFieldModel(2, 0.1, **fit_options).fit(
        z[:5000], y[:5000], max_iter=50
    )
    assert np.linalg.norm(cov.transition_weights_) < 0.2
    difference = cov.score(
        z[5000:], y[5000:], transition_covariates=u[5000:]
    ) - static.score(z[5000:], y[5000:])
    assert abs(difference) < 4


@pytest.mark.slow
def test_sgd_matches_em_objective_and_reference_after_sorting(
    speed_population, fit_options
):
    z, y, u, _ = speed_population(1.0)
    z, y, u = z[:1800], y[:1800], u[:1800]
    em = MultiMapPlaceFieldModel(2, 0.1, **fit_options).fit(
        z, y, transition_covariates=u, max_iter=50
    )
    before = em.log_likelihood_history_[-1]
    p = em._resolve_penalty(z.shape[1])
    params, _ = em._build_param_spec()
    assert_allclose(
        -em._sgd_loss_fn(params, jnp.asarray(z), jnp.asarray(y), p, None),
        before,
        atol=1e-9,
    )
    em.fit_sgd(z, y, transition_covariates=u, num_steps=40, optimizer=optax.adam(1e-4))
    assert abs(em.log_likelihood_history_[-1] - before) < 1e-3 * abs(before)
    assert np.asarray(em.transition_weights_)[0, 0, 0] < 0
    assert np.asarray(em.transition_weights_)[0, 1, 0] > 0
    cold = MultiMapPlaceFieldModel(2, 0.1, **fit_options)
    history = cold.fit_sgd(z, y, transition_covariates=u, num_steps=450)
    assert history[-1] > history[0] + 1
    assert abs(history[-1] - before) < 1e-3 * abs(before)


@pytest.mark.slow
def test_failed_covariate_refit_restores_all_previous_outputs(
    speed_population, fit_options
):
    z, y, u, _ = speed_population(1)
    model = MultiMapPlaceFieldModel(2, 0.1, **fit_options).fit(
        z[:500], y[:500], transition_covariates=u[:500], max_iter=5
    )
    old = {key: getattr(model, key) for key in model._state_keys if hasattr(model, key)}
    with pytest.raises(ValueError):
        model.fit(z[:500], y[:500], transition_covariates=np.zeros((499, 1)))
    for key, value in old.items():
        if isinstance(value, (jax.Array, np.ndarray)):
            np.testing.assert_array_equal(getattr(model, key), value)
        else:
            assert getattr(model, key) == value


@pytest.mark.slow
def test_fixed_k_grid_uses_separate_held_out_covariates(speed_population, fit_options):
    z, y, u, _ = speed_population(1.0)
    rows = fit_over_n_maps(
        z[:600],
        y[:600],
        0.1,
        [1, 2],
        held_out=(z[600:800], y[600:800]),
        transition_covariates=u[:600],
        held_out_transition_covariates=u[600:800],
        fit_kwargs={"max_iter": 10},
        **fit_options,
    )
    assert rows[1]["held_out_log_likelihood"] > rows[0]["held_out_log_likelihood"] + 10
    for row in rows:
        assert_allclose(
            row["held_out_log_likelihood"],
            row["model"].score(
                z[600:800], y[600:800], transition_covariates=u[600:800]
            ),
            rtol=0,
            atol=1e-12,
        )
    with pytest.raises(ValueError, match="Held-out transition_covariates"):
        fit_over_n_maps(
            z[:600],
            y[:600],
            0.1,
            [2],
            held_out=(z[600:800], y[600:800]),
            transition_covariates=u[:600],
        )


@pytest.mark.slow
def test_one_map_and_single_bin_keep_valid_covariate_inference():
    z = np.ones((1, 1))
    y = np.array([[1, 2]])
    model = MultiMapPlaceFieldModel(1, 0.1).fit(
        z, y, transition_covariates=np.zeros((1, 2)), max_iter=2
    )
    assert_allclose(model.switch_hazard([[0, 0], [1, 1]]), 0)
    np.testing.assert_array_equal(model.viterbi_path(), [0])
    assert_allclose(
        model.score(z, y, transition_covariates=np.zeros((1, 2))), model.log_likelihood_
    )


@pytest.mark.slow
def test_none_covariate_fit_is_bit_identical_to_default(speed_population, fit_options):
    z, y, _, _ = speed_population(0)
    first = MultiMapPlaceFieldModel(2, 0.1, **fit_options).fit(
        z[:500], y[:500], max_iter=10
    )
    second = MultiMapPlaceFieldModel(2, 0.1, **fit_options).fit(
        z[:500], y[:500], transition_covariates=None, max_iter=10
    )
    for name in (
        "weights_",
        "transition_matrix_",
        "init_map_prob_",
        "smoothed_map_prob_",
        "pairwise_map_prob_",
        "log_likelihood_history_",
    ):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
