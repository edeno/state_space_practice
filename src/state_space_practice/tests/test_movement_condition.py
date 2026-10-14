"""Stationary bins retain spatial likelihood, distinct from missing tracking."""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.movement_condition import (
    MovementConditionDesign,
    movement_condition_from_position,
    movement_condition_support,
)
from state_space_practice.multi_map_place_field import (
    BidirectionalDesign,
    contiguous_valid_intervals,
)


@pytest.fixture
def movement_problem():
    rng = np.random.default_rng(820)
    x = rng.uniform(-1, 1, 900)
    z = np.c_[np.ones(len(x)), x, x * x]
    c = np.resize(np.array([-1, 1, 0]), len(x))
    a = np.array([[2.5, 0.5, -1], [2, -0.5, -0.5]])[:, :, None]
    u = np.array([[0.2, -0.3, 0.1], [-0.1, 0.2, 0]])[:, :, None]
    # A spatially selective stationary contrast, rather than an intercept.
    v = np.array([[0.8, 0.4, -0.7], [0.7, -0.6, -0.2]])[:, :, None]
    adapter = MovementConditionDesign(3, "increasing coordinate points east")
    w = np.concatenate([a, u, v], axis=1)
    design = np.asarray(adapter.transform(z, c))
    y = rng.poisson(0.1 * np.exp(design @ w[:, :, 0].T))
    return z, c, a, u, v, adapter, y


def test_stationary_spatial_field_and_separate_penalty_blocks(movement_problem):
    z, c, a, u, v, adapter, _ = movement_problem
    w = np.concatenate([a, u, v], axis=1)
    eta = np.einsum("tb,nbk->tnk", adapter.transform(z, c), w)
    expected = np.einsum("tb,nbk->tnk", z, a)
    expected += c[:, None, None] * np.einsum("tb,nbk->tnk", z, u)
    expected += (c == 0)[:, None, None] * np.einsum("tb,nbk->tnk", z, v)
    assert_allclose(eta, expected, atol=1e-12)
    assert np.ptp(np.asarray(z[c == 0] @ v[0, :, 0])) > 0.5
    p = np.asarray(adapter.penalty(0.1, 0.4, 0.8))
    assert_allclose(np.diag(p), np.repeat([0.1, 0.4, 0.8], 3))
    assert_array_equal(p[:6, 6:], 0)
    for actual, wanted in zip(adapter.split_weights(w), (a, u, v), strict=True):
        assert_array_equal(actual, wanted)
    model = MultiMapPlaceFieldModel.from_parameters(w, [[1]], [1], 0.1)
    prediction = adapter.predict_rate_maps(model, z[:10])
    for index, coefficients in enumerate((a - u, a + u, a + v)):
        assert_allclose(
            prediction.rates[:, :, index],
            np.exp(np.einsum("gb,nbk->gnk", z[:10], coefficients)),
        )
    assert_allclose(
        prediction.stationary_log_rate_contrast, np.einsum("gb,nbk->gnk", z[:10], v)
    )
    assert_allclose(
        prediction.moving_log_rate_contrast, 2 * np.einsum("gb,nbk->gnk", z[:10], u)
    )


@pytest.mark.slow
def test_fixed_zero_stationary_and_direction_relabelling_preserve_hmm(movement_problem):
    z, c, a, u, v, adapter, y = movement_problem
    # Two nonidentical maps ensure the posterior invariance check is substantive.
    a = np.concatenate([a, a + 0.3], axis=2)
    u = np.concatenate([u, -u], axis=2)
    v = np.concatenate([v, v * 0.5], axis=2)
    args = ([[0.95, 0.05], [0.1, 0.9]], [0.6, 0.4], 0.1)
    model = MultiMapPlaceFieldModel.from_parameters(
        np.concatenate([a, u, v], axis=1), *args
    )
    reversed_model = MultiMapPlaceFieldModel.from_parameters(
        np.concatenate([a, -u, v], axis=1), *args
    )
    baseline = model.predict_map_posterior(adapter.transform(z, c), y)
    reverse = reversed_model.predict_map_posterior(adapter.transform(z, -c), y)
    for attribute in baseline._fields:
        assert_allclose(
            getattr(reverse, attribute), getattr(baseline, attribute), atol=1e-12
        )
    moving = c != 0
    two = BidirectionalDesign(3, adapter.orientation)
    old_model = MultiMapPlaceFieldModel.from_parameters(
        np.concatenate([a, u], axis=1), *args
    )
    zero_model = MultiMapPlaceFieldModel.from_parameters(
        np.concatenate([a, u, np.zeros_like(v)], axis=1), *args
    )
    old = old_model.predict_map_posterior(
        two.transform(z[moving], c[moving]), y[moving]
    )
    neutral = zero_model.predict_map_posterior(
        adapter.transform(z[moving], c[moving]), y[moving]
    )
    for attribute in old._fields:
        assert_allclose(
            getattr(neutral, attribute), getattr(old, attribute), atol=1e-12
        )


@pytest.mark.slow
def test_zero_movement_contrasts_match_spatial_only_on_mixed_conditions(
    movement_problem,
):
    z, c, a, u, v, adapter, y = movement_problem
    a = np.concatenate([a, a + 0.3], axis=2)
    u = np.zeros_like(a)
    v = np.zeros_like(a)
    args = ([[0.95, 0.05], [0.1, 0.9]], [0.6, 0.4], 0.1)
    spatial = MultiMapPlaceFieldModel.from_parameters(a, *args)
    augmented = MultiMapPlaceFieldModel.from_parameters(
        np.concatenate([a, u, v], axis=1), *args
    )
    standard = spatial.predict_map_posterior(z, y)
    actual = augmented.predict_map_posterior(adapter.transform(z, c), y)
    for attribute in standard._fields:
        assert_allclose(
            getattr(actual, attribute), getattr(standard, attribute), atol=1e-12
        )


def test_pauses_remain_valid_and_unknown_tracking_is_not_stationary():
    x = np.array([0, 1, 1, 1, 0, np.nan, 0, 0, 1])
    t = np.arange(len(x), dtype=float)
    result = movement_condition_from_position(x, t, stationary_speed=0.5, max_gap=1.1)
    assert_allclose(result.condition, [np.nan, 1, 0, 0, -1, np.nan, np.nan, 0, 1])
    assert contiguous_valid_intervals(result.valid, t, max_gap=1.1) == (
        slice(1, 5),
        slice(7, 9),
    )
    changed = movement_condition_from_position(
        np.r_[x[:5], [90, 80, 70, 60]], t, stationary_speed=0.5, max_gap=1.1
    )
    assert_allclose(changed.condition[:5], result.condition[:5])
    quality = np.ones(len(x), dtype=bool)
    quality[2] = False
    rejected = movement_condition_from_position(
        x, t, stationary_speed=0.5, max_gap=1.1, quality=quality
    )
    assert not rejected.valid[2] and not rejected.valid[3]
    gap = movement_condition_from_position(
        [0, 0, 0], [0, 1, 9], stationary_speed=0.5, max_gap=1.1
    )
    assert_allclose(gap.condition, [np.nan, 0, np.nan])
    compiled = jax.jit(
        lambda p: movement_condition_from_position(
            p, t, stationary_speed=0.5, max_gap=1.1
        )
    )(x)
    assert_allclose(compiled.condition, result.condition)


def test_unknown_condition_is_rejected_and_stationary_is_explicit():
    adapter = MovementConditionDesign(1, "east")
    assert_array_equal(adapter.transform([[1]], [0]), [[1, 0, 1]])
    for invalid in ([np.nan], [2], [True]):
        with pytest.raises(ValueError):
            adapter.transform([[1]], invalid)
    compiled = jax.jit(adapter.transform)(np.ones((2, 1)), np.array([0, np.nan]))
    assert_array_equal(compiled[0], [1, 0, 1])
    assert np.isnan(compiled[1, 1:]).all()
    with pytest.raises(ValueError):
        adapter.penalty(0.1, 0.4, -1)
    with pytest.raises(ValueError):
        MovementConditionDesign(1, "", ("west", "east", "stationary"))


def test_support_distinguishes_stationary_moving_and_missing_conditions():
    c = np.repeat([-1, 1, 0], 10)
    visits = np.tile(np.repeat([0, 1], 5), 3)
    gamma = np.ones((30, 1))
    support = movement_condition_support(
        np.zeros(30, dtype=int),
        c,
        gamma,
        visits,
        0.1,
        n_position_bins=2,
        n_neurons=2,
        geometry_id="route-v1",
    )
    assert_allclose(support.confident_seconds[0, :, :, 0], 1, atol=1e-15)
    assert_array_equal(support.visits[0, :, :, 0], 2)
    assert support.supported[0].all()
    assert not support.supported[1].any()
    moving = c != 0
    earlier = movement_condition_support(
        np.zeros(moving.sum(), dtype=int),
        c[moving],
        gamma[moving],
        visits[moving],
        0.1,
        n_position_bins=2,
        n_neurons=2,
        geometry_id="route-v1",
    )
    assert not earlier.supported[:, 2].any()
    assert np.all(earlier.supported[0, :2])
    with pytest.raises(ValueError):
        movement_condition_support(
            [0],
            [np.nan],
            [[1]],
            [0],
            0.1,
            n_position_bins=2,
            n_neurons=2,
            geometry_id="route-v1",
        )


@pytest.mark.slow
def test_stationary_spikes_contribute_to_sequence_likelihood():
    adapter = MovementConditionDesign(1, "east")
    model = MultiMapPlaceFieldModel.from_parameters(
        np.array([[[0], [0], [np.log(5)]]]), [[1]], [1], 0.1
    )
    z = adapter.transform(np.ones((6, 1)), [1, 1, 0, 0, -1, -1])
    y = np.array([[0], [1], [1], [1], [0], [1]])
    changed = y.copy()
    changed[2:4] = 0
    score_difference = float(model.score(z, y) - model.score(z, changed))
    assert_allclose(score_difference, 2 * np.log(0.5), atol=1e-12)


@pytest.mark.slow
def test_stationary_k1_matches_independent_penalized_glm(movement_problem):
    z, c, planted_shared, _, planted_stationary, adapter, y = movement_problem
    design = np.asarray(adapter.transform(z, c))
    penalty = np.asarray(adapter.penalty(0.1, 0.4, 0.4))
    model = MultiMapPlaceFieldModel(1, 0.1, penalty=penalty).fit(design, y, max_iter=3)
    for neuron in range(2):

        def objective(w, neuron=neuron):
            eta = design @ w + np.log(0.1)
            return np.sum(np.exp(eta) - y[:, neuron] * eta) + 0.5 * w @ penalty @ w

        def gradient(w, neuron=neuron):
            return design.T @ (0.1 * np.exp(design @ w) - y[:, neuron]) + penalty @ w

        def hessian(w):
            mu = 0.1 * np.exp(design @ w)
            return design.T @ (mu[:, None] * design) + penalty

        reference = minimize(
            objective,
            np.zeros(9),
            jac=gradient,
            hess=hessian,
            method="trust-exact",
            options={"gtol": 1e-8},
        )
        assert reference.success
        assert np.max(np.abs(gradient(reference.x))) < 1e-5
        assert_allclose(model.weights_[neuron, :, 0], reference.x, atol=1e-5, rtol=0)
    # Stationary tuning is genuinely spatial and different from moving midpoint.
    _, _, stationary = adapter.split_weights(model.weights_)
    assert np.ptp(z @ np.asarray(stationary[0, :, 0])) > 0.5
    assert model.n_basis_ == 9
    x = np.linspace(-1, 1, 101)
    grid = np.c_[np.ones(len(x)), x, x * x]
    planted = np.exp(grid @ (planted_shared[:, :, 0] + planted_stationary[:, :, 0]).T)
    fitted = np.asarray(adapter.predict_rate_maps(model, grid).rates)[:, :, 2, 0]
    for neuron in range(2):
        assert np.corrcoef(planted[:, neuron], fitted[:, neuron])[0, 1] > 0.9
    assert np.sqrt(np.mean((fitted - planted) ** 2) / np.mean(planted**2)) < 0.2


def test_missing_neuron_has_no_stationary_or_directional_support():
    from state_space_practice.multi_map_place_field import directional_support

    conditions = np.tile([-1, 1, 0], 4)
    mask = np.ones((12, 2), bool)
    mask[conditions == 0, 1] = False
    support = movement_condition_support(
        np.zeros(12, dtype=int),
        conditions,
        np.ones((12, 1)),
        np.repeat([0, 1], 6),
        0.5,
        n_position_bins=1,
        n_neurons=2,
        geometry_id="fixture",
        obs_mask=mask,
    )
    assert support.seconds[0, 2, 0, 0] == 2
    assert support.seconds[0, 2, 1, 0] == 0
    assert support.supported[0, 2, 0, 0]
    assert not support.supported[0, 2, 1, 0]
    moving = conditions != 0
    missing_positive = mask[moving].copy()
    missing_positive[conditions[moving] == 1, 1] = False
    direction = directional_support(
        np.zeros(moving.sum(), dtype=int),
        conditions[moving],
        np.ones((moving.sum(), 1)),
        np.repeat([0, 1], 6)[moving],
        0.5,
        n_position_bins=1,
        n_neurons=2,
        geometry_id="fixture",
        obs_mask=missing_positive,
    )
    assert direction.seconds[0, 1, 1, 0] == 0
    assert not direction.supported[0, 1, 1, 0]
