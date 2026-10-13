"""Observed direction, spatial interactions and map-specific support contracts."""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_place_field import (
    BidirectionalDesign,
    contiguous_valid_intervals,
    directional_support,
    fit_over_n_maps,
    select_n_maps,
    travel_direction_from_position,
)
from state_space_practice.simulate.directional_multi_map import (
    DirectionalScenarioConfig,
    simulate_directional_multi_map_session,
)
from state_space_practice.utils import find_permutation


@pytest.fixture
def directional_problem():
    rng = np.random.default_rng(800)
    spatial = np.column_stack([np.ones(80), rng.normal(size=(80, 2))])
    direction = rng.choice([-1, 1], 80)
    shared, contrast = rng.normal(0, 0.3, (2, 2, 3, 2))
    shared[:, 0, :] += 2
    weights = np.concatenate([shared, contrast], axis=1)
    adapter = BidirectionalDesign(
        3, "increasing route coordinate points east", ("west", "east")
    )
    model = MultiMapPlaceFieldModel.from_parameters(
        weights, [[0.9, 0.1], [0.2, 0.8]], [0.6, 0.4], 0.05
    )
    design = adapter.transform(spatial, direction)
    counts = rng.poisson(
        np.exp(design @ weights[0, :, 0])[:, None] * 0.05, size=(80, 2)
    )
    return spatial, direction, shared, contrast, adapter, model, counts


def test_directional_design_predictions_penalty_and_weight_layout(directional_problem):
    z, d, shared, contrast, adapter, model, _ = directional_problem
    actual = np.einsum("tb,nbk->tnk", adapter.transform(z, d), model.weights_)
    expected = np.einsum("tb,nbk->tnk", z, shared) + d[:, None, None] * np.einsum(
        "tb,nbk->tnk", z, contrast
    )
    assert_allclose(actual, expected, atol=1e-12)
    a, u = adapter.split_weights(model.weights_)
    assert_array_equal(a, shared)
    assert_array_equal(u, contrast)
    p_shared, p_direction = np.diag([0.2, 0.8, 1]), np.diag([2, 3, 4])
    p = adapter.penalty(p_shared, p_direction)
    w = np.asarray(model.weights_[0, :, 0])
    assert_allclose(
        w @ p @ w,
        shared[0, :, 0] @ p_shared @ shared[0, :, 0]
        + contrast[0, :, 0] @ p_direction @ contrast[0, :, 0],
    )
    assert_array_equal(np.asarray(p)[:3, 3:], 0)
    fields = adapter.predict_rate_maps(model, z[:6])
    for i, sign in enumerate(adapter.direction_values):
        assert_allclose(
            fields.rates[:, :, i],
            np.exp(np.einsum("gb,nbk->gnk", z[:6], shared + sign * contrast)),
        )
    assert_allclose(
        fields.log_rate_contrast, 2 * np.einsum("gb,nbk->gnk", z[:6], contrast)
    )
    assert (
        np.max(
            np.abs(
                fields.rates.mean(2) - np.exp(np.einsum("gb,nbk->gnk", z[:6], shared))
            )
        )
        > 0.1
    )


def test_zero_contrast_and_direction_reversal_preserve_all_hmm_outputs(
    directional_problem,
):
    z, d, shared, contrast, adapter, model, counts = directional_problem
    baseline = model.predict_map_posterior(adapter.transform(z, d), counts)
    reversed_model = MultiMapPlaceFieldModel.from_parameters(
        np.concatenate([shared, -contrast], axis=1),
        model.transition_matrix_,
        model.init_map_prob_,
        model.dt,
    )
    reverse = reversed_model.predict_map_posterior(adapter.transform(z, -d), counts)
    for attribute in baseline._fields:
        assert_allclose(
            getattr(reverse, attribute), getattr(baseline, attribute), atol=1e-12
        )
    nondirectional = MultiMapPlaceFieldModel.from_parameters(
        shared, model.transition_matrix_, model.init_map_prob_, model.dt
    )
    zero = MultiMapPlaceFieldModel.from_parameters(
        np.concatenate([shared, np.zeros_like(contrast)], axis=1),
        model.transition_matrix_,
        model.init_map_prob_,
        model.dt,
    )
    standard = nondirectional.predict_map_posterior(z, counts)
    neutral = zero.predict_map_posterior(adapter.transform(z, d), counts)
    for attribute in standard._fields:
        assert_allclose(
            getattr(neutral, attribute), getattr(standard, attribute), atol=1e-12
        )


def test_past_only_direction_validity_quality_and_original_time_intervals():
    x = np.array([0, 1, 2, 2, 1, np.nan, 4, 5])
    time = np.arange(8, dtype=float)
    result = travel_direction_from_position(x, time, min_speed=0.5, max_gap=1.1)
    assert_allclose(result.direction, [np.nan, 1, 1, np.nan, -1, np.nan, np.nan, 1])
    changed = travel_direction_from_position(
        np.r_[x[:4], [100, 200, 300, 400]], time, min_speed=0.5, max_gap=1.1
    )
    assert_allclose(changed.direction[:4], result.direction[:4])
    quality = np.ones(8, dtype=bool)
    quality[1] = False
    bad = travel_direction_from_position(
        x, time, quality=quality, min_speed=0.5, max_gap=1.1
    )
    assert not bad.valid[1] and not bad.valid[2]
    assert contiguous_valid_intervals(result.valid, time, max_gap=1.1) == (slice(1, 3),)
    gap_times = [0, 1, 2, 10, 11]
    assert contiguous_valid_intervals(
        np.ones(5, dtype=bool), gap_times, max_gap=1.1
    ) == (slice(0, 3), slice(3, 5))
    gap = travel_direction_from_position(
        np.arange(5), gap_times, min_speed=0.01, max_gap=1.1
    )
    assert not gap.valid[3]  # no velocity/switching edge spans the tracking gap


def test_invalid_direction_is_rejected_or_fails_loudly_when_traced():
    adapter = BidirectionalDesign(1, "eastward")
    for direction in ([0, 1], [np.nan, 1], [2, 1], [True, True]):
        with pytest.raises(ValueError):
            adapter.transform(np.ones((2, 1)), direction)
    traced = jax.jit(adapter.transform)(np.ones((2, 1)), np.array([0, 1]))
    assert np.isnan(traced[0]).any() and np.isfinite(traced[1]).all()
    with pytest.raises(ValueError):
        adapter.penalty([[1, 2], [0, 1]], 1)
    with pytest.raises(ValueError):
        BidirectionalDesign(1, "")


def test_support_keeps_opposite_directions_maps_and_traversals_separate():
    bins = np.zeros(8, dtype=int)
    d = np.repeat([-1, 1], 4)
    gamma = np.tile([[0.9, 0.1], [0.9, 0.1]], (4, 1))
    gamma[4:] = gamma[4:, ::-1]
    visits = np.tile([0, 0, 1, 1], 2)
    result = directional_support(
        bins,
        d,
        gamma,
        visits,
        0.5,
        n_position_bins=2,
        n_neurons=3,
        geometry_id="track-v1",
    )
    assert_allclose(result.seconds[0, 0, :, 0], 1.8)
    assert_allclose(result.seconds[0, 0, :, 1], 0.2)
    assert_array_equal(result.traversals[0, 0, :, 0], 2)
    assert_array_equal(result.traversals[0, 0, :, 1], 0)
    assert np.all(result.supported[0, 0, :, 0])
    assert not np.any(result.supported[0, 0, :, 1])
    assert not np.any(result.supported[1])
    assert np.all(result.direction_exclusive)
    # An opposite-direction visit does not retroactively change saved training support.
    assert not np.any(result.supported[0, 1, :, 0])
    assert result.geometry_id == "track-v1"


def test_support_includes_exact_duration_boundary_but_excludes_short_visits():
    result = directional_support(
        np.r_[np.zeros(10, dtype=int), np.ones(9, dtype=int)],
        np.ones(19),
        np.ones((19, 1)),
        np.r_[np.repeat([0, 1], 5), np.repeat([2, 3, 4], 3)],
        0.1,
        n_position_bins=2,
        n_neurons=1,
        geometry_id="track-v1",
    )
    assert_allclose(result.confident_seconds[:, 1, 0, 0], [1, 0.9], atol=1e-15)
    assert_array_equal(result.supported[:, 1, 0, 0], [True, False])


@pytest.mark.slow
def test_invalid_direction_gaps_are_scored_as_separate_intervals():
    valid = np.array([True, True, False, True, True])
    intervals = contiguous_valid_intervals(valid, np.arange(5), max_gap=1.1)
    assert intervals == (slice(0, 2), slice(3, 5))
    # A structural-zero transition model makes joining the two observed visits
    # especially wrong: the first visit supports map0, the second supports map1.
    model = MultiMapPlaceFieldModel.from_parameters(
        np.array([[[np.log(0.1), np.log(8)]]]), np.eye(2), [0.5, 0.5], 1.0
    )
    z, y = np.ones((5, 1)), np.array([[0], [0], [9999], [8], [8]])

    def score_separately(counts):
        return sum(
            float(model.score(z[interval], counts[interval])) for interval in intervals
        )

    separated = score_separately(y)
    changed = y.copy()
    changed[2] = 0
    assert_allclose(score_separately(changed), separated, atol=1e-12)
    manual = float(model.score(z[:2], y[:2])) + float(model.score(z[3:], y[3:]))
    assert_allclose(separated, manual, atol=1e-12)
    joined = float(model.score(z[valid], y[valid]))
    assert separated - joined > 10


@pytest.mark.slow
def test_directional_k1_matches_independent_penalized_glm(directional_problem):
    z, d, _, _, adapter, _, y = directional_problem
    design = np.asarray(adapter.transform(z, d))
    penalty = np.asarray(adapter.penalty(0.2, 0.8))
    model = MultiMapPlaceFieldModel(1, 0.05, penalty=penalty).fit(design, y, max_iter=3)
    for neuron in range(2):

        def objective(w, neuron=neuron):
            eta = design @ w + np.log(0.05)
            return np.sum(np.exp(eta) - y[:, neuron] * eta) + 0.5 * w @ penalty @ w

        def gradient(w, neuron=neuron):
            return design.T @ (np.exp(design @ w) * 0.05 - y[:, neuron]) + penalty @ w

        def hessian(w):
            mu = np.exp(design @ w) * 0.05
            return design.T @ (mu[:, None] * design) + penalty

        ref = minimize(
            objective,
            np.zeros(6),
            jac=gradient,
            hess=hessian,
            method="trust-exact",
            options={"gtol": 1e-8},
        )
        assert ref.success
        assert np.max(np.abs(gradient(ref.x))) < 1e-5
        assert_allclose(model.weights_[neuron, :, 0], ref.x, atol=1e-5, rtol=0)
    assert model.n_basis_ == 2 * adapter.n_spatial_basis
    assert np.all(model.smoothed_map_prob_ == 1)


@pytest.mark.slow
@pytest.mark.parametrize(
    "scenario, expected_k", [("stable_directional", 1), ("aba", 2)]
)
def test_directional_selection_and_return_use_frozen_training_labels(
    scenario, expected_k
):
    session = simulate_directional_multi_map_session(
        DirectionalScenarioConfig(scenario=scenario, seed=700)
    )
    o = session.observations
    adapter = BidirectionalDesign(o.design_matrix.shape[1], o.orientation)
    difference = np.diff(np.eye(adapter.n_spatial_basis), n=2, axis=0)
    shared = 0.1 * np.eye(adapter.n_spatial_basis) + 0.5 * difference.T @ difference
    for directional in (False, True):
        z = (
            adapter.transform(o.design_matrix, o.direction)
            if directional
            else o.design_matrix
        )
        penalty = adapter.penalty(shared, 4 * shared) if directional else shared
        rows = fit_over_n_maps(
            z[: session.train_end],
            o.spikes[: session.train_end],
            o.dt,
            [1, 2],
            initialization_seeds=[11, 22, 33],
            penalty=penalty,
            init_window_bins=480,
            fit_kwargs={"max_iter": 40, "tol": 1e-7},
        )
        for row in rows:
            model = row["model"]
            val = model.predict_map_posterior(
                z[session.train_end : session.validation_end],
                o.spikes[session.train_end : session.validation_end],
                initial_probs=model.filtered_map_prob_[-1] @ model.transition_matrix_,
            )
            row["held_out_log_likelihood"] = float(val.log_likelihood)
        chosen = select_n_maps(rows, "held_out", 1.0)
        assert chosen == (expected_k if directional else 2)
        if directional and scenario == "aba":
            model = next(row["model"] for row in rows if row["n_maps"] == chosen)
            permutation = np.asarray(
                find_permutation(
                    session.truth.states[: session.train_end], model.viterbi_path()
                )
            )
            training_labels = np.argsort(permutation)[
                np.asarray(model.smoothed_map_prob_).argmax(1)
            ]
            training_truth = session.truth.states[: session.train_end]
            assert set(training_truth) == {0, 1}
            for state in (0, 1):
                assert np.mean(training_labels[training_truth == state] == state) > 0.95
            val = model.predict_map_posterior(
                z[session.train_end : session.validation_end],
                o.spikes[session.train_end : session.validation_end],
                initial_probs=model.filtered_map_prob_[-1] @ model.transition_matrix_,
            )
            validation_truth = session.truth.states[
                session.train_end : session.validation_end
            ]
            validation_labels = np.argsort(permutation)[
                np.asarray(val.smoothed_prob).argmax(1)
            ]
            assert set(validation_truth) == {0, 1}
            for state in (0, 1):
                assert (
                    np.mean(validation_labels[validation_truth == state] == state) > 0.9
                )
            test = model.predict_map_posterior(
                z[session.validation_end :],
                o.spikes[session.validation_end :],
                initial_probs=val.filtered_prob[-1] @ model.transition_matrix_,
            )
            aligned = np.argsort(permutation)[np.asarray(test.smoothed_prob).argmax(1)]
            assert (
                np.mean(aligned == session.truth.states[session.validation_end :])
                > 0.95
            )
            # The return visit is recovered using the original A label, with no
            # test-time relabelling or test-time parameter updates.
            assert (
                np.mean(aligned[o.traversal_ids[session.validation_end :] >= 16] == 0)
                > 0.95
            )
