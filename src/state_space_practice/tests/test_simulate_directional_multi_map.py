"""Directional route sampling, recurrence and first opposite-direction visits."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from state_space_practice.multi_map_place_field import directional_support
from state_space_practice.simulate.directional_multi_map import (
    DIRECTIONAL_SCENARIOS,
    DirectionalScenarioConfig,
    simulate_directional_multi_map_session,
)


@pytest.fixture(scope="module")
def sessions():
    return {
        name: simulate_directional_multi_map_session(
            DirectionalScenarioConfig(scenario=name, seed=700)
        )
        for name in DIRECTIONAL_SCENARIOS
    }


def test_basis_does_not_generate_truth_or_spikes(sessions):
    base = sessions["stable_directional"]
    changed = simulate_directional_multi_map_session(
        replace(base.config, n_interior_knots=7)
    )
    assert_array_equal(base.observations.spikes, changed.observations.spikes)
    assert_array_equal(base.truth.grid_rates, changed.truth.grid_rates)
    assert (
        base.observations.design_matrix.shape[1]
        != changed.observations.design_matrix.shape[1]
    )
    assert_allclose(base.observations.design_matrix.sum(1), 1)


def test_sampling_only_barrier_changes_pooled_fields_without_changing_tuning(sessions):
    before, barrier = sessions["stable_directional"], sessions["barrier_sampling"]
    assert_array_equal(before.truth.grid_rates, barrier.truth.grid_rates)
    o = barrier.observations
    pre = o.time < barrier.sampling_change_time
    w_before = np.mean(o.direction[pre] == 1)
    w_after = np.mean(o.direction[~pre] == 1)
    assert_allclose([w_before, w_after], [0.5, 2 / 3])
    fields = barrier.truth.grid_rates[:, :, :, 0]
    pooled_before = fields[:, :, 0] * (1 - w_before) + fields[:, :, 1] * w_before
    pooled_after = fields[:, :, 0] * (1 - w_after) + fields[:, :, 1] * w_after
    assert np.max(np.abs(pooled_after - pooled_before)) > 1
    assert np.all(barrier.truth.states == 0)


def test_aba_is_direction_balanced_and_trajectory_obeys_the_route(sessions):
    s = sessions["aba"]
    o = s.observations
    assert_array_equal(s.truth.states[o.traversal_ids == 0], 0)
    assert_array_equal(s.truth.states[o.traversal_ids == 8], 1)
    assert_array_equal(s.truth.states[o.traversal_ids == 16], 0)
    for state in (0, 1):
        assert_allclose(np.mean(o.direction[s.truth.states == state] == 1), 0.5)
    assert (
        np.max(np.abs(np.diff(o.position[:, 0])))
        <= np.max(np.abs(o.signed_velocity)) * o.dt + 1e-10
    )
    assert np.all(o.position[:, 1] == 0)
    assert np.array_equal(np.sign(o.signed_velocity).astype(int), o.direction)


def test_late_opposite_direction_is_extrapolation_from_training_support(sessions):
    s = sessions["late_reverse"]
    o = s.observations
    support = directional_support(
        o.position_bins[: s.train_end],
        o.direction[: s.train_end],
        np.ones((s.train_end, 1)),
        o.traversal_ids[: s.train_end],
        o.dt,
        n_position_bins=len(s.spatial_grid),
        n_neurons=s.config.n_neurons,
        geometry_id=o.geometry_id,
    )
    upper = s.spatial_grid[:, 0] > s.config.length_cm / 2 + 2
    assert np.all(support.seconds[upper, 1] > 0)
    assert not np.any(support.seconds[upper, 0])
    assert not np.any(support.supported[upper, 0])
    first = s.train_end
    assert o.direction[first] == -1 and o.position[first, 0] == 80
    assert support.seconds[o.position_bins[first], 0, 0, 0] == 0
    assert np.any(support.supported[:8])
