"""Population simulation and seeded trajectory compatibility."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from state_space_practice.simulate_data import (
    simulate_2d_moving_place_field,
    simulate_multi_map_session,
)


def test_seeded_moving_field_values_are_preserved():
    data = simulate_2d_moving_place_field(
        total_time=30,
        dt=0.02,
        arena_size=80,
        peak_rate=25,
        background_rate=1,
        n_interior_knots=3,
        rng=np.random.default_rng(42),
    )
    assert_array_equal(data["position"][0], [0.06094341595088627, 0.0])
    assert_array_equal(data["position"][-1], [40.364894539649214, 37.26650918665727])
    assert data["spikes"].sum() == 155


@pytest.fixture
def identical_maps():
    return simulate_multi_map_session(
        n_neurons=3,
        total_time=100,
        dwell_time=0.2,
        map_separation=0,
        n_interior_knots=1,
        rng=np.random.default_rng(54),
    )


def test_identical_maps_gaussian_rates_and_empirical_stay(identical_maps):
    data = identical_maps
    assert_array_equal(data["centers"][:, :, 0], data["centers"][:, :, 1])
    distance = np.square(
        data["position"][:, None] - data["centers"][None, :, :, 0]
    ).sum(-1)
    expected_rate = 1 + 29 * np.exp(-distance / 200)
    assert_allclose(data["true_rate"], expected_rate)
    assert abs(np.mean(np.diff(data["states"]) == 0) - 0.9) < 0.02
    assert abs(data["spikes"].sum() - data["true_rate"].sum() * 0.02) < 4 * np.sqrt(
        data["true_rate"].sum() * 0.02
    )


def test_covariate_switch_hazard_and_single_map():
    covariate = np.tile(np.repeat([-1, 1], 100), 25)
    data = simulate_multi_map_session(
        n_neurons=2,
        total_time=100,
        dwell_time=0.2,
        transition_covariate=covariate,
        transition_gain=1,
        n_interior_knots=1,
        rng=np.random.default_rng(55),
    )
    changes = np.diff(data["states"]) != 0
    assert changes[covariate[1:] > 0].mean() > 3 * changes[covariate[1:] < 0].mean()
    assert not data["transition_matrix_is_constant"]
    one = simulate_multi_map_session(n_maps=1, total_time=2, n_interior_knots=1)
    assert np.all(one["states"] == 0)
    assert_array_equal(one["transition_matrix"], [[1]])
    with pytest.raises(ValueError):
        simulate_multi_map_session(transition_covariate=np.zeros(3))
    with pytest.raises(ValueError):
        simulate_multi_map_session(map_separation=2)
