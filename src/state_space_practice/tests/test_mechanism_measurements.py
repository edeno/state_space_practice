"""Measured mechanism inputs and training-supported target selection."""

from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_array_equal

from state_space_practice.simulate.mechanism_measurements import (
    measured_visits,
    training_supported_targets,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)


def test_nondefault_bin_width_and_strict_registration_remove_support():
    obs = simulate_mechanism(
        MechanismConfig(dt=0.2, n_neurons=4, bins_per_visit=200)
    ).observations
    data, _, _ = measured_visits(obs, (0, 1, 2, 3))
    assert data.dt == 0.2
    obs.metadata["matching_confidence"][:4] = np.full((4, 4), 0.94).tolist()
    targets, report = training_supported_targets(
        obs, data.masks, (0, 1, 2, 3), matching_confidence=0.98
    )
    assert np.asarray(report["training_seconds"]).sum() == 0
    assert report["supported_cells"] == 0
    assert not any(m.any() for m in targets[4:])


def _ring(location_bins, stationary=None, n_neurons=2, dt=0.5):
    n_visits = len(location_bins)
    return SimpleNamespace(
        grid_position=np.ones((64, 2)),
        location_bins=tuple(np.asarray(b) for b in location_bins),
        heading=tuple(np.zeros(len(b)) for b in location_bins),
        stationary=tuple(
            np.zeros(len(b), bool) if stationary is None else stationary[v]
            for v, b in enumerate(location_bins)
        ),
        metadata=dict(
            matching_confidence=np.ones((n_visits, n_neurons)).tolist(),
            bin_width_seconds=dt,
        ),
    )


def test_support_needs_exposure_from_two_training_visits_per_neuron():
    # Ring sector = location // 4. Sector 0 is trained in visits 0 and 1 (1 s each);
    # sector 1 only in visit 0 (2 s); sector 2 never.
    bins = [np.r_[0, 0, 4, 4], np.r_[0, 0, 0, 0], np.r_[0, 4, 8, 8]]
    masks = tuple(np.ones((4, 2), bool) for _ in bins)
    masks[1][:, 1] = False  # neuron 1 never observed in the second training visit
    targets, report = training_supported_targets(
        _ring(bins), masks, (0, 1), support_seconds=1.0, support_visits=2
    )
    query = targets[2]
    assert_array_equal(query[:, 0], [True, False, False, False])
    assert not query[:, 1].any()  # one training visit is not enough
    assert report["supported_cells"] == 1


def test_stationary_and_moving_support_are_separate_conditions():
    bins = [np.zeros(4, int), np.zeros(4, int), np.zeros(2, int)]
    stationary = [np.ones(4, bool), np.ones(4, bool), np.array([True, False])]
    masks = tuple(np.ones((len(b), 1), bool) for b in bins)
    targets, _ = training_supported_targets(
        _ring(bins, stationary, n_neurons=1), masks, (0, 1)
    )
    assert_array_equal(targets[2][:, 0], [True, False])
