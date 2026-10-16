"""Physical simulator controls and measured heading adapter, independent of fits."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from state_space_practice.place_field_heading import HeadingDesign
from state_space_practice.simulate.recurrence_mechanisms import (
    MAX_SPARSE_FIELDS,
    SCENARIOS,
    MechanismConfig,
    coordinate_poisson,
    local_suppression,
    simulate_mechanism,
    sparse_fields,
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_physical_mechanisms_and_visit_prefix_stability(scenario):
    cfg = MechanismConfig(
        scenario=scenario, n_neurons=4, n_visits=3, bins_per_visit=160
    )
    first, extended = (
        simulate_mechanism(cfg),
        simulate_mechanism(replace(cfg, n_visits=7)),
    )
    for v in range(3):
        assert_array_equal(
            first.observations.counts[v], extended.observations.counts[v]
        )
        assert_array_equal(first.observations.masks[v], extended.observations.masks[v])
        assert_array_equal(
            first.truth.realized_rates[v], extended.truth.realized_rates[v]
        )
        assert_array_equal(
            first.truth.clean_position[v], extended.truth.clean_position[v]
        )
        distance = np.linalg.norm(
            np.diff(first.truth.clean_position[v], axis=0), axis=1
        )
        # Physical displacement cannot exceed the declared 35 cm/s speed cap.
        assert distance.max() <= cfg.dt * 35 + 1e-10
        assert first.observations.masks[v].any()
        assert np.isfinite(
            first.observations.counts[v][first.observations.masks[v]]
        ).all()
    assert np.all(np.diff(extended.observations.calendar_days) > 0)


def test_spike_draws_have_time_neuron_chunk_parity_and_rank_independent_truth():
    mu = np.linspace(0, 2, 60).reshape(15, 4)
    whole = coordinate_poisson(mu, 3, 2)
    blocks = np.concatenate(
        [coordinate_poisson(mu[:7], 3, 2), coordinate_poisson(mu[7:], 3, 2, start=7)]
    )
    assert_array_equal(whole, blocks)
    assert_array_equal(
        whole[:, [0, 2]],
        coordinate_poisson(mu[:, [0, 2]], 3, 2, neurons=np.array([0, 2])),
    )
    cfg = MechanismConfig(n_neurons=4, bins_per_visit=200)
    first, second = (
        simulate_mechanism(cfg),
        simulate_mechanism(replace(cfg, spatial_rank=10)),
    )
    for v in range(cfg.n_visits):
        assert_array_equal(
            first.truth.realized_rates[v], second.truth.realized_rates[v]
        )
        assert_array_equal(first.observations.counts[v], second.observations.counts[v])


def test_barrier_sampling_is_a_true_field_null_and_local_effect_is_local():
    cfg = MechanismConfig(scenario="barrier_sampling", n_neurons=6, bins_per_visit=600)
    null, local = (
        simulate_mechanism(cfg),
        simulate_mechanism(replace(cfg, scenario="barrier_local")),
    )
    for v in range(1, cfg.n_visits):
        assert_array_equal(null.truth.grid_rates[0], null.truth.grid_rates[v])
    assert_array_equal(
        local.truth.grid_rates[0][:, 2:], local.truth.grid_rates[5][:, 2:]
    )
    assert (
        np.max(
            np.abs(local.truth.grid_rates[0][:, :2] - local.truth.grid_rates[5][:, :2])
        )
        > 2
    )
    # Travel headings follow local edges rather than a scalar destination label.
    headings = null.observations.heading[0]
    known = null.observations.valid_behavior[0] & ~null.observations.stationary[0]
    assert len(np.unique(np.round(headings[known], 6))) >= 3


def test_stationary_spatial_design_retained_unknown_movement_missing_train_scaling():
    z = np.array([[1, 0], [0, 1], [0.5, 0.5]])
    adapter = HeadingDesign.fit((z,), (np.array([0.0, 2.0, 4.0]),), (np.ones(3, bool),))
    x, valid = adapter.transform(
        z,
        np.array([np.nan, 0.0, np.nan]),
        np.array([True, False, False]),
        np.array([0.0, 2.0, 100.0]),
    )
    assert_array_equal(valid, [True, True, False])
    assert_array_equal(x[0, :2], z[0])
    assert_array_equal(x[0, 2:6], np.zeros(4))
    assert_array_equal(x[0, 6:8], z[0])
    assert_array_equal(x[2], np.zeros(adapter.n_basis))
    assert adapter.speed_mean == 2
    assert_allclose(adapter.speed_scale, np.sqrt(8 / 3))
    assert np.linalg.eigvalsh(adapter.precision(np.eye(2))).min() > 0


def test_rotated_basis_and_heading_preserve_physical_predictions_and_prior():
    rng = np.random.default_rng(53)
    z = rng.normal(size=(12, 3))
    orthogonal, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    h = np.linspace(-np.pi, np.pi, 12)
    adapter = HeadingDesign.fit((z,), (np.ones(12),), (np.ones(12, bool),))
    x, _ = adapter.transform(z, h, np.zeros(12, bool), np.ones(12))
    rotated, _ = adapter.transform(z @ orthogonal, h, np.zeros(12, bool), np.ones(12))
    block = np.eye(adapter.n_basis)
    block[:-1, :-1] = np.kron(np.eye(4), orthogonal)
    w = rng.normal(size=adapter.n_basis)
    p = adapter.precision(np.eye(3))
    assert_allclose(x @ w, rotated @ (block.T @ w), atol=1e-12)
    assert_allclose(w @ p @ w, (block.T @ w) @ (block.T @ p @ block) @ (block.T @ w))
    # Rotating geographic north rotates the pair of cosine/sine coefficients.
    angle = 0.7
    shifted, _ = adapter.transform(z, h + angle, np.zeros(12, bool), np.ones(12))
    changed = w.copy()
    changed[3:6] = np.cos(angle) * w[3:6] - np.sin(angle) * w[6:9]
    changed[6:9] = np.sin(angle) * w[3:6] + np.cos(angle) * w[6:9]
    assert_allclose(x @ w, shifted @ changed, atol=1e-12)


def test_registration_corrupts_measured_axis_only_and_mask_is_not_silence():
    cfg = MechanismConfig(
        scenario="registration_error",
        n_neurons=4,
        bins_per_visit=200,
        observation_corruption=False,
    )
    e = simulate_mechanism(cfg)
    assert e.truth.falsely_registered_neurons == (0, 1)
    assert_array_equal(
        e.observations.counts[5][:, 0], e.truth.uncorrupted_counts[5][:, 1]
    )
    assert_array_equal(
        e.observations.counts[5][:, 1], e.truth.uncorrupted_counts[5][:, 0]
    )
    dirty = simulate_mechanism(replace(cfg, observation_corruption=True))
    assert np.isnan(dirty.observations.counts[0][~dirty.observations.masks[0]]).all()
    assert np.any(dirty.observations.counts[0][dirty.observations.masks[0]] == 0)


def test_neuron_population_extension_preserves_observations_for_calibration():
    cfg = MechanismConfig(
        scenario="markov_shared_noise", n_neurons=4, bins_per_visit=180
    )
    small, large = (
        simulate_mechanism(cfg),
        simulate_mechanism(replace(cfg, n_neurons=16)),
    )
    for v in range(cfg.n_visits):
        assert_array_equal(
            small.observations.counts[v], large.observations.counts[v][:, :4]
        )
        assert_array_equal(
            small.observations.masks[v], large.observations.masks[v][:, :4]
        )
        assert_array_equal(small.truth.map_rates[v], large.truth.map_rates[v][:, :4])


def test_later_distinct_map_is_unseen_in_training_and_preserves_population_prefix():
    cfg = MechanismConfig(
        scenario="later_distinct_map", n_neurons=4, bins_per_visit=180
    )
    small = simulate_mechanism(cfg)
    large = simulate_mechanism(replace(cfg, n_neurons=8))
    assert set(np.concatenate(small.truth.states[:4])) == {0, 1}
    assert_array_equal(small.truth.states[5], np.ones(cfg.bins_per_visit, int))
    assert_array_equal(small.truth.states[6], np.full(cfg.bins_per_visit, 2))
    for v in range(cfg.n_visits):
        assert small.truth.map_rates[v].shape[-1] == 3
        assert_array_equal(small.truth.map_rates[v], large.truth.map_rates[v][:, :4])
        assert_array_equal(
            small.observations.counts[v], large.observations.counts[v][:, :4]
        )
    assert (
        np.max(
            np.abs(
                small.truth.map_rates[6][:, :, 2] - small.truth.map_rates[6][:, :, 0]
            )
        )
        > 1
    )


def test_calendar_gaps_change_elapsed_drift_without_changing_motion_or_experience_drift():
    cfg = MechanismConfig(
        scenario="mixed", n_neurons=4, bins_per_visit=180, drift_clock="experience"
    )
    short = simulate_mechanism(cfg)
    long = simulate_mechanism(replace(cfg, calendar_gap_scale=5))
    assert_allclose(
        long.observations.calendar_days, short.observations.calendar_days * 5
    )
    for v in range(cfg.n_visits):
        assert_array_equal(short.truth.clean_position[v], long.truth.clean_position[v])
        assert_array_equal(short.truth.realized_rates[v], long.truth.realized_rates[v])
        assert_array_equal(short.observations.counts[v], long.observations.counts[v])
    elapsed = simulate_mechanism(
        replace(cfg, drift_clock="elapsed", calendar_gap_scale=5)
    )
    assert (
        np.max(np.abs(elapsed.truth.realized_rates[-1] - long.truth.realized_rates[-1]))
        > 1
    )


def test_local_suppression_is_persistent_independent_and_not_periodic():
    schedules = np.array([local_suppression(0, g, 8) for g in range(2000)])
    assert_array_equal(
        schedules[:, :5], [local_suppression(0, g, 5) for g in range(2000)]
    )
    # A fair initial coin; each neuron's later state persists more than chance.
    assert schedules[:, 0].mean() == pytest.approx(0.5, abs=0.04)
    agreement = [(schedules[:, v] == schedules[:, v - 1]).mean() for v in range(1, 8)]
    assert 0.55 < np.mean(agreement) < 0.75
    # Population patterns do not recur: by three visits a neuron's state is
    # near chance, so visit 6 matches no training visit (a periodic schedule
    # matched one in 78% of neurons).
    lag = [(schedules[:, 6] == schedules[:, v]).mean() for v in range(4)]
    assert max(lag) < 0.56
    # Groups are independent: neighbouring neurons' schedules are uncorrelated.
    pairs = np.corrcoef(schedules[::2, :].ravel(), schedules[1::2, :].ravel())[0, 1]
    assert abs(pairs) < 0.05


def test_local_scenarios_suppress_fields_on_the_schedule():
    cfg = MechanismConfig(scenario="local_independent", n_neurons=6, n_visits=6)
    rates = simulate_mechanism(cfg).truth.grid_rates
    peaks = np.array([r.max(0) for r in rates])  # (n_visits, n_neurons)
    compared = 0
    for n in range(6):
        schedule = local_suppression(cfg.seed, n, 6)
        if schedule.any() and not schedule.all():
            assert peaks[schedule, n].max() < peaks[~schedule, n].min()
            compared += 1
    assert compared >= 3


def test_sparse_fields_share_propensity_across_maps_with_lognormal_peaks():
    remapped = np.arange(3000) % 4 != 0
    centers, peaks = sparse_fields(0, 3000, 2, remapped)
    counts = (peaks > 0).sum(-1)  # (n_neurons, n_maps)
    assert counts.max() <= MAX_SPARSE_FIELDS
    assert counts.mean() == pytest.approx(1.0, abs=0.06)
    # Gamma-Poisson counts are overdispersed: variance 1 + 1 = 2 at mean 1.
    assert counts[:, 0].var() == pytest.approx(2.0, rel=0.15)
    # Remapped neurons draw new locations but keep their propensity.
    assert np.corrcoef(counts[remapped, 0], counts[remapped, 1])[0, 1] > 0.3
    assert not np.allclose(centers[remapped, 0], centers[remapped, 1])
    assert_array_equal(centers[~remapped, 0], centers[~remapped, 1])
    assert_array_equal(peaks[~remapped, 0], peaks[~remapped, 1])
    present = peaks[peaks > 0]
    assert np.median(present) == pytest.approx(8.0, rel=0.06)
    assert np.std(np.log(present)) == pytest.approx(0.6, rel=0.06)


@pytest.mark.parametrize("scenario", ["sparse_coverage", "sparse_coverage_return"])
def test_sparse_coverage_trains_on_part_of_the_ring(scenario):
    cfg = MechanismConfig(
        scenario=scenario, n_neurons=40, n_visits=6, bins_per_visit=1200, dt=0.2
    )
    experiment = simulate_mechanism(cfg)
    arc = [
        np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360 / 3
        for p in experiment.truth.clean_position
    ]
    assert max(a.max() for a in arc[:4]) <= 55
    assert min(np.ptp(a) for a in arc[4:]) > 100
    # Some fields lie only in the untrained part of the ring.
    grid = experiment.truth.grid_rates[0]  # (64 positions, n_neurons)
    untrained = np.arange(64) * 120 / 64 > 60
    assert np.sum(grid[untrained].max(0) > 2 * grid[~untrained].max(0)) >= 5
    states = experiment.truth.states
    if scenario == "sparse_coverage_return":
        assert [int(s[0]) for s in states] == [0, 1, 0, 1, 0, 1]
        assert not np.allclose(
            experiment.truth.grid_rates[0], experiment.truth.grid_rates[1]
        )
    else:
        assert all(int(s.max()) == 0 for s in states)
