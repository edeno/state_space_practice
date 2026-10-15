"""Manipulation events, forward-available histories and geometry independent of maps."""

import numpy as np
from numpy.testing import assert_array_equal

from state_space_practice.multi_map_diagnostics import measured_contexts
from state_space_practice.simulate.barrier_cycle import (
    BarrierCycleConfig,
    simulate_barrier_cycle,
)


def test_full_cycle_sham_counterbalance_and_past_behavior_manifest():
    for sham in (False, True):
        for balanced in (False, True):
            obs, truth = simulate_barrier_cycle(
                BarrierCycleConfig(
                    sham=sham, counterbalanced=balanced, bins_per_trial=40
                )
            )
            events = obs.metadata["events"]
            types = {e["type"] for e in events}
            assert {"insertion", "removal", "delayed_reintroduction"}.issubset(types)
            assert all(e["available_at_bin"] == e["bin"] for e in events)
            assert_array_equal(
                obs.metadata["geometry_epochs"],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                if sham
                else (
                    [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1]
                    if balanced
                    else [0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0]
                ),
            )
            for event in obs.metadata["choices"]:
                assert "latent_ability" not in event
                assert event["reward_available_bin"] > event["feature_available_bin"]
            assert all(m.all(1).sum() < len(m) for m in obs.masks)
            assert np.all(np.concatenate(truth.states) == 0)


def test_geometry_does_not_define_a_neural_state_or_collapse_registered_nodes():
    obs, truth = simulate_barrier_cycle(
        BarrierCycleConfig(mechanism="return", bins_per_trial=40)
    )
    assert all(np.unique(s).size == 2 for s in truth.states)
    assert_array_equal(measured_contexts(obs)[0][:, 0], obs.location_bins[0])


def test_latent_learning_positive_control_keeps_proficiency_evaluator_only():
    config = BarrierCycleConfig(mechanism="latent_learning", bins_per_trial=40)
    obs, truth = simulate_barrier_cycle(config)
    larger, expanded = simulate_barrier_cycle(
        BarrierCycleConfig(
            mechanism="latent_learning", bins_per_trial=40, n_neurons=6, n_visits=13
        )
    )
    assert len(truth.choice_probabilities) == 144
    assert "choice_probabilities" not in obs.metadata
    for a, b in zip(obs.counts, larger.counts[:12], strict=True):
        assert_array_equal(a, b[:, :4])
    assert_array_equal(truth.choice_probabilities, expanded.choice_probabilities[:144])
    assert all(len(np.unique(blocks)) == 12 for blocks in obs.metadata["trial_blocks"])
    assert all(
        "ability" not in event and "probability" not in event
        for event in obs.metadata["choices"]
    )


def test_nondefault_trial_boundaries_are_continuous_and_population_prefix_stable():
    config = BarrierCycleConfig(bins_per_trial=80)
    obs, _ = simulate_barrier_cycle(config)
    expanded, _ = simulate_barrier_cycle(
        BarrierCycleConfig(bins_per_trial=80, n_neurons=6, n_visits=13)
    )
    for p, c, other in zip(obs.position, obs.counts, expanded.counts[:12], strict=True):
        assert (
            np.linalg.norm(np.diff(p, axis=0), axis=1).max() <= 22 * config.dt + 1e-12
        )
        assert_array_equal(c, other[:, :4])
    assert (
        len(expanded.counts)
        == len(expanded.calendar_days)
        == len(expanded.metadata["timestamps"])
    )
    reverse, _ = simulate_barrier_cycle(
        BarrierCycleConfig(bins_per_trial=80, counterbalanced=True)
    )
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(obs.position, reverse.position, strict=True)
    )
    first = next(e for e in obs.metadata["choices"] if e["visit"] == 2)
    assert first["past_encounters"] == 0


def test_unmeasured_heading_or_speed_has_no_context():
    from types import SimpleNamespace

    heading = np.array([0.1, np.nan, np.nan, 2.0, 0.3])
    speed = np.array([5.0, 5.0, 0.0, np.nan, 12.0])
    stationary = np.array([False, False, True, False, False])
    obs = SimpleNamespace(
        metadata={},
        counts=[np.zeros((5, 1))],
        location_bins=[np.arange(5)],
        heading=[heading],
        stationary=[stationary],
        speed=[speed],
        valid_behavior=[np.array([True, True, True, True, False])],
    )
    context = measured_contexts(obs)[0]
    # Moving with unknown heading, unknown speed, and invalid behavior.
    assert_array_equal(context[[1, 3, 4]], -1)
    # Stationary bins need no heading; measured bins keep real strata.
    assert context[2, 1] == 4
    assert np.all(context[[0, 2]] >= 0)
