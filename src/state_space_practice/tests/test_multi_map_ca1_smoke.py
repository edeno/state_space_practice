"""Recording support and training-only unit selection in the smoke analysis."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal


@pytest.fixture(scope="module")
def smoke():
    path = Path(__file__).resolve().parents[3] / "notebooks/multi_map_ca1_smoke.py"
    spec = importlib.util.spec_from_file_location("multi_map_ca1_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tracking_gaps_and_invalid_rows_are_not_compressed(smoke):
    times = np.r_[np.arange(6) * 0.02, 1 + np.arange(10) * 0.02]
    position = np.column_stack([times, times])
    speed = np.ones(len(times))
    position[8] = np.nan
    start, end, info = smoke.contiguous_interval(times, position, speed, 0.03)
    assert (start, end) == (9, 16)
    assert info["tracking_gaps"] == 1
    assert info["invalid_tracking_samples"] == 1
    assert info["valid_intervals"] == 3
    assert_allclose(info["chosen_interval_seconds"], 0.12)


def test_unit_selection_ignores_future_spikes_and_counts_half_open_bins(smoke):
    times = np.arange(60001) * 0.002
    train_spikes = np.arange(0.1, 70, 0.2)
    recording = {
        "time": times,
        "position": np.column_stack([np.sin(times), np.cos(times)]),
        "speed": np.ones(len(times)),
        "spike_times": [train_spikes, np.array([0, 69.98, 70, 99.98, 100])],
    }
    a = smoke.prepare_observations(
        recording,
        dt=0.02,
        duration=100,
        max_gap=0.02,
        min_rate=0,
        max_rate=100,
        max_units=2,
    )
    altered = {
        **recording,
        "spike_times": [
            train_spikes,
            np.r_[recording["spike_times"][1], np.arange(70.1, 99.9, 0.001)],
        ],
    }
    altered["spike_times"][1] = np.sort(altered["spike_times"][1])
    b = smoke.prepare_observations(
        altered,
        dt=0.02,
        duration=100,
        max_gap=0.02,
        min_rate=0,
        max_rate=100,
        max_units=2,
    )
    assert_array_equal(a[5], b[5])
    assert a[3][: a[4], 1].sum() == 2
    assert a[3][:, 1].sum() == 4  # closing edge at 100 s is excluded
    assert_array_equal(a[3][: a[4]], b[3][: b[4]])


def test_numeric_export_is_read_without_modifying_the_input(smoke, tmp_path):
    path = tmp_path / "recording.npz"
    np.savez(
        path,
        format_version=1,
        spike_offsets=[0, 2, 3],
        spike_times=[1.0, 2.0, 3.0],
        position_time=[1.0, 2.0, 3.0],
        **{
            "position/head_position_x": [0.0, 1.0, 2.0],
            "position/head_position_y": [1.0, 1.0, 2.0],
            "position/head_speed": [2.0, 3.0, 2.0],
            "track_node_positions": [[0.0, 1.0], [2.0, 2.0]],
        },
    )
    before = path.read_bytes()
    data = smoke.load_recording(path)
    assert_array_equal(data["spike_times"][1], [3.0])
    assert_array_equal(data["position"][:, 0], [0.0, 1.0, 2.0])
    assert path.read_bytes() == before


def test_rate_screen_and_uniform_cap_do_not_select_the_highest_rates(smoke):
    times = np.arange(60001) * 0.002
    rates = np.r_[np.arange(1, 17) * 0.5, 20, 40]
    recording = {
        "time": times,
        "position": np.column_stack([np.sin(times), np.cos(times)]),
        "speed": np.ones(len(times)),
        "spike_times": [np.arange(0.1, 120, 1 / rate) for rate in rates],
    }
    settings = dict(
        dt=0.02,
        duration=100,
        max_gap=0.02,
        min_rate=0.1,
        max_rate=10,
        max_units=8,
        unit_selection_seed=7,
    )
    first = smoke.prepare_observations(recording, **settings)
    second = smoke.prepare_observations(recording, **settings)
    selected, info = first[5], first[6]
    assert np.all(selected < 16)  # both high-rate units are excluded
    assert selected.min() < 8  # a rate-ranked cap would retain only IDs 8..15
    assert_array_equal(selected, second[5])
    assert np.all(np.diff(selected) > 0)
    assert info["units_qualifying_on_training_rate"] == 16
    assert info["cell_type_status"] == "unclassified; firing-rate screen only"
    assert min(info["selected_unit_training_rates_hz"]) >= 0.1
    assert max(info["selected_unit_training_rates_hz"]) <= 10


def test_switch_diagnostics_distinguish_posterior_edges_and_path_runs(smoke):
    from state_space_practice import MultiMapPlaceFieldModel
    from state_space_practice.multi_map_place_field import (
        per_map_log_likelihoods,
        switch_probability,
    )

    model = MultiMapPlaceFieldModel.from_parameters(
        np.log(np.array([[[0.1, 1000]]])), [[0.9, 0.1], [0.1, 0.9]], [1, 0], 0.02
    )
    z, y = np.ones((7, 1)), np.array([[0], [0], [20], [20], [20], [0], [0]])
    posterior = model.predict_map_posterior(z, y)
    model._training_log_emissions = per_map_log_likelihoods(
        z, y, model.weights_, model.dt
    )
    model.switch_probability_ = switch_probability(posterior.pairwise_prob)
    info = smoke.switching_diagnostics(model)
    assert info["viterbi_switches"] == 2
    assert_allclose(info["posterior_expected_switches"], 2, atol=1e-6)
    assert_allclose(info["median_interior_viterbi_dwell_seconds"], 0.06)
    assert info["interior_viterbi_runs"] == 1
    assert_allclose(info["implied_geometric_dwell_seconds"], [0.2, 0.2])
