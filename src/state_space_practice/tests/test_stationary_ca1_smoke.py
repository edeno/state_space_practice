"""Real-pilot preprocessing preserves stops, chronology and observed route visits."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal


@pytest.fixture(scope="module")
def smoke():
    path = (
        Path(__file__).resolve().parents[3]
        / "notebooks/multi_map_stationary_ca1_smoke.py"
    )
    spec = importlib.util.spec_from_file_location("stationary_ca1_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_route_orientation_has_no_linear_embedding_jump_and_preserves_head_offsets(
    smoke,
):
    arrays = {
        "track_nodes": np.array([4, 8, 5]),
        "track_node_positions": np.array([[0, 0], [1, 0], [2, 0]]),
        "track_edges": np.array([[4, 8], [5, 8]]),
        "track_edge_id": np.array([4, 5]),
        "track_edge_distance": np.array([1, 1]),
        "position/head_position_x": np.array([-0.2, 0.5, 1, 1.5, 2.2, 0]),
        "position/head_position_y": np.zeros(6),
        "position/track_segment_id": np.array([4, 4, 4, 5, 5, 6]),
    }
    coordinate, valid, length, edges = smoke.route_coordinate(arrays, [4, 8, 5])
    assert_allclose(coordinate[:5], [-0.2, 0.5, 1, 1.5, 2.2])
    assert_array_equal(valid, [True, True, True, True, True, False])
    assert length == 2 and edges == [4, 5]


def test_contiguous_route_interval_keeps_pauses_and_splits_actual_gaps(smoke):
    valid = np.array([True, True, True, False, True, True, True, True])
    time = np.array([0, 1, 2, 3, 4, 5, 20, 21])
    start, end, info = smoke.longest_route_interval(valid, time, max_gap=1.1)
    assert (start, end) == (0, 3)
    assert info["duration_seconds"] == 2
    assert info["candidate_intervals"] == 3


def test_endpoint_epochs_ignore_pause_and_direction_jitter(smoke):
    coordinate = [
        5,
        8,
        20,
        25,
        8,
        20,
        70,
        92,
        89,
        93,
        90,
        80,
        92,
        79,
        25,
        8,
        12,
        8,
        20,
        30,
    ]
    ids = smoke.endpoint_visit_ids(coordinate, 100)
    assert_array_equal(ids[:11], 0)
    assert_array_equal(ids[11:18], 1)
    assert_array_equal(ids[18:], 2)


def test_training_screen_excludes_validation_boundary_and_future_spikes(smoke):
    baseline = [np.array([0, 1, 2, 10]), np.array([2, 4, 6, 8])]
    rates = smoke.training_rates_half_open(baseline, 0, 10)
    assert_allclose(rates, [0.3, 0.4])
    altered = [np.r_[baseline[0], np.repeat(10.0, 500), np.arange(11, 50)], baseline[1]]
    assert_array_equal(smoke.training_rates_half_open(altered, 0, 10), rates)
    assert smoke.training_rates_half_open([np.array([10.0])], 0, 10)[0] == 0


@pytest.mark.slow
def test_predictive_bin_scores_are_hmm_mixtures_and_sum_to_sequence_score(smoke):
    from state_space_practice import MultiMapPlaceFieldModel

    model = MultiMapPlaceFieldModel.from_parameters(
        np.array([[[np.log(1), np.log(20)]]]), [[0.9, 0.1], [0.1, 0.9]], [0.6, 0.4], 0.1
    )
    z, y = np.ones((5, 1)), np.array([[0], [0], [3], [1], [0]])
    initial = np.array([0.2, 0.8])
    posterior = model.predict_map_posterior(z, y, initial_probs=initial)
    scores = smoke.predictive_log_scores(model, z, y, posterior, initial)
    assert_allclose(scores.sum(), posterior.log_likelihood, atol=1e-12)
    expected_first = np.log(0.2 * np.exp(-0.1) + 0.8 * np.exp(-2))
    assert_allclose(scores[0], expected_first, atol=1e-12)
    assert abs(scores[0] + (0.2 * 0.1 + 0.8 * 2)) > 0.1
