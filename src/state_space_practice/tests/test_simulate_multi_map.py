"""Geometry, data/truth separation, and reproducibility of physical generators."""

import networkx as nx
import numpy as np
import pytest
from numpy.testing import assert_allclose

from state_space_practice.simulate.multi_map import (
    SCENARIOS,
    ScenarioConfig,
    make_complex_geometry,
    session_manifest,
    simulate_multi_map_session,
)


@pytest.fixture(scope="module")
def geometry():
    pytest.importorskip("neurospatial")
    return make_complex_geometry(rank=12)


def test_geometry_wall_loop_branches_and_movement(geometry):
    graph = geometry.env.connectivity
    assert nx.cycle_basis(graph)
    assert max(dict(graph.degree).values()) >= 3
    a, b = geometry.wall_pair
    assert np.linalg.norm(geometry.coordinates_cm[a] - geometry.coordinates_cm[b]) == 20
    assert geometry.distances_cm[a, b] == 100
    assert not graph.has_edge(a, b)
    session = simulate_multi_map_session(ScenarioConfig(n_time=6000), geometry=geometry)
    nodes = session.observations.node_ids
    assert all(i == j or graph.has_edge(i, j) for i, j in zip(nodes[:-1], nodes[1:]))
    manifest = session_manifest(session)
    assert np.all(
        np.asarray(manifest["exposure_seconds"])[geometry.unvisited_nodes] == 0
    )
    assert manifest["observed_zero_count_entries"] > 0
    assert np.any(np.asarray(manifest["exposure_seconds"]) > 0)
    # The known domain contains actual nonzero fields at unvisited locations.
    assert np.all(session.truth.base_rates[geometry.unvisited_nodes] > 0)
    assert not hasattr(session.observations, "states")
    assert not hasattr(session.observations, "weights")


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_generators_reproducible_and_realized_truth(scenario, geometry):
    cfg = ScenarioConfig(scenario=scenario, n_neurons=6, n_time=1000)
    first = simulate_multi_map_session(cfg, geometry=geometry)
    second = simulate_multi_map_session(cfg, geometry=geometry)
    np.testing.assert_array_equal(first.observations.spikes, second.observations.spikes)
    np.testing.assert_array_equal(
        first.observations.node_ids, second.observations.node_ids
    )
    truth = first.truth
    if scenario in ("drift", "local_changes"):
        assert truth.states is None
    elif scenario == "aba":
        assert np.all(truth.states[:300] == 0)
        assert np.all(truth.states[300:600] == 1)
        assert np.all(truth.states[600:] == 0)
    else:
        assert np.all(truth.mixing == 0)
    indices = np.arange(1000, dtype=np.int64)
    assert_allclose(
        truth.rates_at(first.observations.node_ids, indices)[400],
        truth.grid_rates_at(400)[first.observations.node_ids[400]],
    )
    # Poisson draws at different time chunks consume the same independent RNG.
    seed = np.random.SeedSequence(cfg.seed).spawn(4)[2]
    full = np.random.default_rng(seed).poisson(
        cfg.dt * truth.rates_at(first.observations.node_ids, indices)
    )
    np.testing.assert_array_equal(full, first.observations.spikes)
    if scenario == "drift":
        differences = np.diff(truth.mixing[:, 0])
        assert_allclose(differences, 1 / 999, atol=1e-15)
    if scenario == "local_changes":
        assert len(np.unique(truth.local_event_bins)) > 2


def test_fields_independent_of_fit_rank_and_geometry_lookup(geometry):
    low = simulate_multi_map_session(
        ScenarioConfig(seed=3, n_time=1000), geometry=geometry
    )
    high_geometry = make_complex_geometry(rank=24)
    high = simulate_multi_map_session(
        ScenarioConfig(seed=3, n_time=1000), geometry=high_geometry
    )
    np.testing.assert_array_equal(low.truth.base_rates, high.truth.base_rates)
    np.testing.assert_array_equal(low.observations.spikes, high.observations.spikes)
    from state_space_practice.graph_place_field import graph_design_matrix

    z, valid = graph_design_matrix(
        geometry.env, geometry.basis, low.observations.time, low.observations.position
    )
    assert np.all(valid)
    assert_allclose(z, low.observations.design_matrix, atol=1e-14)
