"""Truncated graph modes against dense physical-field references."""

import numpy as np
import pytest
import scipy.linalg
from numpy.testing import assert_allclose

from state_space_practice import graph_place_field as graph

neurospatial = pytest.importorskip("neurospatial")
from neurospatial import Environment  # noqa: E402


def line_environment(n_nodes=120):
    return Environment.from_grid_mask(
        np.ones(n_nodes, dtype=bool), (np.arange(n_nodes + 1, dtype=float),)
    )


@pytest.fixture
def sparse_line():
    return line_environment()


@pytest.mark.parametrize("convention", ["distance", "inverse_distance"])
def test_sparse_modes_match_dense_fields_and_curvature(sparse_line, convention):
    laplacian = graph.build_graph_laplacian(sparse_line, convention)
    values, vectors = scipy.linalg.eigh(laplacian.toarray())
    basis = graph.build_graph_basis(
        sparse_line, rank=9, eigensolver="sparse", laplacian_convention=convention
    )
    assert_allclose(basis.eigvals, values[:9], atol=1e-11)
    assert_allclose(
        laplacian @ basis.eigvecs, basis.eigvecs * basis.eigvals, atol=1e-11
    )
    assert_allclose(basis.eigvecs.T @ basis.eigvecs, np.eye(9), atol=1e-11)
    # Compare fields/operators, not eigenvector signs or arbitrary coordinates.
    expected = (vectors[:, :9] / (0.3 + values[:9])) @ vectors[:, :9].T
    actual = (basis.eigvecs / (0.3 + basis.eigvals)) @ basis.eigvecs.T
    assert_allclose(actual, expected, atol=1e-10)
    assert basis.eigvals[0] == 0


def test_auto_truncation_avoids_full_dense_system(monkeypatch):
    env = line_environment(600)

    def forbidden(*args, **kwargs):
        pytest.fail("A truncated large graph must not allocate its full eigenbasis")

    monkeypatch.setattr(graph, "_full_eigensystem", forbidden)
    basis = graph.build_graph_basis(env, rank=12)
    assert_allclose(basis.eigvecs[:, 0], np.ones(600) / np.sqrt(600), atol=1e-12)
    # Nonconstant fields exercise more than the analytic null mode.
    assert basis.eigvals[-1] > 1e-3
    assert_allclose(basis.eigvecs.T @ basis.eigvecs, np.eye(12), atol=1e-11)
    assert not basis.eigvecs.flags.writeable


def test_sparse_disconnected_components_do_not_leak_and_keep_all_nulls():
    mask = np.ones(161, dtype=bool)
    mask[80] = False
    env = Environment.from_grid_mask(mask, (np.arange(162, dtype=float),))
    basis = graph.build_graph_basis(env, rank=8, eigensolver="sparse")
    assert basis.n_components == 2
    assert np.count_nonzero(basis.eigvals == 0) == 2
    for column in basis.eigvecs.T:
        support = np.flatnonzero(np.abs(column) > 1e-10)
        assert len(np.unique(basis.component_labels[support])) == 1
    for component in range(2):
        field = (basis.component_labels == component).astype(float)
        assert_allclose(basis.eigvecs @ (basis.eigvecs.T @ field), field, atol=1e-11)
    with pytest.raises(ValueError, match="null mode"):
        graph.build_graph_basis(env, rank=1, eigensolver="sparse")


def test_sparse_rank_cache_and_fresh_build_are_deterministic(sparse_line):
    first = graph.build_graph_basis(sparse_line, rank=12, eigensolver="sparse")
    smaller = graph.build_graph_basis(sparse_line, rank=8, eigensolver="sparse")
    assert np.shares_memory(first.eigvecs, smaller.eigvecs)
    again = graph.build_graph_basis(line_environment(), rank=12, eigensolver="sparse")
    assert_allclose(first.eigvecs, again.eigvecs, atol=1e-12)
    assert_allclose(first.eigvals, again.eigvals, atol=1e-12)


def test_sparse_bandwidth_rank_matches_full_cutoff(sparse_line):
    values = scipy.linalg.eigvalsh(graph.build_graph_laplacian(sparse_line).toarray())
    sigma, tol = 30.0, 1e-6
    expected = np.count_nonzero(values <= -np.log(tol) / (sigma**2 / 2))
    basis = graph.build_graph_basis(
        sparse_line, sigma=sigma, tol=tol, eigensolver="sparse"
    )
    assert 1 < expected < 20
    assert len(basis.eigvals) == expected
    assert_allclose(basis.eigvals, values[:expected], atol=1e-11)


def test_sparse_failure_is_explicit_and_validation_precedes_solve(
    sparse_line, monkeypatch
):
    def fail(*args, **kwargs):
        raise RuntimeError("injected ARPACK failure")

    monkeypatch.setattr(graph.sp.linalg, "eigsh", fail)
    with pytest.raises(ValueError, match="sparse eigensolver"):
        graph.build_graph_basis(sparse_line, rank=6, eigensolver="sparse")
    with pytest.raises(ValueError, match="eigensolver"):
        graph.build_graph_basis(sparse_line, rank=6, eigensolver="unknown")
    with pytest.raises(ValueError, match="sigma"):
        graph.build_graph_basis(sparse_line, sigma=-1, eigensolver="sparse")
