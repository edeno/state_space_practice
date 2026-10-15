"""Available-edge and disconnected prior checks in physical coordinates."""

import numpy as np
from numpy.testing import assert_allclose

from state_space_practice.multi_map_geometry_epochs import (
    epoch_field_precision,
    epoch_node_design,
)


def test_blocked_edges_and_disconnected_components_have_no_prior_coupling():
    a = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], float)
    b = a.copy()
    b[0, 1] = b[1, 0] = 0
    precision = epoch_field_precision((a, b))
    # Transform baseline/deviation to physical epoch fields.
    transform = np.block([[np.eye(4), np.zeros((4, 4))], [-np.eye(4), np.eye(4)]])
    physical = transform.T @ precision @ transform
    assert physical[4, 5] == 0
    assert physical[0, 1] < 0
    covariance = np.linalg.inv(physical)
    assert_allclose(covariance[np.ix_([3, 7], [0, 1, 2, 4, 5, 6])], 0, atol=1e-14)
    assert np.linalg.eigvalsh(precision).min() > 0


def test_node_reordering_and_coefficient_rotation_preserve_covariance_and_rates():
    a = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    b = a.copy()
    b[1, 2] = b[2, 1] = 0
    p = epoch_field_precision((a, b))
    rows = epoch_node_design(np.array([0, 2]), np.array([0, 1]), n_nodes=3, n_epochs=2)
    rotation = np.linalg.qr(np.random.default_rng(2022).normal(size=(6, 6)))[0]
    assert_allclose(
        rows @ np.linalg.inv(p) @ rows.T,
        (rows @ rotation)
        @ np.linalg.inv(rotation.T @ p @ rotation)
        @ (rows @ rotation).T,
        atol=1e-13,
    )
    order = np.array([2, 0, 1])
    node_order = np.argsort(order)
    both = np.r_[order, order + 3]
    other = epoch_field_precision((a[np.ix_(order, order)], b[np.ix_(order, order)]))
    assert_allclose(other, p[np.ix_(both, both)])
    reordered = epoch_node_design(
        node_order[np.array([0, 2])], np.array([0, 1]), n_nodes=3, n_epochs=2
    )
    assert_allclose(
        rows @ np.linalg.inv(p) @ rows.T,
        reordered @ np.linalg.inv(other) @ reordered.T,
        atol=1e-13,
    )
