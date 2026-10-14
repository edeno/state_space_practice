"""Proper field priors on a fixed physical node registry across geometry epochs."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def epoch_field_precision(
    adjacencies: tuple[NDArray[np.float64], ...],
    *,
    ridge: float = 0.5,
    smoothness: float = 1.0,
    retention: float = 0.5,
) -> NDArray[np.float64]:
    """Precision in baseline plus per-epoch physical deviations.

    The density is sum_e w_e' (ridge I + smoothness L_e) w_e plus
    retention * sum_{e>0} ||w_e - w_0||^2. No epoch contributes an
    unavailable spatial edge. Retention links corresponding physical nodes only.
    Disconnected components therefore have independent prior covariance.
    """
    if not adjacencies or ridge <= 0 or smoothness < 0 or retention < 0:
        raise ValueError(
            "A proper ridge and nonnegative spatial/retention penalties required"
        )
    g = len(adjacencies[0])
    epochs = len(adjacencies)
    precision = np.zeros((epochs * g, epochs * g))
    for epoch, adjacency in enumerate(adjacencies):
        a = np.asarray(adjacency, float)
        if (
            a.shape != (g, g)
            or not np.isfinite(a).all()
            or np.any(a < 0)
            or not np.allclose(a, a.T)
            or np.any(np.diag(a))
        ):
            raise ValueError(
                "Symmetric available-edge weights on one registered node grid required"
            )
        physical = ridge * np.eye(g) + smoothness * (np.diag(a.sum(1)) - a)
        transform = np.zeros((g, epochs * g))
        transform[:, :g] = np.eye(g)
        if epoch:
            transform[:, epoch * g : (epoch + 1) * g] = np.eye(g)
        precision += transform.T @ physical @ transform
        if epoch:
            precision[epoch * g : (epoch + 1) * g, epoch * g : (epoch + 1) * g] += (
                retention * np.eye(g)
            )
    return precision


def epoch_node_design(
    nodes: NDArray[np.int64],
    epoch: NDArray[np.int64] | int,
    *,
    n_nodes: int,
    n_epochs: int,
) -> NDArray[np.float64]:
    labels = np.asarray(nodes)
    epochs = np.broadcast_to(np.asarray(epoch), labels.shape)
    if (
        labels.ndim != 1
        or np.any(labels < 0)
        or np.any(labels >= n_nodes)
        or np.any(epochs < 0)
        or np.any(epochs >= n_epochs)
    ):
        raise ValueError("Registered physical nodes and known epoch labels required")
    rows = np.zeros((len(labels), n_nodes * n_epochs))
    rows[np.arange(len(labels)), labels] = 1
    different = epochs > 0
    rows[
        np.arange(len(labels))[different],
        epochs[different] * n_nodes + labels[different],
    ] = 1
    return rows
