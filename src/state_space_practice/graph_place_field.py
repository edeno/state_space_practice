"""Graph-Laplacian spatial substrate for a drifting place-field model.

This module is the *substrate seam* between ``neurospatial`` (which owns the spatial
environment — bins, connectivity, geodesic geometry) and the state-space inference in
this package. It turns a fitted ``neurospatial.Environment`` into a compact, geometry
-aware spatial basis (the smoothest eigenvectors of the environment's graph Laplacian)
plus the helpers a Poisson place-field model needs: a per-time design matrix, a per-bin
Poisson exposure (occupancy), and per-bin spike counts.

All per-bin arrays are over the environment's **active** bins (``env.n_bins`` = rows of
``env.bin_centers``); ``env.bin_sequence`` returns indices in this same ``0..n_bins-1``
space (or ``-1`` for out-of-bounds samples). There is no separate interior/full-grid
array here — scattering to a dense plotting grid is a ``neurospatial`` concern.

Laplacian choice
----------------
The convention is explicit rather than hidden inside the basis builder:

``"distance"`` (default)
    The public ``Environment.get_differential_operator()`` convention,
    ``L = D @ D.T``. Its edge weights are ``distance`` because ``D`` uses
    ``sqrt(distance)`` per edge. This preserves the original substrate behavior.
``"inverse_distance"``
    A conductance graph whose edge weights are ``1 / distance``. This is useful
    for sensitivity checks because nearby bins are coupled more strongly.

Both constructions are validated as finite symmetric graph Laplacians and the
selected convention is stored in ``GraphBasis``. ``neurospatial``'s own diffusion
smoothing uses a different finite-volume operator that is currently exposed only
through a private API. It is deliberately not copied here under a misleading
public name.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import warnings
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeVar, cast

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.sparse as sp
from jax import Array
from jax.typing import ArrayLike
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

from state_space_practice.em_driver import (
    restore_attributes,
    run_em,
    snapshot_attributes,
)
from state_space_practice.exceptions import (
    NonFiniteLikelihoodError,
    NotFittedError,
    StateSpaceWarning,
)
from state_space_practice.fitted_state import FittedAttribute, is_set
from state_space_practice.kalman import process_cov_residual_form, rts_backward_scan
from state_space_practice.laplace_smoothing import (
    LAPLACE_MODE_CHECKPOINT,
    poisson_laplace_smoother,
    resolve_parallel,
)
from state_space_practice.likelihood_optimization import (
    ScaleProfile,
    profile_grid,
    profile_scale,
    warn_if_unconverged,
)
from state_space_practice.multinomial_choice import _armijo_slack
from state_space_practice.point_process_kalman import (
    _log_line_search_failures,
    _validate_filter_numerics,
    glm_laplace_update,
    log_conditional_intensity,
    poisson_family,
)
from state_space_practice.sgd_fitting import SGDFittableMixin, SGDParams, SGDParamSpec
from state_space_practice.utils import (
    as_2d_count_matrix,
    psd_solve,
    symmetrize,
    typed_jit,
    validate_count_array,
    validate_int,
    validate_scalar,
)

if TYPE_CHECKING:
    from neurospatial import Environment

logger = logging.getLogger(__name__)

__all__ = [
    "GraphBasis",
    "LaplacianConvention",
    "SUPPORTED_LAPLACIAN_CONVENTIONS",
    "build_graph_laplacian",
    "build_graph_basis",
    "spectral_shape",
    "graph_design_matrix",
    "bin_occupancy",
    "bin_spike_counts",
    "validate_graph_laplacian",
    "spectral_precision",
    "parity_penalty",
    "fit_static_graph_glm",
    "static_log_evidence",
    "select_tau2_by_evidence",
    "GraphPlaceFieldModel",
    "SmootherDiagnostics",
]

# Attribute used to cache the full eigensystem on an Environment instance (keyed by the
# Laplacian's identity so a re-fit environment does not reuse a stale basis).
_CACHE_ATTR = "_graph_place_field_basis_cache"

LaplacianConvention = Literal["distance", "inverse_distance"]
SUPPORTED_LAPLACIAN_CONVENTIONS: tuple[LaplacianConvention, ...] = (
    "distance",
    "inverse_distance",
)


class GraphBasis(NamedTuple):
    """Truncated graph-Laplacian eigenbasis over an environment's active bins.

    Attributes
    ----------
    eigvecs : NDArray, shape (n_bins, rank)
        Smoothest eigenvectors of the selected graph Laplacian as columns,
        ordered by ascending eigenvalue. Row ``i`` is active bin ``i`` (same
        space as ``env.bin_sequence``). On a disconnected graph the eigenvectors
        are component-local (zero outside their connected component).
    eigvals : NDArray, shape (rank,)
        Corresponding eigenvalues (ascending, clipped to be non-negative). The first
        ``n_components`` entries are the null modes (0 up to eigensolver round-off;
        ``_full_eigensystem`` clips only negative round-off, so a tiny positive
        round-off value may remain).
    component_labels : NDArray, shape (n_bins,)
        Connected-component id (``0..n_components-1``) for each active bin.
    bin_sizes : NDArray, shape (n_bins,)
        Per-bin volume (``env.bin_sizes``) for integration/density. **Not** exposure.
    n_components : int
        Number of connected components (= number of retained null modes).
    env_key : tuple
        Identity fingerprint ``(n_bins, nnz, sha256 hex digest)`` of the
        environment's canonical CSR Laplacian and its convention. Consumers
        refuse a basis built for a different environment or convention.
    laplacian_convention : {"distance", "inverse_distance"}
        Edge-weight convention used to construct the Laplacian and eigenbasis.
    """

    eigvecs: NDArray[np.float64]
    eigvals: NDArray[np.float64]
    component_labels: NDArray[np.int_]
    bin_sizes: NDArray[np.float64]
    n_components: int
    env_key: tuple[int, int, str]
    laplacian_convention: LaplacianConvention = "distance"


def _validate_laplacian_convention(convention: str) -> LaplacianConvention:
    """Return a supported convention or raise at the public boundary."""
    if convention not in SUPPORTED_LAPLACIAN_CONVENTIONS:
        supported = ", ".join(repr(value) for value in SUPPORTED_LAPLACIAN_CONVENTIONS)
        raise ValueError(
            f"laplacian convention must be one of {supported}; got {convention!r}. "
            "The finite-volume operator is not exposed by neurospatial's public API."
        )
    return convention


def validate_graph_laplacian(
    laplacian: sp.spmatrix | NDArray[np.float64],
    *,
    n_bins: int | None = None,
    atol: float = 1e-10,
) -> None:
    """Validate the structural invariants of a weighted graph Laplacian.

    A finite symmetric matrix with zero row sums, non-negative diagonal, and
    non-positive off-diagonal entries is a symmetric diagonally dominant graph
    Laplacian and therefore positive semidefinite. These structural checks avoid
    performing another dense eigendecomposition solely for validation.
    """
    if not np.isfinite(atol) or atol < 0:
        raise ValueError(f"atol must be finite and non-negative, got {atol}.")
    matrix = sp.csr_matrix(laplacian, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"graph Laplacian must be square; got shape {matrix.shape}.")
    if matrix.shape[0] == 0:
        raise ValueError("graph Laplacian must contain at least one bin.")
    if n_bins is not None and matrix.shape != (n_bins, n_bins):
        raise ValueError(
            f"graph Laplacian must have shape ({n_bins}, {n_bins}); got {matrix.shape}."
        )
    if matrix.data.size and not np.all(np.isfinite(matrix.data)):
        raise ValueError("graph Laplacian must contain only finite values.")

    max_abs = float(np.max(np.abs(matrix.data))) if matrix.data.size else 0.0
    threshold = atol * max(1.0, max_abs)

    skew = matrix - matrix.T
    skew_max = float(np.max(np.abs(skew.data))) if skew.data.size else 0.0
    if skew_max > threshold:
        raise ValueError(
            f"graph Laplacian must be symmetric; maximum asymmetry is {skew_max:.3g}."
        )

    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    row_sum_max = float(np.max(np.abs(row_sums)))
    if row_sum_max > threshold:
        raise ValueError(
            "graph Laplacian row sums must be zero; "
            f"maximum absolute row sum is {row_sum_max:.3g}."
        )

    diagonal = matrix.diagonal()
    if np.any(diagonal < -threshold):
        raise ValueError("graph Laplacian diagonal entries must be non-negative.")
    coo = matrix.tocoo()
    off_diagonal = coo.data[coo.row != coo.col]
    if off_diagonal.size and np.any(off_diagonal > threshold):
        raise ValueError("graph Laplacian off-diagonal entries must be non-positive.")


def _inverse_distance_laplacian(env: Environment) -> sp.csr_matrix:
    """Construct a conductance Laplacian with edge weight ``1 / distance``."""
    graph = env.connectivity.copy()
    if graph.is_directed():
        raise ValueError("environment connectivity must be an undirected graph.")
    weight_name = "_state_space_practice_inverse_distance"
    for source, target, edge_data in graph.edges(data=True):
        if "distance" not in edge_data:
            raise ValueError(
                f"edge ({source}, {target}) is missing the required 'distance' "
                "attribute for inverse-distance weighting."
            )
        distance = float(edge_data["distance"])
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError(
                f"edge ({source}, {target}) distance must be positive and finite; "
                f"got {distance}."
            )
        edge_data[weight_name] = 1.0 / distance
    return sp.csr_matrix(
        nx.laplacian_matrix(
            graph,
            nodelist=range(env.n_bins),
            weight=weight_name,
        ),
        dtype=float,
    )


def build_graph_laplacian(
    env: Environment,
    convention: LaplacianConvention = "distance",
) -> sp.csr_matrix:
    """Build and validate the environment graph Laplacian.

    ``"distance"`` uses the public ``D @ D.T`` operator and preserves the
    original substrate behavior. ``"inverse_distance"`` treats reciprocal edge
    distance as graph conductance.
    """
    convention = _validate_laplacian_convention(convention)
    if convention == "distance":
        differential_operator = env.get_differential_operator()
        laplacian = sp.csr_matrix(
            differential_operator @ differential_operator.T, dtype=float
        )
    else:
        laplacian = _inverse_distance_laplacian(env)
    validate_graph_laplacian(laplacian, n_bins=env.n_bins)
    return laplacian


def _laplacian_key(
    laplacian: sp.spmatrix, convention: LaplacianConvention
) -> tuple[int, int, str]:
    """Collision-resistant identity of the canonical CSR matrix and convention."""
    matrix = sp.csr_matrix(laplacian, dtype=np.float64, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()

    # Fixed-width little-endian buffers make the digest independent of SciPy's
    # platform-specific sparse-index dtype and canonicalize negative signed zero.
    shape = np.asarray(matrix.shape, dtype="<i8")
    indptr = np.asarray(matrix.indptr, dtype="<i8")
    indices = np.asarray(matrix.indices, dtype="<i8")
    data = np.asarray(matrix.data, dtype="<f8").copy()
    data[data == 0.0] = 0.0

    digest = hashlib.sha256(convention.encode())
    for buffer in (shape, indptr, indices, data):
        digest.update(np.asarray(buffer.size, dtype="<i8").tobytes())
        digest.update(buffer.tobytes(order="C"))
    return int(matrix.shape[0]), int(matrix.nnz), digest.hexdigest()


def _env_key(env: Environment, convention: LaplacianConvention) -> tuple[int, int, str]:
    """Fingerprint of ``env`` under the requested Laplacian convention."""
    return _laplacian_key(build_graph_laplacian(env, convention), convention)


def _check_basis_matches_env(env: Environment, basis: GraphBasis) -> None:
    """Refuse a basis built for a different (or since-refit) environment.

    The basis rows and the ``bin_sequence`` ids the consumers index by must belong to
    the same environment; otherwise the design rows / counts are silently wrong (or,
    if ``env`` has more bins than the basis, a bare ``IndexError``). Cheap bin-count
    check first, then the Laplacian fingerprint (catches a same-size re-fit).
    """
    if basis.eigvecs.shape[0] != env.n_bins:
        raise ValueError(
            f"basis has {basis.eigvecs.shape[0]} bins but env has {env.n_bins} "
            "active bins; the basis was built for a different environment. "
            "Rebuild it with build_graph_basis(env)."
        )
    env_key = _env_key(env, basis.laplacian_convention)
    if basis.env_key != env_key:
        raise ValueError(
            "basis.env_key does not match this environment's Laplacian "
            f"({basis.env_key} != {env_key}); the basis was built for a different "
            "(or since-refit) environment. Rebuild it with build_graph_basis(env)."
        )


def _resolve_rank(
    eigvals: NDArray[np.float64],
    n_components: int,
    rank: int | None,
    sigma: float | None,
    tol: float,
) -> int:
    """Resolve the number of modes to keep.

    An explicit ``rank`` that is too small **raises** (never a silent clamp); only the
    bandwidth-driven auto-rank is floored at ``n_components`` so every null mode is
    retained.
    """
    n_available = int(eigvals.shape[0])
    if rank is not None:
        rank = int(rank)
        if rank < n_components:
            raise ValueError(
                f"rank={rank} < n_components={n_components} would drop a null mode; "
                f"raise rank to at least {n_components} (or use rank=None)."
            )
        return min(rank, n_available)
    if sigma is None:
        return n_available
    if not sigma > 0:
        raise ValueError(f"sigma (smoothing bandwidth) must be positive, got {sigma}.")
    if not 0.0 < tol < 1.0:
        raise ValueError(f"tol must lie in (0, 1), got {tol}.")
    # Keep every mode whose heat-kernel weight exp(-(sigma**2/2) * lambda) >= tol.
    lambda_cut = -np.log(tol) / (sigma**2 / 2.0)
    keep = int(np.searchsorted(eigvals, lambda_cut, side="right"))
    return max(keep, n_components)


def _full_eigensystem(
    laplacian: sp.spmatrix, labels: NDArray[np.int_], n_components: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Component-local dense eigendecomposition of the graph Laplacian.

    Each connected component is decomposed on its own so every eigenvector is localized
    to a single component (zero elsewhere); the null space is then exactly one constant
    mode per component. Each mode's sign is fixed so its first non-negligible entry
    is positive. Returns all ``n_bins`` modes sorted by ascending eigenvalue.
    """
    n_bins = laplacian.shape[0]
    laplacian = laplacian.tocsr()
    val_parts: list[NDArray[np.float64]] = []
    vec_parts: list[NDArray[np.float64]] = []
    for component in range(n_components):
        idx = np.flatnonzero(labels == component)
        block = laplacian[idx][:, idx].toarray()
        block = 0.5 * (block + block.T)  # symmetrize away round-off
        w, v = scipy.linalg.eigh(block)
        w = np.clip(w, 0.0, None)
        # eigh's signs are arbitrary and differ across LAPACK builds; make each
        # mode's first non-negligible entry positive so the basis reproduces.
        lead = np.argmax(np.abs(v) > 1e-6 * np.abs(v).max(axis=0), axis=0)
        v = v * np.sign(v[lead, np.arange(v.shape[1])])
        padded = np.zeros((n_bins, v.shape[1]))
        padded[idx] = v
        val_parts.append(w)
        vec_parts.append(padded)
    eigvals = np.concatenate(val_parts)
    eigvecs = np.concatenate(vec_parts, axis=1)
    order = np.argsort(eigvals, kind="stable")
    return eigvals[order], eigvecs[:, order]


def _truncated_component_modes(
    laplacian: sp.csr_matrix, rank: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lowest component-local modes with a deterministic sparse solve.

    The analytic constant mode is retained exactly. ARPACK failure is explicit;
    a failed truncated request never silently allocates a full large matrix.
    """
    n_nodes = laplacian.shape[0]
    if rank == 1:
        return np.zeros(1), np.ones((n_nodes, 1)) / np.sqrt(n_nodes)
    if rank >= n_nodes:
        values, vectors = scipy.linalg.eigh(laplacian.toarray())
    else:
        scale = max(float(np.max(laplacian.diagonal())), np.finfo(float).tiny)
        try:
            values, vectors = sp.linalg.eigsh(
                laplacian,
                k=rank,
                sigma=-1e-6 * scale,
                which="LM",
                v0=np.random.default_rng(0).standard_normal(n_nodes),
                tol=1e-12,
            )
        except (RuntimeError, sp.linalg.ArpackError) as error:
            raise ValueError(
                "The sparse eigensolver failed; retry with a feasible explicit "
                "dense reference or adjust the requested rank."
            ) from error
    order = np.argsort(values, kind="stable")
    values = np.clip(values[order][:rank], 0.0, None)
    vectors = np.array(vectors[:, order][:, :rank], dtype=float)
    constant = np.ones(n_nodes) / np.sqrt(n_nodes)
    values[0], vectors[:, 0] = 0.0, constant
    vectors[:, 1:] -= constant[:, None] * (constant @ vectors[:, 1:])[None, :]
    vectors[:, 1:] /= np.linalg.norm(vectors[:, 1:], axis=0)
    pivots = np.argmax(np.abs(vectors), axis=0)
    vectors *= np.where(vectors[pivots, np.arange(rank)] < 0, -1.0, 1.0)
    return values, vectors


def _sparse_eigensystem(
    laplacian: sp.csr_matrix,
    labels: NDArray[np.int_],
    n_components: int,
    rank: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Merge component-local modes with O(n_bins * rank) retained mode storage.

    Sparse factorization and ARPACK workspace have additional graph-dependent cost.
    """
    per_component = rank - n_components + 1
    parts: list[tuple[NDArray[np.int_], NDArray[np.float64], NDArray[np.float64]]] = []
    for component in range(n_components):
        indices = np.flatnonzero(labels == component)
        block = laplacian[indices][:, indices].tocsr()
        values, vectors = _truncated_component_modes(
            block, min(per_component, len(indices))
        )
        parts.append((indices, values, vectors))
    all_values = np.concatenate([part[1] for part in parts])
    all_components = np.concatenate(
        [np.full(len(part[1]), i, dtype=int) for i, part in enumerate(parts)]
    )
    all_modes = np.concatenate([np.arange(len(part[1])) for part in parts])
    order = np.argsort(all_values, kind="stable")[:rank]
    # Pad only the retained global columns, not every candidate component mode.
    vectors = np.zeros((laplacian.shape[0], rank))
    for column, index in enumerate(order):
        indices, _, modes = parts[all_components[index]]
        vectors[indices, column] = modes[:, all_modes[index]]
    return all_values[order], vectors


def build_graph_basis(
    env: Environment,
    rank: int | None = None,
    *,
    sigma: float | None = None,
    tol: float = 1e-6,
    laplacian_convention: LaplacianConvention = "distance",
    eigensolver: Literal["auto", "dense", "sparse"] = "auto",
) -> GraphBasis:
    """Build (and cache) the truncated graph-Laplacian eigenbasis for ``env``.

    The default uses the public distance-weighted Laplacian ``L = D @ D.T`` from
    ``env.get_differential_operator()``; ``laplacian_convention`` can instead
    request inverse-distance conductance (see the module docstring). The basis is
    built locally because ``neurospatial`` does not expose its diffusion
    eigenbasis publicly.

    Parameters
    ----------
    env : neurospatial.Environment
        A fitted environment.
    rank : int or None, optional
        Number of smoothest modes to keep. ``None`` (default) keeps all modes unless
        ``sigma`` is given. An explicit ``rank`` below the number of connected
        components raises. ``rank`` is capped at ``env.n_bins``.
    sigma : float or None, optional
        Heat-kernel scale in the selected operator convention. It is not
        automatically a Gaussian width in physical coordinates. When
        ``rank is None`` and ``sigma`` is set, every mode with heat-kernel weight
        ``exp(-(sigma**2/2) * lambda) >= tol`` is kept (floored at ``n_components``).
    tol : float, optional
        Heat-kernel weight cutoff for bandwidth-driven truncation, by default 1e-6.
    laplacian_convention : {"distance", "inverse_distance"}, optional
        Explicit edge-weight convention. The default ``"distance"`` preserves
        the original ``Environment.get_differential_operator()`` behavior.
    eigensolver : {"auto", "dense", "sparse"}, optional
        ``auto`` uses sparse truncated component solves for graphs above 256
        bins when fewer than half the modes are requested. Small/full systems
        retain the dense reference. ``sparse`` requests truncated solves even
        on small graphs; a full-rank request still needs a dense decomposition.
        Bandwidth selection probes low modes until it brackets the cutoff.
        Cache entries retain the requested modes, not a mandatory full basis.
        Degenerate eigenvectors can rotate when rank changes; compare fields
        or subspaces rather than transferring raw coefficients between bases.

    Returns
    -------
    GraphBasis
        The truncated eigenbasis; arrays are read-only and cached on ``env``.
        Each eigenvector's first non-negligible entry is positive, so the basis
        does not depend on the platform's eigensolver sign choice.
    """
    if eigensolver not in ("auto", "dense", "sparse"):
        raise ValueError("eigensolver must be auto, dense, or sparse")
    if rank is not None:
        rank = validate_int(rank, "rank", positive=True)
    elif sigma is not None:
        sigma = validate_scalar(sigma, "sigma", positive=True)
        if not 0 < tol < 1:
            raise ValueError("tol must lie in (0, 1)")
    laplacian_convention = _validate_laplacian_convention(laplacian_convention)
    laplacian = build_graph_laplacian(env, laplacian_convention)
    n_components, labels = connected_components(laplacian, directed=False)

    # Fingerprinting preserves geometry invalidation. Exact requests are cached;
    # a larger available system can serve a smaller request without another solve.
    cache = getattr(env, _CACHE_ATTR, None)
    key = _laplacian_key(laplacian, laplacian_convention)
    if cache is None or cache.get("key") != key:
        cache = {"key": key, "systems": {}, "labels": labels}
        # An environment that forbids attribute assignment simply skips caching.
        with contextlib.suppress(AttributeError):
            setattr(env, _CACHE_ATTR, cache)

    # Accept an old full-basis cache carried by a pickled Environment.
    if "systems" not in cache:
        cache["systems"] = {
            (eigensolver, env.n_bins): (cache["eigvals"], cache["eigvecs"])
        }

    def system(count: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        systems = cache["systems"]
        candidates = sorted(
            c for solver, c in systems if solver == eigensolver and c >= count
        )
        if candidates:
            values, vectors = systems[eigensolver, candidates[0]]
            return values[:count], vectors[:, :count]
        dense = (
            eigensolver == "dense"
            or count == env.n_bins
            or (
                eigensolver == "auto"
                and (env.n_bins <= 256 or count >= env.n_bins // 2)
            )
        )
        if dense:
            values, vectors = _full_eigensystem(laplacian, labels, int(n_components))
            stored_count = env.n_bins
        else:
            values, vectors = _sparse_eigensystem(
                laplacian, labels, int(n_components), count
            )
            stored_count = count
        values.setflags(write=False)
        vectors.setflags(write=False)
        systems[eigensolver, stored_count] = values, vectors
        return values[:count], vectors[:, :count]

    if rank is not None:
        keep = _resolve_rank(np.empty(env.n_bins), int(n_components), rank, None, tol)
        eigvals, eigvecs = system(keep)
    elif sigma is None:
        eigvals, eigvecs = system(env.n_bins)
    else:
        cutoff = -np.log(tol) / (sigma**2 / 2)
        probe = min(env.n_bins, max(32, int(n_components) + 1))
        while True:
            values, vectors = system(probe)
            if probe == env.n_bins or values[-1] > cutoff:
                keep = _resolve_rank(values, int(n_components), None, sigma, tol)
                eigvals, eigvecs = values[:keep], vectors[:, :keep]
                break
            probe = min(env.n_bins, 2 * probe)

    # np.array (a copy), not np.asarray: freezing below must not make the
    # environment's own borrowed bin_sizes array read-only.
    bin_sizes = np.array(env.bin_sizes, dtype=float)
    basis = GraphBasis(
        eigvecs=eigvecs,
        eigvals=eigvals,
        component_labels=np.asarray(cache["labels"]),
        bin_sizes=bin_sizes,
        n_components=int(n_components),
        laplacian_convention=laplacian_convention,
        env_key=key,
    )
    for arr in (basis.eigvecs, basis.eigvals, basis.component_labels, basis.bin_sizes):
        arr.setflags(write=False)
    return basis


def spectral_shape(
    eigvals: NDArray[np.float64], kappa2: float, alpha: float = 1.0
) -> NDArray[np.float64]:
    """Spectral-Matérn diagonal shape ``S = (kappa2 + lambda) ** (-alpha)``.

    ``kappa2 > 0`` keeps every entry finite, including the null modes (``lambda = 0`` ->
    ``kappa2 ** (-alpha)``), so the singular ``1 / lambda`` is never formed. This is the
    diagonal (in the eigenbasis) shape shared by the prior ``P0 = tau2 * S`` and the
    per-neuron drift ``Q_c = q_c * S``.

    Parameters
    ----------
    eigvals : NDArray, shape (rank,)
        Laplacian eigenvalues (non-negative).
    kappa2 : float
        Inverse-lengthscale squared; must be positive.
    alpha : float, optional
        Smoothness exponent, by default 1.0; must be positive.

    Returns
    -------
    NDArray, shape (rank,)
        The strictly positive spectral shape.
    """
    if not kappa2 > 0:
        raise ValueError(
            f"kappa2 (inverse-lengthscale^2) must be positive, got {kappa2}."
        )
    if not alpha > 0:
        raise ValueError(f"alpha (smoothness) must be positive, got {alpha}.")
    return (kappa2 + np.asarray(eigvals, dtype=float)) ** (-alpha)


def _bin_ids(
    env: Environment,
    times: NDArray[np.float64],
    trajectory: NDArray[np.float64],
) -> NDArray[np.int_]:
    """Per-sample active-bin ids on the ``times`` grid (``-1`` out-of-bounds).

    ``dedup=False`` is required: the ``bin_sequence`` default (``dedup=True``) collapses
    consecutive repeats, returning fewer rows than ``n_time`` and misaligning spikes /
    design matrix / time.
    """
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim == 1:
        trajectory = trajectory[:, None]
    # neurospatial types bin_sequence with a ``Self: EnvironmentProtocol`` bound
    # that mypy does not recognize the concrete Environment as satisfying; the
    # call is valid at runtime. The ignore is needed only when the optional
    # neurospatial types are installed; minimal CI environments omit them.
    ids = env.bin_sequence(  # type: ignore[misc, unused-ignore]
        np.asarray(times, dtype=float), trajectory, dedup=False, outside_value=-1
    )
    return np.asarray(ids, dtype=np.int_)


def _validate_interpolation(interpolation: str) -> None:
    if interpolation not in ("nearest", "linear"):
        raise ValueError(
            f"interpolation must be 'nearest' or 'linear', got {interpolation!r}."
        )
    if interpolation == "linear":
        raise NotImplementedError(
            "linear interpolation is not implemented; only nearest-bin lookup is "
            "supported."
        )


def graph_design_matrix(
    env: Environment,
    basis: GraphBasis,
    times: NDArray[np.float64],
    trajectory: NDArray[np.float64],
    *,
    interpolation: str = "nearest",
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Per-time design matrix ``Z`` and a ``valid`` row mask.

    ``Z[t] = Phi[bin_id(t)]`` — the basis evaluated at the animal's bin at time ``t``.
    Bin ids come from ``env.bin_sequence(..., dedup=False)`` and index ``basis.eigvecs``
    directly (both live in the ``0..n_bins-1`` active-bin space). Out-of-bounds samples
    (bin id ``-1``) get ``valid=False`` and a zero design row; callers drop/mask those
    rows consistently across spikes, ``Z`` and times.

    Parameters
    ----------
    env : neurospatial.Environment
    basis : GraphBasis
    times : NDArray, shape (n_time,)
    trajectory : NDArray, shape (n_time,) or (n_time, n_dims)
    interpolation : {"nearest"}, optional
        Only nearest-bin lookup is implemented; ``"linear"`` is accepted by the
        signature but not yet supported.

    Returns
    -------
    Z : NDArray, shape (n_time, rank)
    valid : NDArray[bool], shape (n_time,)
        ``True`` where the sample fell inside the environment.
    """
    _validate_interpolation(interpolation)
    _check_basis_matches_env(env, basis)
    bin_ids = _bin_ids(env, times, trajectory)
    valid = bin_ids >= 0
    rank = basis.eigvecs.shape[1]
    Z = np.zeros((bin_ids.shape[0], rank), dtype=float)
    Z[valid] = basis.eigvecs[bin_ids[valid]]
    return Z, valid


def bin_occupancy(
    env: Environment,
    times: NDArray[np.float64],
    trajectory: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Poisson exposure (seconds spent in each active bin) from ``dt`` x visit counts.

    Computed from the **same** ``bin_sequence(dedup=False)`` binning as
    :func:`bin_spike_counts`, so occupancy and counts are aligned by construction
    (``occupancy_i == 0`` implies ``count_i == 0``). Not weighted by ``bin_sizes`` —
    that is for density/integration, not exposure. (``neurospatial.Environment.occupancy``
    uses an interval/gap-aware allocation that can leave a spiked bin with zero exposure;
    this per-sample version avoids that ill-posed offset.)

    Parameters
    ----------
    env : neurospatial.Environment
    times : NDArray, shape (n_time,)
    trajectory : NDArray, shape (n_time,) or (n_time, n_dims)
    dt : float
        Sampling interval in seconds; must be positive.

    Returns
    -------
    NDArray, shape (n_bins,)
        Seconds of exposure in each active bin.
    """
    if not dt > 0:
        raise ValueError(f"dt must be positive, got {dt}.")
    bin_ids = _bin_ids(env, times, trajectory)
    valid = bin_ids >= 0
    counts = np.bincount(bin_ids[valid], minlength=env.n_bins).astype(float)
    return counts * float(dt)


def bin_spike_counts(
    env: Environment,
    spikes: NDArray[np.float64],
    times: NDArray[np.float64],
    trajectory: NDArray[np.float64],
    basis: GraphBasis,
) -> NDArray[np.float64]:
    """Aggregate per-time spike counts into per-active-bin counts.

    ``spikes`` is per-time counts of shape ``(n_time,)`` or ``(n_time, n_neurons)`` (bin
    raw spike-time arrays onto the ``times`` grid first). Uses the same
    ``bin_sequence(dedup=False)`` ids as :func:`graph_design_matrix` /
    :func:`bin_occupancy`; out-of-bounds samples are excluded.

    Parameters
    ----------
    env : neurospatial.Environment
    spikes : NDArray, shape (n_time,) or (n_time, n_neurons)
        Per-time spike counts.
    times : NDArray, shape (n_time,)
    trajectory : NDArray, shape (n_time,) or (n_time, n_dims)
    basis : GraphBasis
        Built from ``env``; used to assert the basis and ``env`` share one active-bin
        space, so the returned ``(n_bins, ...)`` counts align with the basis rows
        indexed in :func:`graph_design_matrix`.

    Returns
    -------
    NDArray, shape (n_bins, n_neurons)
        Per-active-bin summed spike counts.
    """
    _check_basis_matches_env(env, basis)
    spikes = np.asarray(spikes, dtype=float)
    if spikes.ndim == 1:
        spikes = spikes[:, None]
    bin_ids = _bin_ids(env, times, trajectory)
    if spikes.shape[0] != bin_ids.shape[0]:
        raise ValueError(
            f"spikes has {spikes.shape[0]} time rows but trajectory/times has "
            f"{bin_ids.shape[0]}."
        )
    valid = bin_ids >= 0
    n_neurons = spikes.shape[1]
    out = np.zeros((env.n_bins, n_neurons), dtype=float)
    np.add.at(out, bin_ids[valid], spikes[valid])
    return out


def laplacian_matches_distance_weight(env: Environment) -> bool:
    """True if ``get_differential_operator`` gives the distance-weighted Laplacian.

    A cheap invariant check (used by the contract test): ``D @ D.T`` must equal
    ``nx.laplacian_matrix(env.connectivity, weight="distance")``.
    """
    L = build_graph_laplacian(env, convention="distance").toarray()
    L_nx = nx.laplacian_matrix(
        env.connectivity, nodelist=range(env.n_bins), weight="distance"
    ).toarray()
    return bool(np.allclose(L, L_nx, atol=1e-9))


def spectral_precision(
    eigvals: NDArray[np.float64],
    tau2: float,
    kappa2: float,
    alpha: float = 1.0,
) -> NDArray[np.float64]:
    """Diagonal prior precision ``P0^{-1} = diag((kappa2 + lambda)^alpha / tau2)``.

    The reciprocal of the prior variance ``tau2 * S`` with ``S`` the spectral shape.
    Finite at the null modes because ``kappa2 > 0``.

    Parameters
    ----------
    eigvals : NDArray, shape (rank,)
        Laplacian eigenvalues (non-negative).
    tau2 : float
        Prior amplitude; must be positive.
    kappa2 : float
        Inverse-lengthscale squared; must be positive.
    alpha : float, optional
        Smoothness exponent, by default 1.0; must be positive.

    Returns
    -------
    NDArray, shape (rank,)
        Diagonal prior precision.
    """
    if not tau2 > 0:
        raise ValueError(f"tau2 (prior amplitude) must be positive, got {tau2}.")
    shape = spectral_shape(eigvals, kappa2, alpha)  # validates kappa2, alpha > 0
    return 1.0 / (tau2 * shape)


def parity_penalty(
    eigvals: NDArray[np.float64], n_components: int
) -> NDArray[np.float64]:
    """Pure ``diag(lambda)`` penalty with the null modes left unpenalized.

    The first ``n_components`` entries (the per-component null modes, ordered first by
    :func:`build_graph_basis`) are set to zero so they act as unpenalized per-component
    intercepts. This is the MRF-parity configuration: the penalty is the eigenvalues
    themselves and the REML counterpart counts only positive eigenvalues.

    Parameters
    ----------
    eigvals : NDArray, shape (rank,)
        Laplacian eigenvalues (non-negative, ascending).
    n_components : int
        Number of leading null modes to zero out.

    Returns
    -------
    NDArray, shape (rank,)
        ``eigvals`` with the first ``n_components`` entries set to zero.
    """
    penalty = np.array(eigvals, dtype=float)
    if n_components < 0 or n_components > penalty.shape[0]:
        raise ValueError(
            f"n_components={n_components} out of range for {penalty.shape[0]} modes."
        )
    penalty[:n_components] = 0.0
    return penalty


@partial(typed_jit, static_argnames=("max_iter",))
def _fit_static_graph_glm_core(
    Phi: Array,
    occ: Array,
    counts_2d: Array,
    penalty: Array,
    tolerance: Array,
    *,
    max_iter: int,
) -> tuple[Array, Array, Array]:
    """Compiled Newton solve shared across static fits and evidence evaluations."""
    rank = Phi.shape[1]
    dtype = Phi.dtype
    Lam = jnp.diag(penalty)
    eye = jnp.eye(rank, dtype=dtype)
    visited = occ > 0
    # log-offset; unvisited bins contribute nothing (mu forced to 0 there).
    log_occ = jnp.where(visited, jnp.log(jnp.where(visited, occ, 1.0)), 0.0)

    def _loss(w: Array, y: Array) -> Array:
        eta = Phi @ w + log_occ
        mu = jnp.where(visited, jnp.exp(eta), 0.0)
        poisson_nll = jnp.sum(jnp.where(visited, mu - y * eta, 0.0))
        return poisson_nll + 0.5 * (w @ (penalty * w))

    def _derivatives(w: Array, y: Array) -> tuple[Array, Array]:
        mu = jnp.where(visited, jnp.exp(Phi @ w + log_occ), 0.0)
        grad = Phi.T @ (mu - y) + penalty * w
        hess = Phi.T @ (mu[:, None] * Phi) + Lam
        return grad, hess

    def _fit_one(y: Array) -> tuple[Array, Array, Array]:
        gradient_scale = 1.0 + jnp.sum(y)

        def _step(
            carry: tuple[Array, Array], _: None
        ) -> tuple[tuple[Array, Array], None]:
            w, converged = carry
            current_loss = _loss(w, y)
            grad, hess = _derivatives(w, y)
            delta = psd_solve(hess, grad)
            directional_derivative = grad @ delta
            # Near tolerance the remaining step can lower the loss by less than
            # its round-off; without slack, rounding can reject that step on
            # every iteration and the solve stalls until max_iter.
            slack = _armijo_slack(dtype) * (1.0 + jnp.abs(current_loss))
            is_descent = (
                (~converged)
                & jnp.isfinite(directional_derivative)
                & (directional_derivative > 0.0)
            )

            def _backtrack(
                line_carry: tuple[Array, Array, Array], _: None
            ) -> tuple[tuple[Array, Array, Array], None]:
                step_size, accepted, accepted_w = line_carry
                trial_w = w - step_size * delta
                trial_loss = _loss(trial_w, y)
                sufficient_decrease = (
                    (~accepted)
                    & is_descent
                    & jnp.isfinite(trial_loss)
                    & (
                        trial_loss
                        <= current_loss
                        - 1e-4 * step_size * directional_derivative
                        + slack
                    )
                )
                accepted_w = jnp.where(sufficient_decrease, trial_w, accepted_w)
                accepted = accepted | sufficient_decrease
                step_size = jnp.where(accepted, step_size, 0.5 * step_size)
                return (step_size, accepted, accepted_w), None

            (_step_size, accepted, candidate_w), _backtrack_history = jax.lax.scan(
                _backtrack,
                (
                    jnp.asarray(1.0, dtype=dtype),
                    jnp.asarray(False),
                    w,
                ),
                None,
                length=60,
            )
            new_w = jnp.where(accepted & (~converged), candidate_w, w)
            new_grad, _new_hessian = _derivatives(new_w, y)
            new_converged = converged | (
                jnp.max(jnp.abs(new_grad)) <= tolerance * gradient_scale
            )
            return (new_w, new_converged), None

        initial_w = jnp.zeros(rank, dtype=dtype)
        initial_grad, _ = _derivatives(initial_w, y)
        initially_converged = (
            jnp.max(jnp.abs(initial_grad)) <= tolerance * gradient_scale
        )
        (w, converged), _ = jax.lax.scan(
            _step,
            (initial_w, initially_converged),
            None,
            length=max_iter,
        )
        mu = jnp.where(visited, jnp.exp(Phi @ w + log_occ), 0.0)
        cov = psd_solve(Phi.T @ (mu[:, None] * Phi) + Lam, eye)
        return w, symmetrize(cov), converged

    weights, cov, converged = jax.vmap(_fit_one, in_axes=1)(counts_2d)
    return weights, cov, converged


def fit_static_graph_glm(
    counts: ArrayLike,
    occupancy: ArrayLike,
    eigvecs: ArrayLike,
    penalty_diag: ArrayLike,
    *,
    max_iter: int = 25,
    tol: float = 1e-8,
) -> tuple[Array, Array]:
    """Penalized per-bin Poisson GLM in the eigenbasis (damped Newton).

    Fits ``count_i ~ Poisson(exp(Phi_i w) * occ_i)`` with a diagonal quadratic penalty
    ``0.5 * w^T diag(penalty_diag) w``. Grouping the per-time Poisson likelihood by bin
    with a ``log(occupancy)`` offset makes this the exact ``Q -> 0`` static limit of the
    drifting model, and the MRF-parity target.

    Parameters
    ----------
    counts : ArrayLike, shape (n_bins,) or (n_bins, n_neurons)
        Per-active-bin spike counts (from :func:`bin_spike_counts`).
    occupancy : ArrayLike, shape (n_bins,)
        Per-active-bin exposure in seconds (from :func:`bin_occupancy`).
    eigvecs : ArrayLike, shape (n_bins, rank)
        The basis ``Phi`` (``GraphBasis.eigvecs``).
    penalty_diag : ArrayLike, shape (rank,)
        Diagonal penalty ``P0^{-1}`` (from :func:`spectral_precision` or
        :func:`parity_penalty`). Any unpenalized modes must be identified by
        bins with positive occupancy and must have a finite optimum.
    max_iter : int, optional
        Maximum Newton iterations, by default 25.
    tol : float, optional
        Relative gradient convergence tolerance, by default ``1e-8``.

    Returns
    -------
    weights : Array, shape (rank,) or (n_neurons, rank)
        MAP coefficients.
    cov : Array, shape (rank, rank) or (n_neurons, rank, rank)
        Laplace posterior covariance, the inverse of (Fisher information +
        penalty), at the MAP.

    Raises
    ------
    ValueError
        If occupied design rows do not identify every unpenalized mode, or if a
        neuron's MAP is not finite because an unpenalized mode can lower its rate
        in bins without spikes and leave the bins with spikes unchanged. In
        particular, a parity fit requires visiting every graph component whose
        constant mode is retained, and the neuron must spike in each of them.
    """
    counts_np = np.asarray(counts)
    validate_count_array(counts_np, "counts", allow_empty=False)
    if counts_np.ndim not in (1, 2):
        raise ValueError(
            "counts must have shape (n_bins,) or (n_bins, n_neurons); "
            f"got shape {counts_np.shape}."
        )

    Phi_np = np.asarray(eigvecs, dtype=float)
    if Phi_np.ndim != 2 or min(Phi_np.shape) == 0:
        raise ValueError(
            "eigvecs must be a non-empty array with shape (n_bins, rank); "
            f"got shape {Phi_np.shape}."
        )
    if not np.all(np.isfinite(Phi_np)):
        raise ValueError("eigvecs must contain only finite values.")

    occ_np = np.asarray(occupancy, dtype=float)
    if occ_np.ndim != 1 or occ_np.shape[0] != Phi_np.shape[0]:
        raise ValueError(
            "occupancy must have shape (n_bins,) matching eigvecs; "
            f"got {occ_np.shape} and {Phi_np.shape}."
        )
    if not np.all(np.isfinite(occ_np)) or np.any(occ_np < 0):
        raise ValueError("occupancy must contain only finite, non-negative values.")
    if counts_np.shape[0] != Phi_np.shape[0]:
        raise ValueError(
            "counts and eigvecs must have the same n_bins; "
            f"got {counts_np.shape[0]} and {Phi_np.shape[0]}."
        )

    penalty_np = np.asarray(penalty_diag, dtype=float)
    rank = Phi_np.shape[1]
    if penalty_np.shape != (rank,):
        raise ValueError(
            f"penalty_diag must have shape ({rank},); got {penalty_np.shape}."
        )
    if not np.all(np.isfinite(penalty_np)) or np.any(penalty_np < 0):
        raise ValueError("penalty_diag must contain only finite, non-negative values.")
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(
        max_iter, (int, np.integer)
    ):
        raise ValueError(f"max_iter must be a positive integer; got {max_iter!r}.")
    if max_iter <= 0:
        raise ValueError(f"max_iter must be a positive integer; got {max_iter!r}.")
    tol_arr = np.asarray(tol)
    if tol_arr.shape != () or not np.isfinite(tol_arr) or float(tol_arr) <= 0:
        raise ValueError(f"tol must be a finite positive scalar; got {tol!r}.")

    counts_2d_np = counts_np[:, None] if counts_np.ndim == 1 else counts_np
    if np.any((occ_np == 0) & np.any(counts_2d_np > 0, axis=1)):
        raise ValueError("counts must be zero in bins with zero occupancy.")

    # Positive penalties identify their coordinates regardless of data coverage.
    # The observed design must identify the remaining flat-prior directions;
    # otherwise psd_solve would hide a structurally singular Hessian with jitter.
    unpenalized = penalty_np == 0.0
    if np.any(unpenalized):
        observed_free_design = Phi_np[occ_np > 0][:, unpenalized]
        n_free = int(np.sum(unpenalized))
        identifiable = False
        if observed_free_design.shape[0] >= n_free:
            column_scale = np.max(np.abs(observed_free_design), axis=0)
            if np.all(column_scale > 0):
                identifiable = bool(
                    np.linalg.matrix_rank(observed_free_design / column_scale) == n_free
                )
        if not identifiable:
            raise ValueError(
                "Unpenalized modes are not identifiable from bins with positive "
                "occupancy; visit the missing graph components, reduce the basis, "
                "or use a positive penalty."
            )
        observed_counts = counts_2d_np[occ_np > 0]
        unbounded = [
            neuron
            for neuron in range(observed_counts.shape[1])
            if _has_recession_direction(
                observed_free_design / column_scale, observed_counts[:, neuron] > 0
            )
        ]
        if unbounded:
            raise ValueError(
                f"Neuron(s) {unbounded} have no finite MAP: an unpenalized mode "
                "can lower the rate in occupied bins without spikes while leaving "
                "bins with spikes unchanged (for example, a visited graph "
                "component where the neuron is silent); use a positive penalty."
            )

    dtype = jnp.result_type(Phi_np, occ_np, penalty_np, jnp.float32)
    Phi = jnp.asarray(Phi_np, dtype=dtype)
    occ = jnp.asarray(occ_np, dtype=dtype)
    counts_arr = jnp.asarray(counts_np, dtype=dtype)
    single = counts_arr.ndim == 1
    counts_2d = counts_arr[:, None] if single else counts_arr
    penalty = jnp.asarray(penalty_np, dtype=dtype)
    weights, cov, converged = _fit_static_graph_glm_core(
        Phi,
        occ,
        counts_2d,
        penalty,
        jnp.asarray(float(tol_arr), dtype=dtype),
        max_iter=max_iter,
    )
    n_unconverged = int(jnp.sum(~converged))
    if n_unconverged:
        # A non-converged solve returns a MAP far from the optimum and a Laplace
        # covariance evaluated off the stationary point; surface it rather than let
        # it silently poison tau2 selection or the EM warm-start.
        warnings.warn(
            f"fit_static_graph_glm: {n_unconverged}/{counts_2d.shape[1]} "
            f"neuron(s) did not reach the gradient tolerance {float(tol_arr):.1e} "
            f"within max_iter={max_iter}; raise max_iter or check the "
            "conditioning of penalty_diag / counts.",
            StateSpaceWarning,
            stacklevel=2,
        )
    if single:
        return weights[0], cov[0]
    return weights, cov


def _has_recession_direction(
    design: NDArray[np.float64], spiking: NDArray[np.bool_]
) -> bool:
    """Whether a coefficient direction lowers some silent bin's log rate,
    raises none, and leaves every spiking bin's log rate unchanged.

    Along such a direction the unpenalized Poisson negative log-likelihood
    decreases without reaching a minimum, so the MAP is not finite. ``design``,
    shape ``(n_occupied_bins, n_free)``, must have full column rank, which keeps
    the linear program bounded; ``spiking`` marks bins with positive counts.
    """
    silent = design[~spiking]
    if silent.shape[0] == 0:
        return False
    n_silent = silent.shape[0]
    result = scipy.optimize.linprog(
        silent.sum(axis=0),  # total log-rate change over silent bins
        A_ub=np.vstack((silent, -silent)),
        b_ub=np.concatenate((np.zeros(n_silent), np.ones(n_silent))),
        A_eq=design[spiking] if spiking.any() else None,
        b_eq=np.zeros(int(spiking.sum())) if spiking.any() else None,
        bounds=(None, None),
        method="highs",
    )
    # Any such direction rescales to reach -1 in some silent bin, so the
    # optimum is either 0 or at most -1.
    return bool(result.fun < -0.5)


def static_log_evidence(
    counts: ArrayLike,
    occupancy: ArrayLike,
    eigvecs: ArrayLike,
    eigvals: ArrayLike,
    *,
    tau2: float,
    kappa2: float,
    alpha: float = 1.0,
) -> float:
    """Laplace log-evidence of the static graph GLM at amplitude ``tau2``.

    ``log Z(tau2) ~ [y.eta - mu] - 0.5 w^T Lam w + 0.5 logdet(Lam) - 0.5 logdet(H)``
    evaluated at the MAP ``w``, with ``Lam = P0^{-1}`` the spectral precision and
    ``H = Phi^T diag(mu) Phi + Lam``. Constant ``log(count!)`` terms are dropped (they
    do not depend on ``tau2``). Summed over neurons for multi-neuron ``counts``.

    Parameters
    ----------
    counts : ArrayLike, shape (n_bins,) or (n_bins, n_neurons)
        Per-active-bin spike counts (from :func:`bin_spike_counts`).
    occupancy : ArrayLike, shape (n_bins,)
        Per-active-bin exposure in seconds (from :func:`bin_occupancy`).
    eigvecs : ArrayLike, shape (n_bins, rank)
        The basis ``Phi`` (``GraphBasis.eigvecs``).
    eigvals : ArrayLike, shape (rank,)
        Laplacian eigenvalues (``GraphBasis.eigvals``).
    tau2 : float
        Prior amplitude; must be positive.
    kappa2 : float
        Inverse-lengthscale squared; must be positive.
    alpha : float, optional
        Smoothness exponent, by default 1.0.

    Returns
    -------
    float
        Laplace log-evidence, summed over neurons for multi-neuron ``counts``.
    """
    Phi = jnp.asarray(eigvecs)
    occ = jnp.asarray(occupancy)
    counts_arr = jnp.asarray(counts)
    single = counts_arr.ndim == 1
    counts_2d = counts_arr[:, None] if single else counts_arr
    prec = jnp.asarray(spectral_precision(np.asarray(eigvals), tau2, kappa2, alpha))
    Lam = jnp.diag(prec)
    weights, _ = fit_static_graph_glm(counts_arr, occ, Phi, prec)
    weights_2d = weights[None, :] if single else weights
    visited = occ > 0
    log_occ = jnp.where(visited, jnp.log(jnp.where(visited, occ, 1.0)), 0.0)
    # logdet(Lam) is constant across neurons; sign of prec is positive.
    logdet_lam = jnp.sum(jnp.log(prec))

    def _one(w: Array, y: Array) -> Array:
        eta = Phi @ w + log_occ
        mu = jnp.where(visited, jnp.exp(eta), 0.0)
        data_term = jnp.sum(jnp.where(visited, y * eta - mu, 0.0))
        hess = Phi.T @ (mu[:, None] * Phi) + Lam
        _, logdet_h = jnp.linalg.slogdet(hess)
        return cast(
            Array,
            data_term - 0.5 * (w @ (prec * w)) + 0.5 * logdet_lam - 0.5 * logdet_h,
        )

    ev = jax.vmap(_one, in_axes=(0, 1))(weights_2d, counts_2d.astype(Phi.dtype))
    return float(jnp.sum(ev))


def select_tau2_by_evidence(
    counts: ArrayLike,
    occupancy: ArrayLike,
    basis: GraphBasis,
    *,
    kappa2: float,
    alpha: float = 1.0,
    bounds: tuple[float, float] = (1e-4, 1e4),
) -> float:
    """Return the ``tau2`` maximizing :func:`static_log_evidence`.

    Samples a grid of 65 points in ``log tau2``, refines each candidate maximum
    with a bounded scalar search, and compares the refined peaks, grid values,
    and interval endpoints. The evidence need not be unimodal; the grid locates
    candidate peaks rather than guaranteeing a global optimum for arbitrarily
    narrow peaks or wide bounds.

    Parameters
    ----------
    counts : ArrayLike, shape (n_bins,) or (n_bins, n_neurons)
        Per-active-bin spike counts (from :func:`bin_spike_counts`).
    occupancy : ArrayLike, shape (n_bins,)
        Per-active-bin exposure in seconds (from :func:`bin_occupancy`).
    basis : GraphBasis
        Supplies ``eigvecs`` and ``eigvals`` for the evidence evaluation.
    kappa2 : float
        Inverse-lengthscale squared; must be positive.
    alpha : float, optional
        Smoothness exponent, by default 1.0.
    bounds : tuple[float, float], optional
        Search interval for ``tau2``, by default ``(1e-4, 1e4)``; both endpoints
        must be finite and positive, with the lower strictly below the upper.

    Returns
    -------
    float
        The evidence-maximizing ``tau2``. A ``StateSpaceWarning`` is emitted
        when it is a search bound.
    """
    bounds_arr = np.asarray(bounds, dtype=float)
    if (
        bounds_arr.shape != (2,)
        or not np.all(np.isfinite(bounds_arr))
        or np.any(bounds_arr <= 0)
        or bounds_arr[0] >= bounds_arr[1]
    ):
        raise ValueError(
            "bounds must be two finite positive values with lower < upper; "
            f"got {bounds!r}."
        )
    lo, hi = np.log(bounds_arr)
    evaluations: dict[float, float] = {}

    def _neg_ev(log_tau2: float) -> float:
        if log_tau2 not in evaluations:
            value = -static_log_evidence(
                counts,
                occupancy,
                basis.eigvecs,
                basis.eigvals,
                tau2=float(np.exp(log_tau2)),
                kappa2=kappa2,
                alpha=alpha,
            )
            if not np.isfinite(value):
                raise RuntimeError(
                    "tau2 evidence optimization produced non-finite evidence."
                )
            evaluations[log_tau2] = value
        return evaluations[log_tau2]

    grid = np.linspace(lo, hi, 65)
    losses = np.array([_neg_ev(float(value)) for value in grid])
    best = int(np.argmin(losses))
    best_x, best_loss = float(grid[best]), float(losses[best])

    if np.ptp(losses) > 0:
        # Also refine boundary basins: a peak may lie between the endpoint and
        # its first grid neighbour. Keep the endpoints themselves as candidates.
        candidates = []
        if losses[0] <= losses[1]:
            candidates.append(0)
        for i in range(1, grid.size - 1):
            if (
                losses[i] <= losses[i - 1]
                and losses[i] <= losses[i + 1]
                and (losses[i] < losses[i - 1] or losses[i] < losses[i + 1])
            ):
                candidates.append(i)
        if losses[-1] <= losses[-2]:
            candidates.append(grid.size - 1)
        for i in candidates:
            interval = (grid[max(0, i - 1)], grid[min(grid.size - 1, i + 1)])
            result = scipy.optimize.minimize_scalar(
                _neg_ev, bounds=interval, method="bounded"
            )
            if (
                not result.success
                or not np.isfinite(result.x)
                or not np.isfinite(result.fun)
            ):
                raise RuntimeError(
                    f"tau2 evidence optimization failed: {result.message}"
                )
            if result.fun < best_loss:
                best_x, best_loss = float(result.x), float(result.fun)

    # Preserve the exact supplied endpoints instead of exp(log(bound)) rounding.
    if best_x in (lo, hi):
        warnings.warn(
            "tau2 evidence is maximized at the tau2 search bound "
            f"{float(np.exp(best_x)):.3g}; widen bounds.",
            StateSpaceWarning,
            stacklevel=2,
        )
        return float(bounds_arr[0] if best_x == lo else bounds_arr[1])
    return float(np.exp(best_x))


class _GraphObservationUpdate(NamedTuple):
    mean: Array
    covariance: Array
    log_evidence: Array
    failed_line_search: Array
    relative_newton_step: Array


class _GraphFilterCarry(NamedTuple):
    mean: Array
    covariance: Array
    log_evidence: Array
    failed_bins: Array
    unconverged_bins: Array
    max_relative_step: Array


def _log_graph_newton_nonconvergence(
    n_unconverged: Array,
    n_observed: Array,
    max_relative_step: Array,
    *,
    max_newton_iter: int,
) -> None:
    """Report exhausted Newton budgets, including under jit/grad/vmap."""
    n = int(np.asarray(n_unconverged))
    if n:
        logger.warning(
            "GraphPlaceFieldModel: Newton updates did not converge in %d/%d "
            "observed time bins with max_newton_iter=%d (largest remaining "
            "relative log-rate step %.3g; tolerance 1e-6). Increase "
            "max_newton_iter; the posterior and evidence are unconverged.",
            n,
            int(np.asarray(n_observed)),
            max_newton_iter,
            float(np.asarray(max_relative_step)),
        )


@partial(typed_jit, static_argnames=("dt", "max_log_count", "max_newton_iter"))
def _masked_graph_point_process_filter(
    init_mean: Array,
    init_cov: Array,
    design_matrix: Array,
    spikes: Array,
    valid: Array,
    transition_matrix: Array,
    process_cov: Array,
    *,
    dt: float,
    max_log_count: float,
    max_newton_iter: int,
) -> tuple[Array, Array, Array]:
    """Filter one neuron on the full time grid with masked observations.

    Unlike :func:`stochastic_point_process_filter`, the first observation is
    conditioned directly on ``(init_mean, init_cov)``.  Subsequent rows receive one
    dynamics transition each.  A row whose position is invalid skips only the
    observation update; its dynamics propagation remains in the state trajectory.
    Iterated updates report remaining projected Newton steps above a relative
    tolerance of 1e-6. This checks local conditional modes, not the joint mode
    of the trajectory or accuracy of the Gaussian posterior approximation.

    Parameters
    ----------
    init_mean : Array, shape (rank,)
        Prior mean conditioning the first observation.
    init_cov : Array, shape (rank, rank)
        Prior covariance conditioning the first observation.
    design_matrix : Array, shape (n_time, rank)
        Per-time design rows ``Z`` (basis evaluated at the animal's position).
    spikes : Array, shape (n_time,)
        Per-time spike counts for this neuron.
    valid : Array, shape (n_time,)
        Boolean mask; ``False`` rows skip the observation update but still
        receive a dynamics transition.
    transition_matrix : Array, shape (rank, rank)
        State transition matrix ``A``.
    process_cov : Array, shape (rank, rank)
        Process noise covariance ``Q``.
    dt : float
        Sampling interval in seconds, passed to the Poisson observation family.
    max_log_count : float
        Clamp on the log conditional intensity, passed to the Poisson
        observation family.
    max_newton_iter : int
        Maximum Newton iterations for each per-time Laplace update.

    Returns
    -------
    filtered_mean : Array, shape (n_time, rank)
        Filtered state means.
    filtered_cov : Array, shape (n_time, rank, rank)
        Filtered state covariances.
    marginal_ll : Array, scalar
        Total marginal log-likelihood summed over time bins.
    """
    family = poisson_family(dt, max_log_count=max_log_count)

    def _observation_update(
        prior_mean: Array,
        prior_cov: Array,
        design_row: Array,
        spike_count: Array,
        is_valid: Array,
    ) -> _GraphObservationUpdate:
        def _observed(_: None) -> _GraphObservationUpdate:
            def _eta(state: Array) -> Array:
                return jnp.atleast_1d(log_conditional_intensity(design_row, state))

            def _grad_eta(_state: Array) -> Array:
                return design_row[None, :]

            mean, cov, ll, n_failed_iterations = glm_laplace_update(
                prior_mean,
                prior_cov,
                jnp.atleast_1d(spike_count),
                _eta,
                family,
                grad_eta_func=_grad_eta,
                max_newton_iter=max_newton_iter,
                return_line_search_failures=True,
            )
            relative_step = jnp.zeros((), dtype=prior_mean.dtype)
            if max_newton_iter > 1:
                # The rank-one likelihood changes only eta=z.T w. Its prior
                # variance v=z.T P z reduces the remaining Newton step to
                # [eta-eta0 + v*(mu-y)] / [1+v*mu], without another matrix solve.
                eta = design_row @ mean
                eta0 = design_row @ prior_mean
                v = design_row @ prior_cov @ design_row
                mu = family.mean(jnp.atleast_1d(eta))[0]
                correction = (eta - eta0 + v * (mu - spike_count)) / (1 + v * mu)
                relative_step = jnp.abs(correction) / (1 + jnp.abs(eta))
            return _GraphObservationUpdate(
                mean,
                cov,
                ll,
                (n_failed_iterations > 0).astype(jnp.int32),
                relative_step,
            )

        def _missing(_: None) -> _GraphObservationUpdate:
            return _GraphObservationUpdate(
                prior_mean,
                prior_cov,
                jnp.zeros((), dtype=prior_mean.dtype),
                jnp.zeros((), dtype=jnp.int32),
                jnp.zeros((), dtype=prior_mean.dtype),
            )

        return cast(
            _GraphObservationUpdate,
            jax.lax.cond(is_valid, _observed, _missing, operand=None),
        )

    first_mean, first_cov, first_ll, first_failed, first_step = _observation_update(
        init_mean,
        init_cov,
        design_matrix[0],
        spikes[0],
        valid[0],
    )

    def _step(
        carry: _GraphFilterCarry,
        args: tuple[Array, Array, Array],
    ) -> tuple[_GraphFilterCarry, tuple[Array, Array]]:
        (
            previous_mean,
            previous_cov,
            marginal_ll,
            n_failed_bins,
            n_unconverged,
            max_step,
        ) = carry
        design_row, spike_count, is_valid = args
        prior_mean = transition_matrix @ previous_mean
        prior_cov = symmetrize(
            transition_matrix @ previous_cov @ transition_matrix.T + process_cov
        )
        posterior_mean, posterior_cov, log_likelihood, failed, step = (
            _observation_update(
                prior_mean,
                prior_cov,
                design_row,
                spike_count,
                is_valid,
            )
        )
        marginal_ll = marginal_ll + log_likelihood
        return _GraphFilterCarry(
            posterior_mean,
            posterior_cov,
            marginal_ll,
            n_failed_bins + failed,
            n_unconverged + (step > 1e-6).astype(jnp.int32),
            jnp.maximum(max_step, step),
        ), (
            posterior_mean,
            posterior_cov,
        )

    (
        (_, _, marginal_ll, n_failed_bins, n_unconverged, max_step),
        (
            remaining_mean,
            remaining_cov,
        ),
    ) = jax.lax.scan(
        _step,
        _GraphFilterCarry(
            first_mean,
            first_cov,
            first_ll,
            first_failed,
            (first_step > 1e-6).astype(jnp.int32),
            first_step,
        ),
        (design_matrix[1:], spikes[1:], valid[1:]),
    )
    filtered_mean = jnp.concatenate((first_mean[None, :], remaining_mean), axis=0)
    filtered_cov = jnp.concatenate((first_cov[None, :, :], remaining_cov), axis=0)
    if max_newton_iter > 1:
        # The observed-row denominator is dynamic under jit/grad; share the
        # existing host-side warning policy through a callback. With no observed
        # rows the failure count is zero; clamp the denominator to avoid 0/0.
        jax.debug.callback(
            partial(
                _log_line_search_failures,
                max_newton_iter=max_newton_iter,
                name="GraphPlaceFieldModel",
                unit="observed time bins",
            ),
            n_failed_bins,
            n_units=jnp.maximum(jnp.sum(valid), 1),
        )
        jax.debug.callback(
            partial(_log_graph_newton_nonconvergence, max_newton_iter=max_newton_iter),
            n_unconverged,
            jnp.sum(valid),
            max_step,
        )
    return filtered_mean, filtered_cov, marginal_ll


_Out = TypeVar("_Out")


def _vmap_by_noise_structure(
    fn: Callable[..., _Out],
    static_neurons: tuple[bool, ...] | None,
    *batched: Array,
    batch_size: int | None = None,
) -> _Out:
    """``vmap`` ``fn(static_noise, *args)`` over neurons, grouped by noise.

    With ``static_neurons`` known, static and drifting neurons are vmapped as
    separate groups so each runs only its own joint solver (a batched
    ``lax.cond`` would evaluate both); outputs are restored to neuron order.
    ``None`` vmaps every neuron with the automatic branch choice. ``batch_size``
    vmaps at most that many neurons at once (``lax.map`` over chunks), bounding
    device memory. Each chunk is ``jax.checkpoint``-ed: reverse mode through the
    map would otherwise keep every chunk's intermediates. The checkpoint saves
    the joint smoother's converged mode (``LAPLACE_MODE_CHECKPOINT``), so with
    ``static_neurons`` known the backward pass recomputes one chunk's exact
    Newton map and final linear pass, not its adaptive iteration. With
    ``static_neurons=None`` the iteration sits inside a batched ``lax.cond``,
    whose internal names the policy cannot save, and is replayed.
    """

    def over_neurons(flag: bool | None, *args: Array) -> _Out:
        if batch_size is None:
            return jax.vmap(partial(fn, flag))(*args)
        chunk = jax.checkpoint(
            lambda xs: fn(flag, *xs),
            prevent_cse=False,
            policy=jax.checkpoint_policies.save_only_these_names(
                LAPLACE_MODE_CHECKPOINT
            ),
        )
        return cast(_Out, jax.lax.map(chunk, tuple(args), batch_size=batch_size))

    if static_neurons is None:
        return over_neurons(None, *batched)
    mask = np.asarray(static_neurons, dtype=bool)
    groups = [(np.flatnonzero(m), flag) for m, flag in ((~mask, False), (mask, True))]
    groups = [(index, flag) for index, flag in groups if index.size]
    outputs = [
        over_neurons(flag, *(b[index] for b in batched)) for index, flag in groups
    ]
    if len(outputs) == 1:
        return outputs[0]
    order = np.argsort(np.concatenate([index for index, _ in groups]))
    return cast(
        _Out,
        jax.tree.map(lambda *parts: jnp.concatenate(parts)[order], *outputs),
    )


def _graph_neuron_log_evidence(
    params: SGDParams,
    Z: Array,
    spikes: Array,
    valid: Array,
    eigvals: Array,
    transition: Array,
    *,
    dt: float,
    alpha: float,
    max_log_count: float,
    max_newton_iter: int,
    inference_method: Literal["sequential", "joint"],
    max_smoother_iter: int,
    static_neurons: tuple[bool, ...] | None,
    parallel: bool,
    neuron_batch_size: int | None,
) -> Array:
    """Per-neuron log evidence, shape ``(n_neurons,)``; traced by its callers.

    ``static_neurons`` (joint inference) marks neurons whose drift is exactly
    zero; they are evaluated with zero noise and contribute no drift gradient.
    """
    S = (params["kappa2"] + eigvals) ** (-alpha)
    P0 = jnp.diag(params["tau2"] * S)

    def one(static_noise: bool | None, m0: Array, spk: Array, q: Array) -> Array:
        if inference_method == "joint":
            result = poisson_laplace_smoother(
                m0,
                P0,
                transition,
                jnp.zeros_like(P0) if static_noise else jnp.diag(q * S),
                Z,
                spk,
                valid,
                dt=dt,
                max_iter=max_smoother_iter,
                static_noise=static_noise,
                parallel=parallel,
            )
            return jnp.where(result.converged, result.log_evidence, -jnp.inf)
        return _masked_graph_point_process_filter(
            m0,
            P0,
            Z,
            spk,
            valid,
            transition,
            jnp.diag(q * S),
            dt=dt,
            max_log_count=max_log_count,
            max_newton_iter=max_newton_iter,
        )[2]

    return _vmap_by_noise_structure(
        one,
        static_neurons if inference_method == "joint" else None,
        params["init_mean"],
        spikes,
        params["drift_scale"],
        batch_size=neuron_batch_size,
    )


_GRAPH_LOSS_STATIC_ARGS = (
    "dt",
    "alpha",
    "max_log_count",
    "max_newton_iter",
    "inference_method",
    "max_smoother_iter",
    "parallel",
    "neuron_batch_size",
)


@partial(typed_jit, static_argnames=(*_GRAPH_LOSS_STATIC_ARGS, "static_neurons"))
def _graph_forward_loss(
    params: SGDParams,
    Z: Array,
    spikes: Array,
    valid: Array,
    eigvals: Array,
    transition: Array,
    *,
    dt: float,
    alpha: float,
    max_log_count: float,
    max_newton_iter: int,
    inference_method: Literal["sequential", "joint"],
    max_smoother_iter: int,
    static_neurons: tuple[bool, ...] | None = None,
    parallel: bool = False,
    neuron_batch_size: int | None = None,
) -> Array:
    """Pure shared objective (negative log evidence summed over neurons)."""
    return -jnp.sum(
        _graph_neuron_log_evidence(
            params,
            Z,
            spikes,
            valid,
            eigvals,
            transition,
            dt=dt,
            alpha=alpha,
            max_log_count=max_log_count,
            max_newton_iter=max_newton_iter,
            inference_method=inference_method,
            max_smoother_iter=max_smoother_iter,
            static_neurons=static_neurons,
            parallel=parallel,
            neuron_batch_size=neuron_batch_size,
        )
    )


@partial(typed_jit, static_argnames=(*_GRAPH_LOSS_STATIC_ARGS, "static"))
def _graph_profile_losses(
    params: SGDParams,
    Z: Array,
    spikes: Array,
    valid: Array,
    eigvals: Array,
    transition: Array,
    drift_values: Array,
    *,
    dt: float,
    alpha: float,
    max_log_count: float,
    max_newton_iter: int,
    inference_method: Literal["sequential", "joint"],
    max_smoother_iter: int,
    static: bool,
    parallel: bool = False,
    neuron_batch_size: int | None = None,
) -> Array:
    """Per-neuron negative log evidence at shared drift values.

    Every neuron takes each value of ``drift_values`` (shape ``(n_values,)``,
    coefficient units; all zero when ``static``) in turn. One compiled call
    replaces ``n_values * n_neurons`` host round trips. Returns shape
    ``(n_values, n_neurons)``.
    """
    n_neurons = spikes.shape[0]

    def at(drift: Array) -> Array:
        return -_graph_neuron_log_evidence(
            dict(params, drift_scale=jnp.full(n_neurons, drift)),
            Z,
            spikes,
            valid,
            eigvals,
            transition,
            dt=dt,
            alpha=alpha,
            max_log_count=max_log_count,
            max_newton_iter=max_newton_iter,
            inference_method=inference_method,
            max_smoother_iter=max_smoother_iter,
            static_neurons=(static,) * n_neurons,
            parallel=parallel,
            neuron_batch_size=neuron_batch_size,
        )

    return cast(Array, jax.lax.map(at, drift_values))


class SmootherDiagnostics(NamedTuple):
    """Joint smoother convergence diagnostics, one entry per neuron.

    Attributes
    ----------
    relative_newton_step : Array, shape (n_neurons,)
        ``max|Δ| / (1 + max|path|)`` of the last proposed Newton step.
    n_iterations : Array, shape (n_neurons,)
    n_rejected_steps : Array, shape (n_neurons,)
    converged : Array of bool, shape (n_neurons,)
    """

    relative_newton_step: Array
    n_iterations: Array
    n_rejected_steps: Array
    converged: Array


class _PosteriorSummary(NamedTuple):
    """What the EM M-step needs from one neuron's smoothed posterior.

    ``initial_mean`` ``(rank,)`` and ``initial_cov`` ``(rank, rank)`` are the
    first state's moments; ``increment_cov`` ``(rank, rank)`` is the expected
    increment covariance ``E[(w_{t+1} - A w_t)(·)ᵀ]`` averaged over transitions.
    """

    initial_mean: Array
    initial_cov: Array
    increment_cov: Array


def _summarize_posterior(
    mean: Array, covariance: Array, cross_covariance: Array, transition: Array
) -> _PosteriorSummary:
    """Reduce one neuron's smoothed moments to the M-step's sufficient summaries.

    ``mean`` ``(n_time, rank)``, ``covariance`` ``(n_time, rank, rank)``,
    ``cross_covariance`` ``Cov(w_t, w_{t+1})`` ``(n_time - 1, rank, rank)``.
    """
    if mean.shape[0] < 2:
        increment_cov = jnp.zeros_like(covariance[0])
    else:
        increment_cov = process_cov_residual_form(
            mean,
            covariance[1:].sum(0),
            covariance[:-1].sum(0),
            cross_covariance.sum(0),
            transition,
        )
    return _PosteriorSummary(mean[0], covariance[0], increment_cov)


class _GraphNeuronInference(NamedTuple):
    mean: Array
    covariance: Array | None
    cross_covariance: Array | None
    log_evidence: Array
    filtered_mean: Array | None
    filtered_covariance: Array | None
    summary: _PosteriorSummary
    diagnostics: SmootherDiagnostics | None


@partial(
    typed_jit,
    static_argnames=(
        "dt",
        "max_log_count",
        "max_newton_iter",
        "inference_method",
        "max_smoother_iter",
        "static_neurons",
        "parallel",
        "neuron_batch_size",
        "store_covariances",
    ),
)
def _graph_posterior(
    init_mean: Array,
    spikes: Array,
    drift_scale: Array,
    Z: Array,
    valid: Array,
    P0: Array,
    S: Array,
    transition: Array,
    *,
    dt: float,
    max_log_count: float,
    max_newton_iter: int,
    inference_method: Literal["sequential", "joint"],
    max_smoother_iter: int,
    static_neurons: tuple[bool, ...] | None,
    parallel: bool = False,
    neuron_batch_size: int | None = None,
    store_covariances: bool = True,
) -> _GraphNeuronInference:
    """Per-neuron posterior inference as one compiled program.

    Shapes: ``init_mean`` ``(n_neurons, rank)``, ``spikes`` ``(n_neurons,
    n_time)``, ``drift_scale`` ``(n_neurons,)``; outputs carry a leading
    ``n_neurons`` axis. Compiling the whole batch keeps the filter's host
    callbacks inside a single dispatch. Without ``store_covariances`` the
    ``(n_time, rank, rank)`` outputs are ``None``; the means, evidence and
    M-step summaries are always returned.
    """

    def one(
        static_noise: bool | None, m0: Array, spk: Array, q_c: Array
    ) -> _GraphNeuronInference:
        Q = jnp.zeros_like(P0) if static_noise else jnp.diag(q_c * S)
        filtered_mean: Array | None = None
        filtered_cov: Array | None = None
        diagnostics: SmootherDiagnostics | None = None
        if inference_method == "joint":
            result = poisson_laplace_smoother(
                m0,
                P0,
                transition,
                Q,
                Z,
                spk,
                valid,
                dt=dt,
                max_iter=max_smoother_iter,
                static_noise=static_noise,
                parallel=parallel,
            )
            smoother_mean, smoother_cov, smoother_cross_cov = (
                result.mean,
                result.covariance,
                result.cross_covariance,
            )
            marginal_ll = jnp.where(result.converged, result.log_evidence, -jnp.inf)
            diagnostics = SmootherDiagnostics(
                result.relative_newton_step,
                result.n_iterations,
                result.n_rejected_steps,
                result.converged,
            )
        else:
            filtered_mean, filtered_cov, marginal_ll = (
                _masked_graph_point_process_filter(
                    m0,
                    P0,
                    Z,
                    spk,
                    valid,
                    transition,
                    Q,
                    dt=dt,
                    max_log_count=max_log_count,
                    max_newton_iter=max_newton_iter,
                )
            )
            smoother_mean, smoother_cov, smoother_cross_cov = rts_backward_scan(
                filtered_mean, filtered_cov, transition, Q
            )
        return _GraphNeuronInference(
            smoother_mean,
            smoother_cov if store_covariances else None,
            smoother_cross_cov if store_covariances else None,
            marginal_ll,
            filtered_mean,
            filtered_cov if store_covariances else None,
            _summarize_posterior(
                smoother_mean, smoother_cov, smoother_cross_cov, transition
            ),
            diagnostics,
        )

    return _vmap_by_noise_structure(
        one,
        static_neurons,
        init_mean,
        spikes,
        drift_scale,
        batch_size=neuron_batch_size,
    )


def _padded_neuron_blocks(
    static_neurons: tuple[bool, ...] | None, n_neurons: int, block: int
) -> list[tuple[NDArray[np.intp], int]]:
    """Neuron blocks that share one compiled posterior per noise group.

    ``_graph_posterior`` compiles once per block shape and static/drifting
    pattern. Neurons are grouped by noise structure (one group when
    ``static_neurons`` is None) and each group is cut into blocks of
    ``min(block, group size)``; a group's last block is padded by repeating
    its final neuron, so every block of a group compiles to the same program.
    Returns each block's neuron indices and its count of unpadded neurons.
    """
    mask = np.zeros(n_neurons, dtype=bool)
    if static_neurons is not None:
        mask = np.asarray(static_neurons, dtype=bool)
    blocks = []
    for group in (np.flatnonzero(~mask), np.flatnonzero(mask)):
        if not group.size:
            continue
        size = min(block, group.size)
        for start in range(0, group.size, size):
            index = group[start : start + size]
            blocks.append(
                (np.pad(index, (0, size - index.size), mode="edge"), index.size)
            )
    return blocks


class GraphPlaceFieldModel(SGDFittableMixin):
    """Track a drifting place-field over a graph-Laplacian eigenbasis.

    Latent state per neuron ``c`` is ``w_{c,t} in R^rank``, the coefficients on the
    smoothest ``rank`` eigenvectors ``Phi`` of the environment graph Laplacian. The
    log-rate map is ``eta_{c,t} = Phi w_{c,t}``; at the animal's position ``z_t = Phi[bin(t)]``
    the point-process log-intensity is ``z_t^T w_{c,t}`` and spikes are Poisson with rate
    ``exp(z_t^T w_{c,t}) * dt``. The coefficients drift as a random walk
    ``w_{c,t} = w_{c,t-1} + eps_t``, ``eps_t ~ N(0, q_c * S)`` with the spectral shape
    ``S = (kappa2 I + diag(lambda))^(-alpha)`` shared by the prior ``P0 = tau2 * S``.

    The primary output is the posterior trajectory of the spatial log-rate field,
    available from :meth:`predict_log_rate_trajectory`. ``q_c`` controls how quickly
    that field may drift; recovering its generating value is not required for tracking.
    The normal fitting path learns drift, initial amplitude, spatial shape and
    component baseline prior means from training-data joint Laplace evidence.
    An explicit zero-drift candidate competes with positive-scale profiles;
    bounded L-BFGS uses full-sequence gradients. Set ``update_drift_scale=False``
    for a supplied scale. ``fit_em`` and ``fit_sgd`` retain experimental alternatives.
    With fitted shape, q and kappa2 can trade off; ``field_drift_scale_`` gives
    the resulting mean active-bin log-rate increment variance per transition.

    Requires ``jax.config.update("jax_enable_x64", True)`` before importing
    the package; joint Newton convergence (relative step 1e-8) is not
    reachable in float32.

    ``smoother_diagnostics_`` (joint inference only) holds per-neuron
    :class:`SmootherDiagnostics`; it is unset after a sequential-inference fit.
    With ``store_covariances=False`` the per-time covariance attributes
    (``smoother_cov``, ``smoother_cross_cov``, and under sequential inference
    ``filtered_cov``) are not kept. ``filtered_mean`` / ``filtered_cov`` are
    produced only by sequential inference.
    """

    smoother_mean: FittedAttribute[Array] = FittedAttribute()
    smoother_cov: FittedAttribute[Array] = FittedAttribute()
    smoother_cross_cov: FittedAttribute[Array] = FittedAttribute()
    filtered_mean: FittedAttribute[Array] = FittedAttribute()
    filtered_cov: FittedAttribute[Array] = FittedAttribute()
    drift_profiles_: FittedAttribute[tuple[ScaleProfile, ...]] = FittedAttribute()
    smoother_diagnostics_: FittedAttribute[SmootherDiagnostics] = FittedAttribute()
    parameter_bound_hits_: FittedAttribute[tuple[str, ...]] = FittedAttribute()
    # Per-neuron M-step summaries and the data the posterior was inferred from
    # (recomputes covariances on demand when they are not stored).
    _posterior_summary: FittedAttribute[_PosteriorSummary] = FittedAttribute()
    _inference_data: FittedAttribute[tuple[Array, Array, Array]] = FittedAttribute()
    _fit_output_attrs = (
        "smoother_mean",
        "smoother_cov",
        "smoother_cross_cov",
        "filtered_mean",
        "filtered_cov",
        "drift_profiles_",
        "smoother_diagnostics_",
        "parameter_bound_hits_",
        "_posterior_summary",
        "_inference_data",
    )

    def __init__(
        self,
        env: Environment,
        dt: float,
        *,
        rank: int | None = None,
        sigma: float | None = None,
        kappa2: float = 1.0,
        alpha: float = 1.0,
        tau2: float = 1.0,
        init_drift_scale: float = 1e-3,
        interpolation: Literal["nearest"] = "nearest",
        laplacian_convention: LaplacianConvention = "distance",
        update_drift_scale: bool = True,
        update_amplitude: bool = True,
        update_init_mean: bool = True,
        update_kappa2: bool = True,
        max_firing_rate_hz: float = 500.0,
        max_newton_iter: int = 5,
        inference_method: Literal["sequential", "joint"] = "joint",
        max_smoother_iter: int = 50,
        parallel: bool | None = None,
        neuron_batch_size: int | None = None,
        store_covariances: bool = True,
    ) -> None:
        """Build the graph basis and initialize model hyperparameters.

        Parameters
        ----------
        env : neurospatial.Environment
            A fitted environment; supplies the graph substrate for
            :func:`build_graph_basis`.
        dt : float
            Sampling interval in seconds; must be positive.
        rank : int or None, optional
            Number of smoothest graph-Laplacian modes to keep, forwarded to
            :func:`build_graph_basis`. ``None`` (default) keeps all modes unless
            ``sigma`` is given.
        sigma : float or None, optional
            Smoothing bandwidth, forwarded to :func:`build_graph_basis`.
        kappa2 : float, optional
            Inverse-lengthscale squared in the spectral shape
            ``S = (kappa2 + lambda) ** (-alpha)``, by default 1.0; must be
            positive.
        alpha : float, optional
            Smoothness exponent, by default 1.0; must be positive.
        tau2 : float, optional
            Initial prior/initial-state amplitude ``P0 = tau2 * S``, by default
            1.0; must be positive.
        init_drift_scale : float, optional
            Initial per-neuron drift scale ``q_c`` used to seed ``drift_scale``
            before fitting, by default 1e-3; must be non-negative.
            This scales covariance per transition on the full time grid. For a
            diffusion intensity per second, multiply that intensity by ``dt``;
            changing ``dt`` does not automatically rescale ``q_c``.
        interpolation : {"nearest"}, optional
            Design-matrix lookup mode forwarded to :func:`graph_design_matrix`,
            by default ``"nearest"``. ``"linear"`` is accepted by the signature
            but not implemented.
        laplacian_convention : {"distance", "inverse_distance"}, optional
            Edge-weight convention forwarded to :func:`build_graph_basis`, by
            default ``"distance"``.
        update_drift_scale : bool, optional
            Learn per-neuron q (default True). False retains the supplied scale,
            including exact zero. The normal fit profiles and refines evidence;
            experimental EM uses a posterior-moment update instead.
        update_amplitude : bool, optional
            Learn initial-state amplitude tau2, by default True.
        update_init_mean : bool, optional
            Learn component baseline prior means, by default True. The normal
            fit keeps other spatial means zero; EM/SGD fit every coefficient.
        update_kappa2 : bool, optional
            Learn spatial shape kappa2 by evidence optimization, by default True.
            There is no closed-form EM update, so fit_em leaves it fixed.
        max_firing_rate_hz : float, optional
            Numerical rate clamp for the causal sequential filter
            (``inference_method="sequential"``), by default 500.0. Joint
            inference uses the ordinary Poisson likelihood without this clamp
            (an exponential overflow guard remains).
        max_newton_iter : int, optional
            Maximum Newton iterations per time-step Laplace update in the
            filter, by default 5, with damped updates and a final local
            convergence check (relative remaining log-rate step <= 1e-6).
            One iteration uses curvature at the predicted state and need not
            reach the posterior mode. Larger values use damped iterative updates;
            their Gaussian posterior is still an approximation. Unconverged
            iterated updates are logged; increase the budget when reported.
        inference_method : {"sequential", "joint"}, optional
            Joint trajectory Laplace inference (default), or experimental
            sequential local Laplace filtering/RTS. Joint inference uses adaptive damped
            Newton iteration and implicit mode derivatives; unconverged evidence
            is rejected by gradient optimization. Only sequential inference
            produces the causal ``filtered_mean`` / ``filtered_cov``.
        max_smoother_iter : int, optional
            Joint Newton iteration cap, by default 50. Convergence uses a
            relative remaining state update tolerance of 1e-8.
        parallel : bool or None, optional
            Run the joint smoother's linear passes by associative scans
            (``poisson_laplace_smoother(parallel=...)``). ``None`` (default)
            selects them on GPU/TPU and the sequential pass on CPU, where the
            parallel pass is 1.7-4x slower. Both give the same fit. Ignored by
            ``inference_method="sequential"``.
        neuron_batch_size : int or None, optional
            Infer at most this many neurons at once (``lax.map`` over chunks)
            to bound device memory; ``None`` (default) batches every neuron.
            Gradients recompute each chunk (``jax.checkpoint``) rather than
            storing every chunk's intermediates, which cost 17-34 % more
            per gradient than unchunked on an A100 when the static/drifting
            pattern is known (``fit``); ``fit_sgd`` with learnable drift
            replays each chunk's Newton iteration too (about 2x).
            With gradients, the parallel pass needs about 12-17 GiB per neuron
            at ``n_time`` = 70,930 and rank 20 (sequential: about 4 GiB),
            scaling with ``n_time * rank**2``. The final inference also runs in
            blocks of this size and moves each block's results to host memory;
            static and drifting neurons are blocked separately, each group's
            last block padded to full size, so it compiles at most two
            programs (about 3 min each at that size on an A100).
        store_covariances : bool, optional
            Keep the per-time posterior covariances ``smoother_cov``,
            ``smoother_cross_cov`` and ``filtered_cov`` (default). Each is
            ``(n_neurons, n_time, rank, rank)``: about 0.6 GB per neuron for an
            hour of 20 ms bins at rank 20. With ``False`` only the means and
            per-neuron summaries are kept (``O(n_time * rank)`` per neuron);
            fitting and EM are unchanged and :meth:`predict_rate_map`
            recomputes the requested neuron's covariances.
        """
        # The compiled filter treats dt as static; normalize concrete scalar
        # array inputs to a finite, hashable Python float before caching it.
        dt = validate_scalar(dt, "dt", positive=True)
        if inference_method not in ("sequential", "joint"):
            raise ValueError("inference_method must be sequential or joint.")
        max_smoother_iter = validate_int(
            max_smoother_iter, "max_smoother_iter", positive=True
        )
        if parallel is not None and not isinstance(parallel, bool):
            raise ValueError(f"parallel must be None, True or False; got {parallel!r}.")
        if not isinstance(store_covariances, bool):
            raise ValueError(
                f"store_covariances must be True or False; got {store_covariances!r}."
            )
        if neuron_batch_size is not None:
            if isinstance(neuron_batch_size, (bool, np.bool_)):
                raise ValueError(
                    "neuron_batch_size must be a positive integer or None; "
                    f"got {neuron_batch_size!r}."
                )
            neuron_batch_size = validate_int(
                neuron_batch_size, "neuron_batch_size", positive=True
            )
        kappa2 = validate_scalar(kappa2, "kappa2", positive=True)
        tau2 = validate_scalar(tau2, "tau2", positive=True)
        alpha = validate_scalar(alpha, "alpha", positive=True)
        init_drift_scale = validate_scalar(
            init_drift_scale, "init_drift_scale", nonnegative=True
        )
        max_firing_rate_hz = validate_scalar(
            max_firing_rate_hz, "max_firing_rate_hz", positive=True
        )
        _validate_interpolation(interpolation)
        if isinstance(max_newton_iter, bool) or not isinstance(
            max_newton_iter, (int, np.integer)
        ):
            raise ValueError(
                f"max_newton_iter must be a positive integer, got {max_newton_iter!r}."
            )
        if max_newton_iter < 1:
            # 0 would make the Laplace update a no-op (observation ignored) silently.
            raise ValueError(f"max_newton_iter must be >= 1, got {max_newton_iter}.")

        self.env = env
        self.dt = dt
        self.basis = build_graph_basis(
            env, rank=rank, sigma=sigma, laplacian_convention=laplacian_convention
        )
        self.rank = int(self.basis.eigvecs.shape[1])
        self.kappa2 = kappa2
        self.alpha = alpha
        self.tau2 = tau2
        self.init_drift_scale = init_drift_scale
        self.interpolation = interpolation
        self.max_firing_rate_hz = max_firing_rate_hz
        self.max_newton_iter = max_newton_iter
        self.inference_method = inference_method
        self.max_smoother_iter = max_smoother_iter
        self.parallel = parallel
        self.neuron_batch_size = neuron_batch_size
        self.store_covariances = store_covariances
        self.update_drift_scale = update_drift_scale
        self.update_amplitude = update_amplitude
        self.update_init_mean = update_init_mean
        # kappa2 reshapes S nonlinearly and has no closed-form EM M-step.
        self.update_kappa2 = update_kappa2
        self._log_intensity_func = log_conditional_intensity

        self.transition_matrix = jnp.eye(self.rank)

        # Populated during fit.
        self.n_neurons: int = 1
        self.drift_scale: Array | None = None  # (n_neurons,)
        self.init_mean: Array | None = None  # (n_neurons, rank)
        # Set True only after a fit/fit_sgd that finished with finite, accepted
        # posteriors; the sole gate for _check_fitted. A failed fit that leaves NaN
        # posteriors behind must not read as fitted.
        self._is_fitted: bool = False
        self.log_likelihoods: list[float] = []
        self._n_time: int = 0
        self._mle_static_mask: Array | None = None
        self._mle_field_coordinates = False
        self._mle_baseline_mean = False
        self._mle_reference_factor = float(
            jnp.sum(self._spectral_shape_current()) / self.env.n_bins
        )

    @property
    def _max_log_count(self) -> float:
        return float(np.log(self.max_firing_rate_hz * self.dt))

    def _spectral_shape_current(self) -> Array:
        """Spectral shape ``S`` at the current ``kappa2``.

        Recomputed on every call rather than cached: ``kappa2`` is fitted by
        ``fit``/``fit_sgd``, so a construction-time snapshot would go stale. All
        consumers of ``S`` (prior, drift, filter, M-step) must call this.
        """
        return jnp.asarray(spectral_shape(self.basis.eigvals, self.kappa2, self.alpha))

    def prior_cov(self) -> Array:
        """Prior / initial covariance ``P0 = tau2 * diag(S)``, shape (rank, rank)."""
        return jnp.diag(self.tau2 * self._spectral_shape_current())

    def drift_cov(self, q_c: float) -> Array:
        """Per-transition covariance ``Q_c = q_c * diag(S)``, shape (rank, rank).

        ``q_c`` is variance scale per time row. A per-second diffusion scale must
        first be multiplied by ``dt`` by the caller; no time scaling happens here.
        """
        return jnp.diag(q_c * self._spectral_shape_current())

    def _design_and_spikes(
        self,
        times: NDArray[np.float64],
        trajectory: NDArray[np.float64],
        spikes: ArrayLike,
    ) -> tuple[Array, Array, Array]:
        """Build the full-grid design, aligned spikes, and observation mask.

        Returns ``Z`` of shape ``(n_time, rank)``, ``spikes`` of shape
        ``(n_neurons, n_time)`` (neuron axis first, ready for ``vmap``), and a
        ``valid`` mask. Out-of-bounds rows retain their place in the time grid so the
        latent random walk still advances; only their observation update is skipped.
        """
        Z_full, valid = graph_design_matrix(
            self.env, self.basis, times, trajectory, interpolation=self.interpolation
        )
        spikes_arr = jnp.asarray(spikes)
        if spikes_arr.ndim == 1:
            spikes_arr = spikes_arr[:, None]
        if spikes_arr.ndim != 2:
            raise ValueError(
                "spikes must be 1D (n_time,) or 2D (n_time, n_neurons); "
                f"got shape {spikes_arr.shape}."
            )
        if spikes_arr.shape[0] != Z_full.shape[0]:
            raise ValueError(
                "spikes and trajectory/times must have the same number of rows; "
                f"got {spikes_arr.shape[0]} and {Z_full.shape[0]}."
            )
        return jnp.asarray(Z_full), spikes_arr.T, jnp.asarray(valid)

    def _e_step(self, Z: Array, spikes: Array, valid: Array | None = None) -> float:
        """Per-neuron posterior inference; returns the total log evidence.

        Smoothed moments and the returned evidence come from the joint
        Laplace smoother under ``inference_method="joint"`` (``-inf`` when it
        did not converge). Under ``"sequential"`` they come from the causal
        filter plus RTS, and the filter's ``filtered_mean`` / ``filtered_cov``
        are also kept; joint inference does not run the filter.
        """
        assert self.init_mean is not None
        assert self.drift_scale is not None
        if valid is None:
            valid = jnp.ones((Z.shape[0],), dtype=bool)
        static = self._static_neurons() if self.inference_method == "joint" else None
        n_neurons = int(spikes.shape[0])
        block = self.neuron_batch_size or n_neurons
        if block >= n_neurons:
            inference = self._posterior(
                Z,
                spikes,
                valid,
                self.init_mean,
                self.drift_scale,
                static,
                self.store_covariances,
            )
        else:
            parts, kept = [], []
            for index, n_real in _padded_neuron_blocks(static, n_neurons, block):
                result = self._posterior(
                    Z,
                    spikes[index],
                    valid,
                    self.init_mean[index],
                    self.drift_scale[index],
                    None if static is None else tuple(static[i] for i in index),
                    self.store_covariances,
                )
                # Bounded device memory: finished blocks wait on the host.
                parts.append(
                    jax.tree.map(lambda x, n=n_real: x[:n], jax.device_get(result))
                )
                kept.append(index[:n_real])
            order = np.argsort(np.concatenate(kept))
            inference = jax.tree.map(lambda *xs: np.concatenate(xs)[order], *parts)
        self.smoother_mean = inference.mean
        if inference.filtered_mean is not None:
            self.filtered_mean = inference.filtered_mean
        if inference.covariance is not None:
            assert inference.cross_covariance is not None
            self.smoother_cov = inference.covariance
            self.smoother_cross_cov = inference.cross_covariance
        if inference.filtered_covariance is not None:
            self.filtered_cov = inference.filtered_covariance
        self._posterior_summary = inference.summary
        self._inference_data = (Z, spikes, valid)
        if inference.diagnostics is not None:
            self.smoother_diagnostics_ = inference.diagnostics
        return float(np.sum(np.asarray(inference.log_evidence)))

    def _posterior(
        self,
        Z: Array,
        spikes: Array,
        valid: Array,
        init_mean: Array,
        drift_scale: Array,
        static_neurons: tuple[bool, ...] | None,
        store_covariances: bool,
    ) -> _GraphNeuronInference:
        """Posterior of the given neurons at the current hyperparameters."""
        S = self._spectral_shape_current()
        return _graph_posterior(
            init_mean,
            spikes,
            drift_scale,
            Z,
            valid,
            jnp.diag(self.tau2 * S),
            S,
            self.transition_matrix,
            dt=self.dt,
            max_log_count=self._max_log_count,
            max_newton_iter=self.max_newton_iter,
            inference_method=self.inference_method,
            max_smoother_iter=self.max_smoother_iter,
            parallel=self._parallel,
            static_neurons=static_neurons,
            store_covariances=store_covariances,
        )

    def _warm_start(
        self,
        times: NDArray[np.float64],
        trajectory: NDArray[np.float64],
        spikes: ArrayLike,
    ) -> None:
        """Set per-neuron init_mean from the static GLM MAP on aggregated bins."""
        counts = bin_spike_counts(
            self.env, np.asarray(spikes), times, trajectory, self.basis
        )
        occ = bin_occupancy(self.env, times, trajectory, self.dt)
        prec = spectral_precision(
            self.basis.eigvals, self.tau2, self.kappa2, self.alpha
        )
        w0, _ = fit_static_graph_glm(counts, occ, self.basis.eigvecs, prec)
        w0 = jnp.atleast_2d(w0)  # (n_neurons, rank)
        self.init_mean = w0

    def _m_step(self) -> None:
        """Closed-form updates of per-neuron q_c, shared tau2 and ``init_mean``.

        q_c and tau2 are floored at 1e-12 so the next E-step's covariances stay
        positive definite; EM therefore cannot reach exactly zero drift (the
        default ``fit`` profiles q=0 explicitly).
        """
        assert self.init_mean is not None and self.smoother_mean is not None
        summary = self._posterior_summary
        S = self._spectral_shape_current()

        if self.update_drift_scale:
            if np.shape(self.smoother_mean)[1] < 2:
                raise ValueError(
                    "at least two time rows are required to update drift_scale."
                )
            diag_q_inc = jnp.diagonal(
                jnp.asarray(summary.increment_cov), axis1=-2, axis2=-1
            )
            # q_c* = mean_j( diag(E[dw dw^T])_j / S_j )
            self.drift_scale = jnp.maximum(
                jnp.mean(diag_q_inc / S[None, :], axis=1), 1e-12
            )
        if self.update_amplitude:
            diag_initial_second_moment = jnp.diagonal(
                jnp.asarray(summary.initial_cov), axis1=-2, axis2=-1
            )
            if not self.update_init_mean:
                mean_residual = jnp.asarray(summary.initial_mean) - self.init_mean
                diag_initial_second_moment = (
                    diag_initial_second_moment + mean_residual**2
                )
            # tau2* = mean over neurons/modes of E[(w0-m0)^2] / S.
            self.tau2 = float(
                jnp.maximum(
                    jnp.mean(diag_initial_second_moment / S[None, :]),
                    1e-12,
                )
            )
        if self.update_init_mean:
            self.init_mean = jnp.asarray(summary.initial_mean)

    def fit(
        self,
        times: NDArray[np.float64],
        trajectory: NDArray[np.float64],
        spikes: ArrayLike,
        *,
        method: Literal["mle", "em"] = "mle",
        max_iter: int | None = None,
        tolerance: float | None = None,
        warm_start: bool = True,
        verbose: bool = True,
        drift_bounds: tuple[float, float] = (1e-8, 10.0),
        profile_points: int = 49,
        profile_rounds: int = 3,
        initial_mean_mode: Literal["baseline", "full"] = "baseline",
    ) -> list[float]:
        """Fit by training-data evidence optimization (the normal fitting route).

        Profiles include exact zero drift; bounded L-BFGS fits the enabled
        parameters using full-sequence gradients. ``tolerance`` is the maximum
        projected gradient in optimizer coordinates, per time row (default
        1e-7); ``max_iter`` defaults to 500 per nuisance optimization. The
        returned history concatenates the accepted iterates of each
        profile-round and static-candidate optimization, so it need not be
        monotone across restarts. Its last entry is the evidence at the
        selected parameters; ``n_iter_`` is None.

        Set ``update_drift_scale=False`` to retain a supplied scale, including
        zero. Spatial prior means stay zero while component baselines are free.
        ``warm_start=False`` resumes compatible stored parameters; a warm start
        recomputes initial means and resets q before profiling. Profiles use
        field-variance units with bounds mapped from the constructor shape.

        ``method="em"`` selects experimental GEM rollback, equivalently
        :meth:`fit_em`, with defaults 100 iterations and relative likelihood
        tolerance 1e-4. EM/Adam and sequential inference do not carry the
        automatic estimator's validation guarantees. See :meth:`fit_mle` for
        profile and numerical diagnostics.

        Parameters
        ----------
        times : NDArray, shape (n_time,)
        trajectory : NDArray, shape (n_time, n_position_dims)
        spikes : ArrayLike, shape (n_time,) or (n_time, n_neurons)
        method : {"mle", "em"}, optional
            Evidence optimization (default) or experimental EM.
        max_iter, tolerance : optional
            Iteration cap and convergence tolerance for the selected method
            (defaults above).
        warm_start : bool, optional
            Re-initialize from a static GLM fit (default) or resume stored
            parameters with compatible shapes.
        verbose : bool, optional
            Per-iteration EM logging; ignored by ``method="mle"``.
        drift_bounds, profile_points, profile_rounds, initial_mean_mode
            ``method="mle"`` only; see :meth:`fit_mle`.

        Returns
        -------
        list of float
            The fit's log-likelihood history (``log_likelihood_history_``).
        """
        if method == "em":
            return self.fit_em(
                times,
                trajectory,
                spikes,
                max_iter=100 if max_iter is None else max_iter,
                tolerance=1e-4 if tolerance is None else tolerance,
                warm_start=warm_start,
                verbose=verbose,
            )
        if method != "mle":
            self._clear_fit_state()
            raise ValueError("method must be mle or em.")
        return self.fit_mle(
            times,
            trajectory,
            spikes,
            max_iter=500 if max_iter is None else max_iter,
            gradient_tolerance=1e-7 if tolerance is None else tolerance,
            warm_start=warm_start,
            drift_bounds=drift_bounds,
            profile_points=profile_points,
            profile_rounds=profile_rounds,
            initial_mean_mode=initial_mean_mode,
        )

    def fit_em(
        self,
        times: NDArray[np.float64],
        trajectory: NDArray[np.float64],
        spikes: ArrayLike,
        *,
        max_iter: int = 100,
        tolerance: float = 1e-4,
        warm_start: bool = True,
        verbose: bool = True,
    ) -> list[float]:
        """Fit by EM (GEM with rollback). Returns the accepted marginal-LL history.

        Parameters
        ----------
        times : NDArray, shape (n_time,)
            Sample times in seconds.
        trajectory : NDArray, shape (n_time,) or (n_time, n_dims)
            Animal position at each time sample.
        spikes : ArrayLike, shape (n_time,) or (n_time, n_neurons)
            Per-time spike counts.
        max_iter : int, optional
            Maximum EM iterations, by default 100.
        tolerance : float, optional
            Relative marginal-LL convergence tolerance, by default 1e-4.
        warm_start : bool, optional
            Initialize ``init_mean`` from the static GLM MAP on aggregated bins
            (and reset ``drift_scale`` to ``init_drift_scale``), by default True.
        verbose : bool, optional
            Log per-iteration marginal LL at INFO level, by default True.

        Returns
        -------
        list[float]
            Accepted marginal log-likelihood at each EM iteration.
        """
        # Reset before any validation or attribute mutation: a re-fit that fails (bad
        # args, no in-bounds rows, non-finite E-step) must not leave the model reading
        # as fitted with stale posteriors for a previous neuron count.
        self._clear_fit_state()
        if isinstance(max_iter, (bool, np.bool_)):
            raise ValueError("max_iter must be a positive integer.")
        max_iter = validate_int(max_iter, "max_iter", positive=True)
        tolerance = validate_scalar(tolerance, "tolerance", positive=True)

        spikes_arr = as_2d_count_matrix(spikes, "spikes")
        self.n_neurons = int(spikes_arr.shape[1])
        Z, spk, valid = self._design_and_spikes(times, trajectory, spikes_arr)
        self._n_time = int(Z.shape[0])
        n_valid = int(jnp.sum(valid))
        if n_valid == 0:
            raise ValueError(
                "trajectory contains no in-bounds observations for this environment."
            )
        if self.update_drift_scale and self._n_time < 2:
            raise ValueError(
                "at least two time rows are required to update "
                "drift_scale; set update_drift_scale=False to keep it fixed."
            )

        if warm_start:
            self._warm_start(times, trajectory, spikes_arr)
        elif self.init_mean is None or self.init_mean.shape != (
            self.n_neurons,
            self.rank,
        ):
            self.init_mean = jnp.zeros((self.n_neurons, self.rank))
        # Reset drift_scale only on a warm start or a neuron-count change, matching
        # fit_sgd: a repeated fit(warm_start=False) preserves a learned drift_scale.
        drift_shape_matches = (
            self.drift_scale is not None and self.drift_scale.shape == (self.n_neurons,)
        )
        if warm_start or not drift_shape_matches:
            self.drift_scale = jnp.full(self.n_neurons, self.init_drift_scale)

        _validate_filter_numerics(self.prior_cov(), n_time=self._n_time)

        snapshot_keys = self._fit_output_attrs + ("drift_scale", "init_mean", "tau2")

        def _on_iteration(iteration: int, ll: float, change: float) -> None:
            if verbose:
                logger.info("EM iter %d/%d: LL = %.2f", iteration + 1, max_iter, ll)

        result = run_em(
            lambda: self._e_step(Z, spk, valid),
            self._m_step,
            lambda: snapshot_attributes(self, snapshot_keys),
            lambda state: restore_attributes(self, state),
            max_iter=max_iter,
            tol=tolerance,
            on_first_nonfinite="raise",
            clear_state=self._clear_fit_state,
            require_increase_to_converge=True,
            logger=logger,
            on_iteration=_on_iteration,
        )
        self.log_likelihoods = result.log_likelihoods
        self._record_fit_result(
            result.log_likelihoods,
            result.converged,
            n_iter=len(result.log_likelihoods),
        )
        self._is_fitted = True
        return self.log_likelihoods

    # --- SGDFittableMixin protocol ---

    @property
    def _n_timesteps(self) -> int:
        return self._n_time

    def _build_param_spec(self) -> tuple[SGDParams, SGDParamSpec]:
        from state_space_practice.parameter_transforms import POSITIVE, UNCONSTRAINED

        assert self.init_mean is not None
        assert self.drift_scale is not None
        params: SGDParams = {}
        spec: SGDParamSpec = {}
        if self.update_kappa2:
            params["kappa2"] = jnp.asarray(self.kappa2)
            spec["kappa2"] = POSITIVE
        if self.update_drift_scale:
            params["drift_scale"] = self.drift_scale
            if self._mle_field_coordinates:
                params["drift_scale"] = (
                    params["drift_scale"] * self._field_shape_factor()
                )
            spec["drift_scale"] = POSITIVE
        if self.update_amplitude:
            params["tau2"] = jnp.asarray(self.tau2)
            if self._mle_field_coordinates:
                params["tau2"] = params["tau2"] * self._field_shape_factor()
            spec["tau2"] = POSITIVE
        if self.update_init_mean:
            params["init_mean"] = self.init_mean
            if self._mle_baseline_mean:
                params["init_mean"] = params["init_mean"][:, : self.basis.n_components]
            spec["init_mean"] = UNCONSTRAINED
        if not params:
            raise ValueError(
                "fit_sgd has nothing to optimize: all of update_kappa2, "
                "update_drift_scale, update_amplitude, and update_init_mean are "
                "False. Enable at least one, or use fit() for fixed-parameter inference."
            )
        return params, spec

    def _sgd_loss_fn(
        self, params: SGDParams, Z: Array, spikes: Array, valid: Array
    ) -> Array:
        kappa2 = self._sgd_param(params, "kappa2")
        tau2 = self._sgd_param(params, "tau2")
        drift_scale = self._sgd_param(params, "drift_scale")
        init_mean = self._sgd_param(params, "init_mean")
        if self._mle_field_coordinates:
            factor = self._field_shape_factor(kappa2)
            if "drift_scale" in params:
                drift_scale = drift_scale / factor
            if "tau2" in params:
                tau2 = tau2 / factor
        if self._mle_baseline_mean and "init_mean" in params:
            init_mean = jnp.pad(
                init_mean, ((0, 0), (0, self.rank - self.basis.n_components))
            )
        static_neurons = None
        if self._mle_static_mask is not None:
            drift_scale = jnp.where(self._mle_static_mask, 0.0, drift_scale)
            static_neurons = tuple(bool(b) for b in np.asarray(self._mle_static_mask))
        return self._forward_loss(
            dict(
                kappa2=kappa2, tau2=tau2, init_mean=init_mean, drift_scale=drift_scale
            ),
            Z,
            spikes,
            valid,
            static_neurons,
        )

    def _forward_loss(
        self,
        params: SGDParams,
        Z: Array,
        spikes: Array,
        valid: Array,
        static_neurons: tuple[bool, ...] | None = None,
    ) -> Array:
        """Negative log-likelihood summed over neurons at ``params``.

        ``static_neurons`` marks neurons whose drift is exactly zero (see
        :func:`_graph_forward_loss`).
        """
        return _graph_forward_loss(
            params,
            Z,
            spikes,
            valid,
            jnp.asarray(self.basis.eigvals),
            self.transition_matrix,
            dt=self.dt,
            alpha=self.alpha,
            max_log_count=self._max_log_count,
            max_newton_iter=self.max_newton_iter,
            inference_method=self.inference_method,
            max_smoother_iter=self.max_smoother_iter,
            parallel=self._parallel,
            neuron_batch_size=self.neuron_batch_size,
            static_neurons=static_neurons,
        )

    def _profile_losses(
        self,
        params: SGDParams,
        drift_values: Array,
        Z: Array,
        spikes: Array,
        valid: Array,
        *,
        static: bool,
    ) -> NDArray[np.float64]:
        """Per-neuron losses at shared drift values, ``(n_values, n_neurons)``."""
        return np.asarray(
            _graph_profile_losses(
                params,
                Z,
                spikes,
                valid,
                jnp.asarray(self.basis.eigvals),
                self.transition_matrix,
                drift_values,
                dt=self.dt,
                alpha=self.alpha,
                max_log_count=self._max_log_count,
                max_newton_iter=self.max_newton_iter,
                inference_method=self.inference_method,
                max_smoother_iter=self.max_smoother_iter,
                parallel=self._parallel,
                neuron_batch_size=self.neuron_batch_size,
                static=static,
            )
        )

    @property
    def _parallel(self) -> bool:
        """Resolved ``parallel``; the sequential filter path has no joint pass."""
        return self.inference_method == "joint" and resolve_parallel(self.parallel)

    def _static_neurons(self) -> tuple[bool, ...]:
        """Which stored per-neuron drift scales are exactly zero."""
        assert self.drift_scale is not None
        return tuple(bool(b) for b in np.asarray(self.drift_scale) == 0)

    def _current_params(self) -> SGDParams:
        """Stored hyperparameters in the ``_graph_forward_loss`` layout."""
        assert self.init_mean is not None and self.drift_scale is not None
        return dict(
            kappa2=jnp.asarray(self.kappa2),
            tau2=jnp.asarray(self.tau2),
            init_mean=self.init_mean,
            drift_scale=self.drift_scale,
        )

    def _store_sgd_params(self, params: SGDParams) -> None:
        if self._mle_field_coordinates:
            factor = self._field_shape_factor(
                params.get("kappa2", jnp.asarray(self.kappa2))
            )
            params = dict(params)
            for key in ("drift_scale", "tau2"):
                if key in params:
                    params[key] = params[key] / factor
        if "drift_scale" in params:
            self.drift_scale = params["drift_scale"]
            if self._mle_static_mask is not None:
                self.drift_scale = jnp.where(
                    self._mle_static_mask, 0.0, self.drift_scale
                )
        if "tau2" in params:
            self.tau2 = float(params["tau2"])
        if "kappa2" in params:
            self.kappa2 = float(params["kappa2"])
        if "init_mean" in params:
            self.init_mean = params["init_mean"]
            if self._mle_baseline_mean:
                self.init_mean = jnp.pad(
                    self.init_mean, ((0, 0), (0, self.rank - self.basis.n_components))
                )

    def _field_shape_factor(self, kappa2: Array | None = None) -> Array:
        """Mean field variance per coefficient-scale unit, using orthonormal Phi."""
        shape = (jnp.asarray(self.kappa2) if kappa2 is None else kappa2) + jnp.asarray(
            self.basis.eigvals
        )
        return jnp.sum(shape ** (-self.alpha)) / int(self.env.n_bins)

    @property
    def field_drift_scale_(self) -> NDArray[np.float64]:
        """Mean across graph bins of log-rate increment variance per transition.

        Equals ``q_c * sum(S) / n_bins``. Divide by dt for diffusion variance
        per second. ``drift_scale`` retains its coefficient-scale convention.
        """
        self._check_fitted("field_drift_scale_")
        assert self.drift_scale is not None
        return np.asarray(self.drift_scale * self._field_shape_factor())

    def _finalize_sgd(self, Z: Array, spikes: Array, valid: Array) -> float:
        final_ll = self._e_step(Z, spikes, valid)
        if not np.isfinite(final_ll):
            self._clear_fit_state()
            raise NonFiniteLikelihoodError(
                "GraphPlaceFieldModel: the final E-step produced a non-finite "
                "marginal log-likelihood; the model was not fitted."
            )
        self.log_likelihoods = [final_ll]
        self._is_fitted = True
        return final_ll

    def fit_mle(
        self,
        times: NDArray[np.float64],
        trajectory: NDArray[np.float64],
        spikes: ArrayLike,
        *,
        max_iter: int = 500,
        gradient_tolerance: float = 1e-7,
        drift_bounds: tuple[float, float] = (1e-8, 10.0),
        profile_points: int = 49,
        profile_rounds: int = 3,
        warm_start: bool = True,
        initial_mean_mode: Literal["baseline", "full"] = "baseline",
    ) -> list[float]:
        """Fit training-data Laplace evidence with profiles and bounded L-BFGS.

        Fixed ``update_*`` parameters remain fixed. Profiles include exact zero;
        ``drift_profiles_`` contains conditional profiles at the final nuisance
        parameters, in mean field-increment variance units. These are diagnostics,
        not confidence intervals. ``parameter_bound_hits_`` and
        ``optimizer_result_`` expose numerical bounds and projected gradients.
        Only component baseline prior means are fitted by default. The ``full``
        mean option is experimental because freely fitting every prior mean can
        collapse the fitted initial-state variance. A failed fit clears any
        earlier fit results and restores the starting hyperparameters.

        Parameters
        ----------
        times : NDArray, shape (n_time,)
        trajectory : NDArray, shape (n_time, n_position_dims)
        spikes : ArrayLike, shape (n_time,) or (n_time, n_neurons)
        max_iter : int, optional
            L-BFGS iteration cap per optimization, by default 500.
        gradient_tolerance : float, optional
            Max-abs projected gradient per time row in optimizer coordinates,
            by default 1e-7.
        drift_bounds : tuple of float, optional
            Positive profile range for q in coefficient-variance units, mapped
            to field-variance units with the constructor's spectral shape;
            by default ``(1e-8, 10.0)``.
        profile_points : int, optional
            Log-grid points per drift profile (at least 3), by default 49.
        profile_rounds : int, optional
            Alternations of drift profiling and nuisance optimization, by
            default 3.
        warm_start : bool, optional
            Re-initialize from a static GLM fit (default) or resume stored
            parameters with compatible shapes.
        initial_mean_mode : {"baseline", "full"}, optional
            Free only component baseline prior means (default) or every mean.

        Returns
        -------
        list of float
            Concatenated accepted-iterate log-likelihood history; the last
            entry is the evidence at the selected parameters.
        """
        start = snapshot_attributes(
            self, ("kappa2", "tau2", "init_mean", "drift_scale", "n_neurons", "_n_time")
        )
        self._clear_fit_state()
        try:
            return self._fit_mle(
                times,
                trajectory,
                spikes,
                max_iter=max_iter,
                gradient_tolerance=gradient_tolerance,
                drift_bounds=drift_bounds,
                profile_points=profile_points,
                profile_rounds=profile_rounds,
                warm_start=warm_start,
                initial_mean_mode=initial_mean_mode,
            )
        except Exception:
            self._clear_fit_state()
            restore_attributes(self, start)
            raise
        finally:
            self._mle_field_coordinates = False
            self._mle_baseline_mean = False

    def _profile_drift(
        self,
        Z: Array,
        spk: Array,
        valid: Array,
        drift_bounds: tuple[float, float],
        profile_points: int,
    ) -> tuple[ScaleProfile, ...]:
        base = self._current_params()
        factor = float(self._field_shape_factor())
        bounds = (
            drift_bounds[0] * self._mle_reference_factor,
            drift_bounds[1] * self._mle_reference_factor,
        )
        _, points = profile_grid(bounds, profile_points)
        # (n_grid + 1, n_neurons): exact zero, then the positive grid.
        grid_losses = np.concatenate(
            [
                self._profile_losses(base, jnp.zeros(1), Z, spk, valid, static=True),
                self._profile_losses(
                    base,
                    jnp.asarray(points[1:] / factor),
                    Z,
                    spk,
                    valid,
                    static=False,
                ),
            ]
        )
        results = []
        for cell in range(self.n_neurons):

            def objective(q: float, cell: int = cell) -> float:
                params = dict(
                    base,
                    init_mean=base["init_mean"][cell : cell + 1],
                    drift_scale=jnp.atleast_1d(q / factor),
                )
                return float(
                    self._forward_loss(
                        params, Z, spk[cell : cell + 1], valid, (q == 0,)
                    )
                )

            results.append(
                profile_scale(
                    objective,
                    bounds=bounds,
                    n_grid=profile_points,
                    grid_losses=grid_losses[:, cell],
                )
            )
        return tuple(results)

    def _fit_mle(
        self,
        times: NDArray[np.float64],
        trajectory: NDArray[np.float64],
        spikes: ArrayLike,
        *,
        max_iter: int,
        gradient_tolerance: float,
        drift_bounds: tuple[float, float],
        profile_points: int,
        profile_rounds: int,
        warm_start: bool,
        initial_mean_mode: Literal["baseline", "full"],
    ) -> list[float]:
        """Profile q including zero, then optimize learnable parameters by L-BFGS.

        Uses the selected inference approximation; ``update_*`` flags determine
        trainable parameters. ``drift_bounds`` are coefficient-variance bounds
        mapped to field-variance units using the constructor's spectral shape.
        Exact zero is a separate candidate. Optimization uses field-variance
        coordinates internally; stored q/tau2 retain coefficient units. Only
        component baseline prior means are free by default; spatial prior means
        stay zero.
        """
        max_iter = validate_int(max_iter, "max_iter", positive=True)
        if initial_mean_mode not in ("baseline", "full"):
            raise ValueError("initial_mean_mode must be baseline or full.")
        tolerance = validate_scalar(
            gradient_tolerance, "gradient_tolerance", positive=True
        )
        profile_rounds = validate_int(profile_rounds, "profile_rounds", positive=True)
        profile_points = validate_int(profile_points, "profile_points", positive=True)
        if profile_points < 3 or not 0 < drift_bounds[0] < drift_bounds[1] < np.inf:
            raise ValueError(
                "Need at least three profile points and finite increasing positive drift bounds."
            )
        args, _ = self._prepare_sgd_data(
            times, trajectory, spikes, warm_start=warm_start
        )
        Z, spk, valid = args
        if not any(
            (
                self.update_drift_scale,
                self.update_amplitude,
                self.update_kappa2,
                self.update_init_mean,
            )
        ):
            ll = self._e_step(Z, spk, valid)
            if not np.isfinite(ll):
                raise NonFiniteLikelihoodError(
                    "Final joint inference is unconverged or non-finite."
                )
            self._is_fitted = True
            self.log_likelihoods = [ll]
            self._record_fit_result([ll], True, n_iter=None)
            self.drift_profiles_ = ()
            self.parameter_bound_hits_ = ()
            return [ll]
        self._mle_field_coordinates = True
        self._mle_baseline_mean = (
            self.update_init_mean and initial_mean_mode == "baseline"
        )
        if self._mle_baseline_mean:
            assert self.init_mean is not None
            if self.update_amplitude and self.rank > self.basis.n_components:
                contrasts = self.init_mean[:, self.basis.n_components :]
                shape = self._spectral_shape_current()[self.basis.n_components :]
                self.tau2 = max(self.tau2, float(jnp.mean(contrasts**2 / shape)))
            self.init_mean = self.init_mean.at[:, self.basis.n_components :].set(0.0)
        histories: list[float] = []
        profiles: tuple[ScaleProfile, ...] = ()
        n_unusable = 0
        for _round in range(profile_rounds if self.update_drift_scale else 1):
            assert self.init_mean is not None and self.drift_scale is not None
            if self.update_drift_scale:
                profiles = self._profile_drift(
                    Z, spk, valid, drift_bounds, profile_points
                )
                n_unusable += sum(p.n_nonfinite for p in profiles)
                factor = float(self._field_shape_factor())
                chosen = jnp.asarray([p.scale for p in profiles]) / factor
                self._mle_static_mask = chosen == 0
                # The optimizer sees positive coordinates, with static entries
                # masked from its likelihood and restored to exact zero on store.
                self.drift_scale = jnp.maximum(
                    chosen, drift_bounds[0] * self._mle_reference_factor / factor
                )
            result = self._fit_lbfgs_prepared(
                args,
                {},
                max_iter=max_iter,
                gradient_tolerance=tolerance,
                bounds=self._mle_parameter_bounds(drift_bounds)[0],
            )
            histories.extend(self.log_likelihood_history_)
            if not any(
                (self.update_amplitude, self.update_kappa2, self.update_init_mean)
            ):
                break
        if self.update_drift_scale and not bool(jnp.all(self.drift_scale == 0)):
            keys = self._fit_output_attrs + (
                "kappa2",
                "tau2",
                "init_mean",
                "drift_scale",
                "_mle_static_mask",
                "_mle_field_coordinates",
                "_mle_baseline_mean",
                "_is_fitted",
                "log_likelihoods",
                "log_likelihood_",
                "log_likelihood_history_",
                "converged_",
                "optimizer_result_",
                "n_iter_",
            )
            positive_state = snapshot_attributes(self, keys)
            positive_ll = self.log_likelihood_
            self._mle_static_mask = jnp.ones(self.n_neurons, dtype=bool)
            self.drift_scale = jnp.full(self.n_neurons, drift_bounds[0])
            if self.update_amplitude:
                self.tau2 = max(self.tau2, 0.1 / float(self._field_shape_factor()))
            try:
                static_result = self._fit_lbfgs_prepared(
                    args,
                    {},
                    max_iter=max_iter,
                    gradient_tolerance=tolerance,
                    bounds=self._mle_parameter_bounds(drift_bounds)[0],
                )
            except NonFiniteLikelihoodError as error:
                restore_attributes(self, positive_state)
                warnings.warn(
                    f"The zero-drift candidate was unusable ({error}); keeping "
                    "the positive-drift fit.",
                    StateSpaceWarning,
                    stacklevel=3,
                )
            else:
                histories.extend(self.log_likelihood_history_)
                if self.log_likelihood_ >= positive_ll - 1e-6:
                    result = static_result
                else:
                    restore_attributes(self, positive_state)
        if self.update_drift_scale:
            profiles = self._profile_drift(Z, spk, valid, drift_bounds, profile_points)
            n_unusable += sum(p.n_nonfinite for p in profiles)
        self.drift_profiles_ = profiles
        bounds, names = self._mle_parameter_bounds(drift_bounds)
        lo, hi = np.asarray(bounds).T
        at_bound = np.isclose(result.parameters, lo, atol=1e-8, rtol=0) | np.isclose(
            result.parameters, hi, atol=1e-8, rtol=0
        )
        if self._mle_static_mask is not None:
            # Static drift entries sit at the lower bound by construction.
            at_bound[names == "drift_scale"] &= ~np.asarray(self._mle_static_mask)
        self.parameter_bound_hits_ = tuple(sorted({str(n) for n in names[at_bound]}))
        final_ll = self.log_likelihood_
        if histories:
            histories[-1] = final_ll
        self._record_fit_result(
            histories, result.converged, n_iter=None, log_likelihood=final_ll
        )
        self.optimizer_result_ = result
        self.log_likelihoods = histories
        if n_unusable:
            warnings.warn(
                f"{n_unusable} drift profile evaluations had unconverged or "
                "non-finite evidence and were skipped, so the selected drift "
                "scale may be biased. Increase max_smoother_iter (currently "
                f"{self.max_smoother_iter}).",
                StateSpaceWarning,
                stacklevel=3,
            )
        if any(p.at_upper_bound for p in profiles):
            warnings.warn(
                "Drift scale profile reached its upper bound; expand drift_bounds.",
                StateSpaceWarning,
                stacklevel=3,
            )
        warn_if_unconverged(result, "GraphPlaceFieldModel.fit_mle")
        return histories

    def _mle_parameter_bounds(
        self, drift_bounds: tuple[float, float]
    ) -> tuple[list[tuple[float | None, float | None]], NDArray[np.str_]]:
        """Map coefficient-scale bounds into the actual optimizer coordinates.

        Returns one ``(lo, hi)`` pair and one parameter name per flattened
        optimizer entry, in ``ravel_pytree`` (sorted-key) order.
        """
        params, spec = self._build_param_spec()
        constrained = {
            "drift_scale": np.asarray(drift_bounds) * self._mle_reference_factor,
            "kappa2": np.array([1e-6, 1e4 * (1 + float(np.max(self.basis.eigvals)))]),
            "tau2": np.array([1e-8, 1e4]),
        }
        bounds: list[tuple[float | None, float | None]] = []
        names: list[str] = []
        for name in sorted(params):
            if name == "init_mean":
                pair: tuple[float | None, float | None] = (-200.0, 200.0)
            else:
                values = spec[name].to_unconstrained(jnp.asarray(constrained[name]))
                pair = (float(values[0]), float(values[1]))
            size = int(np.size(params[name]))
            bounds.extend([pair] * size)
            names.extend([name] * size)
        return bounds, np.asarray(names)

    def fit_sgd(
        self,
        times: NDArray[np.float64],
        trajectory: NDArray[np.float64],
        spikes: ArrayLike,
        *,
        optimizer: object | None = None,
        num_steps: int = 200,
        verbose: bool = False,
        convergence_tol: float | None = None,
        warm_start: bool = True,
    ) -> list[float]:
        """Fit graph hyperparameters by minimizing the negative marginal LL.

        Parameters
        ----------
        times : NDArray, shape (n_time,)
            Sample times in seconds.
        trajectory : NDArray, shape (n_time,) or (n_time, n_dims)
            Animal position at each time sample.
        spikes : ArrayLike, shape (n_time,) or (n_time, n_neurons)
            Per-time spike counts.
        optimizer : optax optimizer or None, optional
            Gradient transformation to use; ``None`` (default) uses
            ``adam(1e-2)`` with gradient clipping.
        num_steps : int, optional
            Number of optimization steps, by default 200.
        verbose : bool, optional
            Log progress every 10 steps, by default False.
        convergence_tol : float or None, optional
            If set, stop early once the relative change in marginal LL falls
            below this tolerance for 5 consecutive steps; ``None`` (default)
            disables early stopping.
        warm_start : bool, optional
            Initialize ``init_mean`` from the static GLM MAP on aggregated bins
            (and reset ``drift_scale``), by default True.

        Returns
        -------
        list[float]
            Marginal log-likelihood at each evaluated optimization step that
            produced a finite loss.
        """
        return super().fit_sgd(
            times,
            trajectory,
            spikes,
            optimizer=optimizer,
            num_steps=num_steps,
            verbose=verbose,
            convergence_tol=convergence_tol,
            warm_start=warm_start,
        )

    def _prepare_sgd_data(
        self,
        times: NDArray[np.float64],
        trajectory: NDArray[np.float64],
        spikes: ArrayLike,
        warm_start: bool = True,
    ) -> tuple[tuple[Array, Array, Array], dict[str, Any]]:
        """Validate data before binding it or replacing an earlier fit."""
        spikes_arr = as_2d_count_matrix(spikes, "spikes")
        Z, spk, valid = self._design_and_spikes(times, trajectory, spikes_arr)
        if int(jnp.sum(valid)) == 0:
            raise ValueError(
                "trajectory contains no in-bounds observations for this environment."
            )
        if self.update_drift_scale and Z.shape[0] < 2:
            raise ValueError(
                "at least two time rows are required to update "
                "drift_scale; set update_drift_scale=False to keep it fixed."
            )
        _validate_filter_numerics(self.prior_cov(), n_time=Z.shape[0])

        self._clear_fit_state()
        self._mle_static_mask = None
        self.n_neurons = int(spikes_arr.shape[1])
        self._n_time = int(Z.shape[0])
        state_shape_matches = self.init_mean is not None and self.init_mean.shape == (
            self.n_neurons,
            self.rank,
        )
        if warm_start:
            self._warm_start(times, trajectory, spikes_arr)
        elif state_shape_matches:
            self.init_mean = jnp.asarray(self.init_mean)  # may be user-supplied NumPy
        else:
            self.init_mean = jnp.zeros((self.n_neurons, self.rank))

        drift_shape_matches = (
            self.drift_scale is not None and self.drift_scale.shape == (self.n_neurons,)
        )
        if warm_start or not drift_shape_matches:
            initial_drift = self.init_drift_scale
            if self.update_drift_scale:
                initial_drift = max(initial_drift, 1e-12)
            self.drift_scale = jnp.full(self.n_neurons, initial_drift)
        elif self.update_drift_scale:
            assert self.drift_scale is not None
            self.drift_scale = jnp.maximum(self.drift_scale, 1e-12)

        return (Z, spk, valid), {}

    # --- prediction / scoring ---

    def _clear_fit_state(self) -> None:
        """Unset posterior arrays and fit results after a failed fit."""
        super()._clear_fit_state()
        self.log_likelihoods = []
        self._is_fitted = False
        self._mle_static_mask = None
        self._mle_field_coordinates = False
        self._mle_baseline_mean = False

    def _check_fitted(self, method: str) -> None:
        if not self._is_fitted:
            raise NotFittedError(
                f"Model not fitted (or the last fit failed); call fit(...)/fit_sgd(...) "
                f"successfully before {method}()."
            )

    def predict_log_rate_trajectory(
        self, neuron_idx: int = 0, time_slice: slice | None = None
    ) -> NDArray[np.float64]:
        """Posterior-mean log-rate field over time and active graph bins.

        This is the model's primary drift-tracking output. For posterior coefficient
        means ``m_{c,t}``, it returns ``m_{c,t} @ Phi.T`` without averaging over time.

        Parameters
        ----------
        neuron_idx : int, optional
            Which neuron's trajectory to return, by default 0.
        time_slice : slice or None, optional
            Time window to return; the whole fitted session when ``None``.

        Returns
        -------
        NDArray, shape (n_selected_times, n_bins)
            Posterior-mean log firing rate at every active graph bin and selected
            time point.
        """
        self._check_fitted("predict_log_rate_trajectory")
        assert self.smoother_mean is not None
        if neuron_idx < 0 or neuron_idx >= self.n_neurons:
            raise ValueError(
                f"neuron_idx={neuron_idx} out of range for n_neurons={self.n_neurons}."
            )
        if time_slice is None:
            time_slice = slice(None)
        means = np.asarray(self.smoother_mean[neuron_idx][time_slice])
        if means.shape[0] == 0:
            raise ValueError("time_slice selects no time bins.")
        return cast(NDArray[np.float64], means @ np.asarray(self.basis.eigvecs).T)

    def predict_rate_map(
        self, neuron_idx: int = 0, time_slice: slice | None = None
    ) -> NDArray[np.float64]:
        """Per-active-bin firing rate (Hz), the log-normal posterior mean over time.

        For the linear log-intensity model and Gaussian posterior
        ``w_{c,t} | y ~ N(m_{c,t}, V_{c,t})``,

            E[rate_i | y] = mean_t exp(Phi_i m_{c,t} + 0.5 Phi_i V_{c,t} Phi_i^T),

        the exact posterior expected firing rate at active bin ``i``, averaged over the
        requested time window. This uses ``mean_t E[exp(...)]`` (not ``exp(mean_t ...)``),
        which matters for a drifting field because the two differ. With
        ``store_covariances=False`` the neuron's covariances are recomputed from
        the data of the last fit.

        Parameters
        ----------
        neuron_idx : int, optional
            Which neuron's map to return, by default 0.
        time_slice : slice or None, optional
            Time window to average over; the whole session when ``None``.

        Returns
        -------
        NDArray, shape (n_bins,)
            Estimated firing rate (Hz) at each active bin.
        """
        self._check_fitted("predict_rate_map")
        assert self.smoother_mean is not None
        if neuron_idx < 0 or neuron_idx >= self.n_neurons:
            raise ValueError(
                f"neuron_idx={neuron_idx} out of range for n_neurons={self.n_neurons}."
            )
        if time_slice is None:
            time_slice = slice(None)
        Phi = np.asarray(self.basis.eigvecs)  # (n_bins, rank)
        means = np.asarray(self.smoother_mean[neuron_idx][time_slice])  # (T, rank)
        if is_set(self, "smoother_cov"):
            covariance = self.smoother_cov[neuron_idx]
        else:
            covariance = self._recompute_covariance(neuron_idx)
        covs = np.asarray(covariance[time_slice])  # (T, rank, rank)
        if means.shape[0] == 0:
            raise ValueError("time_slice selects no time bins.")
        log_rate = means @ Phi.T  # (T, n_bins)
        var = np.einsum("br,trs,bs->tb", Phi, covs, Phi)  # (T, n_bins)
        rate = np.exp(log_rate + 0.5 * np.maximum(var, 0.0))
        return cast(NDArray[np.float64], rate.mean(axis=0))

    def _recompute_covariance(self, neuron_idx: int) -> Array:
        """One neuron's smoothed covariances ``(n_time, rank, rank)`` on demand."""
        assert self.init_mean is not None and self.drift_scale is not None
        Z, spikes, valid = self._inference_data
        neurons = slice(neuron_idx, neuron_idx + 1)
        static = self._static_neurons() if self.inference_method == "joint" else None
        result = self._posterior(
            Z,
            spikes[neurons],
            valid,
            self.init_mean[neurons],
            self.drift_scale[neurons],
            None if static is None else static[neurons],
            True,
        )
        assert result.covariance is not None
        return result.covariance[0]

    def score(
        self,
        times: NDArray[np.float64],
        trajectory: NDArray[np.float64],
        spikes: ArrayLike,
    ) -> float:
        """Approximate marginal evidence of a sequence at the fitted parameters.

        Uses the selected inference method and restarts from the fitted initial
        prior; it neither continues the training posterior nor computes a future
        forecast. On training data this matches the fit's final evidence. Joint
        inference uses all supplied observations to construct the trajectory mode.
        No fitted state or parameters are changed.

        Parameters
        ----------
        times : NDArray, shape (n_time,)
            Sample times in seconds.
        trajectory : NDArray, shape (n_time,) or (n_time, n_dims)
            Animal position at each time sample.
        spikes : ArrayLike, shape (n_time,) or (n_time, n_neurons)
            Per-time spike counts; the neuron axis must match the fitted
            ``n_neurons``.

        Returns
        -------
        float
            Total marginal log-likelihood, summed over neurons.
        """
        self._check_fitted("score")
        assert self.init_mean is not None
        assert self.drift_scale is not None
        spikes_arr = as_2d_count_matrix(spikes, "spikes")
        if spikes_arr.shape[1] != self.n_neurons:
            raise ValueError(
                f"spikes has {spikes_arr.shape[1]} neurons but the model was fitted "
                f"with n_neurons={self.n_neurons}."
            )
        Z, spk, valid = self._design_and_spikes(times, trajectory, spikes_arr)
        if int(jnp.sum(valid)) == 0:
            raise ValueError(
                "trajectory contains no in-bounds observations for this environment; "
                "the marginal log-likelihood would depend on no data."
            )
        loss = float(
            self._forward_loss(
                self._current_params(), Z, spk, valid, self._static_neurons()
            )
        )
        if not np.isfinite(loss):
            raise NonFiniteLikelihoodError(
                "Held-out log-likelihood is non-finite: joint Laplace inference "
                "did not converge within max_smoother_iter="
                f"{self.max_smoother_iter} for at least one neuron, or the "
                "evidence overflowed. Increase max_smoother_iter (x64 required)."
            )
        return -loss
