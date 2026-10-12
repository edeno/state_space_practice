"""Fixed-K population maps conditional on measured spatial design rows.

Counts obey y[t,n] ~ Poisson(dt * exp(Z[t] @ W[n,:,s[t]])). An exact
HMM E-step alternates with weighted penalized Poisson GLM M-steps. Weights
are MAP estimates; map-state probabilities condition on these weights.

The design is basis agnostic. For splines use ``build_2d_spline_basis`` and
``evaluate_basis``; for graphs use ``build_graph_basis`` and
``graph_design_matrix`` on a contiguous, fully observed interval. Supply a
PSD spatial penalty in the same coefficient coordinates. Position is observed,
not decoded, and this model does not infer within-map drift or directionality.

Numerics use the *unclipped* Poisson log likelihood, including log factorials.
Log counts are used directly (never log(exp(eta))). Overflowing Newton trials
are rejected by line search; there is no rate ceiling or changed tail objective.
This differs from legacy clipped stationary GLMs outside ordinary rate ranges.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import gammaln
from jax.typing import ArrayLike
from sklearn.cluster import KMeans

from state_space_practice.em_driver import (
    AttributeSnapshot,
    restore_attributes,
    run_em,
    snapshot_attributes,
)
from state_space_practice.exceptions import NotFittedError
from state_space_practice.fitted_state import FittedAttribute, is_set
from state_space_practice.switching_point_process import (
    _descent_step,
    _ridged_newton_direction,
)
from state_space_practice.utils import (
    HMMPosterior,
    hmm_filter,
    hmm_forward_backward,
    hmm_viterbi,
    typed_jit,
    validate_count_array,
    validate_covariance,
    validate_finite_array,
    validate_int,
    validate_probability_vector,
    validate_scalar,
    validate_transition_matrix,
    zero_preserving_log,
)

logger = logging.getLogger(__name__)


@partial(typed_jit, static_argnames=("batch_size", "neuron_batch_size"))
def per_map_log_likelihoods(
    design_matrix: ArrayLike,
    spikes: ArrayLike,
    weights: ArrayLike,
    dt: float,
    *,
    batch_size: int = 256,
    neuron_batch_size: int = 32,
) -> Array:
    """Normalized log spike likelihoods ``(T,K)``; weights have shape ``(N,B,K)``.

    ``design_matrix`` is ``(T,B)``, ``spikes`` is ``(T,N)``. Working rate
    buffers are bounded by ``batch_size * neuron_batch_size * K``. Inputs
    and the ``(T,K)`` output remain dense; this is not out-of-core inference.
    Exact Poisson rates are used, with no clipping. Unrepresentable rates
    produce nonfinite evidence rather than an alternative statistical model.
    """
    z = jnp.asarray(design_matrix, dtype=jnp.result_type(design_matrix, 1.0))
    y, w = jnp.asarray(spikes, dtype=z.dtype), jnp.asarray(weights, dtype=z.dtype)
    if z.ndim != 2 or y.ndim != 2 or w.ndim != 3:
        raise ValueError("Expected design (T,B), spikes (T,N), weights (N,B,K)")
    if y.shape[0] != z.shape[0] or w.shape[:2] != (y.shape[1], z.shape[1]):
        raise ValueError("Incompatible design, spikes, and weights")
    if (
        batch_size < 1
        or neuron_batch_size < 1
        or min(*z.shape, y.shape[1], w.shape[2]) < 1
    ):
        raise ValueError("Array dimensions and batch sizes must be positive")
    nt, nn = z.shape[0], y.shape[1]
    ct, cn = min(batch_size, nt), min(neuron_batch_size, nn)
    pt, pn = (-nt) % ct, (-nn) % cn
    zz = jnp.pad(z, ((0, pt), (0, 0))).reshape(-1, ct, z.shape[1])
    yy = jnp.pad(y, ((0, pt), (0, pn))).reshape(-1, ct, nn + pn)
    ww = jnp.pad(w, ((0, pn), (0, 0), (0, 0)))
    valid_neuron = jnp.arange(nn + pn) < nn

    def block(inputs: tuple[Array, Array]) -> Array:
        zb, yb = inputs

        def neurons(index: int, total: Array) -> Array:
            wb = jax.lax.dynamic_slice_in_dim(ww, index * cn, cn, axis=0)
            counts = jax.lax.dynamic_slice_in_dim(yb, index * cn, cn, axis=1)
            valid = jax.lax.dynamic_slice_in_dim(valid_neuron, index * cn, cn)
            eta = jnp.einsum(
                "tb,nbk->tnk", zb, wb, precision=jax.lax.Precision.HIGHEST
            ) + jnp.log(dt)
            terms = (
                counts[:, :, None] * eta
                - jnp.exp(eta)
                - gammaln(counts[:, :, None] + 1)
            )
            return total + jnp.sum(jnp.where(valid[None, :, None], terms, 0.0), axis=1)

        return cast(
            Array,
            jax.lax.fori_loop(
                0, (nn + pn) // cn, neurons, jnp.zeros((ct, w.shape[2]), z.dtype)
            ),
        )

    return cast(Array, jax.lax.map(block, (zz, yy)).reshape(-1, w.shape[2])[:nt])


@partial(typed_jit, static_argnames=("batch_size", "neuron_batch_size"))
def indexed_per_map_log_likelihoods(
    design_grid: ArrayLike,
    row_indices: ArrayLike,
    spikes: ArrayLike,
    weights: ArrayLike,
    dt: float,
    *,
    batch_size: int = 256,
    neuron_batch_size: int = 32,
) -> Array:
    """Exact Poisson emissions from repeated design rows, shape ``(T,K)``.

    Inputs are ``grid:(G,B), indices:(T,), y:(T,N), W:(N,B,K)``. Each
    neuron batch computes its ``(G,N_batch,K)`` log-count table once, then
    gathers measured rows in time blocks. Tables are local to this call;
    new weights always produce new tables. No positions are discretized here.
    Unreferenced grid rows have no exposure, even if their rates overflow.
    Out-of-range indices yield NaN rather than clamped spatial observations.
    Includes factorial constants; the rate model is unchanged and unclipped.
    """
    grid = jnp.asarray(design_grid, dtype=jnp.result_type(design_grid, 1.0))
    indices = jnp.asarray(row_indices)
    y = jnp.asarray(spikes, dtype=grid.dtype)
    w = jnp.asarray(weights, dtype=grid.dtype)
    if grid.ndim != 2 or indices.ndim != 1 or y.ndim != 2 or w.ndim != 3:
        raise ValueError(
            "Expected grid (G,B), indices (T,), spikes (T,N), weights (N,B,K)"
        )
    if not jnp.issubdtype(indices.dtype, jnp.integer):
        raise ValueError("row_indices must contain integer design-row IDs")
    if len(indices) != len(y) or w.shape[:2] != (y.shape[1], grid.shape[1]):
        raise ValueError("Incompatible grid, indices, spikes, and weights")
    if (
        batch_size < 1
        or neuron_batch_size < 1
        or min(*grid.shape, *y.shape, w.shape[2]) < 1
    ):
        raise ValueError("Array dimensions and batch sizes must be positive")
    nt, nn, nk = y.shape[0], y.shape[1], w.shape[2]
    ct, cn = min(batch_size, nt), min(neuron_batch_size, nn)
    pt, pn = (-nt) % ct, (-nn) % cn
    counts = jnp.pad(y, ((0, pt), (0, pn)))
    row_ids = jnp.pad(indices, (0, pt))
    ww = jnp.pad(w, ((0, pn), (0, 0), (0, 0)))
    valid_neuron = jnp.arange(nn + pn) < nn
    # Mask before exp so an unused overflowing row also has zero derivative.
    visited = jax.ops.segment_sum(jnp.ones(nt), indices, num_segments=len(grid)) > 0

    def neurons(index: int, output: Array) -> Array:
        wb = jax.lax.dynamic_slice_in_dim(ww, index * cn, cn, axis=0)
        valid = jax.lax.dynamic_slice_in_dim(valid_neuron, index * cn, cn)
        eta = jnp.einsum(
            "gb,nbk->gnk", grid, wb, precision=jax.lax.Precision.HIGHEST
        ) + jnp.log(dt)
        eta = jnp.where(visited[:, None, None], eta, 0.0)
        population_count = jnp.sum(
            jnp.where(valid[None, :, None], jnp.exp(eta), 0.0), axis=1
        )

        def times(block: int, total: Array) -> Array:
            first = block * ct
            ids = jax.lax.dynamic_slice_in_dim(row_ids, first, ct)
            yy = jax.lax.dynamic_slice(counts, (first, index * cn), (ct, cn))
            safe_ids = jnp.clip(ids, 0, len(grid) - 1)
            events = jnp.sum(
                jnp.where(valid[None, :, None], yy[:, :, None] * eta[safe_ids], 0.0),
                axis=1,
            )
            factorial = jnp.sum(jnp.where(valid[None, :], gammaln(yy + 1), 0.0), axis=1)
            emission = events - population_count[safe_ids] - factorial[:, None]
            emission = jnp.where(
                ((ids >= 0) & (ids < len(grid)))[:, None], emission, jnp.nan
            )
            previous = jax.lax.dynamic_slice_in_dim(total, first, ct)
            return jax.lax.dynamic_update_slice_in_dim(
                total, previous + emission, first, axis=0
            )

        return cast(Array, jax.lax.fori_loop(0, (nt + pt) // ct, times, output))

    output = jax.lax.fori_loop(
        0, (nn + pn) // cn, neurons, jnp.zeros((nt + pt, nk), grid.dtype)
    )
    return cast(Array, output[:nt])


class _SpatialDesignIndex(NamedTuple):
    design_grid: Array
    row_indices: Array


def _repeated_design_index(design: Array) -> _SpatialDesignIndex | None:
    """Index exact observed design rows; arbitrary continuous designs stay dense."""
    grid, indices = np.unique(np.asarray(design), axis=0, return_inverse=True)
    if len(grid) >= len(design) // 2:
        return None
    return _SpatialDesignIndex(jnp.asarray(grid), jnp.asarray(indices))


@typed_jit
def weighted_poisson_objective(
    weights: ArrayLike,
    design_matrix: ArrayLike,
    counts: ArrayLike,
    time_weights: ArrayLike,
    penalty: ArrayLike,
    dt: float,
) -> Array:
    """Convex negative weighted log likelihood plus ``0.5 w' P w``.

    Omits only the weight-independent log factorials. Zero-responsibility
    rows have no influence, including in overflowing rate trials. Underflow
    preserves finite ``y * eta`` terms, even when ``exp(eta)`` rounds to zero.
    """
    w, z, y, gamma, p = map(
        jnp.asarray, (weights, design_matrix, counts, time_weights, penalty)
    )
    eta = jnp.where(gamma > 0, z @ w + jnp.log(dt), 0.0)
    return jnp.sum(gamma * (jnp.exp(eta) - y * eta)) + 0.5 * w @ p @ w


@typed_jit
def weighted_poisson_derivatives(
    weights: ArrayLike,
    design_matrix: ArrayLike,
    counts: ArrayLike,
    time_weights: ArrayLike,
    penalty: ArrayLike,
    dt: float,
) -> tuple[Array, Array]:
    """Analytic gradient and positive-semidefinite curvature of the same objective."""
    w, z, y, gamma, p = map(
        jnp.asarray, (weights, design_matrix, counts, time_weights, penalty)
    )
    eta = jnp.where(gamma > 0, z @ w + jnp.log(dt), 0.0)
    mu = jnp.exp(eta)
    return z.T @ (gamma * (mu - y)) + p @ w, z.T @ ((gamma * mu)[:, None] * z) + p


class GLMSolution(NamedTuple):
    weights: Array
    converged: Array
    iterations: Array
    stalled: Array


@partial(typed_jit, static_argnames=("max_iter",))
def _weighted_poisson_glm_newton(
    design_matrix: Array,
    counts: Array,
    time_weights: Array,
    penalty: Array,
    initial_weights: Array,
    dt: float,
    *,
    max_iter: int = 40,
    tol: float = 1e-8,
) -> GLMSolution:
    """Line-searched Newton solve, reusing shared ridged/descent primitives."""
    scale = 1.0 + jnp.sum(time_weights * counts)

    def condition(carry: tuple[Array, Array, Array, Array]) -> Array:
        _, iteration, converged, stalled = carry
        return (iteration < max_iter) & ~converged & ~stalled

    def step(
        carry: tuple[Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array]:
        w, iteration, _, _ = carry
        gradient, hessian = weighted_poisson_derivatives(
            w, design_matrix, counts, time_weights, penalty, dt
        )
        direction = _ridged_newton_direction(hessian, gradient)
        eta = jnp.where(time_weights > 0, design_matrix @ w + jnp.log(dt), 0.0)
        loss = weighted_poisson_objective(
            w, design_matrix, counts, time_weights, penalty, dt
        )

        def objective(trial: Array) -> Array:
            return weighted_poisson_objective(
                trial, design_matrix, counts, time_weights, penalty, dt
            )

        def line_loss(delta: Array) -> Callable[[Array], Array]:
            change = jnp.where(time_weights > 0, design_matrix @ delta, 0.0)

            def along(alpha: Array) -> Array:
                trial = w - alpha * delta
                trial_eta = eta - alpha * change
                return (
                    jnp.sum(time_weights * (jnp.exp(trial_eta) - counts * trial_eta))
                    + 0.5 * trial @ penalty @ trial
                )

            return along

        new_w, _ = _descent_step(
            w, direction, gradient, objective, loss, max_iter=40, line_loss=line_loss
        )
        new_g, _ = weighted_poisson_derivatives(
            new_w, design_matrix, counts, time_weights, penalty, dt
        )
        converged = jnp.max(jnp.abs(new_g)) <= tol * scale
        stalled = (~converged) & jnp.all(new_w == w)
        return new_w, iteration + 1, converged, stalled

    g, _ = weighted_poisson_derivatives(
        initial_weights, design_matrix, counts, time_weights, penalty, dt
    )
    w, iterations, converged, stalled = jax.lax.while_loop(
        condition,
        step,
        (
            initial_weights,
            jnp.array(0),
            jnp.max(jnp.abs(g)) <= tol * scale,
            jnp.array(False),
        ),
    )
    return GLMSolution(w, converged, iterations, stalled)


@partial(typed_jit, static_argnames=("max_iter", "neuron_batch_size"))
def update_map_weights(
    design_matrix: Array,
    spikes: Array,
    responsibilities: Array,
    penalty: Array,
    weights: Array,
    dt: float,
    *,
    max_iter: int = 40,
    neuron_batch_size: int = 8,
    tol: float = 1e-8,
) -> GLMSolution:
    """Bounded batches of independent neuron/map solves; frozen responsibilities.

    Inputs have shapes ``Z:(T,B), y:(T,N), gamma:(T,K), P:(B,B), W:(N,B,K)``.
    Diagnostics have shape ``(N,K)`` and weights ``(N,B,K)``. Dense inputs
    remain resident. Curvature buffers scale with the solver batch, not N*K.
    """

    def neuron(inputs: tuple[Array, Array]) -> GLMSolution:
        counts, wn = inputs

        def one_map(inputs: tuple[Array, Array]) -> GLMSolution:
            gamma, wk = inputs
            return _weighted_poisson_glm_newton(
                design_matrix,
                counts,
                gamma,
                penalty,
                wk,
                dt,
                max_iter=max_iter,
                tol=tol,
            )

        result = jax.lax.map(one_map, (responsibilities.T, wn.T))
        return GLMSolution(
            result.weights.T, result.converged, result.iterations, result.stalled
        )

    return cast(
        GLMSolution,
        jax.lax.map(neuron, (spikes.T, weights), batch_size=neuron_batch_size),
    )


def kmeans_map_initialization(
    design_matrix: ArrayLike,
    spikes: ArrayLike,
    n_maps: int,
    window_bins: int,
    penalty: ArrayLike,
    seed: int,
    *,
    soft_floor: float = 0.05,
) -> Array:
    """Training-only initialization from regularized window population projections.

    Windows with different spatial support can cluster by coverage; the benchmark
    tests that confound. Multiple starts describe optimizer sensitivity, not a
    posterior over fields. No truth or future observations enter this function.
    """
    z, y, p = np.asarray(design_matrix), np.asarray(spikes), np.asarray(penalty)
    n_maps = validate_int(n_maps, "n_maps", positive=True)
    window_bins = validate_int(window_bins, "window_bins", positive=True)
    seed = validate_int(seed, "seed", nonnegative=True)
    soft_floor = validate_scalar(soft_floor, "soft_floor", positive=True)
    if soft_floor >= 1:
        raise ValueError("soft_floor must be in (0,1)")
    if z.ndim != 2 or y.ndim != 2 or min(*z.shape, *y.shape) < 1 or len(z) != len(y):
        raise ValueError("Expected nonempty design (T,B) and spikes (T,N)")
    validate_finite_array("design_matrix", z)
    validate_count_array(y, "spikes")
    if p.shape != (z.shape[1], z.shape[1]):
        raise ValueError("penalty must have shape (B,B)")
    validate_covariance(p, "penalty", require_positive_definite=False)
    n_windows = (len(z) + window_bins - 1) // window_bins
    if n_windows < n_maps:
        raise ValueError("Too few initialization windows for n_maps")
    features = []
    for start in range(0, len(z), window_bins):
        zb, yb = z[start : start + window_bins], y[start : start + window_bins]
        gram = zb.T @ zb + p + 1e-6 * np.eye(z.shape[1])
        features.append(np.linalg.solve(gram, zb.T @ yb).ravel())
    labels = KMeans(n_clusters=n_maps, n_init=1, random_state=seed).fit_predict(
        np.stack(features)
    )
    time_labels = np.repeat(labels, window_bins)[: len(z)]
    return jnp.asarray(
        (1.0 - soft_floor) * np.eye(n_maps)[time_labels] + soft_floor / n_maps
    )


class MultiMapPlaceFieldModel:
    """Penalized fixed-K place fields with exact conditional HMM inference.

    Enable ``jax_enable_x64`` before importing this package. Map axis trails:
    ``weights_`` is ``(N,B,K)`` and map probabilities are ``(T,K)``. Labels
    are sorted by training occupancy, ties by original index. History contains
    penalized marginal objectives; ``log_likelihood_`` is unpenalized evidence.
    Unvisited fields have no calibrated uncertainty from this MAP estimator.

    ``score`` restarts a segment at the fitted initial probability by default.
    Pass an explicit initial probability for continuation prediction. Only
    contiguous, fully observed, single-session data are supported.
    """

    weights_: FittedAttribute[Array] = FittedAttribute()
    transition_matrix_: FittedAttribute[Array] = FittedAttribute()
    init_map_prob_: FittedAttribute[Array] = FittedAttribute()
    smoothed_map_prob_: FittedAttribute[Array] = FittedAttribute()
    filtered_map_prob_: FittedAttribute[Array] = FittedAttribute()
    pairwise_map_prob_: FittedAttribute[Array] = FittedAttribute()
    switch_probability_: FittedAttribute[Array] = FittedAttribute()
    log_likelihood_: FittedAttribute[float] = FittedAttribute()
    log_likelihood_history_: FittedAttribute[list[float]] = FittedAttribute()
    converged_: FittedAttribute[bool] = FittedAttribute()
    n_neurons_: FittedAttribute[int] = FittedAttribute()
    n_basis_: FittedAttribute[int] = FittedAttribute()
    glm_converged_: FittedAttribute[Array] = FittedAttribute()
    glm_stalled_: FittedAttribute[Array] = FittedAttribute()
    _training_log_emissions: FittedAttribute[Array] = FittedAttribute()

    _state_keys = (
        "weights_",
        "transition_matrix_",
        "init_map_prob_",
        "smoothed_map_prob_",
        "filtered_map_prob_",
        "pairwise_map_prob_",
        "switch_probability_",
        "log_likelihood_",
        "log_likelihood_history_",
        "converged_",
        "n_neurons_",
        "n_basis_",
        "glm_converged_",
        "glm_stalled_",
        "_training_log_emissions",
    )

    def __init__(
        self,
        n_maps: int,
        dt: float,
        *,
        penalty: ArrayLike = 1.0,
        init_transition_diag: float = 0.995,
        init_window_bins: int = 500,
        seed: int = 0,
        batch_size: int = 256,
        neuron_batch_size: int = 8,
        transition_pseudocount: float = 0.0,
        cache_spatial_design: bool = True,
    ) -> None:
        self.n_maps = validate_int(n_maps, "n_maps", positive=True)
        self.dt = validate_scalar(dt, "dt", positive=True)
        self.penalty = penalty
        self.init_transition_diag = validate_scalar(
            init_transition_diag, "init_transition_diag", positive=True
        )
        if self.init_transition_diag >= 1:
            raise ValueError("init_transition_diag must be in (0,1)")
        self.init_window_bins = validate_int(
            init_window_bins, "init_window_bins", positive=True
        )
        self.seed = validate_int(seed, "seed", nonnegative=True)
        self.batch_size = validate_int(batch_size, "batch_size", positive=True)
        self.neuron_batch_size = validate_int(
            neuron_batch_size, "neuron_batch_size", positive=True
        )
        self.transition_pseudocount = validate_scalar(
            transition_pseudocount, "transition_pseudocount", nonnegative=True
        )
        if not isinstance(cache_spatial_design, (bool, np.bool_)):
            raise ValueError("cache_spatial_design must be boolean")
        self.cache_spatial_design = bool(cache_spatial_design)

    def _validate_data(
        self, design_matrix: ArrayLike, spikes: ArrayLike
    ) -> tuple[Array, Array]:
        z, y = jnp.asarray(design_matrix, dtype=float), jnp.asarray(spikes, dtype=float)
        if (
            z.ndim != 2
            or y.ndim != 2
            or min(*z.shape, *y.shape) < 1
            or z.shape[0] != y.shape[0]
        ):
            raise ValueError("Expected nonempty design (T,B) and spikes (T,N)")
        validate_finite_array("design_matrix", z)
        validate_count_array(y, "spikes")
        if is_set(self, "n_basis_") and (
            z.shape[1] != self.n_basis_ or y.shape[1] != self.n_neurons_
        ):
            raise ValueError(
                "Design basis and neuron dimensions must match the fitted model"
            )
        return z, y

    def _resolve_penalty(self, n_basis: int) -> Array:
        p = jnp.asarray(self.penalty, dtype=float)
        if p.ndim == 0:
            p = validate_scalar(p, "penalty", nonnegative=True) * jnp.eye(n_basis)
        if p.shape != (n_basis, n_basis):
            raise ValueError("penalty must be scalar or shape (B,B)")
        validate_covariance(p, "penalty", require_positive_definite=False)
        return p

    def _check_fitted(self, operation: str) -> None:
        if not is_set(self, "weights_"):
            raise NotFittedError(
                f"Call model.fit(design_matrix, spikes) before {operation}()"
            )

    def _emissions(
        self,
        z: Array,
        y: Array,
        spatial_index: _SpatialDesignIndex | None = None,
        *,
        prepare_index: bool = True,
    ) -> Array:
        if self.cache_spatial_design:
            if spatial_index is None and prepare_index:
                spatial_index = _repeated_design_index(z)
            if spatial_index is not None:
                return indexed_per_map_log_likelihoods(
                    spatial_index.design_grid,
                    spatial_index.row_indices,
                    y,
                    self.weights_,
                    self.dt,
                    batch_size=self.batch_size,
                    neuron_batch_size=self.neuron_batch_size,
                )
        return per_map_log_likelihoods(
            z,
            y,
            self.weights_,
            self.dt,
            batch_size=self.batch_size,
            neuron_batch_size=self.neuron_batch_size,
        )

    def _log_prior(self, p: Array) -> Array:
        value = -0.5 * jnp.einsum("nbk,bc,nck->", self.weights_, p, self.weights_)
        if self.transition_pseudocount > 0:
            value += self.transition_pseudocount * jnp.trace(
                zero_preserving_log(self.transition_matrix_)
            )
        return value

    def fit(
        self,
        design_matrix: ArrayLike,
        spikes: ArrayLike,
        *,
        max_iter: int = 50,
        tol: float = 1e-6,
        max_newton_iter: int = 40,
        initial_responsibilities: ArrayLike | None = None,
    ) -> MultiMapPlaceFieldModel:
        """Fit supplied K with generalized EM and rollback on objective decreases.

        The first weight solve uses training-only window clustering (or supplied
        responsibilities). Underoccupied maps (< B+1 effective bins) retain their
        previous weights. GLM convergence and stalled-solve flags are exposed.
        A failed refit restores all previous fitted outputs.
        """
        z, y = self._validate_data(design_matrix, spikes)
        max_iter = validate_int(max_iter, "max_iter", positive=True)
        max_newton_iter = validate_int(
            max_newton_iter, "max_newton_iter", positive=True
        )
        tol = validate_scalar(tol, "tol", positive=True)
        p = self._resolve_penalty(z.shape[1])
        if initial_responsibilities is None:
            gamma = (
                jnp.ones((len(z), 1))
                if self.n_maps == 1
                else kmeans_map_initialization(
                    z, y, self.n_maps, self.init_window_bins, p, self.seed
                )
            )
        else:
            gamma = jnp.asarray(initial_responsibilities, dtype=z.dtype)
            if (
                gamma.shape != (len(z), self.n_maps)
                or not np.all(np.isfinite(gamma))
                or np.any(gamma < 0)
                or not np.allclose(gamma.sum(1), 1.0)
            ):
                raise ValueError(
                    "initial_responsibilities must have shape (T,K), be nonnegative, and sum to one"
                )
        original = snapshot_attributes(self, self._state_keys)
        unique_rows, inverse = np.unique(np.asarray(z), axis=0, return_inverse=True)
        # Exact repeated-design aggregation, never discretization. Map-specific
        # exposure and weighted counts are recalculated with each frozen E-step.
        aggregate = len(unique_rows) < len(z) // 2
        row_ids = jnp.asarray(inverse)
        unique_design = jnp.asarray(unique_rows)
        spatial_index = (
            _SpatialDesignIndex(unique_design, row_ids) if aggregate else None
        )
        try:
            self.n_neurons_, self.n_basis_ = y.shape[1], z.shape[1]
            direction = jnp.linalg.lstsq(z, jnp.ones(len(z)), rcond=None)[0]
            mean_count = (gamma.T @ y + 0.1) / (gamma.sum(0)[:, None] + 0.1)
            self.weights_ = jnp.einsum(
                "kn,b->nbk", jnp.log(mean_count / self.dt), direction
            )
            stay = self.init_transition_diag
            self.transition_matrix_ = (
                jnp.ones((1, 1))
                if self.n_maps == 1
                else jnp.full(
                    (self.n_maps, self.n_maps), (1 - stay) / (self.n_maps - 1)
                )
                .at[jnp.diag_indices(self.n_maps)]
                .set(stay)
            )
            self.init_map_prob_ = jnp.ones(self.n_maps) / self.n_maps

            def update_weights(responsibilities: Array) -> None:
                if aggregate:
                    solutions = []
                    for k in range(self.n_maps):
                        gamma_k = responsibilities[:, k]
                        exposure = jax.ops.segment_sum(
                            gamma_k, row_ids, num_segments=len(unique_rows)
                        )
                        weighted_counts = jax.ops.segment_sum(
                            gamma_k[:, None] * y, row_ids, num_segments=len(unique_rows)
                        )
                        mean_counts = weighted_counts / jnp.where(
                            exposure[:, None] > 0, exposure[:, None], 1.0
                        )
                        solutions.append(
                            update_map_weights(
                                unique_design,
                                mean_counts,
                                exposure[:, None],
                                p,
                                self.weights_[:, :, k : k + 1],
                                self.dt,
                                max_iter=max_newton_iter,
                                neuron_batch_size=self.neuron_batch_size,
                            )
                        )
                    solution = GLMSolution(
                        *(
                            jnp.concatenate(
                                [s[i] for s in solutions], axis=2 if i == 0 else 1
                            )
                            for i in range(4)
                        )
                    )
                else:
                    solution = update_map_weights(
                        z,
                        y,
                        responsibilities,
                        p,
                        self.weights_,
                        self.dt,
                        max_iter=max_newton_iter,
                        neuron_batch_size=self.neuron_batch_size,
                    )
                keep = responsibilities.sum(0) >= self.n_basis_ + 1
                if not bool(jnp.all(keep)):
                    logger.warning(
                        "Low occupancy maps retain previous weights: %s",
                        np.flatnonzero(~np.asarray(keep)),
                    )
                self.weights_ = jnp.where(
                    keep[None, None], solution.weights, self.weights_
                )
                self.glm_converged_ = solution.converged & keep[None]
                self.glm_stalled_ = solution.stalled

            update_weights(gamma)

            def e_step() -> float:
                self._training_log_emissions = self._emissions(
                    z, y, spatial_index, prepare_index=False
                )
                posterior = hmm_forward_backward(
                    self.init_map_prob_,
                    self.transition_matrix_,
                    self._training_log_emissions,
                )
                self.smoothed_map_prob_ = posterior.smoothed_prob
                self.filtered_map_prob_ = posterior.filtered_prob
                self.pairwise_map_prob_ = posterior.pairwise_prob
                self.log_likelihood_ = float(posterior.log_likelihood)
                return self.log_likelihood_ + float(self._log_prior(p))

            def m_step() -> None:
                update_weights(self.smoothed_map_prob_)
                counts = self.pairwise_map_prob_.sum(
                    0
                ) + self.transition_pseudocount * jnp.eye(self.n_maps)
                mass = counts.sum(1, keepdims=True)
                self.transition_matrix_ = jnp.where(
                    mass > 0,
                    counts / jnp.where(mass > 0, mass, 1.0),
                    self.transition_matrix_,
                )
                self.init_map_prob_ = self.smoothed_map_prob_[0]

            def snapshot() -> AttributeSnapshot:
                return snapshot_attributes(self, self._state_keys)

            def restore(state: AttributeSnapshot) -> None:
                restore_attributes(self, state)

            result = run_em(
                e_step,
                m_step,
                snapshot,
                restore,
                max_iter=max_iter,
                tol=tol,
                decrease_tol=1e-10,
                on_first_nonfinite="raise",
                logger=logger,
            )
            self.log_likelihood_history_, self.converged_ = (
                result.log_likelihoods,
                result.converged,
            )
            order = jnp.asarray(
                np.argsort(-np.asarray(self.smoothed_map_prob_.sum(0)), kind="stable")
            )
            self.weights_ = self.weights_[:, :, order]
            self.transition_matrix_ = self.transition_matrix_[order][:, order]
            self.init_map_prob_ = self.init_map_prob_[order]
            self.smoothed_map_prob_ = self.smoothed_map_prob_[:, order]
            self.filtered_map_prob_ = self.filtered_map_prob_[:, order]
            self.pairwise_map_prob_ = self.pairwise_map_prob_[:, order][:, :, order]
            self._training_log_emissions = self._training_log_emissions[:, order]
            self.glm_converged_, self.glm_stalled_ = (
                self.glm_converged_[:, order],
                self.glm_stalled_[:, order],
            )
            self.switch_probability_ = 1.0 - jnp.trace(
                self.pairwise_map_prob_, axis1=1, axis2=2
            )
        except Exception:
            restore_attributes(self, original)
            raise
        return self

    @classmethod
    def from_parameters(
        cls,
        weights: ArrayLike,
        transition_matrix: ArrayLike,
        init_map_prob: ArrayLike,
        dt: float,
    ) -> MultiMapPlaceFieldModel:
        """Construct known-parameter inference; training posteriors remain unset."""
        w = jnp.asarray(weights, dtype=float)
        if w.ndim != 3 or min(w.shape) < 1:
            raise ValueError("weights must have nonempty shape (N,B,K)")
        validate_finite_array("weights", w)
        validate_transition_matrix(transition_matrix)
        validate_probability_vector(init_map_prob)
        if np.any(np.asarray(transition_matrix) < 0) or np.any(
            np.asarray(init_map_prob) < 0
        ):
            raise ValueError("Probabilities must be nonnegative")
        if jnp.asarray(transition_matrix).shape != (
            w.shape[2],
            w.shape[2],
        ) or jnp.asarray(init_map_prob).shape != (w.shape[2],):
            raise ValueError("Parameters have incompatible map dimensions")
        model = cls(w.shape[2], dt)
        model.weights_, model.transition_matrix_, model.init_map_prob_ = (
            w,
            jnp.asarray(transition_matrix, dtype=float),
            jnp.asarray(init_map_prob, dtype=float),
        )
        model.n_neurons_, model.n_basis_ = w.shape[:2]
        return model

    def _prediction_inputs(
        self,
        design_matrix: ArrayLike,
        spikes: ArrayLike,
        initial_probs: ArrayLike | None,
    ) -> tuple[Array, Array, Array]:
        self._check_fitted("predict")
        z, y = self._validate_data(design_matrix, spikes)
        pi = (
            self.init_map_prob_
            if initial_probs is None
            else jnp.asarray(initial_probs, dtype=float)
        )
        validate_probability_vector(pi)
        if pi.shape != (self.n_maps,) or np.any(np.asarray(pi) < 0):
            raise ValueError("initial_probs must be a nonnegative vector of shape (K,)")
        return z, y, pi

    def predict_map_posterior(
        self,
        design_matrix: ArrayLike,
        spikes: ArrayLike,
        *,
        initial_probs: ArrayLike | None = None,
    ) -> HMMPosterior:
        """Conditional state posterior for a new segment, with frozen fields."""
        z, y, pi = self._prediction_inputs(design_matrix, spikes, initial_probs)
        return hmm_forward_backward(pi, self.transition_matrix_, self._emissions(z, y))

    def score(
        self,
        design_matrix: ArrayLike,
        spikes: ArrayLike,
        *,
        initial_probs: ArrayLike | None = None,
    ) -> float:
        """Normalized sequential predictive log score; segment initial prior is explicit."""
        z, y, pi = self._prediction_inputs(design_matrix, spikes, initial_probs)
        return float(hmm_filter(pi, self.transition_matrix_, self._emissions(z, y))[1])

    def predict_rate_map(self, design_grid: ArrayLike) -> Array:
        """Plug-in rates in Hz ``(G,N,K)``; no field uncertainty is implied."""
        self._check_fitted("predict_rate_map")
        grid = jnp.asarray(design_grid, dtype=float)
        if grid.ndim != 2 or grid.shape[1] != self.n_basis_:
            raise ValueError("design_grid must have shape (G,B)")
        validate_finite_array("design_grid", grid)
        return jnp.exp(jnp.einsum("gb,nbk->gnk", grid, self.weights_))

    def viterbi_path(self) -> Array:
        """Most likely training path, conditional on fitted fields."""
        if not is_set(self, "_training_log_emissions"):
            raise NotFittedError(
                "Call model.fit(design_matrix, spikes) before viterbi_path()"
            )
        return hmm_viterbi(
            self.init_map_prob_, self.transition_matrix_, self._training_log_emissions
        )
