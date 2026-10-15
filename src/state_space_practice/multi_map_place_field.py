"""Fixed-K population maps conditional on measured spatial design rows.

Counts obey y[t,n] ~ Poisson(dt * exp(Z[t] @ W[n,:,s[t]])). An exact
HMM E-step alternates with weighted penalized Poisson GLM M-steps. Weights
are MAP estimates; map-state probabilities condition on these weights.

The design is basis agnostic. For splines use ``build_2d_spline_basis`` and
``evaluate_basis``; for graphs use ``build_graph_basis`` and
``graph_design_matrix`` with valid physical coordinates. Supply a
PSD spatial penalty in the same coefficient coordinates. Position is observed,
not decoded. ``BidirectionalDesign`` adds observed travel-direction interactions
within each map; the model does not infer within-map drift.

Numerics use the *unclipped* Poisson log likelihood, including log factorials.
Log counts are used directly (never log(exp(eta))). Overflowing Newton trials
are rejected by line search; there is no rate ceiling or changed tail objective.
This differs from legacy clipped stationary GLMs outside ordinary rate ranges.

References
----------
Rabiner (1989) supports the exact HMM recursion; Schwarz (1978) the nominal
BIC; Eilers and Marx (1996) the spline difference penalty. Low et al. (2021)
motivate population-coordinated MEC switching and post-hoc behavior analysis;
Sheintuch et al. (2020) motivate reusable CA1 maps across separate visits;
Sanders, Wilson and Gershman (2020) provide a hidden-context interpretation.
This finite HMM alone establishes none of those biological interpretations.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, NamedTuple, TypedDict, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array
from jax.scipy.special import gammaln
from jax.typing import ArrayLike
from numpy.typing import NDArray
from sklearn.cluster import KMeans

from state_space_practice.discrete_transitions import (
    centered_softmax,
    centered_softmax_inverse,
    ignore_first_covariate_row,
    maximize_transition_coefficients,
    relabel_transition_weights,
    transition_matrix_stack,
    validate_transition_inputs,
)
from state_space_practice.em_driver import (
    AttributeSnapshot,
    restore_attributes,
    run_em,
    snapshot_attributes,
)
from state_space_practice.exceptions import NotFittedError
from state_space_practice.fitted_state import FittedAttribute, is_set
from state_space_practice.multi_map_sequences import SequenceData
from state_space_practice.parameter_transforms import (
    STOCHASTIC_ROW,
    UNCONSTRAINED,
    ParameterTransform,
)
from state_space_practice.recording_support import RecordingSupport
from state_space_practice.recordings import RecordingReader
from state_space_practice.sgd_fitting import SGDFittableMixin, SGDParams, SGDParamSpec
from state_space_practice.streaming_hmm import StreamingResult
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
    validate_observation_mask,
    validate_probability_vector,
    validate_scalar,
    validate_transition_matrix,
    zero_preserving_log,
)

logger = logging.getLogger(__name__)


class TravelDirection(NamedTuple):
    """Past-only direction estimate: direction/speed ``(T,)``, validity ``(T,)``.

    Direction is -1/+1 along the declared route coordinate; invalid values are
    NaN, including the first sample. Speed is absolute coordinate units/second.
    """

    direction: Array
    valid: Array
    speed: Array


def travel_direction_from_position(
    route_position: ArrayLike,
    time: ArrayLike,
    *,
    min_speed: float,
    max_gap: float,
    quality: ArrayLike | None = None,
) -> TravelDirection:
    """Estimate travel direction using only the current and previous samples.

    ``route_position``/``time`` have shape ``(T,)``. The caller declares the
    physical orientation of this one-dimensional route coordinate; it is not
    head direction or future destination. Both samples must have valid quality,
    finite position, positive elapsed time <= max_gap, and nonzero speed >=
    min_speed. Time must be finite and strictly increasing. No smoothing uses
    future samples. Unknown/low-speed directions are NaN rather than zero.
    """
    x, t = jnp.asarray(route_position, dtype=float), jnp.asarray(time, dtype=float)
    if x.ndim != 1 or t.shape != x.shape or not len(x):
        raise ValueError("route_position and time must be matching nonempty vectors")
    if not isinstance(t, jax.core.Tracer):
        validate_finite_array("time", t)
    if not isinstance(t, jax.core.Tracer) and np.any(np.diff(np.asarray(t)) <= 0):
        raise ValueError("time must be strictly increasing")
    min_speed = validate_scalar(min_speed, "min_speed", nonnegative=True)
    max_gap = validate_scalar(max_gap, "max_gap", positive=True)
    good = jnp.ones(x.shape, dtype=bool) if quality is None else jnp.asarray(quality)
    if good.shape != x.shape or good.dtype != jnp.bool_:
        raise ValueError("quality must be boolean with shape (T,)")
    elapsed = jnp.diff(t)
    safe_x = jnp.where(jnp.isfinite(x), x, 0.0)
    velocity = jnp.diff(safe_x) / jnp.where(elapsed > 0, elapsed, 1.0)
    valid = (
        good[1:]
        & good[:-1]
        & jnp.isfinite(x[1:])
        & jnp.isfinite(x[:-1])
        & (elapsed > 0)
        & (elapsed <= max_gap)
        & jnp.isfinite(velocity)
        & (jnp.abs(velocity) >= min_speed)
        & (velocity != 0)
    )
    speed = jnp.concatenate(
        [jnp.array([jnp.nan]), jnp.where(valid, jnp.abs(velocity), jnp.nan)]
    )
    direction = jnp.concatenate(
        [jnp.array([jnp.nan]), jnp.where(valid, jnp.sign(velocity), jnp.nan)]
    )
    return TravelDirection(
        direction, jnp.concatenate([jnp.array([False]), valid]), speed
    )


def contiguous_valid_intervals(
    valid: ArrayLike, time: ArrayLike, *, max_gap: float, min_bins: int = 2
) -> tuple[slice, ...]:
    """Original-index slices with no invalid bin or timestamp gap inside them.

    For analyses requiring excluded intervals, fit/score individual contiguous
    slices. Never concatenate these intervals or infer a transition between
    them. This host-side preprocessing helper retains the original time axis.
    """
    good, t = np.asarray(valid), np.asarray(time, dtype=float)
    if good.ndim != 1 or t.shape != good.shape or good.dtype != np.bool_:
        raise ValueError("valid must be a boolean vector matching time")
    validate_finite_array("time", t)
    if np.any(np.diff(t) <= 0):
        raise ValueError("time must be strictly increasing")
    max_gap = validate_scalar(max_gap, "max_gap", positive=True)
    min_bins = validate_int(min_bins, "min_bins", positive=True)
    intervals, start = [], None
    for index, usable in enumerate(good):
        separated = index > 0 and t[index] - t[index - 1] > max_gap
        if start is not None and (not usable or separated):
            if index - start >= min_bins:
                intervals.append(slice(start, index))
            start = None
        if usable and start is None:
            start = index
    if start is not None and len(good) - start >= min_bins:
        intervals.append(slice(start, len(good)))
    return tuple(intervals)


class DirectionalRates(NamedTuple):
    """Rates ``(G,N,2,K)`` in (-1,+1) order and log(+/-) contrast ``(G,N,K)``."""

    rates: Array
    log_rate_contrast: Array


@dataclass(frozen=True)
class BidirectionalDesign:
    """Stateless spatial-plus-direction adapter, with an explicit physical frame.

    ``orientation`` declares what increasing route coordinate means. Direction
    values are always (-1,+1); optional labels name those two physical directions.
    Shared/contrast slices partition the full ``2*n_spatial_basis`` columns.
    The shared coefficients are the midpoint of directional log rates, not a
    direction-occupancy-weighted mean firing rate. K remains the map count.
    """

    n_spatial_basis: int
    orientation: str
    direction_labels: tuple[str, str] = ("negative", "positive")

    def __post_init__(self) -> None:
        validate_int(self.n_spatial_basis, "n_spatial_basis", positive=True)
        if not isinstance(self.orientation, str) or not self.orientation.strip():
            raise ValueError("orientation must name the physical route orientation")
        if (
            len(self.direction_labels) != 2
            or any(
                not isinstance(label, str) or not label.strip()
                for label in self.direction_labels
            )
            or self.direction_labels[0] == self.direction_labels[1]
        ):
            raise ValueError("direction_labels must name two distinct directions")

    @property
    def direction_values(self) -> tuple[int, int]:
        return (-1, 1)

    @property
    def shared_slice(self) -> slice:
        return slice(0, self.n_spatial_basis)

    @property
    def contrast_slice(self) -> slice:
        return slice(self.n_spatial_basis, 2 * self.n_spatial_basis)

    def transform(self, spatial_design: ArrayLike, direction: ArrayLike) -> Array:
        """Return [Z,d*Z] ``(T,2B)`` for finite Z ``(T,B)`` and +/-1 d ``(T,)``.

        Unknown directions must be masked with a finite design placeholder, not set
        to zero and called an average. A traced invalid direction produces a
        NaN row so jitted use cannot silently invent a valid observation.
        """
        z, d = jnp.asarray(spatial_design, dtype=float), jnp.asarray(direction)
        if z.ndim != 2 or z.shape[1] != self.n_spatial_basis or d.shape != (len(z),):
            raise ValueError("Expected spatial_design (T,B) and direction (T,)")
        if d.dtype == jnp.bool_:
            raise ValueError("direction must encode -1/+1, not booleans")
        if not isinstance(z, jax.core.Tracer):
            validate_finite_array("spatial_design", z)
        valid = jnp.isfinite(d) & ((d == -1) | (d == 1))
        if not isinstance(d, jax.core.Tracer) and not np.all(np.asarray(valid)):
            raise ValueError(
                "direction must be finite -1/+1 on a contiguous valid interval"
            )
        return jnp.concatenate([z, jnp.where(valid, d, jnp.nan)[:, None] * z], axis=1)

    def penalty(self, shared: ArrayLike, directional: ArrayLike) -> Array:
        """Block-diagonal PSD penalty; each block is a scalar ridge or (B,B).

        Penalize the contrast toward zero to partially pool directions. Never
        apply one spatial difference operator across the coefficient boundary.
        Proper ridge terms also regularize unsupported component intercepts.
        """
        blocks = []
        for name, value in (("shared", shared), ("directional", directional)):
            block = jnp.asarray(value, dtype=float)
            if block.ndim == 0:
                block = validate_scalar(block, name, nonnegative=True) * jnp.eye(
                    self.n_spatial_basis
                )
            if block.shape != (self.n_spatial_basis, self.n_spatial_basis):
                raise ValueError(f"{name} penalty must be scalar or shape (B,B)")
            validate_covariance(block, name, require_positive_definite=False)
            blocks.append(block)
        return cast(Array, jax.scipy.linalg.block_diag(*blocks))

    def split_weights(self, weights: ArrayLike) -> tuple[Array, Array]:
        """Shared and contrast blocks ``(N,B,K)`` from fitted weights ``(N,2B,K)``."""
        w = jnp.asarray(weights)
        if w.ndim != 3 or w.shape[1] != 2 * self.n_spatial_basis:
            raise ValueError("weights must have shape (N,2B,K)")
        return w[:, self.shared_slice, :], w[:, self.contrast_slice, :]

    def predict_rate_maps(
        self, model: MultiMapPlaceFieldModel, spatial_grid: ArrayLike
    ) -> DirectionalRates:
        """Separate plug-in rates for both directions, retaining the map axis.

        A pooled display requires explicit direction weights. These point
        predictions do not integrate uncertainty in unsupported fields.
        """
        z = jnp.asarray(spatial_grid, dtype=float)
        rates = [
            model.predict_rate_map(self.transform(z, jnp.full(len(z), d)))
            for d in self.direction_values
        ]
        _, contrast = self.split_weights(model.weights_)
        log_contrast = 2 * jnp.einsum("gb,nbk->gnk", z, contrast)
        return DirectionalRates(jnp.stack(rates, axis=2), log_contrast)


class DirectionalSupport(NamedTuple):
    """Map-specific exposure in one geometry; array axes are (position,direction,neuron,map).

    Soft seconds describe responsibility-weighted exposure. Qualified support
    uses confident seconds and separated traversal IDs, not arbitrary tiny
    posterior mass. An optional observed-entry mask supplies per-neuron exposure. Direction-exclusive confident map usage flags possible confounding,
    not identified remapping. These diagnostics are not field uncertainty.
    """

    seconds: Array
    confident_seconds: Array
    traversals: Array
    supported: Array
    direction_exclusive: Array
    geometry_id: str


def directional_support(
    position_bins: ArrayLike,
    direction: ArrayLike,
    map_probabilities: ArrayLike,
    traversal_ids: ArrayLike,
    dt: float,
    *,
    n_position_bins: int,
    n_neurons: int,
    geometry_id: str,
    min_seconds: float = 1.0,
    min_traversals: int = 2,
    min_map_probability: float = 0.8,
    obs_mask: ArrayLike | None = None,
) -> DirectionalSupport:
    """Training-only support by position/direction/neuron/map for one geometry.

    Position bins and observed traversal IDs are integer vectors (T,); direction
    is finite +/-1. Map probabilities (T,K) may be fitted responsibilities or
    explicitly labelled evaluator truth. Traversals must have unique IDs across
    the supplied recording. Count a traversal where map probability meets the
    declared confidence threshold; compute weighted and confident seconds
    separately. Keep identical units/frame/bin definitions in later predictions.
    Do not supply held-out samples when flagging a first visit as extrapolation.
    """
    bins, d, gamma, visits = map(
        np.asarray, (position_bins, direction, map_probabilities, traversal_ids)
    )
    ng = validate_int(n_position_bins, "n_position_bins", positive=True)
    nn = validate_int(n_neurons, "n_neurons", positive=True)
    dt = validate_scalar(dt, "dt", positive=True)
    min_seconds = validate_scalar(min_seconds, "min_seconds", positive=True)
    min_traversals = validate_int(min_traversals, "min_traversals", positive=True)
    threshold = validate_scalar(
        min_map_probability, "min_map_probability", positive=True
    )
    if threshold <= 0.5 or threshold > 1:
        raise ValueError("min_map_probability must be in (0.5,1]")
    if not isinstance(geometry_id, str) or not geometry_id.strip():
        raise ValueError("geometry_id must name this physical frame")
    mask = (
        None
        if obs_mask is None
        else np.asarray(validate_observation_mask(obs_mask, n_time=len(bins), n_obs=nn))
    )
    if mask is not None:
        if d.dtype == np.bool_:
            raise ValueError("direction must encode -1/+1, not boolean")
        observed = mask.any(1)
        bins = np.where(observed, bins, 0)
        d = np.where(observed, d, -1)
        visits = np.where(observed, visits, 0)
    if (
        bins.ndim != 1
        or d.shape != bins.shape
        or visits.shape != bins.shape
        or gamma.ndim != 2
        or gamma.shape[0] != len(bins)
        or not gamma.shape[1]
        or not np.issubdtype(bins.dtype, np.integer)
        or not np.issubdtype(visits.dtype, np.integer)
        or np.any((bins < 0) | (bins >= ng))
        or np.any(visits < 0)
        or d.dtype == np.bool_
        or not np.all(np.isin(d, [-1, 1]))
        or not np.all(np.isfinite(gamma))
        or np.any(gamma < 0)
        or not np.allclose(gamma.sum(1), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError(
            "Invalid position/direction/traversal vectors or map probabilities"
        )
    nk = gamma.shape[1]
    direction_ids = (d == 1).astype(int)
    if mask is not None:
        seconds_n = np.zeros((ng, 2, nn, nk))
        confident_count = np.zeros(seconds_n.shape, dtype=np.int64)
        visits_n = np.zeros(seconds_n.shape, dtype=np.int64)
        for neuron in range(nn):
            observed = mask[:, neuron]
            for k in range(nk):
                np.add.at(
                    seconds_n[:, :, neuron, k],
                    (bins[observed], direction_ids[observed]),
                    gamma[observed, k] * dt,
                )
                selected = observed & (gamma[:, k] >= threshold)
                np.add.at(
                    confident_count[:, :, neuron, k],
                    (bins[selected], direction_ids[selected]),
                    1,
                )
                unique = np.unique(
                    np.column_stack(
                        [bins[selected], direction_ids[selected], visits[selected]]
                    ),
                    axis=0,
                )
                if len(unique):
                    np.add.at(
                        visits_n[:, :, neuron, k], (unique[:, 0], unique[:, 1]), 1
                    )
        confident_n = confident_count * dt
        tolerance = 8 * np.finfo(float).eps * max(min_seconds, dt)
        qualified = (confident_n >= min_seconds - tolerance) & (
            visits_n >= min_traversals
        )
        exclusive = np.count_nonzero(confident_n.sum((0, 2)) > 0, axis=0) == 1
        return DirectionalSupport(
            jnp.asarray(seconds_n),
            jnp.asarray(confident_n),
            jnp.asarray(visits_n),
            jnp.asarray(qualified),
            jnp.asarray(exclusive),
            geometry_id,
        )
    seconds = np.zeros((ng, 2, nk))
    confident_bins = np.zeros((ng, 2, nk), dtype=np.int64)
    traversals = np.zeros((ng, 2, nk), dtype=np.int64)
    for k in range(nk):
        np.add.at(seconds[:, :, k], (bins, direction_ids), gamma[:, k] * dt)
        selected = gamma[:, k] >= threshold
        np.add.at(confident_bins[:, :, k], (bins[selected], direction_ids[selected]), 1)
        unique = np.unique(
            np.column_stack(
                [bins[selected], direction_ids[selected], visits[selected]]
            ),
            axis=0,
        )
        if len(unique):
            np.add.at(traversals[:, :, k], (unique[:, 0], unique[:, 1]), 1)
    # Count first: repeated floating additions can put exactly 1 second below
    # a 1-second threshold (e.g. ten 0.1-second observations).
    confident = confident_bins * dt
    seconds_tolerance = 8 * np.finfo(float).eps * max(min_seconds, dt)
    qualified = (confident >= min_seconds - seconds_tolerance) & (
        traversals >= min_traversals
    )
    direction_exclusive = np.count_nonzero(confident.sum(0) > 0, axis=0) == 1

    def with_neurons(value: np.ndarray[Any, Any]) -> Array:
        return jnp.broadcast_to(jnp.asarray(value)[:, :, None, :], (ng, 2, nn, nk))

    return DirectionalSupport(
        with_neurons(seconds),
        with_neurons(confident),
        with_neurons(traversals),
        with_neurons(qualified),
        jnp.asarray(direction_exclusive),
        geometry_id,
    )


@partial(typed_jit, static_argnames=("batch_size", "neuron_batch_size"))
def per_map_log_likelihoods(
    design_matrix: ArrayLike,
    spikes: ArrayLike,
    weights: ArrayLike,
    dt: float,
    *,
    batch_size: int = 256,
    neuron_batch_size: int = 32,
    obs_mask: ArrayLike | None = None,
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
    mask = (
        None
        if obs_mask is None
        else validate_observation_mask(obs_mask, n_time=nt, n_obs=nn)
    )
    if mask is not None:
        y = jnp.where(mask, y, 0.0)
    ct, cn = min(batch_size, nt), min(neuron_batch_size, nn)
    pt, pn = (-nt) % ct, (-nn) % cn
    zz = jnp.pad(z, ((0, pt), (0, 0))).reshape(-1, ct, z.shape[1])
    yy = jnp.pad(y, ((0, pt), (0, pn))).reshape(-1, ct, nn + pn)
    ww = jnp.pad(w, ((0, pn), (0, 0), (0, 0)))
    valid_neuron = jnp.arange(nn + pn) < nn
    masks = (
        None
        if mask is None
        else jnp.pad(mask, ((0, pt), (0, pn))).reshape(-1, ct, nn + pn)
    )

    def block(inputs: tuple[Array, ...]) -> Array:
        zb, yb = inputs[:2]

        def neurons(index: int, total: Array) -> Array:
            wb = jax.lax.dynamic_slice_in_dim(ww, index * cn, cn, axis=0)
            counts = jax.lax.dynamic_slice_in_dim(yb, index * cn, cn, axis=1)
            valid = jax.lax.dynamic_slice_in_dim(valid_neuron, index * cn, cn)
            eta = jnp.einsum(
                "tb,nbk->tnk", zb, wb, precision=jax.lax.Precision.HIGHEST
            ) + jnp.log(dt)
            observed = (
                valid[None, :, None]
                if masks is None
                else jax.lax.dynamic_slice_in_dim(inputs[2], index * cn, cn, axis=1)[
                    :, :, None
                ]
            )
            if masks is not None:
                eta = jnp.where(observed, eta, 0.0)
            terms = (
                counts[:, :, None] * eta
                - jnp.exp(eta)
                - gammaln(counts[:, :, None] + 1)
            )
            return total + jnp.sum(jnp.where(observed, terms, 0.0), axis=1)

        return cast(
            Array,
            jax.lax.fori_loop(
                0, (nn + pn) // cn, neurons, jnp.zeros((ct, w.shape[2]), z.dtype)
            ),
        )

    inputs = (zz, yy) if masks is None else (zz, yy, masks)
    return cast(Array, jax.lax.map(block, inputs).reshape(-1, w.shape[2])[:nt])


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
    obs_mask: ArrayLike | None = None,
) -> GLMSolution:
    """Bounded batches of independent neuron/map solves; frozen responsibilities.

    Inputs have shapes ``Z:(T,B), y:(T,N), gamma:(T,K), P:(B,B), W:(N,B,K)``.
    Diagnostics have shape ``(N,K)`` and weights ``(N,B,K)``. Dense inputs
    remain resident. Curvature buffers scale with the solver batch, not N*K.
    """

    mask = (
        None
        if obs_mask is None
        else validate_observation_mask(
            obs_mask, n_time=len(spikes), n_obs=spikes.shape[1]
        )
    )
    if mask is not None:
        spikes = jnp.where(mask, spikes, 0.0)

    def neuron(inputs: tuple[Array, ...]) -> GLMSolution:
        counts, wn = inputs[:2]

        def one_map(inputs: tuple[Array, Array]) -> GLMSolution:
            gamma, wk = inputs
            if mask is not None:
                gamma = gamma * observed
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

        observed = jnp.ones(len(counts)) if mask is None else inputs[2]
        result = jax.lax.map(one_map, (responsibilities.T, wn.T))
        return GLMSolution(
            result.weights.T, result.converged, result.iterations, result.stalled
        )

    return cast(
        GLMSolution,
        jax.lax.map(
            neuron,
            (spikes.T, weights) if mask is None else (spikes.T, weights, mask.T),
            batch_size=neuron_batch_size,
        ),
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


def _transition_matrix_map_estimate(
    pairwise_prob: ArrayLike, previous: ArrayLike, pseudocount: float = 0.0
) -> Array:
    """Diagonal Dirichlet MAP update; zero-mass rows retain their previous values."""
    pairwise, old = jnp.asarray(pairwise_prob), jnp.asarray(previous)
    pseudocount = validate_scalar(pseudocount, "pseudocount", nonnegative=True)
    if old.ndim != 2 or old.shape[0] != old.shape[1] or pairwise.shape[1:] != old.shape:
        raise ValueError("Expected pairwise (T-1,K,K) and previous (K,K)")
    counts = pairwise.sum(0) + pseudocount * jnp.eye(len(old))
    mass = counts.sum(1, keepdims=True)
    return jnp.where(mass > 0, counts / jnp.where(mass > 0, mass, 1.0), old)


def tensor_spline_difference_penalty(
    n_per_dim: int, order: int = 2
) -> NDArray[np.float64]:
    """P-spline penalty ``(n**2,n**2)`` on a square tensor coefficient grid.

    Uses ``kron(D.T @ D,I) + kron(I,D.T @ D)`` for order-th differences.
    This is invariant to exchanging the coordinate axes. For cubic splines from
    ``build_2d_spline_basis``, n is ``n_interior_knots + 3``. Multiply by a
    chosen strength before passing it to the model; affine fields have zero
    second-difference penalty. Add a ridge if a proper prior is required.
    """
    n = validate_int(n_per_dim, "n_per_dim", positive=True)
    order = validate_int(order, "order", positive=True)
    if order >= n:
        raise ValueError("order must be smaller than n_per_dim")
    differences = np.diff(np.eye(n), n=order, axis=0)
    curvature = differences.T @ differences
    return np.kron(curvature, np.eye(n)) + np.kron(np.eye(n), curvature)


def switch_probability(pairwise_prob: ArrayLike) -> Array:
    """Conditional switch probability on source-bin edges, shape ``(T-1,)``."""
    pairwise = jnp.asarray(pairwise_prob)
    if pairwise.ndim != 3 or pairwise.shape[1] != pairwise.shape[2]:
        raise ValueError("pairwise_prob must have shape (T-1,K,K)")
    return 1.0 - jnp.trace(pairwise, axis1=1, axis2=2)


def _aligned_covariates(
    x: ArrayLike, covariate: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    a, b = np.asarray(x, dtype=float), np.asarray(covariate, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or min(len(a), len(b)) < 2:
        raise ValueError("Expected one-dimensional series with at least two entries")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError(
            "Covariates must be finite; choose a contiguous valid interval"
        )
    length = min(len(a), len(b))
    return a[:length], b[:length]


def _correlation(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    a, b = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / scale) if scale > 0 else float("nan")


def lagged_correlation(
    x: ArrayLike, covariate: ArrayLike, max_lag: int
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Pearson correlation of x[t] with covariate[t+lag].

    Truncate to common length, retaining at least two pairs at every lag.
    Constant series return NaN. For switch edges use covariate[:-1] for
    source-bin alignment or covariate[1:] for destination-bin alignment.
    """
    a, b = _aligned_covariates(x, covariate)
    max_lag = validate_int(max_lag, "max_lag", nonnegative=True)
    if max_lag >= len(a) - 1:
        raise ValueError("max_lag must leave at least two aligned pairs")
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    values = []
    for lag in lags:
        if lag < 0:
            values.append(_correlation(a[-lag:], b[:lag]))
        elif lag > 0:
            values.append(_correlation(a[:-lag], b[lag:]))
        else:
            values.append(_correlation(a, b))
    return lags, np.asarray(values)


def circular_shift_null(
    x: ArrayLike,
    covariate: ArrayLike,
    n_shuffles: int,
    rng: np.random.Generator,
    min_shift: int,
) -> NDArray[np.float64]:
    """Zero-lag correlations after shifts in [min_shift,n-min_shift).

    Preserve each series' circular autocorrelation. This descriptive null
    assumes a stationary contiguous interval; it establishes no causality.
    """
    a, b = _aligned_covariates(x, covariate)
    n_shuffles = validate_int(n_shuffles, "n_shuffles", positive=True)
    min_shift = validate_int(min_shift, "min_shift", positive=True)
    if 2 * min_shift >= len(a):
        raise ValueError("min_shift leaves no permitted circular shifts")
    shifts = rng.integers(min_shift, len(a) - min_shift, size=n_shuffles)
    return np.asarray([_correlation(np.roll(a, shift), b) for shift in shifts])


def covariate_by_map(
    smoothed_prob: ArrayLike, covariate: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Posterior-weighted mean/std per map; unoccupied maps return NaN."""
    gamma, values = (
        np.asarray(smoothed_prob, dtype=float),
        np.asarray(covariate, dtype=float),
    )
    if gamma.ndim != 2 or values.shape != (len(gamma),) or min(gamma.shape) < 1:
        raise ValueError("Expected probabilities (T,K) and covariate (T,)")
    if (
        not np.all(np.isfinite(gamma))
        or np.any(gamma < 0)
        or not np.allclose(gamma.sum(1), 1)
        or not np.all(np.isfinite(values))
    ):
        raise ValueError(
            "Expected finite covariates and normalized nonnegative probabilities"
        )
    mass = gamma.sum(0)
    denominator = np.where(mass > 0, mass, 1.0)
    mean = gamma.T @ values / denominator
    variance = np.sum(gamma * (values[:, None] - mean) ** 2, axis=0) / denominator
    return np.where(mass > 0, mean, np.nan), np.where(
        mass > 0, np.sqrt(variance), np.nan
    )


def _stochastic_support_transform(probabilities: Array) -> ParameterTransform:
    """Row-simplex transform that retains structural zeros in a warm start."""
    if np.all(np.asarray(probabilities) > 0):
        return STOCHASTIC_ROW
    active = [np.flatnonzero(row > 0) for row in np.asarray(probabilities)]
    rows, columns = probabilities.shape

    def to_real(p: Array) -> Array:
        logits = jnp.zeros((rows, columns - 1), dtype=p.dtype)
        for row, indices in enumerate(active):
            values = jnp.log(p[row, indices])
            logits = logits.at[row, : len(indices) - 1].set(values[:-1] - values[-1])
        return logits

    def to_simplex(logits: Array) -> Array:
        p = jnp.zeros((rows, columns), dtype=logits.dtype)
        for row, indices in enumerate(active):
            values = jax.nn.softmax(
                jnp.concatenate(
                    [logits[row, : len(indices) - 1], jnp.zeros(1, dtype=logits.dtype)]
                )
            )
            p = p.at[row, indices].set(values)
        return p

    return ParameterTransform(to_real, to_simplex)


def _fully_observed_mask(spikes: ArrayLike, obs_mask: ArrayLike | None) -> bool:
    """Validate a single-sequence mask before routing all-True to the legacy path."""
    if obs_mask is None or jnp.ndim(spikes) != 2:
        return False
    shape = jnp.shape(spikes)
    return bool(
        np.asarray(
            validate_observation_mask(obs_mask, n_time=shape[0], n_obs=shape[1])
        ).all()
    )


class MultiMapPlaceFieldModel(SGDFittableMixin):
    """Penalized fixed-K place fields with exact conditional HMM inference.

    Enable ``jax_enable_x64`` before importing this package. Map axis trails:
    ``weights_`` is ``(N,B,K)`` and map probabilities are ``(T,K)``. Labels
    are sorted by training occupancy, ties by original index. History contains
    penalized marginal objectives; ``log_likelihood_`` is unpenalized evidence.
    Unvisited fields have no calibrated uncertainty from this MAP estimator.

    ``score`` restarts a segment at the fitted initial probability by default.
    Pass an explicit initial probability for continuation prediction. Masks and
    independent visits share one neuron/basis axis. fit_recording uses replayable
    input blocks and explicit summary/disk results for long recordings.

    Parameters
    ----------
    n_maps : int
        Supplied positive number of shared population maps.
    dt : float
        Positive bin width in seconds; fields predict rates in Hz.
    penalty : scalar or array of shape (B,B)
        Nonnegative ridge strength or symmetric positive-semidefinite penalty.
        EM and SGD maximize marginal evidence minus half the quadratic form.
    init_transition_diag : float
        Initial self-transition probability in (0,1), ignored for K=1.
    init_window_bins : int
        Training-only population-rate clustering window size.
    seed : int
        Nonnegative seed for initialization; use independent starts to assess
        sensitivity to local optima.
    batch_size, neuron_batch_size : int
        Positive emission/GLM batch sizes. Dense fit inputs/posteriors remain resident;
        fit_recording bounds replayed blocks and stores optional time series on disk.
    transition_pseudocount : float
        Nonnegative diagonal Dirichlet exponent, shared by EM and SGD.
    transition_regularization : float
        Nonnegative L2 on transition covariate weights. With N sequence edges,
        the unaveraged objective subtracts N times this penalty. Covariates
        should be scaled using training data only, with no intercept column.
        Covariate row t drives the transition into bin t: xi[t] pairs with
        row t+1. Only information available at that bin can be predictive.
    cache_spatial_design : bool
        Cache exactly repeated complete design rows within emission calls.

    Examples
    --------
    >>> from state_space_practice.simulate_data import simulate_multi_map_session
    >>> session = simulate_multi_map_session(total_time=60.0)
    >>> model = MultiMapPlaceFieldModel(2, session['dt'], init_window_bins=100)
    >>> model.fit(session['design_matrix'], session['spikes'], max_iter=30)
    >>> rates = model.predict_rate_map(session['design_matrix'][:10])
    >>> history = model.fit_sgd(session['design_matrix'], session['spikes'], num_steps=50)
    >>> covariates = jnp.zeros((len(session['spikes']), 1))
    >>> model.fit(session['design_matrix'], session['spikes'], transition_covariates=covariates)

    This is an in-sample API example. Held-out evaluation needs a training-only
    basis, fixed neuron coordinates, and separate chronological segments.
    """

    weights_: FittedAttribute[Array] = FittedAttribute()
    transition_matrix_: FittedAttribute[Array] = FittedAttribute()
    transition_logits_: FittedAttribute[Array] = FittedAttribute()
    transition_weights_: FittedAttribute[Array] = FittedAttribute()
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
    n_time_: FittedAttribute[int] = FittedAttribute()
    glm_converged_: FittedAttribute[Array] = FittedAttribute()
    glm_stalled_: FittedAttribute[Array] = FittedAttribute()
    sequence_lengths_: FittedAttribute[Array] = FittedAttribute()
    observed_exposure_: FittedAttribute[Array] = FittedAttribute()
    glm_supported_: FittedAttribute[Array] = FittedAttribute()
    identity_overlap_: FittedAttribute[Array] = FittedAttribute()
    identity_overlap_connected_: FittedAttribute[bool] = FittedAttribute()
    streaming_result_: FittedAttribute[StreamingResult] = FittedAttribute()
    recording_support_: FittedAttribute[RecordingSupport] = FittedAttribute()
    streaming_profile_: FittedAttribute[dict[str, float]] = FittedAttribute()
    recording_schema_: FittedAttribute[dict[str, Any]] = FittedAttribute()
    _training_log_emissions: FittedAttribute[Array] = FittedAttribute()

    _state_keys = (
        "weights_",
        "transition_matrix_",
        "transition_logits_",
        "transition_weights_",
        "_transition_covariates",
        "_transition_penalty_reference",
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
        "n_time_",
        "glm_converged_",
        "glm_stalled_",
        "_training_log_emissions",
        "sequence_lengths_",
        "observed_exposure_",
        "glm_supported_",
        "identity_overlap_",
        "identity_overlap_connected_",
        "streaming_result_",
        "recording_support_",
        "streaming_profile_",
        "recording_schema_",
        "_sequence_data",
        "_sequence_was_batched",
        "_sequence_lengths_tuple",
        "_sgd_n_time",
        "n_iter_",
        "optimizer_result_",
    )

    _fit_output_attrs = _state_keys
    _sgd_param_attrs = {
        "weights": "weights_",
        "transition_matrix": "transition_matrix_",
        "transition_logits": "transition_logits_",
        "transition_weights": "transition_weights_",
    }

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
        transition_regularization: float = 1e-5,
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
        self.transition_regularization = validate_scalar(
            transition_regularization, "transition_regularization", nonnegative=True
        )
        self._sequence_data: SequenceData | None = None
        self._sequence_was_batched = False
        self._sequence_lengths_tuple: tuple[int, ...] = ()
        self._sgd_n_time: int | None = None
        self._transition_covariates: Array | None = None
        self._transition_penalty_reference = self.n_maps - 1
        if not isinstance(cache_spatial_design, (bool, np.bool_)):
            raise ValueError("cache_spatial_design must be boolean")
        self.cache_spatial_design = bool(cache_spatial_design)

    def _fully_observed_diagnostics(self) -> None:
        mass = self.smoothed_map_prob_.sum(0)
        self.sequence_lengths_ = jnp.asarray([self.n_time_], dtype=jnp.int32)
        self.observed_exposure_ = jnp.broadcast_to(
            mass[None] * self.dt, (self.n_neurons_, self.n_maps)
        )
        self.glm_supported_ = jnp.broadcast_to(
            (mass >= self.n_basis_ + 1)[None], (self.n_neurons_, self.n_maps)
        )
        self.identity_overlap_ = jnp.asarray([[self.n_neurons_]])
        self.identity_overlap_connected_ = True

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

    def fit_recording(
        self, recording: RecordingReader, **kwargs: Any
    ) -> MultiMapPlaceFieldModel:
        """Replayable out-of-core EM; requires work_dir= for durable checkpoints.

        See streaming_fit.fit_recording for chunk, retention and restart options.
        Dense posterior attrs remain unset; use streaming_result_.read for disk
        output. Streaming SGD has not yet passed the large-data derivative gate.
        """
        from state_space_practice.streaming_fit import fit_recording

        return fit_recording(self, recording, **kwargs)

    def predict_recording(
        self, recording: RecordingReader, **kwargs: Any
    ) -> StreamingResult:
        """Exact checkpoint/replay inference; summary or explicitly retained disk output."""
        from state_space_practice.streaming_hmm import infer_recording

        return infer_recording(self, recording, **kwargs)

    def score_recording(
        self,
        recording: RecordingReader,
        *,
        chunk_size: int = 2048,
        algorithm: Literal["sequential", "parallel"] = "sequential",
    ) -> float:
        """Sum independent-visit log evidence with frozen shared parameters."""
        from state_space_practice.streaming_hmm import score_recording

        return score_recording(
            self, recording, chunk_size=chunk_size, algorithm=algorithm
        )

    def map_time_series(
        self, *, sequence: int | None = None, filtered: bool = False
    ) -> Array:
        """Real-bin map probabilities; select and trim a batched training visit."""
        name = "filtered_map_prob_" if filtered else "smoothed_map_prob_"
        if not is_set(self, name):
            raise NotFittedError(
                "Dense posteriors are unset; streamed fits use streaming_result_.read"
            )
        value = cast(Array, getattr(self, name))
        if value.ndim == 2:
            if sequence not in (None, 0):
                raise ValueError("sequence is out of range")
            return (
                value
                if self._sequence_data is None
                else value[: int(self.sequence_lengths_[0])]
            )
        if sequence is None or sequence < 0 or sequence >= len(self.sequence_lengths_):
            raise ValueError("Supply a valid sequence= for a multi-sequence fit")
        return value[sequence, : int(self.sequence_lengths_[sequence])]

    def switch_time_series(self, *, sequence: int | None = None) -> Array:
        """Within-visit switch probabilities, excluding padding and visit boundaries."""
        self._check_fitted("switch_time_series")
        if not is_set(self, "switch_probability_"):
            raise NotFittedError(
                "Dense switch probabilities are unset after streamed fits"
            )
        value = self.switch_probability_
        if value.ndim == 1:
            if sequence not in (None, 0):
                raise ValueError("sequence is out of range")
            return (
                value
                if self._sequence_data is None
                else value[: max(int(self.sequence_lengths_[0]) - 1, 0)]
            )
        if sequence is None or sequence < 0 or sequence >= len(self.sequence_lengths_):
            raise ValueError("Supply a valid sequence= for a multi-sequence fit")
        return value[sequence, : max(int(self.sequence_lengths_[sequence]) - 1, 0)]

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
        if self._sequence_data is not None:
            from state_space_practice.multi_map_sequences import prior, transitions

            tw = (
                self.transition_weights_
                if is_set(self, "transition_weights_")
                else None
            )
            return prior(
                self,
                self._sequence_data,
                self.weights_,
                transitions(self, self._sequence_data, self.transition_matrix_, tw),
                tw,
            )
        if is_set(self, "streaming_result_"):
            from state_space_practice.streaming_fit import _transition_prior

            return -0.5 * jnp.einsum(
                "nbk,bc,nck->", self.weights_, p, self.weights_
            ) + _transition_prior(self, self.streaming_result_)
        value = -0.5 * jnp.einsum("nbk,bc,nck->", self.weights_, p, self.weights_)
        if is_set(self, "transition_weights_"):
            assert self._transition_covariates is not None
            return value + self._transition_log_prior(
                self._transitions(self._transition_covariates),
                self.transition_weights_,
            )
        if self.transition_pseudocount > 0:
            value += self.transition_pseudocount * jnp.trace(
                zero_preserving_log(self.transition_matrix_)
            )
        return value

    def _bind_transition_covariates(
        self, covariates: ArrayLike | None, n_time: int, *, reset: bool
    ) -> None:
        if covariates is None:
            if not reset and is_set(self, "transition_weights_"):
                raise ValueError(
                    "transition_covariates are required for a covariate-transition model"
                )
            for name in ("transition_weights_", "transition_logits_"):
                if is_set(self, name):
                    delattr(self, name)
            self._transition_covariates = None
            self._transition_penalty_reference = self.n_maps - 1
            return
        u = jnp.asarray(covariates, dtype=float)
        if u.ndim != 2 or u.shape[0] != n_time or not u.shape[1]:
            raise ValueError("transition_covariates must have nonempty shape (T,F)")
        u = ignore_first_covariate_row(u)
        g = (
            jnp.zeros((u.shape[1], self.n_maps, self.n_maps - 1), dtype=u.dtype)
            if reset or not is_set(self, "transition_weights_")
            else self.transition_weights_
        )
        validate_transition_inputs(self.transition_matrix_, u, g, n_time)
        self._transition_covariates = u
        self.transition_weights_ = g
        self.transition_logits_ = centered_softmax_inverse(
            self.transition_matrix_, minimum_probability=0.0
        )
        if reset:
            self._transition_penalty_reference = self.n_maps - 1

    def _transitions(self, covariates: ArrayLike | None) -> Array:
        if not is_set(self, "transition_weights_"):
            if covariates is not None:
                raise ValueError(
                    "This model has constant transitions; transition_covariates must be None"
                )
            return self.transition_matrix_
        if covariates is None:
            raise ValueError(
                "transition_covariates are required for a covariate-transition model"
            )
        stack = transition_matrix_stack(
            self.transition_matrix_, covariates, self.transition_weights_
        )
        assert stack is not None
        return stack[1:]

    def _transition_log_prior(self, edges: Array, weights: Array) -> Array:
        """Same unaveraged mean-log smoothing and L2 objective as the M-step."""
        if len(edges) == 0:
            return jnp.asarray(0.0)
        full = jnp.concatenate(
            [weights, jnp.zeros((*weights.shape[:2], 1), dtype=weights.dtype)], axis=-1
        )
        # Keep the original regularization reference when occupancy sorting
        # changes the displayed reference category. This preserves the objective.
        rebased = (
            full
            - full[
                :,
                :,
                self._transition_penalty_reference : self._transition_penalty_reference
                + 1,
            ]
        )
        value = -len(edges) * self.transition_regularization * jnp.sum(rebased**2)
        if self.transition_pseudocount > 0:
            value += self.transition_pseudocount * jnp.trace(
                jnp.mean(zero_preserving_log(edges), axis=0)
            )
        return value

    def _update_covariate_transitions(self) -> None:
        """Optimize in the original penalty reference, then restore display order."""
        r = self._transition_penalty_reference
        perm = np.r_[np.delete(np.arange(self.n_maps), r), r]
        inverse = np.argsort(perm)
        baseline, g, _ = maximize_transition_coefficients(
            self.pairwise_map_prob_[:, perm][:, :, perm],
            self.transition_matrix_[perm][:, perm],
            self._transition_covariates,
            relabel_transition_weights(self.transition_weights_, perm),
            transition_prior=jnp.ones((self.n_maps, self.n_maps))
            + self.transition_pseudocount * jnp.eye(self.n_maps),
            l2_penalty=self.transition_regularization,
        )
        assert g is not None
        self.transition_matrix_ = baseline[inverse][:, inverse]
        self.transition_logits_ = centered_softmax_inverse(
            self.transition_matrix_, minimum_probability=0.0
        )
        self.transition_weights_ = relabel_transition_weights(g, inverse)

    def _initial_responsibilities(
        self, z: Array, y: Array, p: Array, initial: ArrayLike | None
    ) -> Array:
        if initial is None:
            return (
                jnp.ones((len(z), 1))
                if self.n_maps == 1
                else kmeans_map_initialization(
                    z, y, self.n_maps, self.init_window_bins, p, self.seed
                )
            )
        gamma = jnp.asarray(initial, dtype=z.dtype)
        if (
            gamma.shape != (len(z), self.n_maps)
            or not np.all(np.isfinite(gamma))
            or np.any(gamma < 0)
            or not np.allclose(gamma.sum(1), 1.0)
        ):
            raise ValueError(
                "initial_responsibilities must have shape (T,K), be nonnegative, and sum to one"
            )
        return gamma

    def _initialize_parameters(self, z: Array, y: Array, gamma: Array) -> None:
        self.n_neurons_, self.n_basis_, self.n_time_ = y.shape[1], z.shape[1], len(z)
        direction = jnp.linalg.lstsq(z, jnp.ones(len(z)), rcond=None)[0]
        mean_count = (gamma.T @ y + 0.1) / (gamma.sum(0)[:, None] + 0.1)
        self.weights_ = jnp.einsum(
            "kn,b->nbk", jnp.log(mean_count / self.dt), direction
        )
        stay = self.init_transition_diag
        self.transition_matrix_ = (
            jnp.ones((1, 1))
            if self.n_maps == 1
            else jnp.full((self.n_maps, self.n_maps), (1 - stay) / (self.n_maps - 1))
            .at[jnp.diag_indices(self.n_maps)]
            .set(stay)
        )
        self.init_map_prob_ = jnp.ones(self.n_maps) / self.n_maps

    def _finalize_fit(self) -> None:
        order = jnp.asarray(
            np.argsort(-np.asarray(self.smoothed_map_prob_.sum(0)), kind="stable")
        )
        self.weights_ = self.weights_[:, :, order]
        self.transition_matrix_ = self.transition_matrix_[order][:, order]
        if is_set(self, "transition_weights_"):
            self.transition_weights_ = relabel_transition_weights(
                self.transition_weights_, order
            )
            self.transition_logits_ = centered_softmax_inverse(
                self.transition_matrix_, minimum_probability=0.0
            )
            self._transition_penalty_reference = int(
                np.flatnonzero(np.asarray(order) == self._transition_penalty_reference)[
                    0
                ]
            )
        self.init_map_prob_ = self.init_map_prob_[order]
        self.smoothed_map_prob_ = self.smoothed_map_prob_[:, order]
        self.filtered_map_prob_ = self.filtered_map_prob_[:, order]
        self.pairwise_map_prob_ = self.pairwise_map_prob_[:, order][:, :, order]
        self._training_log_emissions = self._training_log_emissions[:, order]
        for name in ("glm_converged_", "glm_stalled_"):
            if is_set(self, name):
                setattr(self, name, getattr(self, name)[:, order])
        self.switch_probability_ = switch_probability(self.pairwise_map_prob_)

    def fit(
        self,
        design_matrix: ArrayLike,
        spikes: ArrayLike,
        *,
        max_iter: int = 50,
        tol: float = 1e-6,
        max_newton_iter: int = 40,
        initial_responsibilities: ArrayLike | None = None,
        transition_covariates: ArrayLike | None = None,
        obs_mask: ArrayLike | None = None,
    ) -> MultiMapPlaceFieldModel:
        """Fit supplied K with generalized EM and rollback on objective decreases.

        The first weight solve uses training-only window clustering (or supplied
        responsibilities). Underoccupied maps (< B+1 effective bins) retain their
        previous weights. GLM convergence and stalled-solve flags are exposed.
        A failed refit restores all previous fitted outputs.
        transition_covariates (T,F) enables fitted transition weights (F,K,K-1)
        with the last destination state as reference. Row zero is ignored.
        transition_matrix_ then denotes the zero-covariate baseline. This
        option changes switch probabilities, not direct firing-rate effects.
        """
        if _fully_observed_mask(spikes, obs_mask):
            self.fit(
                design_matrix,
                spikes,
                max_iter=max_iter,
                tol=tol,
                max_newton_iter=max_newton_iter,
                initial_responsibilities=initial_responsibilities,
                transition_covariates=transition_covariates,
            )
            self._fully_observed_diagnostics()
            return self
        if obs_mask is not None or jnp.ndim(spikes) == 3:
            from state_space_practice.multi_map_sequences import fit

            return fit(
                self,
                design_matrix,
                spikes,
                obs_mask=obs_mask,
                covariates=transition_covariates,
                initial=initial_responsibilities,
                max_iter=max_iter,
                max_newton_iter=max_newton_iter,
                tol=tol,
            )
        z, y = self._validate_data(design_matrix, spikes)
        max_iter = validate_int(max_iter, "max_iter", positive=True)
        max_newton_iter = validate_int(
            max_newton_iter, "max_newton_iter", positive=True
        )
        tol = validate_scalar(tol, "tol", positive=True)
        p = self._resolve_penalty(z.shape[1])
        gamma = self._initial_responsibilities(z, y, p, initial_responsibilities)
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
            self._sequence_data = None
            self._sequence_was_batched = False
            self._sgd_n_time = None
            for name in (
                "sequence_lengths_",
                "observed_exposure_",
                "glm_supported_",
                "identity_overlap_",
                "identity_overlap_connected_",
                "streaming_result_",
                "streaming_profile_",
                "recording_support_",
                "recording_schema_",
            ):
                if is_set(self, name):
                    delattr(self, name)
            self._initialize_parameters(z, y, gamma)
            self._bind_transition_covariates(transition_covariates, len(z), reset=True)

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
                # Frozen maps discard their solve, as in the masked-sequence path.
                self.glm_stalled_ = solution.stalled & keep[None]

            update_weights(gamma)

            def e_step() -> float:
                self._training_log_emissions = self._emissions(
                    z, y, spatial_index, prepare_index=False
                )
                posterior = hmm_forward_backward(
                    self.init_map_prob_,
                    self._transitions(self._transition_covariates),
                    self._training_log_emissions,
                )
                self.smoothed_map_prob_ = posterior.smoothed_prob
                self.filtered_map_prob_ = posterior.filtered_prob
                self.pairwise_map_prob_ = posterior.pairwise_prob
                self.log_likelihood_ = float(posterior.log_likelihood)
                return self.log_likelihood_ + float(self._log_prior(p))

            def m_step() -> None:
                update_weights(self.smoothed_map_prob_)
                if is_set(self, "transition_weights_"):
                    self._update_covariate_transitions()
                else:
                    self.transition_matrix_ = _transition_matrix_map_estimate(
                        self.pairwise_map_prob_,
                        self.transition_matrix_,
                        self.transition_pseudocount,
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
            self._record_fit_result(
                result.log_likelihoods,
                result.converged,
                n_iter=len(result.log_likelihoods),
                log_likelihood=self.log_likelihood_,
            )
            self._finalize_fit()
        except Exception:
            restore_attributes(self, original)
            raise
        return self

    def fit_sgd(
        self,
        design_matrix: ArrayLike,
        spikes: ArrayLike,
        *,
        num_steps: int = 200,
        optimizer: optax.GradientTransformation | None = None,
        convergence_tol: float | None = None,
        verbose: bool = False,
        initial_responsibilities: ArrayLike | None = None,
        transition_covariates: ArrayLike | None = None,
        obs_mask: ArrayLike | None = None,
    ) -> list[float]:
        """Optimize the same full-sequence penalized objective as EM.

        Returns objective history. A fitted model supplies a warm start unless
        initial responsibilities are given. Warm starts preserve structural
        zeros; zeros are fixed support, not learnable probabilities. All bins
        form one HMM sequence; batch sizes bound emission work, not the data.
        Optional transition_covariates (T,F) uses the same destination-bin
        convention and transition regularization as EM. A covariate-model warm
        start requires explicit covariates with the original feature columns.
        """
        if _fully_observed_mask(spikes, obs_mask):
            history = self.fit_sgd(
                design_matrix,
                spikes,
                num_steps=num_steps,
                optimizer=optimizer,
                convergence_tol=convergence_tol,
                verbose=verbose,
                initial_responsibilities=initial_responsibilities,
                transition_covariates=transition_covariates,
            )
            self._fully_observed_diagnostics()
            return history
        return super().fit_sgd(
            design_matrix,
            spikes,
            num_steps=num_steps,
            optimizer=optimizer,
            convergence_tol=convergence_tol,
            verbose=verbose,
            initial_responsibilities=initial_responsibilities,
            transition_covariates=transition_covariates,
            obs_mask=obs_mask,
        )

    def _prepare_sgd_data(
        self, *args: Any, **kwargs: Any
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        original = snapshot_attributes(self, self._state_keys)
        try:
            return self._prepare_sgd_data_impl(*args, **kwargs)
        except Exception:
            restore_attributes(self, original)
            raise

    def _prepare_sgd_data_impl(
        self, *args: Any, **kwargs: Any
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if len(args) != 2:
            raise ValueError("Supply design_matrix and spikes")
        initial = kwargs.pop("initial_responsibilities", None)
        covariates = kwargs.pop("transition_covariates", None)
        obs_mask = kwargs.pop("obs_mask", None)
        if kwargs:
            raise ValueError(f"Unknown fitting arguments: {sorted(kwargs)}")
        if obs_mask is not None or jnp.ndim(args[1]) == 3:
            from state_space_practice.multi_map_sequences import (
                initial_responsibilities,
                initialize,
                prepare,
                update_weights,
            )

            data = prepare(self, args[0], args[1], obs_mask, covariates)
            reset = initial is not None or not is_set(self, "weights_")
            gamma = (
                initial_responsibilities(self, data, initial)
                if reset
                else jnp.ones((*data.counts.shape[:2], self.n_maps)) / self.n_maps
            )
            initialize(self, data, gamma, reset=reset)
            if reset:
                update_weights(self, data, gamma)
            return (data,), {}
        self._sequence_data = None
        self._sequence_was_batched = False
        self._sgd_n_time = None
        z, y = self._validate_data(*args)
        p = self._resolve_penalty(z.shape[1])
        spatial_index = _repeated_design_index(z) if self.cache_spatial_design else None
        if initial is not None or not is_set(self, "weights_"):
            gamma = self._initial_responsibilities(z, y, p, initial)
            original = snapshot_attributes(self, self._state_keys)
            try:
                self._initialize_parameters(z, y, gamma)
                self._bind_transition_covariates(covariates, len(z), reset=True)
                # Match EM's first weighted field solve before optimizing the
                # full sequence objective. Labels come from training only.
                solution = update_map_weights(
                    z,
                    y,
                    gamma,
                    p,
                    self.weights_,
                    self.dt,
                    neuron_batch_size=self.neuron_batch_size,
                )
                keep = gamma.sum(0) >= self.n_basis_ + 1
                self.weights_ = jnp.where(
                    keep[None, None], solution.weights, self.weights_
                )
                validate_finite_array("initial weights", self.weights_)
            except Exception:
                restore_attributes(self, original)
                raise
        else:
            self._bind_transition_covariates(covariates, len(z), reset=False)
        self.n_time_ = len(z)
        for name in (
            "sequence_lengths_",
            "observed_exposure_",
            "glm_supported_",
            "identity_overlap_",
            "identity_overlap_connected_",
            "streaming_result_",
            "streaming_profile_",
            "recording_support_",
        ):
            if is_set(self, name):
                delattr(self, name)
        return (z, y, p, spatial_index), {}

    @property
    def _n_timesteps(self) -> int:
        return self.n_time_ if self._sgd_n_time is None else self._sgd_n_time

    def _build_param_spec(self) -> tuple[SGDParams, SGDParamSpec]:
        pi = self.init_map_prob_[None, :]
        params = {
            "weights": self.weights_,
            "transition_matrix": self.transition_matrix_,
            "init_map_prob": pi,
        }
        spec = {
            "weights": UNCONSTRAINED,
            "transition_matrix": _stochastic_support_transform(self.transition_matrix_),
            "init_map_prob": _stochastic_support_transform(pi),
        }
        if is_set(self, "transition_weights_"):
            del params["transition_matrix"], spec["transition_matrix"]
            params.update(
                transition_logits=self.transition_logits_,
                transition_weights=self.transition_weights_,
            )
            spec.update(
                transition_logits=UNCONSTRAINED, transition_weights=UNCONSTRAINED
            )
        return params, spec

    def _sgd_loss_fn(
        self,
        params: SGDParams,
        z: Array | SequenceData,
        y: Array | None = None,
        p: Array | None = None,
        spatial_index: _SpatialDesignIndex | None = None,
    ) -> Array:
        if isinstance(z, SequenceData):
            from state_space_practice.multi_map_sequences import sgd_loss

            return sgd_loss(self, params, z)
        assert y is not None and p is not None
        weights = params["weights"]
        if "transition_weights" in params:
            stack = transition_matrix_stack(
                centered_softmax(params["transition_logits"]),
                self._transition_covariates,
                params["transition_weights"],
            )
            assert stack is not None
            transitions = stack[1:]
        else:
            transitions = params["transition_matrix"]
        if spatial_index is None:
            emissions = per_map_log_likelihoods(
                z,
                y,
                weights,
                self.dt,
                batch_size=self.batch_size,
                neuron_batch_size=self.neuron_batch_size,
            )
        else:
            emissions = indexed_per_map_log_likelihoods(
                spatial_index.design_grid,
                spatial_index.row_indices,
                y,
                weights,
                self.dt,
                batch_size=self.batch_size,
                neuron_batch_size=self.neuron_batch_size,
            )
        evidence = hmm_filter(params["init_map_prob"][0], transitions, emissions)[1]
        prior = -0.5 * jnp.einsum("nbk,bc,nck->", weights, p, weights)
        if "transition_weights" in params:
            prior += self._transition_log_prior(
                transitions, params["transition_weights"]
            )
        elif self.transition_pseudocount > 0:
            prior += self.transition_pseudocount * jnp.trace(
                zero_preserving_log(transitions)
            )
        return -evidence - prior

    def _store_sgd_params(self, params: SGDParams) -> None:
        super()._store_sgd_params(params)
        self.init_map_prob_ = params["init_map_prob"][0]
        if "transition_logits" in params:
            self.transition_matrix_ = centered_softmax(self.transition_logits_)

    def _finalize_sgd(
        self,
        z: Array | SequenceData,
        y: Array | None = None,
        p: Array | None = None,
        spatial_index: _SpatialDesignIndex | None = None,
    ) -> float:
        if isinstance(z, SequenceData):
            from state_space_practice.multi_map_sequences import (
                finalize,
                store_posterior,
            )
            from state_space_practice.multi_map_sequences import (
                posterior as sequence_posterior,
            )

            result = sequence_posterior(self, z)
            store_posterior(self, z, result)
            for name in ("glm_converged_", "glm_stalled_"):
                if is_set(self, name):
                    delattr(self, name)
            finalize(self, z)
            return float(result.log_likelihood)
        assert y is not None and p is not None
        self._training_log_emissions = self._emissions(
            z, y, spatial_index, prepare_index=False
        )
        posterior = hmm_forward_backward(
            self.init_map_prob_,
            self._transitions(self._transition_covariates),
            self._training_log_emissions,
        )
        self.smoothed_map_prob_, self.filtered_map_prob_, self.pairwise_map_prob_ = (
            posterior.smoothed_prob,
            posterior.filtered_prob,
            posterior.pairwise_prob,
        )
        for name in ("glm_converged_", "glm_stalled_"):
            if is_set(self, name):
                delattr(self, name)
        self._finalize_fit()
        return float(posterior.log_likelihood)

    @classmethod
    def from_parameters(
        cls,
        weights: ArrayLike,
        transition_matrix: ArrayLike,
        init_map_prob: ArrayLike,
        dt: float,
        *,
        transition_weights: ArrayLike | None = None,
        **kwargs: Any,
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
        model = cls(w.shape[2], dt, **kwargs)
        model.weights_, model.transition_matrix_, model.init_map_prob_ = (
            w,
            jnp.asarray(transition_matrix, dtype=float),
            jnp.asarray(init_map_prob, dtype=float),
        )
        model.n_neurons_, model.n_basis_ = w.shape[:2]
        if transition_weights is not None:
            g = jnp.asarray(transition_weights, dtype=float)
            if g.ndim != 3 or not g.shape[0]:
                raise ValueError(
                    "transition_weights must have nonempty shape (F,K,K-1)"
                )
            validate_transition_inputs(
                model.transition_matrix_, jnp.zeros((1, g.shape[0])), g, 1
            )
            model.transition_weights_ = g
            model.transition_logits_ = centered_softmax_inverse(
                model.transition_matrix_, minimum_probability=0.0
            )
        return model

    def _prediction_inputs(
        self,
        design_matrix: ArrayLike,
        spikes: ArrayLike,
        initial_probs: ArrayLike | None,
        operation: str,
    ) -> tuple[Array, Array, Array]:
        self._check_fitted(operation)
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
        transition_covariates: ArrayLike | None = None,
        obs_mask: ArrayLike | None = None,
    ) -> HMMPosterior:
        """Conditional posterior with frozen fields and destination-bin covariates.

        Covariate-transition models require transition_covariates (T,F).
        initial_probs is the predictive prior before the first observation;
        covariate row zero is ignored for this independently supplied segment.
        """
        if _fully_observed_mask(spikes, obs_mask):
            return self.predict_map_posterior(
                design_matrix,
                spikes,
                initial_probs=initial_probs,
                transition_covariates=transition_covariates,
            )
        if obs_mask is not None or jnp.ndim(spikes) == 3:
            from state_space_practice.multi_map_sequences import posterior, prepare

            self._check_fitted("predict_map_posterior")
            state = snapshot_attributes(self, self._state_keys)
            try:
                data = prepare(
                    self, design_matrix, spikes, obs_mask, transition_covariates
                )
                pi = (
                    self.init_map_prob_
                    if initial_probs is None
                    else jnp.asarray(initial_probs, dtype=float)
                )
                validate_probability_vector(pi)
                if pi.shape != (self.n_maps,) or np.any(np.asarray(pi) < 0):
                    raise ValueError(
                        "initial_probs must be a nonnegative vector of shape (K,)"
                    )
                result = posterior(self, data, pi)
                if jnp.ndim(spikes) == 2:
                    result = HMMPosterior(
                        result.smoothed_prob[0],
                        result.pairwise_prob[0],
                        result.filtered_prob[0],
                        result.log_likelihood,
                    )
                return result
            finally:
                restore_attributes(self, state)
        z, y, pi = self._prediction_inputs(
            design_matrix, spikes, initial_probs, "predict_map_posterior"
        )
        transitions = self._prediction_transitions(transition_covariates, len(z))
        return hmm_forward_backward(pi, transitions, self._emissions(z, y))

    def score(
        self,
        design_matrix: ArrayLike,
        spikes: ArrayLike,
        *,
        initial_probs: ArrayLike | None = None,
        transition_covariates: ArrayLike | None = None,
        obs_mask: ArrayLike | None = None,
    ) -> float:
        """Normalized predictive log score; require covariates for covariate fits.

        initial_probs is the prior before the first observation. To continue
        a sequence, apply its first destination's transition to the previous
        filtered probability before supplying that prior.
        """
        if _fully_observed_mask(spikes, obs_mask):
            return self.score(
                design_matrix,
                spikes,
                initial_probs=initial_probs,
                transition_covariates=transition_covariates,
            )
        if obs_mask is not None or jnp.ndim(spikes) == 3:
            from state_space_practice.multi_map_sequences import posterior, prepare

            self._check_fitted("score")
            state = snapshot_attributes(self, self._state_keys)
            try:
                data = prepare(
                    self, design_matrix, spikes, obs_mask, transition_covariates
                )
                pi = (
                    self.init_map_prob_
                    if initial_probs is None
                    else jnp.asarray(initial_probs, dtype=float)
                )
                validate_probability_vector(pi)
                if pi.shape != (self.n_maps,) or np.any(np.asarray(pi) < 0):
                    raise ValueError(
                        "initial_probs must be a nonnegative vector of shape (K,)"
                    )
                result = posterior(self, data, pi)
                if jnp.ndim(spikes) == 2:
                    result = HMMPosterior(
                        result.smoothed_prob[0],
                        result.pairwise_prob[0],
                        result.filtered_prob[0],
                        result.log_likelihood,
                    )
                return float(result.log_likelihood)
            finally:
                restore_attributes(self, state)
        z, y, pi = self._prediction_inputs(
            design_matrix, spikes, initial_probs, "score"
        )
        return float(
            hmm_filter(
                pi,
                self._prediction_transitions(transition_covariates, len(z)),
                self._emissions(z, y),
            )[1]
        )

    def _prediction_transitions(
        self, covariates: ArrayLike | None, n_time: int
    ) -> Array:
        if covariates is not None and (
            len(jnp.shape(covariates)) != 2 or jnp.shape(covariates)[0] != n_time
        ):
            raise ValueError(
                "transition_covariates must have n_time rows matching observations"
            )
        return self._transitions(covariates)

    def switch_hazard(self, covariate_values: ArrayLike) -> Array:
        """Per-bin switch probabilities (V,K) at declared covariate rows (V,F).

        Evaluate only supported combinations. Caller supplies units/scaling;
        this is a transition hazard conditional on source map, not firing rate.
        """
        self._check_fitted("switch_hazard")
        if not is_set(self, "transition_weights_"):
            raise ValueError("switch_hazard requires fitted covariate transitions")
        u = jnp.asarray(covariate_values, dtype=float)
        if u.ndim != 2 or not len(u):
            raise ValueError("covariate_values must have nonempty shape (V,F)")
        padded = jnp.concatenate([jnp.zeros_like(u[:1]), u], axis=0)
        edges = self._transitions(padded)
        return jnp.asarray(1 - jnp.diagonal(edges, axis1=1, axis2=2))

    def predict_rate_map(
        self,
        design_grid: ArrayLike,
        map_index: int | None = None,
        neuron_index: int | None = None,
    ) -> Array:
        """Plug-in rates in Hz ``(G,N,K)``; integer selectors remove their axes.

        Grid rows use the fitted coefficient basis. No field uncertainty is
        implied. Passing both selectors returns a one-dimensional rate vector.
        """
        self._check_fitted("predict_rate_map")
        grid = jnp.asarray(design_grid, dtype=float)
        if grid.ndim != 2 or grid.shape[1] != self.n_basis_:
            raise ValueError("design_grid must have shape (G,B)")
        validate_finite_array("design_grid", grid)
        rates = jnp.exp(jnp.einsum("gb,nbk->gnk", grid, self.weights_))
        if map_index is not None:
            map_index = validate_int(map_index, "map_index", nonnegative=True)
            if map_index >= self.n_maps:
                raise ValueError("map_index is out of range")
            rates = rates[:, :, map_index]
        if neuron_index is not None:
            neuron_index = validate_int(neuron_index, "neuron_index", nonnegative=True)
            if neuron_index >= self.n_neurons_:
                raise ValueError("neuron_index is out of range")
            rates = rates[:, neuron_index]
        return rates

    @property
    def n_free_params(self) -> int:
        """Nominal K*N*B + K*(K-1) + (K-1), plus F*K*(K-1) with covariates.

        Shrinkage and fixed structural zeros reduce effective complexity, so
        this nominal count can overpenalize. Prefer blocked predictive scores.
        """
        self._check_fitted("n_free_params")
        return (
            self.n_maps * self.n_neurons_ * self.n_basis_
            + self.n_maps * (self.n_maps - 1)
            + self.n_maps
            - 1
            + (
                int(self.transition_weights_.size)
                if is_set(self, "transition_weights_")
                else 0
            )
        )

    def bic(self) -> float:
        """Nominal BIC using unpenalized training evidence and T time bins."""
        self._check_fitted("bic")
        if not is_set(self, "n_time_") or not is_set(self, "log_likelihood_"):
            raise NotFittedError("Call model.fit(design_matrix, spikes) before bic()")
        return float(
            -2 * self.log_likelihood_ + self.n_free_params * np.log(self.n_time_)
        )

    def aic(self) -> float:
        """Nominal AIC using the unpenalized training marginal likelihood."""
        self._check_fitted("aic")
        if not is_set(self, "log_likelihood_"):
            raise NotFittedError("Call model.fit(design_matrix, spikes) before aic()")
        return -2 * self.log_likelihood_ + 2 * self.n_free_params

    def __repr__(self) -> str:
        fitted = is_set(self, "weights_")
        details = (
            f", n_neurons={self.n_neurons_}, n_basis={self.n_basis_}" if fitted else ""
        )
        return f"MultiMapPlaceFieldModel(n_maps={self.n_maps}, dt={self.dt}, fitted={fitted}{details})"

    def viterbi_path(self, *, sequence: int | None = None) -> Array:
        """Most likely training path, conditional on fitted fields."""
        if not is_set(self, "_training_log_emissions"):
            raise NotFittedError(
                "Call model.fit(design_matrix, spikes) before viterbi_path()"
            )
        if self._sequence_data is not None:
            data = self._sequence_data
            if self._sequence_was_batched and sequence is None:
                raise ValueError("Supply sequence= for a multi-sequence fit")
            index = 0 if sequence is None else sequence
            if index < 0 or index >= len(data.lengths):
                raise ValueError("sequence is out of range")
            length = int(data.lengths[index])
            ll = (
                self._training_log_emissions[index, :length]
                if self._sequence_was_batched
                else self._training_log_emissions[:length]
            )
            cov = None if data.covariates is None else data.covariates[index, :length]
            a = self._transitions(cov)
            if a.ndim == 3:
                a = jnp.concatenate([self.transition_matrix_[None], a])
            return hmm_viterbi(self.init_map_prob_, a, ll)
        if sequence not in (None, 0):
            raise ValueError("sequence is out of range")
        return hmm_viterbi(
            self.init_map_prob_,
            self.transition_matrix_
            if not is_set(self, "transition_weights_")
            else jnp.concatenate(
                [
                    self.transition_matrix_[None],
                    self._transitions(self._transition_covariates),
                ]
            ),
            self._training_log_emissions,
        )


class MapFitRow(TypedDict):
    """One fixed-K fit and its training/held-out diagnostics."""

    n_maps: int
    log_likelihood: float
    bic: float
    aic: float
    held_out_log_likelihood: float | None
    model: MultiMapPlaceFieldModel
    initialization_objectives: list[float]
    initialization_seeds: list[int]


def fit_over_n_maps(
    design_matrix: ArrayLike,
    spikes: ArrayLike,
    dt: float,
    n_maps_grid: Sequence[int],
    *,
    held_out: tuple[ArrayLike, ArrayLike] | None = None,
    transition_covariates: ArrayLike | None = None,
    held_out_transition_covariates: ArrayLike | None = None,
    fit_kwargs: Mapping[str, Any] | None = None,
    initialization_seeds: Sequence[int] | None = None,
    **model_kwargs: Any,
) -> list[MapFitRow]:
    """Fit a fixed-K grid, choosing starts solely by training MAP objective.

    ``fit_kwargs`` go to EM; other keywords go to the constructor. Each K
    uses one start by default; supply initialization_seeds for multiple starts.
    Scores include Poisson factorials. Held-out segments start at the fitted
    initial prior, independently of the training chain. Supply a contiguous
    fully observed segment in the same spatial basis and neuron coordinates.
    K selection on this segment requires another untouched test segment for
    an unbiased final evaluation. Failed fits raise rather than disappearing.
    Covariate transitions need separate training and held-out design matrices
    supplied as transition_covariates and held_out_transition_covariates.
    """
    grid = [validate_int(k, "n_maps", positive=True) for k in n_maps_grid]
    if not grid or len(set(grid)) != len(grid):
        raise ValueError("n_maps_grid must be nonempty with distinct positive counts")
    seeds = (
        [validate_int(model_kwargs.get("seed", 0), "seed", nonnegative=True)]
        if initialization_seeds is None
        else [
            validate_int(seed, "seed", nonnegative=True)
            for seed in initialization_seeds
        ]
    )
    if not seeds:
        raise ValueError("initialization_seeds must be nonempty")
    settings = dict(fit_kwargs or {})
    if transition_covariates is not None:
        if "transition_covariates" in settings:
            raise ValueError("Supply transition_covariates once")
        settings["transition_covariates"] = transition_covariates
    uses_covariates = settings.get("transition_covariates") is not None
    if held_out is not None and uses_covariates != (
        held_out_transition_covariates is not None
    ):
        raise ValueError(
            "Held-out transition_covariates must accompany a covariate-transition fit"
        )
    if held_out is None and held_out_transition_covariates is not None:
        raise ValueError(
            "held_out_transition_covariates requires held_out observations"
        )
    if held_out is not None:
        if len(held_out) != 2:
            raise ValueError("held_out must be (design_matrix, spikes)")
        probe = MultiMapPlaceFieldModel(grid[0], dt, **model_kwargs)
        z, y = probe._validate_data(design_matrix, spikes)
        zh, yh = probe._validate_data(*held_out)
        if zh.shape[1] != z.shape[1] or yh.shape[1] != y.shape[1]:
            raise ValueError("Held-out basis and neuron dimensions must match training")
    rows: list[MapFitRow] = []
    for k in grid:
        models = [
            MultiMapPlaceFieldModel(k, dt, **{**model_kwargs, "seed": seed}).fit(
                design_matrix, spikes, **settings
            )
            for seed in seeds
        ]
        objectives = [model.log_likelihood_history_[-1] for model in models]
        model = models[int(np.argmax(objectives))]
        rows.append(
            {
                "n_maps": k,
                "log_likelihood": model.log_likelihood_,
                "bic": model.bic(),
                "aic": model.aic(),
                "held_out_log_likelihood": None
                if held_out is None
                else model.score(
                    *held_out, transition_covariates=held_out_transition_covariates
                ),
                "model": model,
                "initialization_objectives": objectives,
                "initialization_seeds": seeds.copy(),
            }
        )
    return rows


def select_n_maps(
    rows: Sequence[Mapping[str, Any]],
    criterion: str = "bic",
    tolerance_nats: float = 1.0,
) -> int:
    """Smallest K within tolerance of the best BIC/AIC or held-out score.

    ``criterion`` is bic, aic, or held_out. BIC/AIC are minimized; normalized
    marginal held-out log likelihood is maximized. The tolerance uses the raw
    criterion units (BIC/AIC units or total nats), not nats per observation.
    Nonfinite or missing scores are rejected; this is no posterior over K.
    """
    tolerance = validate_scalar(tolerance_nats, "tolerance_nats", nonnegative=True)
    keys = {"bic": "bic", "aic": "aic", "held_out": "held_out_log_likelihood"}
    if criterion not in keys or not rows:
        raise ValueError("Use nonempty rows and criterion bic, aic, or held_out")
    key = keys[criterion]
    try:
        scores = np.asarray([float(row[key]) for row in rows])
        counts = [validate_int(row["n_maps"], "n_maps", positive=True) for row in rows]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Every row needs n_maps and a finite {key}") from error
    if not np.all(np.isfinite(scores)):
        raise ValueError("All selection scores must be finite")
    loss = -scores if criterion == "held_out" else scores
    return min(
        count
        for count, value in zip(counts, loss, strict=True)
        if value <= loss.min() + tolerance
    )
