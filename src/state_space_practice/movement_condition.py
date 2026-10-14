"""Spatial fields for negative travel, positive travel and observed stationarity.

Stationarity is an observed condition with its own spatial contrast. Missing or
unreliable tracking is invalid, never silently encoded as stationary. The shared
map state still indexes population maps, independently of movement condition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from state_space_practice.multi_map_place_field import (
    BidirectionalDesign,
    MultiMapPlaceFieldModel,
    directional_support,
)
from state_space_practice.utils import (
    validate_covariance,
    validate_finite_array,
    validate_observation_mask,
    validate_scalar,
)


class MovementCondition(NamedTuple):
    """Past-only condition/speed/validity vectors (T,); unknown condition is NaN."""

    condition: Array
    valid: Array
    speed: Array


def movement_condition_from_position(
    route_position: ArrayLike,
    time: ArrayLike,
    *,
    stationary_speed: float,
    max_gap: float,
    quality: ArrayLike | None = None,
) -> MovementCondition:
    """Classify travel from current/previous route positions, retaining pauses.

    Finite, good-quality pairs with positive elapsed time <= max_gap are valid.
    Speed below stationary_speed encodes observed stationarity (0); otherwise
    signed travel is -1/+1 in the caller's declared physical route orientation.
    Invalid tracking and the first sample remain NaN, with false validity.
    This threshold is a measurement convention, not a latent behavioral state.
    route_position/time/quality have shape (T,); no future smoothing is used.
    """
    x, t = jnp.asarray(route_position, dtype=float), jnp.asarray(time, dtype=float)
    if x.ndim != 1 or t.shape != x.shape or not len(x):
        raise ValueError("route_position and time must be matching nonempty vectors")
    if not isinstance(t, jax.core.Tracer):
        validate_finite_array("time", t)
        if np.any(np.diff(np.asarray(t)) <= 0):
            raise ValueError("time must be strictly increasing")
    threshold = validate_scalar(stationary_speed, "stationary_speed", positive=True)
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
    )
    speed = jnp.abs(velocity)
    condition = jnp.where(speed < threshold, 0, jnp.sign(velocity))
    return MovementCondition(
        jnp.r_[jnp.nan, jnp.where(valid, condition, jnp.nan)],
        jnp.r_[False, valid],
        jnp.r_[jnp.nan, jnp.where(valid, speed, jnp.nan)],
    )


class MovementConditionRates(NamedTuple):
    """Rates (G,N,3,K), plus moving and stationary log contrasts (G,N,K).

    Condition order is (-1,+1,0). Moving contrast is log(+/-); stationary
    contrast is log(stationary) minus the midpoint of the two moving log rates.
    """

    rates: Array
    moving_log_rate_contrast: Array
    stationary_log_rate_contrast: Array


@dataclass(frozen=True)
class MovementConditionDesign:
    """[Z,dZ,I_stationary Z] with coefficients [a,u,v] and three separate priors.

    Moving log rates are Z@(a +/- u); stationary log rate is Z@(a+v).
    Both u and v partially pool toward zero. The underlying model uses 3B
    columns, weights (N,3B,K) and the same K population maps in every condition.
    A zero code is accepted only as explicitly observed stationarity.
    """

    n_spatial_basis: int
    orientation: str
    condition_labels: tuple[str, str, str] = ("negative", "positive", "stationary")

    def __post_init__(self) -> None:
        if len(self.condition_labels) != 3 or len(set(self.condition_labels)) != 3:
            raise ValueError("condition_labels must name three distinct conditions")
        BidirectionalDesign(
            self.n_spatial_basis, self.orientation, self.condition_labels[:2]
        )
        if (
            not isinstance(self.condition_labels[2], str)
            or not self.condition_labels[2].strip()
        ):
            raise ValueError("stationary label must be nonempty")

    @property
    def condition_values(self) -> tuple[int, int, int]:
        return (-1, 1, 0)

    @property
    def shared_slice(self) -> slice:
        return slice(0, self.n_spatial_basis)

    @property
    def directional_slice(self) -> slice:
        return slice(self.n_spatial_basis, 2 * self.n_spatial_basis)

    @property
    def stationary_slice(self) -> slice:
        return slice(2 * self.n_spatial_basis, 3 * self.n_spatial_basis)

    def transform(self, spatial_design: ArrayLike, condition: ArrayLike) -> Array:
        """Return (T,3B); finite conditions are -1/+1/0, never missing values."""
        z, c = jnp.asarray(spatial_design, dtype=float), jnp.asarray(condition)
        if z.ndim != 2 or z.shape[1] != self.n_spatial_basis or c.shape != (len(z),):
            raise ValueError("Expected spatial_design (T,B) and condition (T,)")
        if c.dtype == jnp.bool_:
            raise ValueError("condition must encode -1/+1/0, not booleans")
        if not isinstance(z, jax.core.Tracer):
            validate_finite_array("spatial_design", z)
        valid = jnp.isfinite(c) & ((c == -1) | (c == 1) | (c == 0))
        if not isinstance(c, jax.core.Tracer) and not np.all(np.asarray(valid)):
            raise ValueError("condition must be observed -1/+1/0; unknown is invalid")
        direction = jnp.where(valid, c, jnp.nan)
        stopped = jnp.where(valid, (c == 0).astype(float), jnp.nan)
        return jnp.concatenate(
            [z, direction[:, None] * z, stopped[:, None] * z], axis=1
        )

    def penalty(
        self, shared: ArrayLike, directional: ArrayLike, stationary: ArrayLike
    ) -> Array:
        """Separate scalar-ridge or PSD (B,B) penalties, with no cross-block terms."""
        moving = BidirectionalDesign(self.n_spatial_basis, self.orientation).penalty(
            shared, directional
        )
        stop = jnp.asarray(stationary, dtype=float)
        if stop.ndim == 0:
            stop = validate_scalar(stop, "stationary", nonnegative=True) * jnp.eye(
                self.n_spatial_basis
            )
        if stop.shape != (self.n_spatial_basis, self.n_spatial_basis):
            raise ValueError("stationary penalty must be scalar or shape (B,B)")
        validate_covariance(stop, "stationary", require_positive_definite=False)
        return cast(Array, jax.scipy.linalg.block_diag(moving, stop))

    def split_weights(self, weights: ArrayLike) -> tuple[Array, Array, Array]:
        """Return shared/directional/stationary (N,B,K) blocks from (N,3B,K)."""
        w = jnp.asarray(weights)
        if w.ndim != 3 or w.shape[1] != 3 * self.n_spatial_basis:
            raise ValueError("weights must have shape (N,3B,K)")
        return (
            w[:, self.shared_slice, :],
            w[:, self.directional_slice, :],
            w[:, self.stationary_slice, :],
        )

    def predict_rate_maps(
        self, model: MultiMapPlaceFieldModel, spatial_grid: ArrayLike
    ) -> MovementConditionRates:
        """Separate plug-in spatial rates for moving directions and stationarity."""
        z = jnp.asarray(spatial_grid, dtype=float)
        rates = [
            model.predict_rate_map(self.transform(z, jnp.full(len(z), c)))
            for c in self.condition_values
        ]
        _, directional, stationary = self.split_weights(model.weights_)
        return MovementConditionRates(
            jnp.stack(rates, axis=2),
            2 * jnp.einsum("gb,nbk->gnk", z, directional),
            jnp.einsum("gb,nbk->gnk", z, stationary),
        )


class MovementConditionSupport(NamedTuple):
    """One-geometry exposure arrays (position,condition,neuron,map), order (-1,+1,0).

    Visits are observed independent movement traversals or stationary visits,
    supplied by the caller. No mask/neuron-dropout support is implied.
    """

    seconds: Array
    confident_seconds: Array
    visits: Array
    supported: Array
    condition_exclusive: Array
    geometry_id: str


def movement_condition_support(
    position_bins: ArrayLike,
    condition: ArrayLike,
    map_probabilities: ArrayLike,
    visit_ids: ArrayLike,
    dt: float,
    *,
    n_position_bins: int,
    n_neurons: int,
    geometry_id: str,
    min_seconds: float = 1.0,
    min_visits: int = 2,
    min_map_probability: float = 0.8,
    obs_mask: ArrayLike | None = None,
) -> MovementConditionSupport:
    """Training-only support; movement visits never establish stationary support.

    Conditions must be finite -1/+1/0; visit IDs are observed independent epochs,
    not map-state changes or individual time bins. Positions/conditions/IDs are
    (T,) and probabilities (T,K). Optional obs_mask supplies per-neuron exposure. Call separately for
    distinct geometries and never include future first visits in saved support.
    """
    bins, c, gamma, visits = map(
        np.asarray, (position_bins, condition, map_probabilities, visit_ids)
    )
    mask = (
        None
        if obs_mask is None
        else np.asarray(
            validate_observation_mask(obs_mask, n_time=len(bins), n_obs=n_neurons)
        )
    )
    if (
        bins.ndim != 1
        or c.shape != bins.shape
        or visits.shape != bins.shape
        or gamma.ndim != 2
        or gamma.shape[0] != len(bins)
        or c.dtype == np.bool_
        or not np.all(np.isin(c if mask is None else c[mask.any(1)], [-1, 1, 0]))
    ):
        raise ValueError(
            "Invalid position/condition/visit vectors or map probabilities"
        )
    supports = [
        directional_support(
            bins[c == value],
            -np.ones(np.sum(c == value)),
            gamma[c == value],
            visits[c == value],
            dt,
            n_position_bins=n_position_bins,
            n_neurons=n_neurons,
            geometry_id=geometry_id,
            min_seconds=min_seconds,
            min_traversals=min_visits,
            min_map_probability=min_map_probability,
            obs_mask=None if mask is None else mask[c == value],
        )
        for value in (-1, 1, 0)
    ]

    def combine(attribute: str) -> Array:
        return jnp.stack([getattr(s, attribute)[:, 0, :, :] for s in supports], axis=1)

    confident = combine("confident_seconds")
    exclusive = (
        jnp.count_nonzero(confident[:, :, 0, :].sum(0) > 0, axis=0) == 1
        if mask is None
        else jnp.count_nonzero(confident.sum((0, 2)) > 0, axis=0) == 1
    )
    return MovementConditionSupport(
        combine("seconds"),
        confident,
        combine("traversals"),
        combine("supported"),
        exclusive,
        geometry_id,
    )
