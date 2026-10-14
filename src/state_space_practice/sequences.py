"""Shared independent-sequence masks, padding and reduction weights.

Trailing fully missing bins are padding; interior missing bins retain latent
states and transitions. These helpers do not integrate other model families.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from state_space_practice.utils import validate_observation_mask

_T = TypeVar("_T")


def _observed(obs_mask: ArrayLike) -> Array:
    mask = jnp.asarray(obs_mask)
    if mask.dtype != jnp.bool_ or mask.ndim not in (2, 3):
        raise ValueError("obs_mask must be boolean with shape (S,T) or (S,T,N)")
    return jnp.any(mask, axis=-1) if mask.ndim == 3 else mask


def sequence_lengths(obs_mask: ArrayLike) -> Array:
    """Last observed bin plus one per sequence, ``(S,)`` int32; empty is zero."""
    observed = _observed(obs_mask)
    return jnp.max(
        jnp.where(observed, jnp.arange(observed.shape[1]) + 1, 0), axis=1
    ).astype(jnp.int32)


def bin_weights(obs_mask: ArrayLike) -> Array:
    """Real latent-bin weights ``(S,T)``, including interior missing bins."""
    return (
        jnp.arange(jnp.shape(obs_mask)[1]) < sequence_lengths(obs_mask)[:, None]
    ).astype(float)


def transition_weights(obs_mask: ArrayLike) -> Array:
    """Real within-sequence edge weights ``(S,T-1)``."""
    return bin_weights(obs_mask)[:, 1:]


def observed_bin_weights(obs_mask: ArrayLike) -> Array:
    """Observed-bin indicators ``(S,T)`` for likelihood reduction scaling."""
    return _observed(obs_mask).astype(float)


def n_observed_bins(
    obs_mask: ArrayLike | None, n_time: int, *, batched: bool = False
) -> int:
    """Count observed bins, with an explicit convention for ambiguous 2-D masks.

    Canonical ``(S,T,N)`` and single ``(T,)``/``(T,N)`` masks are unambiguous.
    Pass ``batched=True`` for a whole-bin ``(S,T)`` mask. It cannot be inferred
    from shape alone. ``n_time`` supplies the count only when the mask is None.
    """
    if obs_mask is None:
        return n_time
    mask = np.asarray(obs_mask)
    if mask.dtype != np.bool_:
        raise ValueError("obs_mask must be boolean")
    if mask.ndim not in (1, 2, 3) or (batched and mask.ndim == 1):
        raise ValueError("obs_mask must match single or batched time/entry axes")
    whole_bins = mask.ndim == 1 or (mask.ndim == 2 and batched)
    return int(np.count_nonzero(mask if whole_bins else np.any(mask, axis=-1)))


def canonicalize_sequences(
    observations: ArrayLike, obs_mask: ArrayLike | None, *, n_obs: int
) -> tuple[Array, Array | None, bool]:
    """Validate ``(T,N)``/``(S,T,N)``; return arrays with sequence axis.

    ``None`` stays ``None``. Batched sequences need at least one observed bin.
    """
    y = jnp.asarray(observations)
    if y.ndim not in (2, 3) or y.shape[-1] != n_obs or min(y.shape) < 1:
        raise ValueError("observations must be nonempty (T,N) or (S,T,N)")
    batched = y.ndim == 3
    if not batched:
        mask = (
            None
            if obs_mask is None
            else validate_observation_mask(obs_mask, n_time=y.shape[0], n_obs=n_obs)[
                None
            ]
        )
        return y[None], mask, False
    if obs_mask is None:
        return y, None, True
    raw = jnp.asarray(obs_mask)
    if raw.ndim not in (2, 3) or raw.shape[0] != y.shape[0]:
        raise ValueError("obs_mask must have matching leading sequence axis")
    mask = jax.vmap(
        lambda m: validate_observation_mask(m, n_time=y.shape[1], n_obs=n_obs)
    )(raw)
    empty = np.flatnonzero(np.asarray(sequence_lengths(mask)) == 0)
    if len(empty):
        raise ValueError(f"Sequence {empty.tolist()} has no observed entry")
    return y, mask, True


def pad_sequences(
    sequences: Sequence[ArrayLike], obs_masks: Sequence[ArrayLike] | None = None
) -> tuple[Array, Array]:
    """Right-pad ragged time-leading arrays and observed-entry masks.

    One-dimensional inputs have one observation; masks always return ``(S,T,N)``.
    All sequences must share trailing coordinates.
    """
    if len(sequences) == 0 or (
        obs_masks is not None and len(obs_masks) != len(sequences)
    ):
        raise ValueError("Supply nonempty sequences and matching obs_masks")
    arrays = [np.asarray(s) for s in sequences]
    if any(
        a.ndim < 1 or not len(a) or a.shape[1:] != arrays[0].shape[1:] for a in arrays
    ):
        raise ValueError("Sequences must be nonempty with common trailing dimensions")
    nt = max(map(len, arrays))
    n_obs = arrays[0].shape[-1] if arrays[0].ndim > 1 else 1
    padded = np.zeros(
        (len(arrays), nt, *arrays[0].shape[1:]), dtype=np.result_type(*arrays)
    )
    mask = np.zeros((len(arrays), nt, n_obs), dtype=bool)
    for s, array in enumerate(arrays):
        padded[s, : len(array)] = array
        mask[s, : len(array)] = (
            True
            if obs_masks is None
            else np.asarray(
                validate_observation_mask(obs_masks[s], n_time=len(array), n_obs=n_obs)
            )
        )
    return jnp.asarray(padded), jnp.asarray(mask)


def map_over_sequences(fn: Callable[..., _T], *args: Any) -> _T:
    """Map an independent-sequence function over its leading axes."""
    return jax.vmap(fn)(*args)
