"""Training-only scaling and past-only behavioral covariates for transitions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta

from state_space_practice.recordings import RecordingReader
from state_space_practice.utils import validate_int, validate_scalar


@dataclass(frozen=True)
class TransitionCovariateScaling:
    """Column means/scales (F,) learned from within-training edges only.

    Row zero is ignored by transitions and excluded from scaling. Constant
    columns retain scale one. Predictions reuse these frozen values.
    """

    mean: NDArray[np.float64]
    scale: NDArray[np.float64]

    @classmethod
    def fit(
        cls, values: NDArray[np.float64], training_stop: int
    ) -> TransitionCovariateScaling:
        u = np.asarray(values, dtype=float)
        training_stop = validate_int(training_stop, "training_stop", positive=True)
        if (
            u.ndim != 2
            or not u.shape[1]
            or training_stop < 2
            or training_stop > len(u)
            or not np.isfinite(u).all()
        ):
            raise ValueError(
                "Expected finite values (T,F) and at least two training bins"
            )
        mean = u[1:training_stop].mean(0)
        scale = u[1:training_stop].std(0)
        return cls(mean, np.where(scale > 0, scale, 1.0))

    def transform(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply frozen training scaling to finite rows (V,F) or (S,T,F)."""
        u = np.asarray(values, dtype=float)
        if (
            u.ndim not in (2, 3)
            or u.shape[-1:] != self.mean.shape
            or not np.isfinite(u).all()
        ):
            raise ValueError("values must be finite and match fitted feature columns")
        return np.asarray((u - self.mean) / self.scale, dtype=float)

    @classmethod
    def fit_sequences(
        cls, values: NDArray[np.float64], lengths: Sequence[int]
    ) -> TransitionCovariateScaling:
        """Pool real destination edges from training visits; exclude row zero/padding."""
        u = np.asarray(values, dtype=float)
        if u.ndim != 3 or not u.shape[-1] or len(lengths) != len(u):
            raise ValueError("Expected (S,T,F) and one real length per sequence")
        blocks = []
        for visit, length in enumerate(lengths):
            length = validate_int(length, "sequence length", positive=True)
            if length > u.shape[1]:
                raise ValueError("Sequence length exceeds padded time axis")
            blocks.append(u[visit, 1:length])
        edges = np.concatenate(blocks)
        if not len(edges) or not np.isfinite(edges).all():
            raise ValueError("At least one finite within-visit training edge required")
        mean, scale = edges.mean(0), edges.std(0)
        return cls(mean, np.where(scale > 0, scale, 1.0))

    @classmethod
    def fit_recording(
        cls, reader: RecordingReader, *, chunk_size: int = 2048
    ) -> TransitionCovariateScaling:
        """Stable pooled moments from replayable training edges, with bounded reads."""
        chunk_size = validate_int(chunk_size, "chunk_size", positive=True)
        if not reader.n_covariates:
            raise ValueError("Recording has no transition covariates")
        count = 0
        mean = np.zeros(reader.n_covariates)
        variance_sum = np.zeros_like(mean)
        for visit, length in enumerate(reader.lengths):
            for start in range(1, length, chunk_size):
                u = reader.read_covariates(
                    visit, start, min(start + chunk_size, length)
                )
                if u is None or not np.isfinite(u).all():
                    raise ValueError("Real transition covariates must be finite")
                size = len(u)
                block_mean = u.mean(0)
                delta = block_mean - mean
                total = count + size
                variance_sum += (
                    np.sum((u - block_mean) ** 2, axis=0)
                    + delta**2 * count * size / total
                )
                mean += delta * size / total
                count = total
        if not count:
            raise ValueError("At least one within-visit training edge required")
        scale = np.sqrt(variance_sum / count)
        return cls(mean, np.where(scale > 0, scale, 1.0))


def lagged_reward_history(
    rewards: NDArray[np.float64],
    *,
    discount: float = 0.98,
    quantile: float | None = None,
) -> NDArray[np.float64]:
    """Past-only reward and behavioral success index (T,2).

    Column zero is reward[t-1], with zero at startup. Column one is the mean
    of a discounted Beta(1,1) success model updated only through t-1. A
    quantile in (0,1) instead supplies a marginal sensitivity curve; such
    curves are not joint posterior draws or a known animal learning state.
    Rewards (T,) must be binary outcomes available at the end of their bins.
    """
    r = np.asarray(rewards, dtype=float)
    discount = validate_scalar(discount, "discount", positive=True)
    if (
        discount > 1
        or r.ndim != 1
        or not len(r)
        or not np.isfinite(r).all()
        or np.any((r != 0) & (r != 1))
    ):
        raise ValueError("Expected binary rewards and discount in (0,1]")
    if quantile is not None and not 0 < quantile < 1:
        raise ValueError("quantile must be in (0,1)")
    alpha, failures = np.ones(len(r)), np.ones(len(r))
    success, failure = 0.0, 0.0
    for t in range(len(r)):
        alpha[t], failures[t] = 1 + success, 1 + failure
        success = discount * success + r[t]
        failure = discount * failure + 1 - r[t]
    belief = (
        alpha / (alpha + failures)
        if quantile is None
        else beta.ppf(quantile, alpha, failures)
    )
    return np.column_stack([np.r_[0.0, r[:-1]], belief])


def fit_reward_history_discount(
    rewards: NDArray[np.float64],
    training_stop: int,
    *,
    candidates: Sequence[float] = (0.9, 0.98, 1.0),
) -> float:
    """Choose a behavior-only discount by training prequential reward score.

    All candidate curves predict reward t using only outcomes through t-1.
    Neural spikes and held-out rewards never select this parameter.
    """
    training_stop = validate_int(training_stop, "training_stop", positive=True)
    r = np.asarray(rewards, dtype=float)
    if training_stop > len(r) or not candidates:
        raise ValueError("Expected a valid training_stop and nonempty candidates")
    losses = []
    for discount in candidates:
        p = lagged_reward_history(r[:training_stop], discount=discount)[:, 1]
        losses.append(
            -np.sum(
                r[:training_stop] * np.log(p) + (1 - r[:training_stop]) * np.log1p(-p)
            )
        )
    return float(candidates[int(np.argmin(losses))])
