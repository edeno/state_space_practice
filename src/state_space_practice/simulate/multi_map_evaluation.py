"""Small evaluator-only checks for physical fields and fixed-label state recovery.

These helpers never initialize fits or select models. Negative controls preserve
training label alignment and deliberately corrupt predictions, so an evaluator
cannot make them look correct by assigning new labels to final-test observations.
"""

from __future__ import annotations

import numpy as np
from jax.typing import ArrayLike
from numpy.typing import NDArray


def field_center_support(
    position: ArrayLike,
    states: ArrayLike,
    centers: ArrayLike,
    dt: float,
    radius: float,
    *,
    independent_visit_gap: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Evaluator-only exposure near planted centers, separately for each map.

    Inputs are position ``(T,2)``, planted states ``(T,)`` and centers ``(N,2,K)``.
    Return seconds and visit counts, each ``(N,K)``. Samples less than ``radius``
    from a center count as exposure. Visits are separated by more than the
    declared time gap. This descriptive screen is not field-posterior uncertainty
    or a universal identifiability criterion. Planted states/centers must never
    enter fitting or hyperparameter selection.
    """
    coordinates = np.asarray(position, dtype=float)
    labels = np.asarray(states)
    locations = np.asarray(centers, dtype=float)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or not len(coordinates)
        or labels.shape != (len(coordinates),)
        or locations.ndim != 3
        or locations.shape[1] != 2
        or not locations.shape[0]
        or not locations.shape[2]
        or not np.issubdtype(labels.dtype, np.integer)
    ):
        raise ValueError(
            "Expected position (T,2), integer states (T,), centers (N,2,K)"
        )
    if (
        not np.all(np.isfinite(coordinates))
        or not np.all(np.isfinite(locations))
        or np.any((labels < 0) | (labels >= locations.shape[2]))
        or not np.all(np.isfinite([dt, radius, independent_visit_gap]))
        or dt <= 0
        or radius <= 0
        or independent_visit_gap < 0
    ):
        raise ValueError(
            "Require finite coordinates, valid states and positive dt/radius"
        )
    seconds = np.zeros((locations.shape[0], locations.shape[2]), dtype=float)
    visits = np.zeros(seconds.shape, dtype=np.int64)
    for neuron in range(locations.shape[0]):
        for state in range(locations.shape[2]):
            near = np.flatnonzero(
                (labels == state)
                & (
                    np.linalg.norm(coordinates - locations[neuron, :, state], axis=1)
                    < radius
                )
            )
            seconds[neuron, state] = len(near) * dt
            if len(near):
                visits[neuron, state] = 1 + np.count_nonzero(
                    np.diff(near) * dt > independent_visit_gap
                )
    return seconds, visits


def rate_nrmse(
    prediction: ArrayLike, truth: ArrayLike, *, support: ArrayLike | None = None
) -> float | None:
    """Rate-amplitude error on an equally weighted physical grid, shape ``(G,N)``.

    ``support:(G,)`` selects a declared exposure stratum. An empty stratum
    returns None, rather than a fabricated zero error. True rates must be positive.
    """
    estimated, actual = (
        np.asarray(prediction, dtype=float),
        np.asarray(truth, dtype=float),
    )
    if estimated.ndim != 2 or estimated.shape != actual.shape:
        raise ValueError("prediction and truth must have matching shape (G,N)")
    if (
        not np.all(np.isfinite(estimated))
        or not np.all(np.isfinite(actual))
        or np.any(actual <= 0)
    ):
        raise ValueError(
            "Predictions must be finite and truth rates positive and finite"
        )
    selected = (
        np.ones(len(actual), dtype=bool)
        if support is None
        else np.asarray(support, dtype=bool)
    )
    if selected.shape != (len(actual),):
        raise ValueError("support must have shape (G,)")
    if not np.any(selected):
        return None
    return float(
        np.sqrt(
            np.mean((estimated[selected] - actual[selected]) ** 2)
            / np.mean(actual[selected] ** 2)
        )
    )


def field_negative_control(
    prediction: ArrayLike, truth: ArrayLike, *, support: ArrayLike | None = None
) -> dict[str, float | None]:
    """Reassign neuron identities while keeping the reference physical grid fixed."""
    rates = np.asarray(prediction)
    if rates.ndim != 2 or rates.shape[1] < 2:
        raise ValueError("The neuron-reassignment control needs at least two neurons")
    return {
        "rate_nrmse": rate_nrmse(rates, truth, support=support),
        "neuron_reassigned_rate_nrmse": rate_nrmse(
            rates[:, ::-1], truth, support=support
        ),
    }


def binary_state_metrics(
    probability_one: ArrayLike, true_states: NDArray[np.int64]
) -> dict[str, float]:
    """Accuracy/Brier score after a fixed training-derived label alignment."""
    probability = np.asarray(probability_one, dtype=float)
    states = np.asarray(true_states)
    if probability.ndim != 1 or probability.shape != states.shape or not len(states):
        raise ValueError("Probabilities and states must be matching nonempty vectors")
    if (
        not np.all(np.isfinite(probability))
        or np.any((probability < 0) | (probability > 1))
        or not np.all(np.isin(states, [0, 1]))
    ):
        raise ValueError("Expected binary states and probabilities in [0,1]")
    return {
        "accuracy": float(np.mean((probability > 0.5) == states)),
        "brier": float(np.mean((probability - states) ** 2)),
    }


def state_negative_control(
    probability_one: ArrayLike, true_states: NDArray[np.int64]
) -> dict[str, float]:
    """Invert binary predictions without realigning labels on evaluation truth."""
    actual = binary_state_metrics(probability_one, true_states)
    wrong = binary_state_metrics(1 - np.asarray(probability_one), true_states)
    return {
        "accuracy": actual["accuracy"],
        "brier": actual["brier"],
        "inverted_accuracy": wrong["accuracy"],
        "inverted_brier": wrong["brier"],
    }
