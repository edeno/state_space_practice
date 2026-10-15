"""Measured inputs and training-supported targets for mechanism simulations.

These adapt :func:`~state_space_practice.simulate.recurrence_mechanisms.simulate_mechanism`
observations for held-out comparisons. Only measured quantities (behavior,
registration confidence, training-visit exposure) are used, never truth.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.place_field_heading import HeadingDesign
from state_space_practice.simulate.recurrence_mechanisms import MeasuredVisits


def measured_visits(
    observations: MeasuredVisits,
    training_visits: tuple[int, ...],
    *,
    n_harmonics: int = 1,
    clock: str = "elapsed",
    matching_confidence: float = 0.9,
) -> tuple[ComparisonVisits, HeadingDesign, NDArray[np.float64]]:
    """Heading-interaction design, masks and field precision for every visit.

    The heading adapter is fit on ``training_visits`` only. Entries are masked
    where behavior is invalid or a neuron's registration confidence for that
    visit is below ``matching_confidence``. ``clock`` selects calendar days
    ("elapsed") or cumulative experience as the drift clock.

    Returns
    -------
    visits : ComparisonVisits
        Design (n_time, n_basis) per visit, counts and masks (n_time, n_neurons).
    heading : HeadingDesign
        The fitted adapter.
    precision : NDArray, shape (n_basis, n_basis)
        Field prior precision transformed to the heading design.
    """
    adapter = HeadingDesign.fit(
        tuple(observations.spatial_design[v] for v in training_visits),
        tuple(observations.speed[v] for v in training_visits),
        tuple(observations.valid_behavior[v] for v in training_visits),
        n_harmonics=n_harmonics,
    )
    transformed = tuple(
        adapter.transform(z, h, s, v, valid=m)
        for z, h, s, v, m in zip(
            observations.spatial_design,
            observations.heading,
            observations.stationary,
            observations.speed,
            observations.valid_behavior,
            strict=True,
        )
    )
    confidence = np.asarray(observations.metadata["matching_confidence"])
    masks = tuple(
        m & valid[:, None] & (confidence[v] >= matching_confidence)[None]
        for v, (m, (_, valid)) in enumerate(
            zip(observations.masks, transformed, strict=True)
        )
    )
    clocks = (
        observations.calendar_days if clock == "elapsed" else observations.experience
    )
    return (
        ComparisonVisits(
            tuple(x for x, _ in transformed),
            observations.counts,
            masks,
            observations.metadata["bin_width_seconds"],
            clocks.copy(),
            observations.metadata,
        ),
        adapter,
        adapter.precision(observations.spatial_precision),
    )


def training_supported_targets(
    observations: Any,
    masks: tuple[NDArray[np.bool_], ...],
    training_visits: tuple[int, ...],
    *,
    matching_confidence: float = 0.9,
    support_seconds: float = 1.0,
    support_visits: int = 2,
) -> tuple[tuple[NDArray[np.bool_], ...], dict[str, Any]]:
    """Keep entries whose location and travel condition were trained per neuron.

    A (location, condition, neuron) cell is supported when the training visits
    give it at least ``support_seconds`` of observed exposure across at least
    ``support_visits`` separate visits. Conditions are four travel-direction
    quadrants plus stationary; locations are the 10 graph nodes, or 16 ring
    sectors otherwise. Destinations are never used.

    Returns
    -------
    targets : tuple of NDArray, each (n_time, n_neurons)
        ``masks`` restricted to supported cells and registration confidence.
    report : dict
        Training exposure per cell, independent visit counts and cell totals.
    """
    graph = len(observations.grid_position) == 10
    locations = (
        observations.location_bins
        if graph
        else tuple(b // 4 for b in observations.location_bins)
    )
    n_locations = 10 if graph else 16
    conditions = tuple(
        np.where(
            s, 4, ((np.nan_to_num(h) + np.pi) % (2 * np.pi) / (np.pi / 2)).astype(int)
        )
        for h, s in zip(observations.heading, observations.stationary, strict=True)
    )
    confidence = np.asarray(observations.metadata["matching_confidence"])
    dt = observations.metadata["bin_width_seconds"]
    exposure = np.zeros((n_locations, 5, masks[0].shape[1]))
    visits = np.zeros_like(exposure, dtype=int)
    for v in training_visits:
        contribution = np.zeros_like(exposure)
        for t in range(len(masks[v])):
            contribution[locations[v][t], conditions[v][t]] += (
                dt * masks[v][t] * (confidence[v] >= matching_confidence)
            )
        exposure += contribution
        visits += contribution > 0
    supported = (exposure >= support_seconds - 1e-10) & (visits >= support_visits)
    targets = tuple(
        m & supported[location, d] & (confidence[v] >= matching_confidence)[None]
        for v, (m, location, d) in enumerate(
            zip(masks, locations, conditions, strict=True)
        )
    )
    return targets, dict(
        training_seconds=exposure,
        independent_training_visits=visits,
        supported_cells=int(supported.sum()),
        total_cells=int(supported.size),
        matching_threshold=matching_confidence,
    )
