"""Bidirectional route experiments with observations separate from planted fields.

Stable directional fields, balanced A-B-A maps, changed direction sampling and
late opposite-direction visits share one declared physical route. Gaussian fields
are independent of the fitted cubic spline basis. Direction is observed signed
travel velocity, not a latent map label or a future route destination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline

from state_space_practice.utils import validate_int, validate_scalar

DirectionalScenario = Literal[
    "stable_directional", "aba", "barrier_sampling", "late_reverse"
]
DIRECTIONAL_SCENARIOS: tuple[DirectionalScenario, ...] = (
    "stable_directional",
    "aba",
    "barrier_sampling",
    "late_reverse",
)


@dataclass(frozen=True)
class DirectionalScenarioConfig:
    scenario: DirectionalScenario = "stable_directional"
    seed: int = 0
    n_neurons: int = 8
    n_traversals: int = 24
    samples_per_traversal: int = 240
    dt: float = 0.05
    length_cm: float = 80.0
    field_width_cm: float = 12.0
    n_grid: int = 21
    n_interior_knots: int = 4

    def __post_init__(self) -> None:
        if self.scenario not in DIRECTIONAL_SCENARIOS:
            raise ValueError("Unknown directional scenario")
        for name in ("seed",):
            validate_int(getattr(self, name), name, nonnegative=True)
        for name in (
            "n_neurons",
            "n_traversals",
            "samples_per_traversal",
            "n_grid",
            "n_interior_knots",
        ):
            validate_int(getattr(self, name), name, positive=True)
        for name in ("dt", "length_cm", "field_width_cm"):
            validate_scalar(getattr(self, name), name, positive=True)
        if self.n_traversals < 12 or self.n_traversals % 12:
            raise ValueError("n_traversals must be a positive multiple of 12")
        if self.n_grid < 3 or self.samples_per_traversal < self.n_grid:
            raise ValueError(
                "Require n_grid >=3 and at least n_grid samples per traversal"
            )
        if self.length_cm <= 4 * self.field_width_cm:
            raise ValueError("Route must be longer than four field widths")


@dataclass(frozen=True)
class DirectionalObservations:
    time: NDArray[np.float64]
    position: NDArray[np.float64]  # (T,2), a declared horizontal route
    direction: NDArray[np.int64]  # (T,), measured instantaneous signed velocity
    signed_velocity: NDArray[np.float64]
    traversal_ids: NDArray[np.int64]
    position_bins: NDArray[np.int64]
    spikes: NDArray[np.int64]
    design_matrix: NDArray[np.float64]
    dt: float
    geometry_id: str
    orientation: str


@dataclass(frozen=True)
class DirectionalTruth:
    states: NDArray[np.int64]
    grid_rates: NDArray[np.float64]  # (G,N,2,K), directions (-1,+1)


@dataclass(frozen=True)
class DirectionalSession:
    config: DirectionalScenarioConfig
    observations: DirectionalObservations
    truth: DirectionalTruth
    spatial_grid: NDArray[np.float64]
    grid_design: NDArray[np.float64]
    train_end: int
    validation_end: int
    sampling_change_time: float | None


def simulate_directional_multi_map_session(
    config: DirectionalScenarioConfig | None = None,
) -> DirectionalSession:
    """One contiguous route recording; planted truth never enters fitter inputs.

    All scenarios alternate complete directed traversals. In late_reverse, early
    traversals stop halfway; the last training traversal first covers the full
    route in +1, and the first validation traversal visits its upper half in -1.
    In barrier_sampling, a declared midpoint event only doubles +1 traversal
    duration. Connectivity and direction-conditioned fields remain unchanged.
    The observed instantaneous velocity is available at the current bin, including
    idealized instantaneous turnarounds; it is not estimated from future positions.
    Field and spike RNG streams are separate. Splines use the known physical domain,
    not future trajectory quantiles. These fixtures do not validate open-arena heading.
    """
    config = DirectionalScenarioConfig() if config is None else config
    field_stream, spike_stream = np.random.SeedSequence(config.seed).spawn(2)
    field_rng, spike_rng = (
        np.random.default_rng(field_stream),
        np.random.default_rng(spike_stream),
    )
    n_maps = 2 if config.scenario == "aba" else 1
    centers = field_rng.uniform(15, config.length_cm - 15, (config.n_neurons, n_maps))
    shifts = field_rng.uniform(3, 9, (config.n_neurons, n_maps))
    preference = field_rng.choice([-1, 1], (config.n_neurons, n_maps))
    peaks = field_rng.uniform(20, 30, (config.n_neurons, n_maps))

    def rates_at(
        position: NDArray[np.float64], direction: int, state: int
    ) -> NDArray[np.float64]:
        center = centers[:, state] + direction * shifts[:, state]
        amplitude = peaks[:, state] * np.exp(0.65 * direction * preference[:, state])
        return 0.4 + amplitude * np.exp(
            -0.5 * ((position[:, None] - center) / config.field_width_cm) ** 2
        )

    positions: list[NDArray[np.float64]] = []
    directions: list[NDArray[np.int64]] = []
    velocities: list[NDArray[np.float64]] = []
    traversal_ids: list[NDArray[np.int64]] = []
    states: list[NDArray[np.int64]] = []
    boundaries = [0]
    for lap in range(config.n_traversals):
        sign = 1 if lap % 2 == 0 else -1
        length = config.length_cm
        if config.scenario == "late_reverse" and lap < config.n_traversals // 2:
            length /= 2
        samples = config.samples_per_traversal
        if (
            config.scenario == "barrier_sampling"
            and lap >= config.n_traversals // 2
            and sign == 1
        ):
            samples *= 2
        position = np.linspace(0, length, samples, endpoint=False)
        if sign == -1:
            position = length - position
        state = (
            int(config.n_traversals // 3 <= lap < 2 * config.n_traversals // 3)
            if n_maps == 2
            else 0
        )
        positions.append(position)
        directions.append(np.full(samples, sign, dtype=np.int64))
        velocities.append(np.full(samples, sign * length / (samples * config.dt)))
        traversal_ids.append(np.full(samples, lap, dtype=np.int64))
        states.append(np.full(samples, state, dtype=np.int64))
        boundaries.append(boundaries[-1] + samples)
    x = np.concatenate(positions)
    direction = np.concatenate(directions)
    velocity = np.concatenate(velocities)
    laps = np.concatenate(traversal_ids)
    path = np.concatenate(states)
    rate = np.empty((len(x), config.n_neurons))
    for state in range(n_maps):
        for sign in (-1, 1):
            selected = (path == state) & (direction == sign)
            rate[selected] = rates_at(x[selected], sign, state)
    counts = spike_rng.poisson(rate * config.dt).astype(np.int64)
    # Full constant-spanning cubic basis; fixed apparatus knots are known a priori.
    knots = np.r_[
        np.zeros(4),
        np.linspace(0, config.length_cm, config.n_interior_knots + 2)[1:-1],
        np.full(4, config.length_cm),
    ]
    grid = np.linspace(0, config.length_cm, config.n_grid)
    design = BSpline.design_matrix(x, knots, 3).toarray()
    grid_design = BSpline.design_matrix(grid, knots, 3).toarray()
    bins = np.floor(x / (config.length_cm / (config.n_grid - 1)) + 0.5).astype(np.int64)
    grid_rates = np.stack(
        [
            np.stack([rates_at(grid, sign, k) for sign in (-1, 1)], axis=2)
            for k in range(n_maps)
        ],
        axis=-1,
    )
    observations = DirectionalObservations(
        np.arange(len(x), dtype=float) * config.dt,
        np.column_stack([x, np.zeros(len(x))]),
        direction,
        velocity,
        laps,
        bins,
        counts,
        design,
        config.dt,
        f"horizontal-route-0-{config.length_cm:g}-cm-v1",
        "increasing x points east",
    )
    return DirectionalSession(
        config,
        observations,
        DirectionalTruth(path, grid_rates),
        np.column_stack([grid, np.zeros(len(grid))]),
        grid_design,
        boundaries[config.n_traversals // 2 + 1],
        boundaries[2 * config.n_traversals // 3 + 1],
        boundaries[config.n_traversals // 2] * config.dt
        if config.scenario == "barrier_sampling"
        else None,
    )
