"""Small conditional transition fixtures with spatial and behavioral controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from state_space_practice.movement_condition import MovementConditionDesign
from state_space_practice.transition_covariates import (
    fit_reward_history_discount,
    lagged_reward_history,
)


@dataclass(frozen=True)
class TransitionObservations:
    """Fit-visible spatial design, spikes, candidate covariates and provenance."""

    design: NDArray[np.float64]
    spikes: NDArray[np.int64]
    covariates: NDArray[np.float64]
    names: tuple[str, ...]
    metadata: dict[str, Any]
    rewards: NDArray[np.float64]
    position: NDArray[np.float64]
    movement: NDArray[np.float64]


@dataclass(frozen=True)
class TransitionTruth:
    """Evaluator-only states (T,), hazard (T,), rates (T,N) and mechanism."""

    states: NDArray[np.int64]
    hazard: NDArray[np.float64]
    rates: NDArray[np.float64]
    mechanism: str


def simulate_transition_session(
    scenario: str,
    seed: int,
    *,
    n_time: int = 8000,
    n_neurons: int = 12,
    training_stop: int = 4000,
) -> tuple[TransitionObservations, TransitionTruth]:
    """Generate speed, encounter, history, null or coverage-only observations.

    Trajectories repeatedly cover three fixed positions in both directions,
    including genuine pauses. The generator has fixed spatial fields with
    observed directional and stationary modulation, all modeled by the fit.
    Encounter follows synthetic insertion by a known delay. Geometry stays
    fixed: this is an event-timing fixture, not a physical barrier experiment.
    Outcomes arrive at bin end and enter histories only in the following bin.
    """
    if scenario not in ("speed", "encounter", "history", "null", "coverage"):
        raise ValueError("Unknown transition scenario")
    if n_time < 100 or not 2 <= training_stop < n_time or n_neurons < 4:
        raise ValueError(
            "Use at least 100 bins, four neurons and a valid training split"
        )
    rng = np.random.default_rng(seed)
    position_index = np.resize(np.array([0, 0, 1, 2, 2, 2, 1, 0]), n_time)
    if scenario == "coverage":
        # Changed sampling occurs without any underlying shared map switch.
        position_index[n_time // 2 :] = np.resize(
            np.array([0, 0, 0, 1, 0, 0, 1, 2]), n_time - n_time // 2
        )
    position = position_index.astype(float) / 2
    movement = np.sign(np.r_[0, np.diff(position)])
    design = np.asarray(
        MovementConditionDesign(3, "increasing route coordinate").transform(
            np.eye(3)[position_index], movement
        )
    )
    ar = np.empty(n_time)
    ar[0] = rng.normal()
    for t in range(1, n_time):
        ar[t] = 0.97 * ar[t - 1] + np.sqrt(1 - 0.97**2) * rng.normal()
    # Positive speed-like sensor channel independent of the route sampling.
    speed = np.exp(0.35 * ar)
    insertion = np.zeros(n_time)
    encounter = np.zeros(n_time)
    barrier = np.zeros(n_time)
    starts = np.arange(20, n_time - 40, 50) + rng.integers(
        0, 10, size=len(np.arange(20, n_time - 40, 50))
    )
    for start in starts:
        insertion[start] = 1
        delay = int(rng.integers(5, 20))
        encounter[start + delay : start + delay + 3] = 1
        barrier[start : start + 30] = 1
    success = np.where((np.arange(n_time) // 250) % 2, 0.8, 0.2)
    rewards = (rng.random(n_time) < success).astype(float)
    discount = fit_reward_history_discount(rewards, training_stop)
    history = lagged_reward_history(rewards, discount=discount)
    raw = np.column_stack(
        [
            speed,
            insertion,
            encounter,
            history[:, 0],
            history[:, 1],
            barrier,
            np.cumsum((encounter > 0) & np.r_[True, encounter[:-1] == 0]),
            np.arange(n_time) * 0.1,
            np.r_[0.0, 1 - rewards[:-1]],
        ]
    )
    names = (
        "speed",
        "insertion",
        "encounter",
        "lagged_reward",
        "success_index",
        "barrier_present",
        "experience",
        "elapsed_time",
        "lagged_error",
    )
    linear = np.full(n_time, -3.0)
    standardized_speed = (speed - speed[:training_stop].mean()) / speed[
        :training_stop
    ].std()
    if scenario in ("speed", "encounter", "history"):
        linear += 0.8 * standardized_speed
    if scenario == "encounter":
        linear += 1.5 * encounter
    if scenario == "history":
        # A declared past-only index effect; no truth claim about animal belief.
        true_history = lagged_reward_history(rewards, discount=0.98)[:, 1]
        linear += 4 * (true_history - 0.5)
    hazard = 1 / (1 + np.exp(-linear))
    states = np.zeros(n_time, dtype=np.int64)
    switches = rng.random(n_time) < hazard
    if scenario == "coverage":
        hazard[:] = 0
    else:
        for t in range(1, n_time):
            states[t] = states[t - 1] ^ switches[t]
    rates = np.empty((n_time, n_neurons))
    for n in range(n_neurons):
        center = (n % 3) / 2
        localized = 0.5 + np.exp(-((position - center) ** 2) / (2 * 0.35**2))
        map_gain = np.where(states == n % 2, 32.0, 1.5)
        rate = (
            localized
            * map_gain
            * np.exp(
                0.15 * ((n % 3) - 1) * movement + 0.1 * (-1) ** n * (movement == 0)
            )
        )
        rates[:, n] = rate
    spikes = rng.poisson(0.1 * rates).astype(np.int64)
    definitions = []
    for name in names:
        definitions.append(
            dict(
                name=name,
                units="seconds" if name == "elapsed_time" else "dimensionless",
                encoding="binary"
                if name
                in (
                    "insertion",
                    "encounter",
                    "lagged_reward",
                    "lagged_error",
                    "barrier_present",
                )
                else "continuous",
                timestamp="destination-bin start",
                availability="outcome from previous bin"
                if name in ("lagged_reward", "lagged_error", "success_index")
                else "synthetic sensor available at bin start",
            )
        )
    metadata = dict(
        dt=0.1,
        seed=seed,
        training_stop=training_stop,
        behavior_discount=discount,
        candidates=definitions,
        startup_movement="observed synthetic pause",
        limits="Synthetic event flags do not alter geometry; speed-like sensor is not route displacement speed; success index is a behavior-only proxy",
    )
    return TransitionObservations(
        design, spikes, raw, names, metadata, rewards, position, movement
    ), TransitionTruth(states, hazard, rates, scenario)
