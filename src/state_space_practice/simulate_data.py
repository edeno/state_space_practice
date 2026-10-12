from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from state_space_practice.place_field_model import build_2d_spline_basis
from state_space_practice.utils import validate_int, validate_scalar


class EdenBrownJumpSimulation(NamedTuple):
    """Output of :func:`simulate_eden_brown_2004_jump`."""

    time: np.ndarray
    position: np.ndarray
    spike_indicator: np.ndarray
    dt: float
    true_params1: np.ndarray
    true_params2: np.ndarray


class EdenBrownLinearSimulation(NamedTuple):
    """Output of :func:`simulate_eden_brown_2004_linear`."""

    time: np.ndarray
    position: np.ndarray
    spike_indicator: np.ndarray
    dt: float
    true_params: np.ndarray


def receptive_field_model(position: ArrayLike, params: np.ndarray) -> np.ndarray:
    if params.ndim == 1:
        params = params[None]
    log_max_rate, place_field_center, scale = params.T
    result: np.ndarray = np.exp(
        log_max_rate - (position - place_field_center) ** 2 / (2 * scale**2)
    )
    return result


def _eden_brown_2004_base(
    dt: float = 0.020,
    total_time: float = 8000.0,
    speed: float = 125.0,
    track_length: float = 300.0,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Shared setup for Eden & Brown 2004 simulations."""
    n_total_steps = int(total_time / dt)
    time = np.arange(0, total_time, dt)

    run1 = np.arange(0, track_length, speed * dt)
    run2 = np.arange(track_length, 0, -speed * dt)
    run = np.concatenate((run1, run2))

    position = np.concatenate([run] * int(np.ceil(n_total_steps / run.shape[0])))
    position = position[:n_total_steps]

    true_params1 = np.array([np.log(10.0), 250.0, np.sqrt(12.0)])
    true_params2 = np.array([np.log(30.0), 150.0, np.sqrt(20.0)])

    return time, position, n_total_steps, true_params1, true_params2


def _resolve_rng(
    rng: np.random.Generator | None, seed: int | None
) -> np.random.Generator:
    """The generator to draw from: ``rng`` if given, else one seeded by ``seed``."""
    if rng is not None:
        if seed is not None:
            raise ValueError("Pass either rng or seed, not both.")
        return rng
    return np.random.default_rng(seed)


def simulate_eden_brown_2004_jump(
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> EdenBrownJumpSimulation:
    """Simulate a 1D place cell whose field jumps halfway through the session.

    Eden et al. (2004) setup: 8000 s of back-and-forth runs on a 300 cm track
    at 125 cm/s, 20 ms bins; the Gaussian receptive field switches from
    ``true_params1`` to ``true_params2`` at the midpoint.

    Parameters
    ----------
    rng : numpy.random.Generator or None, optional
        Generator for the Poisson spike draws.
    seed : int or None, optional
        Seed for a fresh generator when ``rng`` is None. With both None
        (the default) the spikes are nondeterministic (fresh OS entropy);
        pass ``seed`` (or a seeded ``rng``) for a reproducible realization.

    Returns
    -------
    EdenBrownJumpSimulation
    """
    rng = _resolve_rng(rng, seed)
    dt = 0.020
    time, position, _, true_params1, true_params2 = _eden_brown_2004_base(dt=dt)

    true_rate1 = receptive_field_model(position[: position.shape[0] // 2], true_params1)
    true_rate2 = receptive_field_model(position[position.shape[0] // 2 :], true_params2)
    true_rate = np.concatenate((true_rate1, true_rate2))
    spike_indicator = rng.poisson(true_rate * dt)

    return EdenBrownJumpSimulation(
        time, position, spike_indicator, dt, true_params1, true_params2
    )


def simulate_eden_brown_2004_linear(
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> EdenBrownLinearSimulation:
    """Simulate a 1D place cell whose field drifts linearly over the session.

    Same track and timing as :func:`simulate_eden_brown_2004_jump`, with the
    receptive-field parameters interpolated linearly from ``true_params1`` to
    ``true_params2``.

    Parameters
    ----------
    rng : numpy.random.Generator or None, optional
        Generator for the Poisson spike draws.
    seed : int or None, optional
        Seed for a fresh generator when ``rng`` is None. With both None
        (the default) the spikes are nondeterministic (fresh OS entropy);
        pass ``seed`` (or a seeded ``rng``) for a reproducible realization.

    Returns
    -------
    EdenBrownLinearSimulation
    """
    rng = _resolve_rng(rng, seed)
    dt = 0.020
    time, position, n_total_steps, true_params1, true_params2 = _eden_brown_2004_base(
        dt=dt
    )

    # Interpolate between true_params1 and true_params2
    true_params = np.linspace(true_params1, true_params2, n_total_steps)
    log_max_rate, place_field_center, scale = true_params.T
    true_rate = np.exp(
        log_max_rate - (position - place_field_center) ** 2 / (2 * scale**2)
    )
    spike_indicator = rng.poisson(true_rate * dt)

    return EdenBrownLinearSimulation(time, position, spike_indicator, dt, true_params)


def _lawnmower_trajectory(
    n_time: int, dt: float, arena_size: float, speed: float, rng: np.random.Generator
) -> np.ndarray:
    """Sweeping trajectory with the original single jitter draw and draw order."""
    step_size = speed * dt
    steps_per_row = int(np.ceil(arena_size / step_size))
    row_spacing = 5.0
    n_rows = int(np.ceil(arena_size / row_spacing))
    y_levels = np.linspace(0, arena_size, n_rows)
    x_forward = np.linspace(0, arena_size, steps_per_row)
    x_reverse = x_forward[::-1]
    row_indices = np.arange(n_rows)
    all_x = np.where(
        (row_indices % 2 == 0)[:, None], x_forward[None, :], x_reverse[None, :]
    ).ravel()
    all_y = np.repeat(y_levels, steps_per_row)
    n_sweep = len(all_x)
    n_tiles = int(np.ceil(n_time / n_sweep))
    tiled_x = np.tile(all_x, n_tiles)[:n_time]
    tiled_y = np.tile(all_y, n_tiles)[:n_time]
    noise = rng.normal(0, step_size * 0.5, (n_time, 2))
    position = np.column_stack([tiled_x, tiled_y]) + noise
    return np.clip(position, 0, arena_size)


def gaussian_place_field_rate(
    position: np.ndarray,
    centers: np.ndarray,
    peak_rate: float,
    background_rate: float,
    place_field_sigma: float,
) -> np.ndarray:
    """Gaussian rates in Hz, shape (n_points,n_neurons); coordinates are (x,y)."""
    position, centers = (
        np.asarray(position, dtype=float),
        np.asarray(centers, dtype=float),
    )
    peak_rate = validate_scalar(peak_rate, "peak_rate", positive=True)
    background_rate = validate_scalar(
        background_rate, "background_rate", nonnegative=True
    )
    place_field_sigma = validate_scalar(
        place_field_sigma, "place_field_sigma", positive=True
    )
    if (
        position.ndim != 2
        or centers.ndim != 2
        or position.shape[1] != 2
        or centers.shape[1] != 2
    ):
        raise ValueError("position and centers must have shapes (T,2) and (N,2)")
    if (
        not np.all(np.isfinite(position))
        or not np.all(np.isfinite(centers))
        or peak_rate < background_rate
    ):
        raise ValueError("Coordinates must be finite and peak_rate >= background_rate")
    distances = np.sum((position[:, None] - centers[None]) ** 2, axis=-1)
    result: np.ndarray = background_rate + (peak_rate - background_rate) * np.exp(
        -distances / (2 * place_field_sigma**2)
    )
    return result


def simulate_multi_map_session(
    n_neurons: int = 8,
    n_maps: int = 2,
    total_time: float = 300.0,
    dt: float = 0.02,
    arena_size: float = 80.0,
    speed: float = 20.0,
    peak_rate: float = 30.0,
    background_rate: float = 1.0,
    place_field_sigma: float = 10.0,
    dwell_time: float = 20.0,
    map_separation: float = 1.0,
    n_interior_knots: int = 4,
    transition_covariate: np.ndarray | None = None,
    transition_gain: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Population spikes from Gaussian fields selected by a shared Markov map.

    Map 0 centers are uniform in the arena. Other centers interpolate toward
    independent centers by map_separation in [0,1]; zero makes maps identical.
    A transition into bin t switches uniformly to another map with hazard
    min(dt/dwell_time * exp(transition_gain * covariate[t]),0.5). The caller
    standardizes the optional covariate (T,). K=1 never switches.

    Returns time (T,), position (T,2), spikes (T,N), states (T,), true_rate
    (T,N) in Hz, centers (N,2,K), transition_matrix (K,K) at zero covariate,
    transition_hazard (T,), transition_matrix_is_constant, design_matrix
    (T,B), basis_info, and dt. States, centers and true_rate are evaluator
    truth; pass only design_matrix and spikes to fitting. The full-session
    spline design is a convenience fixture; build a training-only basis for
    held-out benchmarks. This simple arena differs from the graph scenarios
    in simulate.multi_map, whose observations and truth are separate objects.
    """
    n_neurons = validate_int(n_neurons, "n_neurons", positive=True)
    n_maps = validate_int(n_maps, "n_maps", positive=True)
    n_interior_knots = validate_int(n_interior_knots, "n_interior_knots", positive=True)
    dt = validate_scalar(dt, "dt", positive=True)
    total_time = validate_scalar(total_time, "total_time", positive=True)
    arena_size = validate_scalar(arena_size, "arena_size", positive=True)
    speed = validate_scalar(speed, "speed", positive=True)
    dwell_time = validate_scalar(dwell_time, "dwell_time", positive=True)
    place_field_sigma = validate_scalar(
        place_field_sigma, "place_field_sigma", positive=True
    )
    peak_rate = validate_scalar(peak_rate, "peak_rate", positive=True)
    background_rate = validate_scalar(
        background_rate, "background_rate", nonnegative=True
    )
    map_separation = validate_scalar(map_separation, "map_separation", nonnegative=True)
    transition_gain = validate_scalar(transition_gain, "transition_gain")
    n_time = int(total_time / dt)
    if (
        n_time < 2
        or map_separation > 1
        or arena_size <= 2 * place_field_sigma
        or peak_rate < background_rate
    ):
        raise ValueError(
            "Require at least two bins, separation <= 1, arena > 2*sigma, and peak >= background"
        )
    covariate = (
        np.zeros(n_time)
        if transition_covariate is None
        else np.asarray(transition_covariate, dtype=float)
    )
    if covariate.shape != (n_time,) or not np.all(np.isfinite(covariate)):
        raise ValueError("transition_covariate must be finite with shape (T,)")
    rng = np.random.default_rng(42) if rng is None else rng
    position = _lawnmower_trajectory(n_time, dt, arena_size, speed, rng)
    base = rng.uniform(
        place_field_sigma, arena_size - place_field_sigma, (n_neurons, 2)
    )
    alternate = rng.uniform(
        place_field_sigma, arena_size - place_field_sigma, (n_neurons, 2, n_maps)
    )
    centers = base[:, :, None] + map_separation * (alternate - base[:, :, None])
    centers[:, :, 0] = base
    # Work in log hazard to avoid overflow under extreme supplied covariates.
    hazard = np.exp(
        np.minimum(np.log(dt / dwell_time) + transition_gain * covariate, np.log(0.5))
    )
    if n_maps == 1:
        hazard[:] = 0
    states = np.empty(n_time, dtype=int)
    states[0] = rng.integers(n_maps)
    switch = rng.random(n_time) < hazard
    offsets = rng.integers(1, max(n_maps, 2), n_time)
    for t in range(1, n_time):
        states[t] = (
            (states[t - 1] + offsets[t]) % n_maps if switch[t] else states[t - 1]
        )
    true_rate = np.empty((n_time, n_neurons))
    for k in range(n_maps):
        selected = states == k
        true_rate[selected] = gaussian_place_field_rate(
            position[selected],
            centers[:, :, k],
            peak_rate,
            background_rate,
            place_field_sigma,
        )
    spikes = rng.poisson(true_rate * dt)
    design, basis_info = build_2d_spline_basis(position, n_interior_knots)
    h = min(dt / dwell_time, 0.5)
    transitions = (
        np.ones((1, 1)) if n_maps == 1 else np.full((n_maps, n_maps), h / (n_maps - 1))
    )
    if n_maps > 1:
        np.fill_diagonal(transitions, 1 - h)
    return {
        "time": np.arange(n_time) * dt,
        "position": position,
        "spikes": spikes,
        "states": states,
        "true_rate": true_rate,
        "centers": centers,
        "transition_matrix": transitions,
        "transition_hazard": hazard,
        "transition_matrix_is_constant": transition_covariate is None
        or transition_gain == 0
        or n_maps == 1,
        "design_matrix": design,
        "basis_info": basis_info,
        "dt": dt,
    }


def simulate_2d_moving_place_field(
    total_time: float = 600.0,
    dt: float = 0.004,
    arena_size: float = 100.0,
    speed: float = 20.0,
    peak_rate: float = 30.0,
    background_rate: float = 1.0,
    place_field_sigma: float = 12.0,
    drift_speed: float = 0.02,
    n_interior_knots: int = 5,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Simulate a neuron with a 2D place field that drifts over time.

    The animal runs a lawnmower trajectory in a square arena. The neuron's
    place field center moves linearly from one location to another over
    the session. The design matrix uses the same ``build_2d_spline_basis``
    as ``PlaceFieldModel``, so the basis is directly comparable.

    Parameters
    ----------
    total_time : float
        Duration in seconds.
    dt : float
        Time bin width in seconds.
    arena_size : float
        Side length of square arena in cm.
    speed : float
        Animal speed in cm/s.
    peak_rate : float
        Peak in-field firing rate in Hz (typical CA1: 10-40 Hz).
    background_rate : float
        Out-of-field baseline firing rate in Hz (typical CA1: 0.5-2 Hz).
    place_field_sigma : float
        Place field width (std dev) in cm (typical CA1 open field: 10-15 cm).
    drift_speed : float
        Place field center drift in cm/s.
    n_interior_knots : int
        Number of interior B-spline knots per spatial dimension.
        Total basis functions = (n_interior_knots + 3)^2.
    rng : numpy.random.Generator or None
        Random number generator.

    Returns
    -------
    dict with keys:
        time : (n_time,) array
        position : (n_time, 2) array — animal x, y position
        spikes : (n_time,) int array — spike counts per bin
        true_rate : (n_time,) array — true firing rate in Hz
        true_center : (n_time, 2) array — true place field center over time
        design_matrix : (n_time, n_basis) array — 2D spline basis evaluated at position
        basis_info : dict — spline basis specification (same format as PlaceFieldModel)
        dt : float
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_time = int(total_time / dt)
    time = np.arange(n_time) * dt

    position = _lawnmower_trajectory(n_time, dt, arena_size, speed, rng)

    # --- Drifting place field center ---
    total_drift = drift_speed * total_time
    start_center = np.array([arena_size * 0.35, arena_size * 0.35])
    drift_direction = np.array([1.0, 0.5])
    drift_direction = drift_direction / np.linalg.norm(drift_direction)
    end_center = start_center + drift_direction * total_drift

    # Clip to stay within arena (with margin)
    margin = place_field_sigma
    end_center = np.clip(end_center, margin, arena_size - margin)

    true_center = np.linspace(start_center, end_center, n_time)

    # --- True firing rate from 2D Gaussian place field + background ---
    dist_sq = np.sum((position - true_center) ** 2, axis=1)
    true_rate = background_rate + (peak_rate - background_rate) * np.exp(
        -dist_sq / (2 * place_field_sigma**2)
    )

    # --- Build design matrix from 2D spline basis ---
    # Uses the same build_2d_spline_basis as PlaceFieldModel, so the basis
    # is directly comparable between simulation and model fitting.
    design_matrix, basis_info = build_2d_spline_basis(
        position, n_interior_knots=n_interior_knots
    )

    # --- Generate spikes ---
    spikes = rng.poisson(true_rate * dt)

    return {
        "time": time,
        "position": position,
        "spikes": spikes,
        "true_rate": true_rate,
        "true_center": true_center,
        "design_matrix": design_matrix,
        "basis_info": basis_info,
        "dt": dt,
    }
