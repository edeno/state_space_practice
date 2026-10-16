"""Short physical mechanism experiments, separate from the matched scale fixture.

Gaussian/geodesic fields do not depend on fitted rank. Coordinate-keyed spike
draws and visit-specific streams preserve existing visits when the experiment is
extended. Truth is evaluator-only; fitters receive MeasuredVisits and geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.csgraph import shortest_path
from scipy.stats import gamma, poisson

SCENARIOS = (
    "static_directional",
    "return",
    "drift",
    "directional_learning",
    "gain",
    "local_independent",
    "local_grouped",
    "mixed",
    "coverage_only",
    "late_reverse",
    "registration_error",
    "shared_noise",
    "barrier_local",
    "barrier_sampling",
    "no_shared_support",
    "stationary_expanding",
    "markov_oracle",
    "markov_shared_noise",
    "balanced_return",
    "local_multiple",
    "local_history",
    "later_distinct_map",
    "sparse_coverage",
    "sparse_coverage_return",
)
# Several fields per neuron at uniform locations, with a lasting per-neuron
# propensity shared across maps and lognormal peak rates. Training visits
# cover only part of the ring.
SPARSE_SCENARIOS = ("sparse_coverage", "sparse_coverage_return")
MAX_SPARSE_FIELDS = 6


@dataclass(frozen=True)
class MechanismConfig:
    scenario: str = "return"
    seed: int = 1000
    n_neurons: int = 8
    n_visits: int = 7
    bins_per_visit: int = 600
    dt: float = 0.1
    spatial_rank: int = 6
    field_width_cm: float = 14.0
    peak_rate_hz: float = 18.0
    remap_fraction: float = 0.75
    strength: float = 1.0
    tracking_gap_seconds: float = 2.0
    observation_corruption: bool = True
    dwell_seconds: float = 60.0
    dwell_shape: float = 3.0
    direction_bias: float = 0.5
    drift_per_clock_cm: float = 0.9
    drift_clock: str = "elapsed"
    field_asymmetry: float = 0.0
    map_separation_scale: float = 1.0
    calendar_gap_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError("Unknown mechanism scenario")
        if (
            min(self.n_neurons, self.n_visits, self.bins_per_visit, self.spatial_rank)
            < 1
        ):
            raise ValueError("Positive experiment dimensions required")
        if self.n_neurons * self.n_visits * self.bins_per_visit > 2_000_000:
            raise ValueError(
                "Scientific reference exceeds its two-million-entry resident budget"
            )
        if (
            self.seed < 0
            or not np.isfinite(
                [
                    self.dt,
                    self.field_width_cm,
                    self.peak_rate_hz,
                    self.strength,
                    self.tracking_gap_seconds,
                ]
            ).all()
            or min(self.dt, self.field_width_cm, self.peak_rate_hz) <= 0
            or self.strength < 0
            or self.tracking_gap_seconds < 0
            or not 0 <= self.remap_fraction <= 1
            or not 0 <= self.direction_bias <= 1
            or not 0 <= self.map_separation_scale <= 1
            or min(self.dwell_seconds, self.dwell_shape) <= 0
            or not np.isfinite(self.calendar_gap_scale)
            or self.calendar_gap_scale <= 0
            or self.drift_clock not in ("elapsed", "experience")
            or not np.isfinite(
                [
                    self.dwell_seconds,
                    self.dwell_shape,
                    self.direction_bias,
                    self.drift_per_clock_cm,
                    self.field_asymmetry,
                ]
            ).all()
        ):
            raise ValueError("Finite physical parameters and probability required")


def coordinate_uniform(
    seed: int,
    visit: int,
    times: NDArray[Any],
    neurons: NDArray[Any],
    *,
    stream: int = 0,
) -> NDArray[np.float64]:
    t = np.asarray(times, dtype=np.uint64)[:, None]
    n = np.asarray(neurons, dtype=np.uint64)[None]
    key = (
        t * np.uint64(0x9E3779B97F4A7C15)
        + n * np.uint64(0xBF58476D1CE4E5B9)
        + np.uint64((seed + visit * 100003 + stream * 10000019) % 2**64)
    )
    key = (key ^ (key >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    key = (key ^ (key >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    key = key ^ (key >> np.uint64(31))
    return (key >> np.uint64(11)).astype(float) / 2**53


def coordinate_poisson(
    mu: NDArray[Any],
    seed: int,
    visit: int,
    *,
    start: int = 0,
    neurons: NDArray[Any] | None = None,
) -> NDArray[np.int64]:
    values = np.asarray(mu, float)
    units = np.arange(values.shape[1]) if neurons is None else neurons
    u = coordinate_uniform(
        seed, visit, np.arange(start, start + len(values)), units, stream=5
    )
    # scipy's ppf(0) convention is -1, whereas the count inverse starts at zero.
    return np.asarray(
        poisson.ppf(np.maximum(u, np.nextafter(0.0, 1.0)), values), dtype=np.int64
    )


@dataclass(frozen=True)
class MeasuredVisits:
    position: tuple[NDArray[np.float64], ...]
    spatial_design: tuple[NDArray[np.float64], ...]
    heading: tuple[NDArray[np.float64], ...]
    stationary: tuple[NDArray[np.bool_], ...]
    speed: tuple[NDArray[np.float64], ...]
    valid_behavior: tuple[NDArray[np.bool_], ...]
    counts: tuple[NDArray[np.float64], ...]
    masks: tuple[NDArray[np.bool_], ...]
    location_bins: tuple[NDArray[np.int64], ...]
    calendar_days: NDArray[np.float64]
    experience: NDArray[np.float64]
    grid_position: NDArray[np.float64]
    grid_design: NDArray[np.float64]
    spatial_precision: NDArray[np.float64]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class MechanismTruth:
    realized_rates: tuple[NDArray[np.float64], ...]
    states: tuple[NDArray[np.int64], ...] | None
    uncorrupted_counts: tuple[NDArray[np.int64], ...]
    clean_position: tuple[NDArray[np.float64], ...]
    grid_rates: tuple[NDArray[np.float64], ...]
    falsely_registered_neurons: tuple[int, ...]
    map_rates: tuple[NDArray[np.float64], ...]
    choice_probabilities: tuple[float, ...] = ()


@dataclass(frozen=True)
class MechanismExperiment:
    config: MechanismConfig
    observations: MeasuredVisits
    truth: MechanismTruth


def _ring_basis(arc: NDArray[Any], rank: int) -> NDArray[np.float64]:
    centers = np.arange(rank) * 120 / rank
    distance = np.abs(np.asarray(arc)[:, None] - centers[None])
    distance = np.minimum(distance, 120 - distance)
    rows = np.exp(-0.5 * (distance / (0.75 * 120 / rank)) ** 2)
    return cast(NDArray[np.float64], rows / rows.sum(1, keepdims=True))


def sparse_fields(
    seed: int, n_neurons: int, n_maps: int, remapped: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Field centers (cm) and peak rates (Hz), each (n_neurons, n_maps, MAX_SPARSE_FIELDS).

    Each neuron's propensity is Gamma(shape 1, mean 1) fields per map on the
    120 cm ring and is shared across maps. Field counts are Poisson in the
    propensity (at most ``MAX_SPARSE_FIELDS``), centers are uniform and peaks
    are lognormal with median 8 Hz and log-scale 0.6. Absent fields have zero
    peak. Neurons not in ``remapped`` keep their first-map fields in every map.
    """
    centers = np.zeros((n_neurons, n_maps, MAX_SPARSE_FIELDS))
    peaks = np.zeros_like(centers)
    for n in range(n_neurons):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 11, n]))
        propensity = rng.gamma(1.0, 1.0)
        for k in range(n_maps):
            count = min(int(rng.poisson(propensity)), MAX_SPARSE_FIELDS)
            location = rng.uniform(0, 120, MAX_SPARSE_FIELDS)
            peak = np.exp(rng.normal(np.log(8.0), 0.6, MAX_SPARSE_FIELDS))
            centers[n, k] = location
            peaks[n, k] = np.where(np.arange(MAX_SPARSE_FIELDS) < count, peak, 0.0)
        if not remapped[n]:
            centers[n, 1:], peaks[n, 1:] = centers[n, :1], peaks[n, :1]
    return centers, peaks


def local_suppression(seed: int, group: int, n_visits: int) -> NDArray[np.bool_]:
    """Per-visit field suppression for one neuron group, shape (n_visits,).

    A persistent two-state chain: the initial state is a fair coin and each
    later visit flips with a group-specific probability drawn from
    U(0.2, 0.6). Groups are independent and the schedule is not tied to the
    visit index, so population patterns recur only by chance. Prefixes are
    stable as ``n_visits`` grows.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9, group]))
    initial = rng.random() < 0.5
    flip_probability = rng.uniform(0.2, 0.6)
    flips = rng.random(n_visits) < flip_probability
    flips[0] = initial
    return cast(NDArray[np.bool_], np.cumsum(flips) % 2 == 1)


def _graph() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    xy = np.array(
        [
            [0, 0],
            [20, 0],
            [40, 0],
            [40, 20],
            [20, 20],
            [0, 20],
            [20, -20],
            [40, -20],
            [60, 0],
            [60, 20],
        ],
        float,
    )
    adjacency = np.zeros((10, 10))
    for a, b in (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 0),
        (1, 6),
        (6, 7),
        (7, 2),
        (2, 8),
        (8, 9),
        (9, 3),
    ):
        adjacency[a, b] = adjacency[b, a] = np.linalg.norm(xy[a] - xy[b])
    return xy, adjacency


def _walk(
    config: MechanismConfig,
    visit: int,
    xy: NDArray[Any] | None,
    adjacency: NDArray[Any] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 2, visit]))
    nt = config.bins_per_visit
    speed = np.zeros(nt)
    heading = np.zeros(nt)
    stationary = np.zeros(nt, bool)
    pause = 0
    if xy is None:
        restricted = config.scenario in (
            "coverage_only",
            "no_shared_support",
            "stationary_expanding",
            *SPARSE_SCENARIOS,
        )
        low, high = (
            (0.0, 55.0)
            if restricted and visit < 4
            else (70.0, 110.0)
            if config.scenario == "no_shared_support"
            else (0.0, 120.0)
        )
        arc = float(rng.uniform(low + 2, high - 2))
        direction = 1 if rng.random() < config.direction_bias else -1
        if config.scenario == "late_reverse":
            direction = 1 if visit < 4 else -1
        positions = np.zeros((nt, 2))
        design = np.zeros((nt, config.spatial_rank))
        coords = []
        for t in range(nt):
            if pause == 0 and rng.random() < (
                0.035 if config.scenario == "stationary_expanding" else 0.006
            ):
                pause = max(1, int(rng.uniform(1, 4.5) / config.dt))
            stationary[t] = pause > 0
            if pause:
                pause -= 1
            else:
                speed[t] = float(np.clip(rng.normal(20, 4), 8, 35))
                arc += direction * speed[t] * config.dt
                if high - low < 120:
                    if arc > high:
                        arc = 2 * high - arc
                        direction = -1
                    if arc < low:
                        arc = 2 * low - arc
                        direction = 1
                else:
                    arc %= 120
                    if (
                        config.scenario == "balanced_return"
                        and t % max(1, int(12 / config.dt)) == 0
                    ):
                        direction *= -1
                    elif config.scenario != "late_reverse" and rng.random() < 0.002:
                        direction *= -1
            angle = 2 * np.pi * arc / 120
            positions[t] = 120 / (2 * np.pi) * np.array([np.cos(angle), np.sin(angle)])
            heading[t] = angle + (np.pi / 2 if direction > 0 else -np.pi / 2)
            coords.append(arc)
        design[:] = _ring_basis(np.asarray(coords), config.spatial_rank)
    else:
        assert adjacency is not None
        positions = np.zeros((nt, 2))
        design = np.zeros((nt, len(xy)))
        source = int(rng.integers(len(xy)))
        destination = int(rng.choice(np.flatnonzero(adjacency[source])))
        distance = 0.0
        for t in range(nt):
            if pause == 0 and rng.random() < 0.006:
                pause = int(rng.integers(10, 45))
            stationary[t] = pause > 0
            if pause:
                pause -= 1
            else:
                speed[t] = float(np.clip(rng.normal(20, 4), 8, 35))
                distance += speed[t] * config.dt
                while distance >= adjacency[source, destination]:
                    distance -= adjacency[source, destination]
                    source = destination
                    destination = int(rng.choice(np.flatnonzero(adjacency[source])))
            fraction = distance / adjacency[source, destination]
            positions[t] = (1 - fraction) * xy[source] + fraction * xy[destination]
            heading[t] = np.arctan2(*(xy[destination] - xy[source])[::-1])
            design[t, source], design[t, destination] = 1 - fraction, fraction
    return positions, design, heading, speed, stationary


def simulate_mechanism(config: MechanismConfig) -> MechanismExperiment:
    """Generate a bounded physical experiment with evaluator-only truth.

    Visit-level returns and bin-wise Markov oracle states are different fixtures.
    Local field expression changes do not change observation masks. Pauses retain
    position coding. Incorrect identities remain observed unless their measured
    matching confidence is excluded in a separately declared sensitivity analysis.
    """
    nn, nt, nv = config.n_neurons, config.bins_per_visit, config.n_visits
    n_maps = 3 if config.scenario == "later_distinct_map" else 2
    graph_case = config.scenario in ("barrier_local", "barrier_sampling")
    xy, adjacency = _graph() if graph_case else (None, None)
    grid_arc = np.arange(64) * 120 / 64
    grid_position = (
        (
            120
            / (2 * np.pi)
            * np.c_[
                np.cos(2 * np.pi * grid_arc / 120), np.sin(2 * np.pi * grid_arc / 120)
            ]
        )
        if xy is None
        else xy
    )
    grid_design = (
        _ring_basis(grid_arc, config.spatial_rank) if xy is None else np.eye(len(xy))
    )
    b = grid_design.shape[1]
    if adjacency is None:
        lap = (
            np.diag(np.full(b, 2.0))
            - np.roll(np.eye(b), 1, axis=1)
            - np.roll(np.eye(b), -1, axis=1)
        )
    else:
        edge = (adjacency > 0).astype(float)
        lap = np.diag(edge.sum(1)) - edge
    precision = np.eye(b) + lap
    center_rows: list[Any] = []
    secondary_rows: list[Any] = []
    peak_rows: list[Any] = []
    preference_rows: list[Any] = []
    affected = []
    for n in range(nn):
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 1, n]))
        center_rows.append(
            rng.uniform(0, 120, n_maps)
            if xy is None
            else rng.integers(len(xy), size=n_maps)
        )
        secondary_rows.append(
            rng.uniform(0, 120) if xy is None else rng.integers(len(xy))
        )
        peak_rows.append(config.peak_rate_hz * rng.uniform(0.7, 1.2))
        preference_rows.append(rng.uniform(-np.pi, np.pi))
        affected.append(rng.random() < config.remap_fraction)
    sparse = config.scenario in SPARSE_SCENARIOS
    sparse_centers, sparse_peaks = sparse_fields(
        config.seed, nn, n_maps, np.asarray(affected)
    )
    if sparse:
        peak_rows = [1.0] * nn  # Per-field peaks carry the rate.
    centers = np.asarray(center_rows, dtype=float)
    secondary = np.asarray(secondary_rows, dtype=float)
    peaks = np.asarray(peak_rows, dtype=float)
    preferences = np.asarray(preference_rows, dtype=float)
    if graph_case and config.scenario == "barrier_local":
        centers[: min(2, nn), 0] = np.arange(min(2, nn)) + 1
    centers[~np.asarray(affected), 1] = centers[~np.asarray(affected), 0]
    if xy is None:
        delta = (centers[:, 1] - centers[:, 0] + 60) % 120 - 60
        centers[:, 1] = (centers[:, 0] + config.map_separation_scale * delta) % 120
    calendar_values = [0.0]
    for visit in range(1, nv):
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 7, visit]))
        calendar_values.append(
            calendar_values[-1]
            + config.calendar_gap_scale * float(rng.uniform(0.5, 2.5))
        )
    calendar = np.asarray(calendar_values, dtype=float)
    arrays: dict[str, list[Any]] = {
        key: []
        for key in (
            "position",
            "design",
            "heading",
            "speed",
            "stationary",
            "valid",
            "counts",
            "masks",
            "bins",
            "rates",
            "raw",
            "clean_position",
            "grid_rates",
            "states",
            "map_rates",
        )
    }
    has_population_state = config.scenario in (
        "later_distinct_map",
        "balanced_return",
        "return",
        "mixed",
        "registration_error",
        "markov_oracle",
        "markov_shared_noise",
        "static_directional",
        "coverage_only",
        "late_reverse",
        "stationary_expanding",
        *SPARSE_SCENARIOS,
        "no_shared_support",
    )
    falsely_registered = (
        tuple(range(min(2, nn))) if config.scenario == "registration_error" else ()
    )
    matching = np.ones((nv, nn)) * 0.995
    for visit in range(nv):
        current_adj = None if adjacency is None else adjacency.copy()
        if current_adj is not None and visit >= 2:
            current_adj[1, 2] = current_adj[2, 1] = 0
        pos, z, h, v, stationary = _walk(config, visit, xy, current_adj)
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 3, visit]))
        states = np.full(
            nt,
            visit % 2
            if config.scenario
            in (
                "return",
                "mixed",
                "registration_error",
                "later_distinct_map",
                "sparse_coverage_return",
            )
            else 0,
            dtype=np.int64,
        )
        if config.scenario == "later_distinct_map" and visit >= 6:
            states[:] = 2
        if config.scenario in ("markov_oracle", "markov_shared_noise"):
            states[0] = int(rng.integers(2))
            for t in range(1, nt):
                states[t] = states[t - 1] if rng.random() < 0.98 else 1 - states[t - 1]
        if config.scenario == "balanced_return":
            # Nongeometric shared dwells independent of motion. Long visits give
            # each template repeated physical coverage in both travel directions.
            first, state = 0, int(rng.integers(2))
            while first < nt:
                duration = max(
                    1,
                    int(
                        rng.gamma(
                            config.dwell_shape,
                            config.dwell_seconds / config.dwell_shape,
                        )
                        / config.dt
                    ),
                )
                states[first : first + duration] = state
                first += duration
                state = 1 - state
        shift = (
            config.strength
            * config.drift_per_clock_cm
            * (calendar[visit] if config.drift_clock == "elapsed" else visit)
            if config.scenario in ("drift", "mixed")
            else 0.0
        )
        contrast = 0.65 * config.strength
        if config.scenario == "directional_learning":
            contrast *= visit / (visit + 3)
        gain = np.full(
            nt,
            float(rng.normal(0, 0.45 * config.strength))
            if config.scenario == "gain"
            else 0.0,
        )
        if config.scenario in ("shared_noise", "markov_shared_noise"):
            gain[0] = rng.normal(0, 0.6 * config.strength)
            for t in range(1, nt):
                gain[t] = 0.97 * gain[t - 1] + rng.normal(
                    0, 0.6 * config.strength * np.sqrt(1 - 0.97**2)
                )

        def rates_at(
            points: NDArray[Any],
            head: NDArray[Any],
            paused: NDArray[Any],
            velocity: NDArray[Any],
            labels: NDArray[Any],
            *,
            is_grid: bool = False,
            shift: float = shift,
            current_adj: NDArray[Any] | None = current_adj,
            visit: int = visit,
            z: NDArray[Any] = z,
            contrast: float = contrast,
        ) -> NDArray[np.float64]:
            projection = np.cos(head[:, None] - preferences[None])
            if xy is None:
                arc = (
                    (np.arctan2(points[:, 1], points[:, 0]) % (2 * np.pi))
                    * 120
                    / (2 * np.pi)
                )
                center = centers[np.arange(nn)[None], labels[:, None]] + shift
                center = (
                    center
                    + 0.15 * config.field_width_cm * projection * (~paused)[:, None]
                )
                center = center + 0.25 * config.field_width_cm * paused[:, None]
                distance = np.abs(arc[:, None] - center) % 120
                distance = np.minimum(distance, 120 - distance)
                if sparse:
                    offset = center - centers[np.arange(nn)[None], labels[:, None]]
                    field = sparse_centers[np.arange(nn)[None], labels[:, None]]
                    gap = np.abs(arc[:, None, None] - field - offset[..., None]) % 120
                    gap = np.minimum(gap, 120 - gap)
                    sparse_bump = np.sum(
                        sparse_peaks[np.arange(nn)[None], labels[:, None]]
                        * np.exp(-0.5 * (gap / config.field_width_cm) ** 2),
                        axis=-1,
                    )
                secondary_distance = np.abs(arc[:, None] - secondary[None])
                secondary_distance = np.minimum(
                    secondary_distance, 120 - secondary_distance
                )
            else:
                assert current_adj is not None
                distances = shortest_path(adjacency, directed=False)
                # Exact geodesic distance from a point on its containing edge.
                rows = np.eye(len(xy)) if is_grid else z
                distance = np.full((len(points), nn), np.inf)
                secondary_distance = np.full_like(distance, np.inf)
                for node in range(len(xy)):
                    on_edge = rows[:, node] > 0
                    offset = np.linalg.norm(points - xy[node], axis=1)
                    location = centers[np.arange(nn)[None], labels[:, None]].astype(int)
                    distance[on_edge] = np.minimum(
                        distance[on_edge],
                        offset[on_edge, None] + distances[node, location[on_edge]],
                    )
                    secondary_distance[on_edge] = np.minimum(
                        secondary_distance[on_edge],
                        offset[on_edge, None]
                        + distances[node, secondary.astype(int)][None],
                    )
            expression = np.ones((len(points), nn))
            if config.scenario in (
                "local_independent",
                "local_grouped",
                "local_multiple",
                "local_history",
            ):
                for n in range(nn):
                    group = (
                        n
                        if config.scenario in ("local_independent", "local_multiple")
                        else n // 2
                    )
                    on = int(local_suppression(config.seed, group, visit + 1)[-1])
                    if config.scenario == "local_history":
                        on, duration = 0, 0
                        for prior_visit in range(visit + 1):
                            flip = coordinate_uniform(
                                config.seed,
                                prior_visit,
                                np.array([group]),
                                np.array([0]),
                                stream=78,
                            )[0, 0] < 0.35 * np.exp(-0.4 * duration)
                            on = 1 - on if flip else on
                            duration = 0 if flip else duration + 1
                    expression[:, n] = 1 - 0.75 * on
            if config.scenario == "barrier_local" and visit >= 2:
                expression[:, : min(2, nn)] = 0.4
            bump = (
                sparse_bump
                if sparse and xy is None
                else np.exp(-0.5 * (distance / config.field_width_cm) ** 2)
            )
            if xy is None and config.field_asymmetry:
                signed = (arc[:, None] - center + 60) % 120 - 60
                bump *= np.exp(
                    config.field_asymmetry * np.tanh(signed / config.field_width_cm)
                )
            other = (
                0.0
                if sparse
                else 0.15
                * np.exp(
                    -0.5 * (secondary_distance / (0.7 * config.field_width_cm)) ** 2
                )
            )
            if config.scenario in ("local_multiple", "local_history"):
                # Secondary fields have their own physical expression process;
                # suppressing one field does not mask the other or the neuron.
                secondary_on = np.array(
                    [
                        coordinate_uniform(
                            config.seed, visit, np.array([n]), np.array([0]), stream=79
                        )[0, 0]
                        > 0.5
                        for n in range(nn)
                    ]
                )
                other *= np.where(secondary_on, 0.25, 2.5)[None]
            direction = np.exp(contrast * projection * (~paused)[:, None])
            amplitude = np.where(paused, 0.6, 1.0)[:, None] * peaks[None]
            result = (
                0.15 + amplitude * direction * (expression * bump + other)
            ) * np.exp(0.2 * (velocity[:, None] - 20) / 10)
            return np.asarray(result, dtype=float)

        map_rates = np.stack(
            [
                rates_at(pos, h, stationary, v, np.full(nt, k, dtype=int))
                for k in range(n_maps)
            ],
            axis=-1,
        )
        rates = rates_at(pos, h, stationary, v, states) * np.exp(gain[:, None])
        sampling_mean = config.dt * rates
        if config.scenario in ("shared_noise", "markov_shared_noise"):
            u = coordinate_uniform(
                config.seed, visit, np.arange(nt), np.arange(nn), stream=6
            )
            sampling_mean *= gamma.ppf(
                np.maximum(u, np.nextafter(0.0, 1.0)), a=5.0, scale=0.2
            )
        raw = coordinate_poisson(sampling_mean, config.seed, visit)
        grid_rates = rates_at(
            grid_position,
            np.zeros(len(grid_position)),
            np.zeros(len(grid_position), bool),
            np.full(len(grid_position), 20.0),
            np.full(
                len(grid_position),
                2
                if config.scenario == "later_distinct_map" and visit >= 6
                else visit % 2
                if config.scenario
                in (
                    "return",
                    "mixed",
                    "registration_error",
                    "later_distinct_map",
                    "sparse_coverage_return",
                )
                else 0,
            ),
            is_grid=True,
        )
        availability = np.ones(nn, bool)
        valid = np.ones(nt, bool)
        if config.observation_corruption:
            corruption = np.random.default_rng(
                np.random.SeedSequence([config.seed, 4, visit])
            )
            availability = corruption.random(nn) > 0.12
            availability[0] = True
            gap_start = min(int(round(10 / config.dt)), nt // 2)
            valid[
                gap_start : gap_start
                + int(round(config.tracking_gap_seconds / config.dt))
            ] = False
            if gap_start + int(round(config.tracking_gap_seconds / config.dt)) < nt:
                valid[
                    gap_start + int(round(config.tracking_gap_seconds / config.dt))
                ] = False
        mask = np.broadcast_to(availability[None], (nt, nn)).copy() & valid[:, None]
        if config.observation_corruption:
            for n in range(nn):
                start = int(round((5 + n % 5 * 3) / config.dt))
                stop = start + int(round(1.5 / config.dt))
                mask[start:stop, n] = False
        observed = raw.astype(float)
        if falsely_registered and visit >= 5:
            observed[:, falsely_registered] = observed[
                :, tuple(reversed(falsely_registered))
            ]
            matching[visit, list(falsely_registered)] = 0.94
        observed[~mask] = np.nan
        clean = pos.copy()
        pos = np.where(valid[:, None], pos, np.nan)
        h = np.where(valid, h, np.nan)
        v = np.where(valid, v, np.nan)
        z = np.where(valid[:, None], z, 0)
        bins = np.argmin(
            np.linalg.norm(clean[:, None] - grid_position[None], axis=-1), axis=1
        ).astype(np.int64)
        for key, value in (
            ("position", pos),
            ("design", z),
            ("heading", h),
            ("speed", v),
            ("stationary", stationary),
            ("valid", valid),
            ("counts", observed),
            ("masks", mask),
            ("bins", bins),
            ("rates", rates),
            ("map_rates", map_rates),
            ("raw", raw),
            ("clean_position", clean),
            ("grid_rates", grid_rates),
            ("states", states),
        ):
            arrays[key].append(value)
    metadata = dict(
        neuron_ids=[f"registered-{n}" for n in range(nn)],
        visit_ids=[f"visit-{v}" for v in range(nv)],
        timestamps=[
            (
                datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=float(day))
            ).isoformat()
            for day in calendar
        ],
        bin_width_seconds=config.dt,
        generator_version="physical-mechanisms-v2-coverage-dwell-controls",
        geometry_version="ring-120cm-v1"
        if xy is None
        else "loop-branch-common-nodes-v1",
        basis_version=f"geometry-rank-{b}-v1",
        matching_confidence=matching.tolist(),
        geometry_epochs=[int(v >= 2) if graph_case else 0 for v in range(nv)],
        visit_features=[
            [int(v >= 2) if graph_case else 0, float(v)] for v in range(nv)
        ],
        direction_encoding="measured local travel heading; known pauses retain stationary coding",
        real_boundary_semantics="independent visits; no overnight discrete edge",
    )
    if config.scenario == "balanced_return":
        metadata["trial_blocks"] = [
            (np.arange(nt) // max(1, int(12 / config.dt))).tolist() for _ in range(nv)
        ]
        metadata["trial_semantics"] = (
            "Known 12-second travel-direction commands; context HMM stays continuous through their boundaries"
        )
    obs = MeasuredVisits(
        tuple(arrays["position"]),
        tuple(arrays["design"]),
        tuple(arrays["heading"]),
        tuple(arrays["stationary"]),
        tuple(arrays["speed"]),
        tuple(arrays["valid"]),
        tuple(arrays["counts"]),
        tuple(arrays["masks"]),
        tuple(arrays["bins"]),
        calendar,
        np.arange(nv, dtype=float),
        grid_position,
        grid_design,
        precision,
        metadata,
    )
    truth = MechanismTruth(
        tuple(arrays["rates"]),
        tuple(arrays["states"]) if has_population_state else None,
        tuple(arrays["raw"]),
        tuple(arrays["clean_position"]),
        tuple(arrays["grid_rates"]),
        falsely_registered,
        tuple(arrays["map_rates"]),
    )
    return MechanismExperiment(config, obs, truth)
