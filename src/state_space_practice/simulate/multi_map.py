"""Small complex-geometry place-field experiments with separate evaluator truth.

Fields are localized geodesic bumps on physical nodes, independent of the
fitted spectral basis. No fit parameters or latent states are observations.
This module deliberately implements four mechanisms rather than a simulator
framework. ``neurospatial`` is needed only to build the known geometry/basis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from state_space_practice.graph_place_field import GraphBasis, build_graph_basis
from state_space_practice.utils import validate_int, validate_scalar

if TYPE_CHECKING:
    from neurospatial import Environment

Scenario = Literal["stable_coverage", "aba", "drift", "local_changes"]
SCENARIOS: tuple[Scenario, ...] = ("stable_coverage", "aba", "drift", "local_changes")


@dataclass(frozen=True)
class ScenarioConfig:
    scenario: Scenario = "aba"
    seed: int = 0
    n_neurons: int = 32
    n_time: int = 12000
    dt: float = 0.02
    rank: int = 24
    field_width_cm: float = 18.0
    peak_rate_hz: float = 22.0
    map_separation: float = 1.0
    move_every: int = 10

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {self.scenario}")
        for name in ("n_neurons", "n_time", "rank", "move_every"):
            validate_int(getattr(self, name), name, positive=True)
        validate_int(self.seed, "seed", nonnegative=True)
        for name in ("dt", "field_width_cm", "peak_rate_hz"):
            validate_scalar(getattr(self, name), name, positive=True)
        separation = validate_scalar(
            self.map_separation, "map_separation", nonnegative=True
        )
        if separation > 1:
            raise ValueError("map_separation must be in [0,1]")


@dataclass(frozen=True)
class ComplexGeometry:
    env: Environment
    basis: GraphBasis
    coordinates_cm: NDArray[np.float64]
    distances_cm: NDArray[np.float64]
    rarely_visited_nodes: NDArray[np.int64]
    unvisited_nodes: NDArray[np.int64]
    wall_pair: tuple[int, int]


def make_complex_geometry(rank: int = 24) -> ComplexGeometry:
    """10 cm physical grid: loop, branches and parallel paths across a wall.

    Coordinates, connectivity and domain are declared from the apparatus,
    independently of trajectories. Two accessible distal arm nodes are never
    visited; the preceding arm region is rare. No diagonal wall crossing.
    """
    from neurospatial import Environment

    mask = np.zeros((15, 10), dtype=bool)
    mask[2:11, 2] = True
    mask[2:11, 4] = True
    mask[2, 2:5] = mask[10, 2:5] = True
    mask[6, 4:9] = True
    mask[0:3, 2] = True
    mask[10:15, 4] = True
    edges = (np.arange(16, dtype=float) * 10, np.arange(11, dtype=float) * 10)
    env = Environment.from_grid_mask(
        mask, edges, connect_diagonal_neighbors=False, name="loop_wall_branches"
    )
    basis = build_graph_basis(env, rank=rank, laplacian_convention="inverse_distance")
    coords = np.asarray(env.bin_centers, dtype=float)
    graph = env.connectivity
    distances = np.asarray(
        nx.floyd_warshall_numpy(
            graph, nodelist=list(range(env.n_bins)), weight="distance"
        ),
        dtype=float,
    )
    rare = np.flatnonzero(coords[:, 0] >= 115).astype(np.int64)
    unvisited = np.flatnonzero(coords[:, 0] >= 135).astype(np.int64)
    first = int(np.argmin(np.linalg.norm(coords - [65, 25], axis=1)))
    second = int(np.argmin(np.linalg.norm(coords - [65, 45], axis=1)))
    return ComplexGeometry(
        env, basis, coords, distances, rare, unvisited, (first, second)
    )


@dataclass(frozen=True)
class SessionObservations:
    """Only measured inputs; design depends on known geometry and positions."""

    time: NDArray[np.float64]
    position: NDArray[np.float64]
    node_ids: NDArray[np.int64]
    spikes: NDArray[np.int64]
    design_matrix: NDArray[np.float64]
    dt: float


@dataclass(frozen=True)
class SessionTruth:
    """Evaluator-only fields/history. Shared state is undefined for drift/local changes."""

    base_rates: NDArray[np.float64]  # (G,N,2), compact physical fields
    states: NDArray[np.int64] | None
    mixing: NDArray[np.float64]  # (T,N), field-deformation fraction
    local_event_bins: NDArray[np.int64] | None

    def rates_at(
        self, node_ids: NDArray[np.int64], time_indices: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """On-demand realized rates ``(len(time_indices),N)``; no T*N*K tensor."""
        fields = self.base_rates[node_ids]
        fraction = self.mixing[time_indices]
        return np.exp(
            (1 - fraction) * np.log(fields[:, :, 0])
            + fraction * np.log(fields[:, :, 1])
        )

    def grid_rates_at(self, time_index: int) -> NDArray[np.float64]:
        fraction = self.mixing[time_index][None]
        return cast(
            NDArray[np.float64],
            np.exp(
                (1 - fraction) * np.log(self.base_rates[:, :, 0])
                + fraction * np.log(self.base_rates[:, :, 1])
            ),
        )


@dataclass(frozen=True)
class SimulatedSession:
    config: ScenarioConfig
    observations: SessionObservations
    truth: SessionTruth
    geometry: ComplexGeometry


def _trajectory(
    config: ScenarioConfig, geometry: ComplexGeometry, rng: np.random.Generator
) -> NDArray[np.int64]:
    coords = geometry.coordinates_cm
    allowed = np.setdiff1d(np.arange(len(coords)), geometry.unvisited_nodes)
    ordinary = np.setdiff1d(allowed, geometry.rarely_visited_nodes)
    graph = geometry.env.connectivity
    start = int(ordinary[0])
    walk = [start]
    # Waypoints and paths use only allowed edges. Coverage changes without
    # geometry changes; periodic broad probes preserve shared map support.
    while len(walk) * config.move_every < config.n_time:
        t = len(walk) * config.move_every
        probabilities = np.ones(len(ordinary))
        if config.scenario == "stable_coverage":
            preferred_y = 25 if t < config.n_time // 2 else 45
            probabilities *= np.where(coords[ordinary, 1] == preferred_y, 8.0, 0.3)
        destinations = ordinary
        if rng.random() < 0.02:
            destinations = allowed
            probabilities = np.ones(len(allowed))
        dest = int(rng.choice(destinations, p=probabilities / probabilities.sum()))
        route = nx.shortest_path(graph, walk[-1], dest, weight="distance")
        walk.extend(route[1:] if len(route) > 1 else route)
    return np.repeat(np.asarray(walk, dtype=np.int64), config.move_every)[
        : config.n_time
    ]


def simulate_multi_map_session(
    config: ScenarioConfig | None = None, *, geometry: ComplexGeometry | None = None
) -> SimulatedSession:
    """Generate one reproducible experiment; fitter inputs are ``.observations``.

    Independent deterministic streams govern fields, movement, spikes and local
    dynamics. All scenarios at the same seed share base fields and spike RNG;
    only stable_coverage changes trajectory sampling. Fields are generated by
    geodesic distance, never by model predictions or fitted coefficients.
    """
    config = ScenarioConfig() if config is None else config
    geometry = make_complex_geometry(config.rank) if geometry is None else geometry
    streams = [
        np.random.default_rng(s) for s in np.random.SeedSequence(config.seed).spawn(4)
    ]
    field_rng, movement_rng, spike_rng, dynamic_rng = streams
    nn, nt, ng = config.n_neurons, config.n_time, len(geometry.coordinates_cm)
    centers = field_rng.integers(0, ng, size=(nn, 2))
    secondary = field_rng.integers(0, ng, size=nn)
    peaks = config.peak_rate_hz * field_rng.uniform(0.7, 1.3, nn)
    fields = []
    for k in range(2):
        bump = np.exp(
            -0.5
            * (geometry.distances_cm[:, centers[:, k]] / config.field_width_cm) ** 2
        )
        other = np.exp(
            -0.5
            * (geometry.distances_cm[:, secondary] / (0.65 * config.field_width_cm))
            ** 2
        )
        fields.append(0.4 + peaks[None] * (bump + 0.25 * other))
    rates = np.stack(fields, axis=-1)
    rates[:, :, 1] = np.exp(
        (1 - config.map_separation) * np.log(rates[:, :, 0])
        + config.map_separation * np.log(rates[:, :, 1])
    )
    states: NDArray[np.int64] | None = None
    local_events: NDArray[np.int64] | None = None
    fraction = np.zeros((nt, nn))
    if config.scenario == "stable_coverage":
        states = np.zeros(nt, dtype=np.int64)
    elif config.scenario == "aba":
        states = np.zeros(nt, dtype=np.int64)
        states[int(0.30 * nt) : int(0.60 * nt)] = 1
        fraction[:] = states[:, None]
    elif config.scenario == "drift":
        fraction[:] = np.linspace(0, 1, nt)[:, None]
    else:
        local_events = dynamic_rng.integers(int(0.15 * nt), int(0.85 * nt), nn).astype(
            np.int64
        )
        # One small group shares a local event; most cells change asynchronously.
        local_events[: min(4, nn)] = int(0.45 * nt)
        affected = dynamic_rng.random(nn) < 0.6
        affected[: min(4, nn)] = True
        fraction[:] = (np.arange(nt)[:, None] >= local_events[None]) * affected[None]
    truth = SessionTruth(rates, states, fraction, local_events)
    nodes = _trajectory(config, geometry, movement_rng)
    spikes = np.empty((nt, nn), dtype=np.int64)
    # Chunking keeps realized rate storage bounded. RNG draws are in fixed
    # time/neuron order, so computational chunk size does not change the data.
    for start in range(0, nt, 256):
        indices = np.arange(start, min(start + 256, nt), dtype=np.int64)
        spikes[indices] = spike_rng.poisson(
            config.dt * truth.rates_at(nodes[indices], indices)
        )
    observations = SessionObservations(
        np.arange(nt, dtype=float) * config.dt,
        geometry.coordinates_cm[nodes],
        nodes,
        spikes,
        geometry.basis.eigvecs[nodes],
        config.dt,
    )
    return SimulatedSession(config, observations, truth, geometry)


def session_manifest(session: SimulatedSession) -> dict[str, Any]:
    """Compact geometry/support diagnostics suitable for saved experiment manifests."""
    obs, geom = session.observations, session.geometry
    exposure = np.bincount(obs.node_ids, minlength=len(geom.coordinates_cm)) * obs.dt
    a, b = geom.wall_pair
    return {
        "geometry": "loop_wall_branches_v1",
        "grid_spacing_cm": 10.0,
        "coordinates_cm": geom.coordinates_cm.tolist(),
        "edges": [[int(i), int(j)] for i, j in geom.env.connectivity.edges],
        "wall_pair": [a, b],
        "wall_euclidean_cm": float(
            np.linalg.norm(geom.coordinates_cm[a] - geom.coordinates_cm[b])
        ),
        "wall_geodesic_cm": float(geom.distances_cm[a, b]),
        "exposure_seconds": exposure.tolist(),
        "unvisited_nodes": np.flatnonzero(exposure == 0).tolist(),
        "rare_arm_nodes": geom.rarely_visited_nodes.tolist(),
        "observed_zero_count_entries": int(np.sum(obs.spikes == 0)),
        "shared_state_defined": session.truth.states is not None,
    }
