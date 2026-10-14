"""Replayable physical graph counts, with compact trajectories and no dense truth.

Gaussian geodesic fields are independent of the fitted local design rank. The
common node registry contains near but wall-separated paths, loops, a bottleneck,
a rare arm, and a disconnected component. Missing cells remain distinct from
observed silent fields. All count draws are keyed by visit/time/registered cell.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.csgraph import shortest_path

from state_space_practice.recordings import CountBlock
from state_space_practice.simulate.chronic_multi_map import ChronicMultiMapRecording
from state_space_practice.simulate.recurrence_mechanisms import coordinate_uniform


class PhysicalChronicRecording(ChronicMultiMapRecording):
    """Indexed local design with measured forward/reverse/stationary conditions.

    A stationary shared map, map-specific center drift, and independent local
    changes are explicit alternative mechanisms. Grid resolution is physical;
    changing fitted rank never changes the simulated fields or spike draws.
    """

    def __init__(
        self,
        *,
        n_neurons: int = 8,
        n_basis: int = 64,
        n_grid: int = 1000,
        n_maps: int = 2,
        lengths: tuple[int, ...] = (1000,) * 8,
        dt: float = 0.02,
        seed: int = 2000,
        dropout: bool = True,
        mechanism: str = "return",
        width_cm: float = 14.0,
        drift_cm_per_day: float = 0.5,
        map_separation: float = 0.75,
        noisy: bool = False,
        day_gap: float = 1.0,
    ):
        if (
            min(n_neurons, n_basis, n_grid, n_maps, *lengths) < 1
            or dt <= 0
            or n_grid < 30
            or (n_basis - 1) % 3
            or width_cm <= 0
        ):
            raise ValueError(
                "Positive physical axes; basis = 1 + 3 * spatial rank required"
            )
        if mechanism not in (
            "stationary",
            "return",
            "drift",
            "local",
            "mixed",
            "registration_null",
        ):
            raise ValueError("Unknown physical mechanism")
        self.n_neurons, self.n_basis, self.n_covariates = n_neurons, n_basis, 0
        self.n_maps, self.lengths, self.dt, self.seed, self.dropout = (
            n_maps,
            lengths,
            dt,
            seed,
            dropout,
        )
        (
            self.mechanism,
            self.width_cm,
            self.drift_cm_per_day,
            self.map_separation,
            self.noisy,
        ) = mechanism, width_cm, drift_cm_per_day, map_separation, noisy
        # Vertically adjacent paths cannot cross the wall except at their endpoints.
        self.junctions = np.array(
            [
                [0, 0],
                [60, 0],
                [60, 6],
                [0, 6],
                [120, 0],
                [120, 60],
                [60, 60],
                [60, 100],
                [180, 60],
                [180, 100],
                [260, 0],
                [300, 0],
            ],
            float,
        )
        self.edges = np.array(
            [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (1, 4),
                (4, 5),
                (5, 6),
                (6, 2),
                (6, 7),
                (5, 8),
                (8, 9),
                (9, 5),
                (10, 11),
            ],
            int,
        )
        edge_lengths = np.linalg.norm(
            self.junctions[self.edges[:, 0]] - self.junctions[self.edges[:, 1]], axis=1
        )
        self.edge_lengths = edge_lengths
        adjacency = np.zeros((len(self.junctions), len(self.junctions)))
        for (a, b), length in zip(self.edges, edge_lengths, strict=True):
            adjacency[a, b] = adjacency[b, a] = length
        self.junction_distances = shortest_path(adjacency, directed=False)
        allocation = np.maximum(
            2, np.floor(n_grid * edge_lengths / edge_lengths.sum()).astype(int)
        )
        while allocation.sum() < n_grid:
            allocation[
                int(np.argmax(n_grid * edge_lengths / edge_lengths.sum() - allocation))
            ] += 1
        while allocation.sum() > n_grid:
            allocation[
                int(np.argmax(allocation - n_grid * edge_lengths / edge_lengths.sum()))
            ] -= 1
        self.edge_offsets = np.r_[0, np.cumsum(allocation)]
        self.node_edge = np.repeat(np.arange(len(self.edges)), allocation)
        self.node_fraction = np.concatenate(
            [(np.arange(n) + 0.5) / n for n in allocation]
        )
        endpoints = self.junctions[self.edges[self.node_edge]]
        self.grid_position = endpoints[:, 0] + self.node_fraction[:, None] * (
            endpoints[:, 1] - endpoints[:, 0]
        )
        self.n_grid = n_grid
        # Prefix-stable centers/parameters; n_neurons and n_maps cannot advance RNG.
        ids = np.r_[np.arange(n_neurons), np.arange(n_neurons) + 1_000_000]
        centers = coordinate_uniform(seed, 0, np.arange(n_maps), ids, stream=20).T
        self.centers = (centers * n_grid).astype(int)
        remaps = (
            coordinate_uniform(seed, 0, np.arange(n_maps), ids, stream=21).T
            < map_separation
        )
        self.centers = np.where(remaps, self.centers, self.centers[:, [0]])
        self.second_centers = (
            coordinate_uniform(seed, 0, np.arange(n_maps), ids, stream=22).T * n_grid
        ).astype(int)
        self.peaks = (
            4 + 14 * coordinate_uniform(seed, 0, np.array([0]), ids, stream=23)[0]
        )
        self.directional = 0.7 * (
            2 * coordinate_uniform(seed, 0, np.array([0]), ids, stream=24)[0] - 1
        )
        self.calendar_days = np.arange(len(lengths)) * day_gap
        self.indices = []
        self.states = []
        for visit, length in enumerate(lengths):
            index, state = self._trajectory(visit, length, allocation)
            self.indices.append(index)
            self.states.append(state)
        spatial_rank = (n_basis - 1) // 3
        anchors = np.linspace(0, n_grid - 1, spatial_rank, dtype=int)
        distances = self._distances(np.arange(n_grid), anchors)
        spatial = np.exp(
            -0.5 * (distances / max(width_cm, edge_lengths.sum() / spatial_rank)) ** 2
        )
        self._grid = np.zeros((3 * n_grid, n_basis))
        for direction in range(3):
            self._grid[direction * n_grid : (direction + 1) * n_grid, 0] = 1
            self._grid[
                direction * n_grid : (direction + 1) * n_grid,
                1 + direction * spatial_rank : 1 + (direction + 1) * spatial_rank,
            ] = spatial
        self.metadata = dict(
            generator_version="physical-chronic-v3-independent-false-match",
            neuron_ids=[f"unit-{n}" for n in range(n_neurons)],
            basis_version=f"geodesic-local-{n_basis}-v1",
            geometry_version=f"rooms-walls-{n_grid}-v1",
            visit_ids=[f"visit-{v}" for v in range(len(lengths))],
            timestamps=[
                (
                    datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=float(d))
                ).isoformat()
                for d in self.calendar_days
            ],
            row_position=np.tile(np.arange(n_grid), 3).tolist(),
            row_condition=np.repeat(
                ["forward", "reverse", "stationary"], n_grid
            ).tolist(),
            dt=dt,
            seed=seed,
            n_maps=n_maps,
            mechanism=mechanism,
            dropout=dropout,
            width_cm=width_cm,
            day_gap=day_gap,
            drift_cm_per_day=drift_cm_per_day,
            map_separation=map_separation,
            noisy=noisy,
            edges=self.edges.tolist(),
            junctions=self.junctions.tolist(),
            registration="exact declared union with dropout",
        )
        self.fingerprint = hashlib.sha256(
            json.dumps(
                dict(metadata=self.metadata, lengths=lengths), sort_keys=True
            ).encode()
        ).hexdigest()

    def _distances(
        self, locations: NDArray[Any], centers: NDArray[Any]
    ) -> NDArray[np.float64]:
        le = self.node_edge[locations]
        ce = self.node_edge[centers]
        lf = self.node_fraction[locations] * self.edge_lengths[le]
        cf = self.node_fraction[centers] * self.edge_lengths[ce]
        # Broadcastable pair axes; direct same-edge distance beats endpoint detours.
        distance = np.where(
            le[:, None] == ce[None, :], np.abs(lf[:, None] - cf[None, :]), np.inf
        )
        for a in range(2):
            for b in range(2):
                left = lf if a == 0 else self.edge_lengths[le] - lf
                right = cf if b == 0 else self.edge_lengths[ce] - cf
                route = (
                    left[:, None]
                    + self.junction_distances[
                        self.edges[le, a][:, None], self.edges[ce, b][None, :]
                    ]
                    + right[None, :]
                )
                distance = np.minimum(distance, route)
        return distance

    def _trajectory(
        self, visit: int, length: int, allocation: NDArray[Any]
    ) -> tuple[NDArray[np.int32], NDArray[np.int8]]:
        rng = np.random.default_rng(self.seed + visit * 100003)
        out = np.empty(length, np.int32)
        states = np.empty(length, np.int8)
        edge = 0
        fraction = 0.5
        direction = 1
        pause = 0
        state = visit % self.n_maps
        next_switch = int(rng.gamma(3, 30) / self.dt) + 1  # non-geometric dwell
        for t in range(length):
            if t >= next_switch:
                state = (state + 1) % self.n_maps
                next_switch = t + max(1, int(rng.gamma(3, 30) / self.dt))
            if pause:
                pause -= 1
                condition = 2
            else:
                fraction += direction * 22 * self.dt / self.edge_lengths[edge]
                condition = int(direction < 0)
                if fraction <= 0 or fraction >= 1:
                    junction = self.edges[edge, int(fraction >= 1)]
                    candidates = np.flatnonzero((self.edges == junction).any(1))
                    probability = np.ones(len(candidates))
                    probability[np.isin(candidates, [8, 10])] = 0.08
                    edge = int(
                        rng.choice(candidates, p=probability / probability.sum())
                    )
                    direction = 1 if self.edges[edge, 0] == junction else -1
                    fraction = 0.0 if direction == 1 else 1.0
                if rng.random() < self.dt * 0.03:
                    pause = int(rng.uniform(1, 5) / self.dt)
            node = self.edge_offsets[edge] + min(
                allocation[edge] - 1, max(0, int(fraction * allocation[edge]))
            )
            out[t] = int(node) + condition * self.n_grid
            states[t] = state if self.mechanism in ("return", "mixed") else 0
        return out, states

    def read_indices(self, visit: int, start: int, stop: int) -> NDArray[np.int64]:
        return self.indices[visit][start:stop].astype(np.int64)

    def true_states(self, visit: int, start: int, stop: int) -> NDArray[np.int64]:
        return self.states[visit][start:stop].astype(np.int64)

    def _realized_centers(
        self, visit: int, state: int, ids: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        centers = self.centers[ids, state].copy()
        if self.mechanism in ("drift", "mixed") and state == 0:
            edges = self.node_edge[centers]
            fractions = np.clip(
                self.node_fraction[centers]
                + self.calendar_days[visit]
                * self.drift_cm_per_day
                * np.where(ids % 2, 1, -1)
                / self.edge_lengths[edges],
                0,
                1,
            )
            allocation = np.diff(self.edge_offsets)[edges]
            centers = self.edge_offsets[edges] + np.minimum(
                allocation - 1, (fractions * allocation).astype(int)
            )
        return np.asarray(centers, dtype=np.int64)

    def read_counts(
        self, visit: int, start: int, stop: int, neurons: slice
    ) -> CountBlock:
        registered_ids = np.arange(self.n_neurons)[neurons]
        ids = registered_ids.copy()
        if self.mechanism == "registration_null" and visit >= 4:
            ids += (ids % 11 == 0) * self.n_neurons
        physical_ids = np.where(
            ids >= self.n_neurons, ids - self.n_neurons + 1_000_000, ids
        )
        rows = self.read_indices(visit, start, stop)
        nodes = rows % self.n_grid
        states = self.true_states(visit, start, stop)
        # Evaluate one realized map at a time; no time x neuron x map tensor.
        rate = np.empty((len(rows), len(ids)))
        for state in np.unique(states):
            chosen = states == state
            centers = self._realized_centers(visit, int(state), ids)
            distance = self._distances(nodes[chosen], centers)
            second = self._distances(
                nodes[chosen], self.second_centers[ids, int(state)]
            )
            rate[chosen] = 0.15 + self.peaks[ids][None] * (
                np.exp(-0.5 * (distance / self.width_cm) ** 2)
                + 0.4 * np.exp(-0.5 * (second / self.width_cm) ** 2)
            )
        rate *= np.exp(
            self.directional[ids][None]
            * np.where(
                rows[:, None] // self.n_grid == 2,
                0,
                np.where(rows[:, None] // self.n_grid == 0, 1, -1),
            )
        )
        if self.mechanism in ("local", "mixed"):
            rate *= np.where(
                (ids[None] % 5 == 0) & ((visit + ids[None] // 5) % 3 == 1), 0.15, 1
            )
        if self.noisy:
            factor = 0.3 + 1.4 * coordinate_uniform(
                self.seed,
                visit,
                np.arange(start, stop) // max(1, int(2 / self.dt)),
                np.array([0]),
                stream=35,
            )
            rate *= factor
            # Independent Gamma(shape=2,rate=2) factors also create excess count variance.
            first = coordinate_uniform(
                self.seed, visit, np.arange(start, stop), physical_ids, stream=36
            )
            second = coordinate_uniform(
                self.seed, visit, np.arange(start, stop), physical_ids, stream=37
            )
            rate *= (
                -np.log(np.maximum(first, np.nextafter(0.0, 1.0)))
                - np.log(np.maximum(second, np.nextafter(0.0, 1.0)))
            ) / 2
        mu = rate * self.dt
        u = coordinate_uniform(
            self.seed, visit, np.arange(start, stop), physical_ids, stream=5
        )
        probability = np.exp(-mu)
        cdf = probability.copy()
        counts = np.zeros(mu.shape, np.uint16)
        for value in range(256):
            remaining = u > cdf
            if not remaining.any():
                break
            counts += remaining
            probability *= mu / (value + 1)
            cdf += probability
        else:
            raise ValueError("Inverse Poisson tail did not terminate")
        available = (
            np.ones(len(ids), bool)
            if not self.dropout
            else (registered_ids + visit * 3) % 10 >= 2
        )
        mask = np.broadcast_to(available, counts.shape).copy()
        gap = (np.arange(start, stop) >= self.lengths[visit] // 3) & (
            np.arange(start, stop) < self.lengths[visit] // 3 + max(1, int(2 / self.dt))
        )
        mask[gap] = False
        return CountBlock(counts, mask)

    def export(
        self,
        directory: str | Path,
        *,
        chunk_size: int = 2048,
        neuron_batch_size: int = 128,
    ) -> Path:
        """Export exactly the same tracking masks as replay, including natural gaps."""
        manifest = super().export(
            directory, chunk_size=chunk_size, neuron_batch_size=neuron_batch_size
        )
        root = Path(directory)
        for visit, length in enumerate(self.lengths):
            tracking = np.ones(length, bool)
            tracking[length // 3 : length // 3 + max(1, int(2 / self.dt))] = False
            np.save(root / f"tracking-{visit}.npy", tracking)
        return manifest
