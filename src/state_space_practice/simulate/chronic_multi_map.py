"""Deterministic block generator for fixed-map recording/registration benchmarks.

Counts use coordinate-keyed uniforms and inverse Poisson sampling; replay and
neuron/time chunk sizes cannot change draws. Truth is simulator-only, not an
initialization argument. This matched static generator does not validate drift,
biological recurrence or complex-environment mechanisms.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from state_space_practice.recordings import CountBlock, write_mapped_block


class ChronicMultiMapRecording:
    """Replayable indexed ring design, shared maps and controlled cell dropout."""

    def __init__(
        self,
        *,
        n_neurons: int = 16,
        n_basis: int = 8,
        n_grid: int = 64,
        n_maps: int = 2,
        lengths: tuple[int, ...] = (4000, 4000, 4000),
        dt: float = 0.02,
        seed: int = 1,
        dropout: bool = True,
        dwell_bins: int = 1600,
    ) -> None:
        if (
            min(n_neurons, n_basis, n_grid, n_maps, *lengths) < 1
            or n_grid < n_basis
            or dt <= 0
            or dwell_bins < 1
        ):
            raise ValueError("Positive dimensions/dt and grid >= basis required")
        self.n_neurons, self.n_basis, self.n_covariates = n_neurons, n_basis, 0
        self.lengths = lengths
        self.dt, self.seed, self.n_maps, self.dropout = dt, seed, n_maps, dropout
        self.dwell_bins = dwell_bins
        x = np.arange(n_grid) / n_grid
        centers = np.arange(n_basis) / n_basis
        distance = np.abs(x[:, None] - centers[None])
        distance = np.minimum(distance, 1 - distance)
        grid = np.exp(-0.5 * (distance / (1.2 / n_basis)) ** 2)
        self._grid = grid / grid.sum(1, keepdims=True)
        rng = np.random.default_rng(seed)
        peaks = rng.uniform(0, 1, (n_neurons, n_maps))
        width = 0.08
        differences = np.abs(centers[None, :, None] - peaks[:, None, :])
        differences = np.minimum(differences, 1 - differences)
        self.truth_weights = -0.7 + 3 * np.exp(-0.5 * (differences / width) ** 2)
        self.metadata = dict(
            neuron_ids=[f"unit-{n}" for n in range(n_neurons)],
            basis_version=f"ring-rbf-{n_basis}-v1",
            geometry_version=f"ring-{n_grid}-v1",
            visit_ids=[f"visit-{v}" for v in range(len(lengths))],
            timestamps=[f"day-{v}" for v in range(len(lengths))],
            row_position=list(map(int, range(n_grid))),
            row_condition=["unspecified"] * n_grid,
            registration="simulated exact IDs with declared dropout",
            dt=dt,
            seed=seed,
            n_maps=n_maps,
            dropout=dropout,
            dwell_bins=dwell_bins,
            generator_version="chronic-matched-v2",
        )
        self.fingerprint = hashlib.sha256(
            json.dumps(
                dict(metadata=self.metadata, lengths=lengths), sort_keys=True
            ).encode()
            + self.truth_weights.tobytes()
            + self._grid.tobytes()
        ).hexdigest()

    def design_grid(self) -> NDArray[np.float64]:
        return cast(NDArray[np.float64], self._grid)

    def read_indices(self, visit: int, start: int, stop: int) -> NDArray[np.int64]:
        return ((np.arange(start, stop) + visit * 17) % len(self._grid)).astype(
            np.int64
        )

    def read_design(self, visit: int, start: int, stop: int) -> NDArray[np.float64]:
        return cast(
            NDArray[np.float64], self._grid[self.read_indices(visit, start, stop)]
        )

    def read_covariates(self, visit: int, start: int, stop: int) -> None:
        return None

    def true_states(self, visit: int, start: int, stop: int) -> NDArray[np.int64]:
        # Real independent visits return A-B-A, with repeated within-visit switches
        # on long scale workloads. Synthetic truth is never passed to the fitter.
        return (
            (np.arange(start, stop) // self.dwell_bins + visit) % self.n_maps
        ).astype(np.int64)

    def read_counts(
        self, visit: int, start: int, stop: int, neurons: slice
    ) -> CountBlock:
        units = np.arange(self.n_neurons)[neurons]
        times = np.arange(start, stop, dtype=np.uint64)[:, None]
        key = (
            times * np.uint64(0x9E3779B97F4A7C15)
            + units.astype(np.uint64)[None] * np.uint64(0xBF58476D1CE4E5B9)
            + np.uint64((self.seed + visit * 100003) % 2**64)
        )
        key = (key ^ (key >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        key = (key ^ (key >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        key = key ^ (key >> np.uint64(31))
        uniform = (key >> np.uint64(11)).astype(float) / 2**53
        rate_grid = np.einsum(
            "gb,nbk->gnk", self._grid, self.truth_weights[neurons], optimize=True
        )
        eta = rate_grid[self.read_indices(visit, start, stop)]
        states = self.true_states(visit, start, stop)
        mu = self.dt * np.exp(
            np.take_along_axis(eta, states[:, None, None], axis=-1)[:, :, 0]
        )
        probability = np.exp(-mu)
        cumulative = probability.copy()
        counts = np.zeros(mu.shape, dtype=np.uint16)
        for value in range(256):
            remaining = uniform > cumulative
            if not remaining.any():
                break
            counts += remaining
            probability *= mu / (value + 1)
            cumulative += probability
        else:
            raise ValueError("Generator inverse Poisson tail did not terminate")
        available = (
            np.ones(len(units), bool)
            if not self.dropout
            else ((units + visit * 3) % 10 >= 2)
        )
        mask = np.broadcast_to(available[None], counts.shape).copy()
        # Tracking gap retains the regular grid and transition edges.
        gap = (np.arange(start, stop) >= self.lengths[visit] // 3) & (
            np.arange(start, stop) < self.lengths[visit] // 3 + 3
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
        """Write deterministic memory-mapped inputs, without a full count allocation."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=False)
        np.save(root / "grid.npy", self._grid)
        visits: list[dict[str, Any]] = []
        for visit, length in enumerate(self.lengths):
            counts = np.lib.format.open_memmap(
                root / f"counts-{visit}.npy",
                mode="w+",
                dtype=np.uint16,
                shape=(length, self.n_neurons),
            )
            indices = np.lib.format.open_memmap(
                root / f"indices-{visit}.npy",
                mode="w+",
                dtype=np.int64,
                shape=(length,),
            )
            for start in range(0, length, chunk_size):
                stop = min(start + chunk_size, length)
                write_mapped_block(
                    indices, slice(start, stop), self.read_indices(visit, start, stop)
                )
                for neuron in range(0, self.n_neurons, neuron_batch_size):
                    neurons = slice(
                        neuron, min(neuron + neuron_batch_size, self.n_neurons)
                    )
                    write_mapped_block(
                        counts,
                        (slice(start, stop), neurons),
                        self.read_counts(visit, start, stop, neurons).counts,
                    )
                counts.flush()
                indices.flush()
            availability = (
                np.ones(self.n_neurons, bool)
                if not self.dropout
                else ((np.arange(self.n_neurons) + visit * 3) % 10 >= 2)
            )
            tracking = np.ones(length, bool)
            tracking[length // 3 : length // 3 + 3] = False
            np.save(root / f"availability-{visit}.npy", availability)
            np.save(root / f"tracking-{visit}.npy", tracking)
            counts.flush()
            indices.flush()
            del counts, indices
            visits.append(
                dict(
                    length=length,
                    counts=f"counts-{visit}.npy",
                    indices=f"indices-{visit}.npy",
                    availability=f"availability-{visit}.npy",
                    tracking=f"tracking-{visit}.npy",
                )
            )
        manifest = root / "recording.json"
        manifest.write_text(
            json.dumps(
                dict(
                    fingerprint=self.fingerprint,
                    metadata=self.metadata,
                    n_basis=self.n_basis,
                    n_covariates=0,
                    design_grid="grid.npy",
                    visits=visits,
                ),
                indent=2,
            )
            + "\n"
        )
        return manifest
