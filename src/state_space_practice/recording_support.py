"""Training-only exposure and independent-visit support on exact complete rows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from state_space_practice.recordings import RecordingReader, read_mapped_block


@dataclass(frozen=True)
class RecordingSupport:
    """Requested-neuron summaries ``(G,N_selected,K)``, with physical row metadata.

    Grid rows must include geometry/location/direction or stationary condition.
    Unvisited rows have zero exposure, distinct from inaccessible rows and observed
    silence. These diagnostics condition on MAP fields; they are not field intervals.
    """

    neuron_indices: tuple[int, ...]
    exposure_seconds: NDArray[np.float64]
    confident_seconds: NDArray[np.float64]
    independent_visits: NDArray[np.int32]
    accessible: NDArray[np.bool_]
    metadata: dict[str, Any]

    def supported(
        self, *, minimum_seconds: float = 1.0, minimum_visits: int = 2
    ) -> NDArray[np.bool_]:
        return (
            (self.confident_seconds >= minimum_seconds)
            & (self.independent_visits >= minimum_visits)
            & self.accessible[:, None, None]
        )


def recording_support(
    reader: RecordingReader,
    gamma_paths: list[Path],
    neuron_indices: tuple[int, ...],
    *,
    dt: float,
    chunk_size: int,
    confident_probability: float = 0.8,
    minimum_visit_seconds: float = 0.2,
) -> RecordingSupport:
    """Replay frozen training gamma; no time × neuron × map × location tensor."""
    grid = reader.design_grid()
    if (
        grid is None
        or not neuron_indices
        or len(set(neuron_indices)) != len(neuron_indices)
        or min(neuron_indices) < 0
        or max(neuron_indices) >= reader.n_neurons
    ):
        raise ValueError(
            "Support needs an exact complete design grid and unique valid neuron indices"
        )
    if (
        len(gamma_paths) != len(reader.lengths)
        or not 0 < confident_probability <= 1
        or dt <= 0
        or minimum_visit_seconds <= 0
    ):
        raise ValueError("Invalid support paths/thresholds")
    first = np.load(gamma_paths[0], mmap_mode="r", allow_pickle=False)
    k = first.shape[-1]
    first._mmap.close()
    shape = (len(grid), len(neuron_indices), k)
    exposure = np.zeros(shape)
    confident = np.zeros(shape)
    visits = np.zeros(shape, dtype=np.int32)
    for visit, length in enumerate(reader.lengths):
        visit_exposure = np.zeros(shape)
        gamma_array = np.load(gamma_paths[visit], mmap_mode="r", allow_pickle=False)
        with gamma_array._mmap:
            if gamma_array.shape != (length, k):
                raise ValueError("Support gamma must match each real visit/map axis")
            for start in range(0, length, chunk_size):
                stop = min(start + chunk_size, length)
                ids = reader.read_indices(visit, start, stop)
                if ids is None or np.any(ids < 0) or np.any(ids >= len(grid)):
                    raise ValueError("Invalid exact row IDs")
                gamma = read_mapped_block(gamma_array, slice(start, stop))
                for selected, neuron in enumerate(neuron_indices):
                    mask = reader.read_counts(
                        visit, start, stop, slice(neuron, neuron + 1)
                    ).mask[:, 0]
                    amount = mask[:, None] * gamma * dt
                    np.add.at(exposure[:, selected], ids, amount)
                    good = amount * (gamma >= confident_probability)
                    np.add.at(confident[:, selected], ids, good)
                    np.add.at(visit_exposure[:, selected], ids, good)
            visits += (visit_exposure >= minimum_visit_seconds).astype(np.int32)
    accessible = np.asarray(
        reader.metadata.get("accessible_design_rows", np.ones(len(grid), bool)),
        dtype=bool,
    )
    if accessible.shape != (len(grid),):
        raise ValueError("accessible_design_rows must match the exact grid")
    return RecordingSupport(
        neuron_indices, exposure, confident, visits, accessible, dict(reader.metadata)
    )
