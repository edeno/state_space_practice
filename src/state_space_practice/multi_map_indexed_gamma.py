"""Exact out-of-core version of the independent Gamma local count reference.

Complete indexed rows define the context, including measured direction. Aggregates
are sufficient for a single rate draw shared over each scored sequence. This is
an alternative representation, not an approximation to a Gaussian field prior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

from state_space_practice.recordings import RecordingReader


@dataclass
class IndexedGammaFieldReference:
    shape: NDArray[np.float64]
    rate: NDArray[np.float64]
    exposure: NDArray[np.float64]
    discount_rate: float = 0.0
    clock: float = 0.0
    seen_contexts: NDArray[np.bool_] | None = None

    @classmethod
    def fit_recording(
        cls,
        reader: RecordingReader,
        *,
        shape: float = 0.5,
        rate: float = 0.1,
        discount_rate: float = 0.0,
        chunk_size: int = 2048,
        neuron_batch_size: int = 128,
        clocks: NDArray[np.float64] | None = None,
    ) -> IndexedGammaFieldReference:
        grid = reader.design_grid()
        if grid is None or shape <= 0 or rate <= 0 or discount_rate < 0:
            raise ValueError("Proper prior and complete indexed design required")
        a = np.full((len(grid), reader.n_neurons), shape)
        b = np.full_like(a, rate)
        exposure = np.zeros_like(a)
        time = (
            np.arange(len(reader.lengths), dtype=float)
            if clocks is None
            else np.asarray(clocks)
        )
        if len(time) != len(reader.lengths) or np.any(np.diff(time) < 0):
            raise ValueError("Chronological real visit clocks required")
        seen = np.zeros(len(grid), bool)
        for visit in range(len(reader.lengths)):
            if visit:
                rho = np.exp(-discount_rate * (time[visit] - time[visit - 1]))
                if rho == 0:
                    raise ValueError("Discount horizon underflow")
                a[seen] *= rho
                b[seen] *= rho
            for first in range(0, reader.n_neurons, neuron_batch_size):
                cells = slice(first, min(first + neuron_batch_size, reader.n_neurons))
                y, e, _ = indexed_statistics(
                    reader, visit, cells, chunk_size=chunk_size
                )
                a[:, cells] += y
                b[:, cells] += e
                exposure[:, cells] += e
            for first in range(0, reader.lengths[visit], chunk_size):
                indices = reader.read_indices(
                    visit, first, min(first + chunk_size, reader.lengths[visit])
                )
                if indices is None:
                    raise ValueError("Complete indexed contexts required")
                seen[indices] = True
        return cls(a, b, exposure, discount_rate, float(time[-1]), seen)

    def predict_recording(
        self,
        reader: RecordingReader,
        *,
        cells: tuple[int, ...],
        chunk_size: int = 2048,
        clocks: NDArray[np.float64] | None = None,
    ) -> dict[str, Any]:
        time = (
            np.arange(1, len(reader.lengths) + 1, dtype=float) + self.clock
            if clocks is None
            else np.asarray(clocks)
        )
        if (
            reader.n_neurons != self.shape.shape[1]
            or len(time) != len(reader.lengths)
            or np.any(np.diff(np.r_[self.clock, time]) < 0)
        ):
            raise ValueError("Query clocks/cells must follow training")
        score = 0.0
        entries = 0
        spikes = 0
        # Only scored neurons are retained; conditioning cancels in this independent family.
        for cell in cells:
            a = self.shape[:, cell].copy()
            b = self.rate[:, cell].copy()
            previous = self.clock
            seen = (
                self.exposure.any(1)
                if self.seen_contexts is None
                else self.seen_contexts
            ).copy()
            for visit, when in enumerate(time):
                rho = np.exp(-self.discount_rate * (when - previous))
                a[seen] *= rho
                b[seen] *= rho
                if rho == 0:
                    raise ValueError("Discount horizon underflow")
                y, e, c = indexed_statistics(
                    reader, visit, slice(cell, cell + 1), chunk_size=chunk_size
                )
                y, e, c = y[:, 0], e[:, 0], c[:, 0]
                score += float(
                    np.sum(
                        gammaln(a + y)
                        - gammaln(a)
                        + a * np.log(b)
                        - (a + y) * np.log(b + e)
                        + c
                    )
                )
                a += y
                b += e
                previous = when
                for first in range(0, reader.lengths[visit], chunk_size):
                    indices = reader.read_indices(
                        visit, first, min(first + chunk_size, reader.lengths[visit])
                    )
                    if indices is None:
                        raise ValueError("Complete indexed contexts required")
                    seen[indices] = True
                entries += int(round(e.sum() / float(reader.metadata["dt"])))
                spikes += int(y.sum())
        return dict(
            log_likelihood=score,
            observed_target_entries=entries,
            target_spikes=spikes,
            nats_per_entry=score / entries if entries else None,
        )


def indexed_statistics(
    reader: RecordingReader, visit: int, cells: slice, *, chunk_size: int = 2048
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    grid = reader.design_grid()
    if grid is None:
        raise ValueError("Indexed grid required")
    neurons = np.arange(reader.n_neurons)[cells]
    y = np.zeros((len(grid), len(neurons)))
    e = np.zeros_like(y)
    c = np.zeros_like(y)
    dt = float(reader.metadata["dt"])
    for start in range(0, reader.lengths[visit], chunk_size):
        stop = min(start + chunk_size, reader.lengths[visit])
        rows = reader.read_indices(visit, start, stop)
        if rows is None:
            raise ValueError("Exact row indices required")
        block = reader.read_counts(visit, start, stop, cells)
        counts = np.where(block.mask, block.counts, 0)
        for n in range(len(neurons)):
            y[:, n] += np.bincount(rows, weights=counts[:, n], minlength=len(grid))
            e[:, n] += np.bincount(
                rows, weights=dt * block.mask[:, n], minlength=len(grid)
            )
            constants = np.where(
                block.mask[:, n],
                counts[:, n] * np.log(dt) - gammaln(counts[:, n] + 1),
                0,
            )
            c[:, n] += np.bincount(rows, weights=constants, minlength=len(grid))
    return y, e, c
