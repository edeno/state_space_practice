"""Replayable time/neuron-block readers for independent neural recordings.

Readers own source identity and common neuron/geometry coordinates. They must
return identical rows on replay. No reader is allowed to compress tracking gaps.
"""

from __future__ import annotations

import hashlib
import json
import mmap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, Protocol, cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def read_mapped_block(
    array: NDArray[Any], selection: Any, *, dtype: Any = None
) -> NDArray[Any]:
    """Copy a block through a temporary mapping, then unmap its source pages.

    Closing the mapping bounds resident file pages on Darwin and Linux without
    relying on platform-specific madvise behavior. The original NPY mappings
    provide headers/coordinates but are not touched by time-dependent reads.
    Pass an original, complete NPY memmap, not a sliced memmap view.
    """
    if not isinstance(array, np.memmap):
        return np.array(array[selection], dtype=dtype, copy=True)
    if array.filename is None:
        raise ValueError("Bounded NPY reads require a named source file")
    mapped = np.memmap(
        array.filename,
        dtype=array.dtype,
        mode="r",
        offset=array.offset,
        shape=array.shape,
        order="F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C",
    )
    try:
        return np.array(mapped[selection], dtype=dtype, copy=True)
    finally:
        cast(Any, mapped)._mmap.close()


def release_mapped_pages(array: NDArray[Any]) -> None:
    """Release clean mapped pages after a bounded copy, retaining OS file cache.

    This is best-effort and does not guarantee an RSS bound on Darwin. Readers
    use temporary mappings instead. Writers must flush before invoking it.
    """
    mapping = getattr(array, "_mmap", None)
    if (
        mapping is not None
        and hasattr(mapping, "madvise")
        and hasattr(mmap, "MADV_DONTNEED")
    ):
        mapping.madvise(mmap.MADV_DONTNEED)


def write_mapped_block(array: NDArray[Any], selection: Any, values: Any) -> None:
    """Write a bounded block through a temporary mapping and flush/unmap it."""
    if not isinstance(array, np.memmap):
        array[selection] = values
        return
    if array.filename is None:
        raise ValueError("Bounded NPY writes require a named source file")
    mapped = np.memmap(
        array.filename,
        dtype=array.dtype,
        mode="r+",
        offset=array.offset,
        shape=array.shape,
        order="F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C",
    )
    try:
        mapped[selection] = values
        mapped.flush()
    finally:
        cast(Any, mapped)._mmap.close()


def identity_overlap_connected(overlap: NDArray[Any]) -> bool:
    """Necessary evidence: shared-neuron graph connects all visits.

    Shared neurons alone do not establish field support or biological recurrence.
    """
    reached = {0}
    while True:
        updated = reached | {
            int(v) for source in reached for v in np.flatnonzero(overlap[source] > 0)
        }
        if updated == reached:
            return len(reached) == len(overlap)
        reached = updated


def recording_schema(reader: RecordingReader) -> dict[str, Any]:
    """Common coordinates retained with fitted fields; visit accessibility may vary."""
    keys = (
        "neuron_ids",
        "basis_version",
        "geometry_version",
        "transition_feature_names",
        "transition_scaling",
    )
    values = {key: reader.metadata[key] for key in keys if key in reader.metadata}
    return dict(
        json.loads(json.dumps(values, sort_keys=True, default=json_array_default))
    )


class CountBlock(NamedTuple):
    """Counts and boolean observed-entry mask, both ``(C,N_block)``."""

    counts: NDArray[Any]
    mask: NDArray[np.bool_]


class RecordingReader(Protocol):
    """Independent visits with shared neuron/basis coordinates and replayable reads.

    ``lengths`` declare real visits; interior fully missing bins remain real.
    Array adapters infer trailing padding as in the dense API. ``fingerprint``
    must identify immutable content, registration and all design transformations.
    Optional exact grid/indices enable lossless complete-row aggregation.
    """

    lengths: tuple[int, ...]
    n_neurons: int
    n_basis: int
    n_covariates: int

    @property
    def fingerprint(self) -> str: ...

    metadata: Mapping[str, Any]

    def read_design(self, visit: int, start: int, stop: int) -> FloatArray: ...
    def read_counts(
        self, visit: int, start: int, stop: int, neurons: slice
    ) -> CountBlock: ...
    def read_covariates(
        self, visit: int, start: int, stop: int
    ) -> FloatArray | None: ...
    def design_grid(self) -> FloatArray | None: ...
    def read_indices(
        self, visit: int, start: int, stop: int
    ) -> NDArray[np.int64] | None: ...


def json_array_default(value: Any) -> Any:
    """``json.dumps`` fallback serializing NumPy arrays and scalars as lists/values."""
    return np.asarray(value).tolist()


def _hash_arrays(arrays: Sequence[NDArray[Any]], metadata: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(
        json.dumps(dict(metadata), sort_keys=True, default=json_array_default).encode()
    )
    for a in arrays:
        digest.update(str((a.shape, a.dtype.str)).encode())
        for start in range(0, len(a), 4096):
            digest.update(np.ascontiguousarray(a[start : start + 4096]).tobytes())
    return digest.hexdigest()


class ArrayRecording:
    """Resident dense adapter, useful for parity tests and short recordings.

    Provide a list of independent visits. It never concatenates HMM sequences.
    Arrays must remain immutable after construction; source hashes are checked
    by restart. Missing counts/designs are sanitized at block-read time.
    """

    def __init__(
        self,
        designs: Sequence[NDArray[Any]],
        counts: Sequence[NDArray[Any]],
        *,
        masks: Sequence[NDArray[Any]] | None = None,
        covariates: Sequence[NDArray[Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not designs or len(designs) != len(counts):
            raise ValueError("Supply matching nonempty visits")
        self._design = [np.asarray(z, dtype=float) for z in designs]
        self._counts = [np.asarray(y) for y in counts]
        self._mask = (
            [np.ones(y.shape, bool) for y in self._counts]
            if masks is None
            else [np.asarray(m) for m in masks]
        )
        self._covariates = (
            None
            if covariates is None
            else [np.asarray(u, dtype=float) for u in covariates]
        )
        self.n_neurons, self.n_basis = (
            self._counts[0].shape[1],
            self._design[0].shape[1],
        )
        self.n_covariates = 0 if covariates is None else covariates[0].shape[1]
        if len(self._mask) != len(counts) or (
            covariates is not None and len(covariates) != len(counts)
        ):
            raise ValueError("Masks/covariates must match visits")
        lengths = []
        for v, (z, y, mask) in enumerate(
            zip(self._design, self._counts, self._mask, strict=True)
        ):
            if mask.shape == (len(y),):
                mask = np.broadcast_to(mask[:, None], y.shape)
                self._mask[v] = mask
            if (
                z.ndim != 2
                or y.ndim != 2
                or z.shape != (len(y), self.n_basis)
                or y.shape[1] != self.n_neurons
                or mask.shape != y.shape
                or mask.dtype != bool
            ):
                raise ValueError("Common design/neuron axes and boolean masks required")
            observed = np.flatnonzero(mask.any(-1))
            if not len(observed):
                raise ValueError(f"Visit {v} has no observed entries")
            lengths.append(int(observed[-1]) + 1)
            if self._covariates is not None and self._covariates[v].shape != (
                len(y),
                self.n_covariates,
            ):
                raise ValueError("Covariate shape must match visits")
        self.lengths = tuple(lengths)
        self.metadata = dict(metadata or {})

    @property
    def fingerprint(self) -> str:
        """Recheck resident source content, including masks and metadata."""
        return _hash_arrays(
            [*self._design, *self._counts, *self._mask, *(self._covariates or [])],
            self.metadata,
        )

    def read_design(self, visit: int, start: int, stop: int) -> FloatArray:
        observed = np.asarray(self._mask[visit][start:stop].any(-1))
        return np.where(observed[:, None], self._design[visit][start:stop], 0.0)

    def read_counts(
        self, visit: int, start: int, stop: int, neurons: slice
    ) -> CountBlock:
        mask = self._mask[visit][start:stop, neurons]
        return CountBlock(
            np.where(mask, self._counts[visit][start:stop, neurons], 0), mask
        )

    def read_covariates(self, visit: int, start: int, stop: int) -> FloatArray | None:
        return None if self._covariates is None else self._covariates[visit][start:stop]

    def design_grid(self) -> FloatArray | None:
        return None

    def read_indices(
        self, visit: int, start: int, stop: int
    ) -> NDArray[np.int64] | None:
        return None


class NpyRecording:
    """Memory-mapped per-visit counts/masks and dense or indexed design rows.

    Manifest: common neuron_ids, basis_version, geometry_version, visit IDs/
    timestamps, explicit lengths and SHA256 fingerprint of source content.
    Each visit supplies relative ``counts``, ``mask``, optional ``covariates``
    and either ``design`` or ``indices`` into a common exact ``design_grid``.
    The grid must include the *complete* direction/stationary design row.
    This adapter never allocates full arrays on host/device.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        manifest = json.loads(self.path.read_text())
        self.metadata = manifest["metadata"]
        self.declared_fingerprint = manifest["fingerprint"]
        self._source_paths = [self.path]
        self.n_neurons = len(self.metadata["neuron_ids"])
        self.n_basis = int(manifest["n_basis"])
        self.n_covariates = int(manifest.get("n_covariates", 0))
        visits = manifest["visits"]
        self.lengths = tuple(int(v["length"]) for v in visits)
        if not visits or min(self.lengths) < 1:
            raise ValueError("Visits must have positive real lengths")

        def open_array(name: str) -> NDArray[Any]:
            target = (self.path.parent / name).resolve()
            if not target.is_relative_to(self.path.parent.resolve()):
                raise ValueError(
                    "Recording paths must remain inside the manifest directory"
                )
            self._source_paths.append(target)
            return cast(
                NDArray[Any], np.load(target, mmap_mode="r", allow_pickle=False)
            )

        self._grid = (
            None
            if "design_grid" not in manifest
            else open_array(manifest["design_grid"])
        )
        self._visits = [
            {
                key: open_array(v[key])
                for key in (
                    "counts",
                    "mask",
                    "availability",
                    "tracking",
                    "design",
                    "indices",
                    "covariates",
                )
                if key in v
            }
            for v in visits
        ]
        for length, v in zip(self.lengths, self._visits, strict=True):
            if v["counts"].shape != (length, self.n_neurons) or (
                "mask" in v
                and (v["mask"].shape != v["counts"].shape or v["mask"].dtype != bool)
            ):
                raise ValueError("Counts/masks must match declared visit/neuron axes")
            if self._grid is None and v["design"].shape != (length, self.n_basis):
                raise ValueError("Design shape must match visit/basis axes")
            if self._grid is not None and (
                self._grid.shape[1] != self.n_basis or v["indices"].shape != (length,)
            ):
                raise ValueError("Exact grid/indices must match basis/time axes")
            for name, shape in (
                ("availability", (self.n_neurons,)),
                ("tracking", (length,)),
            ):
                if name in v and (v[name].shape != shape or v[name].dtype != bool):
                    raise ValueError(f"{name} must be boolean with shape {shape}")
            if self._grid is not None and not np.issubdtype(
                v["indices"].dtype, np.integer
            ):
                raise ValueError("Exact row IDs must be integer")
            if self.n_covariates and v["covariates"].shape != (
                length,
                self.n_covariates,
            ):
                raise ValueError("Covariates must match visit/feature axes")

        # Match dense padding semantics without materializing the recording mask.
        trimmed = []
        for visit, declared_length in enumerate(self.lengths):
            final_observed = -1
            for stop in range(declared_length, 0, -4096):
                start = max(stop - 4096, 0)
                observed = np.zeros(stop - start, dtype=bool)
                for neuron in range(0, self.n_neurons, 64):
                    columns = slice(neuron, min(neuron + 64, self.n_neurons))
                    v = self._visits[visit]
                    mask = (
                        read_mapped_block(v["mask"], (slice(start, stop), columns))
                        if "mask" in v
                        else np.ones((stop - start, columns.stop - neuron), bool)
                    )
                    if "availability" in v:
                        mask &= read_mapped_block(v["availability"], columns)[None]
                    if "tracking" in v:
                        mask &= read_mapped_block(v["tracking"], slice(start, stop))[
                            :, None
                        ]
                    observed |= mask.any(1)
                    if observed[-1]:
                        break
                valid = np.flatnonzero(observed)
                if len(valid):
                    final_observed = start + int(valid[-1])
                    break
            if final_observed < 0:
                raise ValueError(f"Visit {visit} has no observed entries")
            trimmed.append(final_observed + 1)
        self.lengths = tuple(trimmed)

    @property
    def fingerprint(self) -> str:
        """Immutable source identity plus guards against local source edits."""
        stats = [
            (
                str(path.relative_to(self.path.parent)),
                path.stat().st_size,
                path.stat().st_mtime_ns,
            )
            for path in self._source_paths
        ]
        return hashlib.sha256(
            (self.declared_fingerprint + json.dumps(stats, sort_keys=True)).encode()
        ).hexdigest()

    def read_design(self, visit: int, start: int, stop: int) -> FloatArray:
        v = self._visits[visit]
        if self._grid is None:
            design = read_mapped_block(v["design"], slice(start, stop), dtype=float)
            if "tracking" in v:
                # Untracked bins are fully masked; their stored rows (often NaN
                # position) get the finite placeholder ArrayRecording supplies.
                tracked = read_mapped_block(v["tracking"], slice(start, stop))
                design = np.where(tracked[:, None], design, 0.0)
            return cast(FloatArray, design)
        return cast(
            FloatArray,
            np.array(
                self._grid[self.read_indices(visit, start, stop)],
                dtype=float,
                copy=True,
            ),
        )

    def read_counts(
        self, visit: int, start: int, stop: int, neurons: slice
    ) -> CountBlock:
        v = self._visits[visit]
        mask = (
            read_mapped_block(v["mask"], (slice(start, stop), neurons))
            if "mask" in v
            else np.ones((stop - start, v["counts"][:, neurons].shape[1]), dtype=bool)
        )
        if "availability" in v:
            mask = mask & read_mapped_block(v["availability"], neurons)[None]
        if "tracking" in v:
            mask = mask & read_mapped_block(v["tracking"], slice(start, stop))[:, None]
        result = CountBlock(
            np.where(
                mask, read_mapped_block(v["counts"], (slice(start, stop), neurons)), 0
            ),
            np.array(mask, copy=True),
        )
        return result

    def read_covariates(self, visit: int, start: int, stop: int) -> FloatArray | None:
        return (
            None
            if not self.n_covariates
            else cast(
                FloatArray,
                read_mapped_block(
                    self._visits[visit]["covariates"], slice(start, stop), dtype=float
                ),
            )
        )

    def design_grid(self) -> FloatArray | None:
        return self._grid

    def read_indices(
        self, visit: int, start: int, stop: int
    ) -> NDArray[np.int64] | None:
        if self._grid is None:
            return None
        array = self._visits[visit]["indices"]
        result = read_mapped_block(array, slice(start, stop), dtype=np.int64)
        if np.any(result < 0) or np.any(result >= len(self._grid)):
            raise ValueError("Exact row IDs are out of range")
        return result


class VisitSubset:
    """Select whole declared visits for training/evaluation, with common coordinates."""

    def __init__(self, reader: RecordingReader, visits: tuple[int, ...]) -> None:
        if (
            not visits
            or len(set(visits)) != len(visits)
            or min(visits) < 0
            or max(visits) >= len(reader.lengths)
        ):
            raise ValueError("Select unique valid visits")
        self.reader, self.visits = reader, visits
        self.lengths = tuple(reader.lengths[v] for v in visits)
        self.n_neurons, self.n_basis, self.n_covariates = (
            reader.n_neurons,
            reader.n_basis,
            reader.n_covariates,
        )
        self.metadata = dict(reader.metadata)
        for key in ("visit_ids", "session_ids", "timestamps", "visit_metadata"):
            if key in self.metadata:
                values = self.metadata[key]
                if len(values) != len(reader.lengths):
                    raise ValueError(f"{key} must have one entry per visit")
                self.metadata[key] = [values[v] for v in visits]
        # Custom visit-axis values are declared explicitly, avoiding accidental
        # slicing of a neuron/grid axis when its size happens to equal S.
        if "per_visit" in self.metadata:
            selected = {}
            for key, values in self.metadata["per_visit"].items():
                if len(values) != len(reader.lengths):
                    raise ValueError(f"per_visit.{key} must have one entry per visit")
                selected[key] = [values[v] for v in visits]
            self.metadata["per_visit"] = selected
        source_indices = reader.metadata.get(
            "source_visit_indices", tuple(range(len(reader.lengths)))
        )
        self.metadata["source_visit_indices"] = [source_indices[v] for v in visits]
        self.metadata["selected_visits"] = visits

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(
            (self.reader.fingerprint + repr(self.visits)).encode()
        ).hexdigest()

    def read_design(self, visit: int, start: int, stop: int) -> FloatArray:
        return self.reader.read_design(self.visits[visit], start, stop)

    def read_counts(
        self, visit: int, start: int, stop: int, neurons: slice
    ) -> CountBlock:
        return self.reader.read_counts(self.visits[visit], start, stop, neurons)

    def read_covariates(self, visit: int, start: int, stop: int) -> FloatArray | None:
        return self.reader.read_covariates(self.visits[visit], start, stop)

    def design_grid(self) -> FloatArray | None:
        return self.reader.design_grid()

    def read_indices(
        self, visit: int, start: int, stop: int
    ) -> NDArray[np.int64] | None:
        return self.reader.read_indices(self.visits[visit], start, stop)
