"""Exact replay/checkpoint HMM inference over time/neuron-block recording readers.

Only declared visits restart the HMM. Full posterior retention is explicit disk
storage; transient files are scoped to a result directory and published atomically.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import logsumexp
from numpy.typing import NDArray

from state_space_practice.discrete_transitions import (
    centered_softmax,
    ignore_first_covariate_row,
)
from state_space_practice.exceptions import NonFiniteLikelihoodError
from state_space_practice.fitted_state import is_set
from state_space_practice.recordings import (
    RecordingReader,
    identity_overlap_connected,
    json_array_default,
    read_mapped_block,
    recording_schema,
    write_mapped_block,
)
from state_space_practice.utils import (
    typed_jit,
    validate_count_array,
    validate_finite_array,
    validate_int,
    zero_preserving_log,
)

if TYPE_CHECKING:
    from state_space_practice.multi_map_place_field import MultiMapPlaceFieldModel


def _log_matrix_product(
    left: tuple[Array, Array], right: tuple[Array, Array]
) -> tuple[Array, Array]:
    """Associative scaled log-semiring matrix product, with leading batch axes."""
    a, a_scale = left
    b, b_scale = right
    product = logsumexp(a[..., :, :, None] + b[..., None, :, :], axis=-2)
    shift = jnp.max(product, axis=(-2, -1))
    shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
    return product - shift[..., None, None], a_scale + b_scale + shift


@typed_jit
def parallel_forward_chunk(
    previous: Array, transitions: Array, emissions: Array, first: Array
) -> tuple[Array, Array, Array]:
    """Exact associative scan inside a compute chunk; arbitrary destination edges."""
    edges = transitions.at[0].set(
        jnp.where(first, jnp.eye(len(previous)), transitions[0])
    )
    operators = zero_preserving_log(edges) + emissions[:, None, :]
    matrices, scales = jax.lax.associative_scan(
        _log_matrix_product, (operators, jnp.zeros(len(emissions)))
    )
    joint = logsumexp(previous[None, :, None] + matrices, axis=1)
    log_mass = logsumexp(joint, axis=-1)
    filters = joint - log_mass[:, None]
    cumulative = scales + log_mass
    increments = cumulative - jnp.concatenate([jnp.zeros(1), cumulative[:-1]])
    return filters[-1], filters, increments


@typed_jit
def parallel_backward_chunk(
    filters: Array,
    next_edges: Array,
    next_emissions: Array,
    next_beta: Array,
    has_next: Array,
) -> tuple[Array, Array, Array]:
    """Scaled suffix products; retain each real pair once at its source bin."""
    operators = zero_preserving_log(next_edges) + next_emissions[:, None, :]
    operators = jnp.where(
        has_next[:, None, None],
        operators,
        zero_preserving_log(jnp.eye(filters.shape[-1]))[None],
    )

    # Reverse the operands when scanning reversed time: M_t @ M_(t+1).
    def reverse_product(
        left: tuple[Array, Array], right: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        return _log_matrix_product(right, left)

    matrices, _ = jax.lax.associative_scan(
        reverse_product, (operators, jnp.zeros(len(filters))), reverse=True
    )
    beta = logsumexp(matrices + next_beta[None, None, :], axis=-1)
    beta -= logsumexp(beta, axis=-1, keepdims=True)
    joint = filters + beta
    gamma = jnp.exp(joint - logsumexp(joint, axis=-1, keepdims=True))
    following_beta = jnp.concatenate([beta[1:], next_beta[None]])
    log_pair = (
        filters[:, :, None]
        + zero_preserving_log(next_edges)
        + next_emissions[:, None, :]
        + following_beta[:, None, :]
    )
    xi = jnp.where(
        has_next[:, None, None],
        jnp.exp(log_pair - logsumexp(log_pair, axis=(-2, -1), keepdims=True)),
        0.0,
    )
    return beta[0], gamma, xi


@typed_jit
def forward_chunk(
    previous: Array, transitions: Array, emissions: Array, first: Array
) -> tuple[Array, Array, Array]:
    """Normalized log filter; row i is the transition into this chunk's bin i."""

    def step(
        log_filter: Array, inputs: tuple[Array, Array, Array]
    ) -> tuple[Array, tuple[Array, Array]]:
        edge, ll, index = inputs
        predicted = jnp.where(
            first & (index == 0),
            log_filter,
            logsumexp(log_filter[:, None] + zero_preserving_log(edge), axis=0),
        )
        joint = predicted + ll
        normalizer = logsumexp(joint)
        result = joint - normalizer
        return result, (result, normalizer)

    final, (filters, increments) = jax.lax.scan(
        step, previous, (transitions, emissions, jnp.arange(len(emissions)))
    )
    return final, filters, increments


@typed_jit
def backward_chunk(
    filters: Array,
    next_edges: Array,
    next_emissions: Array,
    next_beta: Array,
    has_next: Array,
) -> tuple[Array, Array, Array]:
    """Smoothed/pairwise probabilities; pair t connects this bin to its next bin."""

    def step(
        beta_next: Array, inputs: tuple[Array, Array, Array, Array]
    ) -> tuple[Array, tuple[Array, Array]]:
        log_filter, edge, ll_next, valid = inputs
        log_edge = zero_preserving_log(edge)
        beta = jnp.where(
            valid, logsumexp(log_edge + ll_next[None] + beta_next[None], axis=1), 0.0
        )
        beta = beta - logsumexp(beta)
        joint = log_filter + beta
        gamma = jnp.exp(joint - logsumexp(joint))
        log_pair = log_filter[:, None] + log_edge + ll_next[None] + beta_next[None]
        xi = jnp.where(valid, jnp.exp(log_pair - logsumexp(log_pair)), 0.0)
        return beta, (gamma, xi)

    first_beta, (gamma, xi) = jax.lax.scan(
        step, next_beta, (filters, next_edges, next_emissions, has_next), reverse=True
    )
    return first_beta, gamma, xi


@typed_jit
def viterbi_chunk(
    previous: Array, transitions: Array, emissions: Array, first: Array
) -> tuple[Array, Array]:
    def step(scores: Array, inputs: tuple[Array, Array, Array]) -> tuple[Array, Array]:
        edge, ll, index = inputs
        candidates = scores[:, None] + zero_preserving_log(edge)
        parent = jnp.argmax(candidates, axis=0)
        next_scores = (
            jnp.where(first & (index == 0), scores, jnp.max(candidates, axis=0)) + ll
        )
        next_scores -= jnp.max(next_scores)
        return next_scores, parent

    return cast(
        tuple[Array, Array],
        jax.lax.scan(
            step, previous, (transitions, emissions, jnp.arange(len(emissions)))
        ),
    )


def emission_block(
    model: MultiMapPlaceFieldModel,
    reader: RecordingReader,
    visit: int,
    start: int,
    stop: int,
) -> Array:
    """Reduce bounded neuron blocks into ``(C,K)``; no full count read."""
    from state_space_practice.multi_map_place_field import per_map_log_likelihoods

    z = jnp.asarray(reader.read_design(visit, start, stop))
    if z.shape != (stop - start, reader.n_basis):
        raise ValueError("Reader returned incorrect design shape")
    validate_finite_array("design", z)
    result = jnp.zeros((stop - start, model.n_maps))
    for n in range(0, reader.n_neurons, model.neuron_batch_size):
        neurons = slice(n, min(n + model.neuron_batch_size, reader.n_neurons))
        block = reader.read_counts(visit, start, stop, neurons)
        if (
            block.mask.dtype != bool
            or block.counts.shape != (stop - start, neurons.stop - n)
            or block.mask.shape != block.counts.shape
        ):
            raise ValueError("Reader returned incorrect count/mask shape or dtype")
        y = jnp.where(block.mask, block.counts, 0.0)
        validate_count_array(y, "spikes")
        result += per_map_log_likelihoods(
            z,
            y,
            model.weights_[neurons],
            model.dt,
            obs_mask=block.mask,
            batch_size=model.batch_size,
            neuron_batch_size=model.neuron_batch_size,
        )
    return result


def transition_block(
    model: MultiMapPlaceFieldModel,
    reader: RecordingReader,
    visit: int,
    start: int,
    stop: int,
) -> Array:
    """Destination-bin transitions, including a cross-chunk first edge."""
    u = reader.read_covariates(visit, start, stop)
    if is_set(model, "transition_weights_"):
        if u is None or u.shape != (stop - start, model.transition_weights_.shape[0]):
            raise ValueError("Reader covariates must match fitted transition features")
        if start == 0:
            u = np.asarray(ignore_first_covariate_row(u))
        validate_finite_array("transition_covariates", u)
        edges = centered_softmax(
            model.transition_logits_[None]
            + jnp.einsum("tf,fij->tij", jnp.asarray(u), model.transition_weights_)
        )
        if start == 0:
            edges = edges.at[0].set(model.transition_matrix_)
        return edges
    if u is not None:
        raise ValueError("Reader has covariates but model has constant transitions")
    return jnp.broadcast_to(
        model.transition_matrix_, (stop - start, model.n_maps, model.n_maps)
    )


def _digest(ll: Array, edges: Array) -> str:
    h = hashlib.sha256(np.asarray(ll).tobytes())
    h.update(np.asarray(edges).tobytes())
    return h.hexdigest()


def score_recording(
    model: MultiMapPlaceFieldModel,
    reader: RecordingReader,
    *,
    chunk_size: int = 2048,
    algorithm: Literal["sequential", "parallel"] = "sequential",
) -> float:
    """One forward pass for a frozen-parameter score; no posterior files or replay."""
    model._check_fitted("score_recording")
    chunk_size = validate_int(chunk_size, "chunk_size", positive=True)
    if algorithm not in ("sequential", "parallel") or (
        reader.n_neurons,
        reader.n_basis,
    ) != (model.n_neurons_, model.n_basis_):
        raise ValueError("Invalid algorithm or incompatible recording axes")
    if is_set(model, "recording_schema_"):
        actual = recording_schema(reader)
        if any(
            actual.get(key) != value for key, value in model.recording_schema_.items()
        ):
            raise ValueError(
                "Recording neuron IDs/basis/geometry/transition schema differs from fitted fields"
            )
    forward = forward_chunk if algorithm == "sequential" else parallel_forward_chunk
    total, correction = 0.0, 0.0
    identity = reader.fingerprint
    for visit, length in enumerate(reader.lengths):
        previous = zero_preserving_log(model.init_map_prob_)
        for start in range(0, length, chunk_size):
            stop = min(start + chunk_size, length)
            previous, _, increments = forward(
                previous,
                transition_block(model, reader, visit, start, stop),
                emission_block(model, reader, visit, start, stop),
                jnp.asarray(start == 0),
            )
            values = np.asarray(increments)
            if not np.isfinite(values).all():
                raise NonFiniteLikelihoodError(
                    f"Nonfinite streamed score in visit {visit}, bins {start}:{stop}"
                )
            part = math.fsum(values.tolist())
            corrected = part - correction
            updated = total + corrected
            correction = (updated - total) - corrected
            total = updated
    if reader.fingerprint != identity:
        raise ValueError("Recording source changed during scoring")
    return total


@dataclass(frozen=True)
class StreamingResult:
    """Explicit summary or disk output; retained arrays are read by visit/slice."""

    log_likelihood: float
    occupancy: NDArray[np.float64]
    transition_counts: NDArray[np.float64]
    initial_probabilities: NDArray[np.float64]
    observed_exposure: NDArray[np.float64]
    observed_bins: int
    identity_overlap: NDArray[np.int64]
    transition_log_diagonal_sum: float
    lengths: tuple[int, ...]
    path: Path | None

    def read(
        self, field: str, *, sequence: int, start: int = 0, stop: int | None = None
    ) -> NDArray[Any]:
        """Read retained gamma, filtered, pairwise, emissions or Viterbi rows."""
        if self.path is None:
            raise ValueError("Summary-only result has no retained time series")
        if sequence < 0 or sequence >= len(self.lengths):
            raise ValueError("sequence is out of range")
        allowed = {"smoothed", "filtered", "pairwise", "emissions", "viterbi"}
        if field not in allowed:
            raise ValueError(f"field must be one of {sorted(allowed)}")
        target = self.path / f"visit-{sequence}" / f"{field}.npy"
        if not target.exists():
            raise ValueError(f"{field} was not retained")
        values = np.load(target, mmap_mode="r", allow_pickle=False)
        return cast(NDArray[Any], np.asarray(values[start:stop]).copy())


def infer_recording(
    model: MultiMapPlaceFieldModel,
    reader: RecordingReader,
    *,
    chunk_size: int = 2048,
    output: str | Path | None = None,
    retention: Literal["summary", "disk"] = "summary",
    retain_pairwise: bool = False,
    retain_filtered: bool = False,
    viterbi: bool = False,
    algorithm: Literal["sequential", "parallel"] = "sequential",
) -> StreamingResult:
    """Exact multi-visit inference using disk boundaries and deterministic replay.

    Disk retention always stores smoothed probabilities and emissions. Pairwise,
    filtered and paths are opt-in and require disk retention. Summary results
    write only per-chunk boundaries, discarded on return or interruption.
    Caller owns the result directory; an existing output is never overwritten.
    Active buffers scale with C*N_block*K and C*K*K, independently of total T.
    Forward checkpoints scale on disk with ceil(T/C)*K; no host T array is needed.
    """
    model._check_fitted("infer_recording")
    chunk_size = validate_int(chunk_size, "chunk_size", positive=True)
    if is_set(model, "recording_schema_"):
        actual_schema = recording_schema(reader)
        if any(
            actual_schema.get(key) != value
            for key, value in model.recording_schema_.items()
        ):
            raise ValueError(
                "Recording neuron IDs/basis/geometry/transition schema differs from the fitted fields"
            )
    if algorithm not in ("sequential", "parallel"):
        raise ValueError("algorithm must be sequential or parallel")
    forward = forward_chunk if algorithm == "sequential" else parallel_forward_chunk
    backward = backward_chunk if algorithm == "sequential" else parallel_backward_chunk
    if (
        (reader.n_neurons, reader.n_basis) != (model.n_neurons_, model.n_basis_)
        or not reader.lengths
        or min(reader.lengths) < 1
    ):
        raise ValueError("Reader axes/visits must match the fitted model")
    if retention not in ("summary", "disk") or (retention == "disk" and output is None):
        raise ValueError("Disk retention requires an output directory")
    if retention == "summary" and (retain_pairwise or retain_filtered or viterbi):
        raise ValueError(
            "retain_pairwise, retain_filtered and viterbi require retention='disk'"
        )
    destination = None if output is None else Path(output)
    if destination is not None and destination.exists():
        raise FileExistsError(destination)
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
    root = Path(
        tempfile.mkdtemp(
            prefix="ssp-hmm-", dir=None if destination is None else destination.parent
        )
    )
    k = model.n_maps
    occupancy = np.zeros(k)
    counts = np.zeros((k, k))
    initial = np.zeros((len(reader.lengths), k))
    exposure = np.zeros((reader.n_neurons, k))
    present = np.zeros((len(reader.lengths), reader.n_neurons), dtype=np.int64)
    observed_bins, log_diag = 0, 0.0
    evidence_total, evidence_correction = 0.0, 0.0
    try:
        for visit, length in enumerate(reader.lengths):
            previous_observed_bins = observed_bins
            directory = root / f"visit-{visit}"
            directory.mkdir()
            n_chunks = (length + chunk_size - 1) // chunk_size
            checkpoints = np.lib.format.open_memmap(
                directory / "boundaries.npy",
                mode="w+",
                dtype=float,
                shape=(n_chunks, k),
            )
            checksums = np.lib.format.open_memmap(
                directory / "checksums.npy", mode="w+", dtype="S64", shape=(n_chunks,)
            )
            gamma_disk = (
                np.lib.format.open_memmap(
                    directory / "smoothed.npy",
                    mode="w+",
                    dtype=float,
                    shape=(length, k),
                )
                if retention == "disk"
                else None
            )
            emission_disk = (
                np.lib.format.open_memmap(
                    directory / "emissions.npy",
                    mode="w+",
                    dtype=float,
                    shape=(length, k),
                )
                if retention == "disk"
                else None
            )
            filters_disk = (
                np.lib.format.open_memmap(
                    directory / "filtered.npy",
                    mode="w+",
                    dtype=float,
                    shape=(length, k),
                )
                if retain_filtered
                else None
            )
            xi_disk = (
                np.lib.format.open_memmap(
                    directory / "pairwise.npy",
                    mode="w+",
                    dtype=float,
                    shape=(max(length - 1, 0), k, k),
                )
                if retain_pairwise and length > 1
                else None
            )
            if retain_pairwise and length == 1:
                np.save(directory / "pairwise.npy", np.empty((0, k, k)))
            pointers = (
                np.lib.format.open_memmap(
                    directory / "parents.npy",
                    mode="w+",
                    dtype=np.int32,
                    shape=(length, k),
                )
                if viterbi
                else None
            )
            previous = zero_preserving_log(model.init_map_prob_)
            mode_scores = previous
            for block in range(n_chunks):
                start, stop = block * chunk_size, min((block + 1) * chunk_size, length)
                write_mapped_block(checkpoints, block, np.asarray(previous))
                ll = emission_block(model, reader, visit, start, stop)
                edges = transition_block(model, reader, visit, start, stop)
                write_mapped_block(checksums, block, _digest(ll, edges).encode())
                previous, filters, increments = forward(
                    previous, edges, ll, jnp.asarray(start == 0)
                )
                values = np.asarray(increments)
                if not np.isfinite(values).all():
                    raise NonFiniteLikelihoodError(
                        f"Nonfinite streamed likelihood in visit {visit}, bins {start}:{stop}"
                    )
                part = math.fsum(values.tolist())
                corrected = part - evidence_correction
                updated = evidence_total + corrected
                evidence_correction = (updated - evidence_total) - corrected
                evidence_total = updated
                real_edges = edges[1:] if start == 0 else edges
                log_diag += float(
                    jnp.sum(
                        jnp.diagonal(zero_preserving_log(real_edges), axis1=1, axis2=2)
                    )
                )
                if emission_disk is not None:
                    write_mapped_block(
                        emission_disk, slice(start, stop), np.asarray(ll)
                    )
                if filters_disk is not None:
                    write_mapped_block(
                        filters_disk, slice(start, stop), np.exp(np.asarray(filters))
                    )
                if pointers is not None:
                    mode_scores, parents = viterbi_chunk(
                        mode_scores, edges, ll, jnp.asarray(start == 0)
                    )
                    write_mapped_block(
                        pointers, slice(start, stop), np.asarray(parents)
                    )
            next_beta = jnp.zeros(k)
            next_ll = jnp.zeros(k)
            next_edge = jnp.eye(k)
            for block in reversed(range(n_chunks)):
                start, stop = block * chunk_size, min((block + 1) * chunk_size, length)
                ll = emission_block(model, reader, visit, start, stop)
                edges = transition_block(model, reader, visit, start, stop)
                if _digest(ll, edges).encode() != read_mapped_block(checksums, block):
                    raise ValueError("Recording reader changed on replay")
                _, filters, _ = forward(
                    jnp.asarray(read_mapped_block(checkpoints, block)),
                    edges,
                    ll,
                    jnp.asarray(start == 0),
                )
                next_emissions = jnp.concatenate([ll[1:], next_ll[None]])
                next_edges = jnp.concatenate([edges[1:], next_edge[None]])
                valid = jnp.arange(start, stop) + 1 < length
                next_beta, gamma, xi = backward(
                    filters, next_edges, next_emissions, next_beta, valid
                )
                next_ll, next_edge = ll[0], edges[0]
                gg, xx = np.asarray(gamma), np.asarray(xi)
                if gamma_disk is not None:
                    write_mapped_block(gamma_disk, slice(start, stop), gg)
                occupancy += gg.sum(0)
                counts += xx.sum(0)
                if start == 0:
                    initial[visit] = gg[0]
                if xi_disk is not None:
                    write_mapped_block(
                        xi_disk,
                        slice(start, min(stop, length - 1)),
                        xx[: min(stop, length - 1) - start],
                    )
                observed = np.zeros(stop - start, dtype=bool)
                for n in range(0, reader.n_neurons, model.neuron_batch_size):
                    neurons = slice(
                        n, min(n + model.neuron_batch_size, reader.n_neurons)
                    )
                    mask = reader.read_counts(visit, start, stop, neurons).mask
                    exposure[neurons] += mask.T @ gg * model.dt
                    present[visit, neurons] |= mask.any(0)
                    observed |= mask.any(1)
                observed_bins += int(observed.sum())
            if observed_bins == previous_observed_bins:
                raise ValueError(f"Visit {visit} has no observed entries")
            if pointers is not None:
                path = np.lib.format.open_memmap(
                    directory / "viterbi.npy",
                    mode="w+",
                    dtype=np.int32,
                    shape=(length,),
                )
                state = int(jnp.argmax(mode_scores))
                for block in reversed(range(n_chunks)):
                    start, stop = (
                        block * chunk_size,
                        min((block + 1) * chunk_size, length),
                    )
                    parent_rows = read_mapped_block(pointers, slice(start, stop))
                    values = np.empty(stop - start, dtype=np.int32)
                    for index in reversed(range(stop - start)):
                        values[index] = state
                        state = int(parent_rows[index, state])
                    write_mapped_block(path, slice(start, stop), values)
                path.flush()
                del path, pointers
                (directory / "parents.npy").unlink()
            for value in (
                checkpoints,
                checksums,
                gamma_disk,
                emission_disk,
                filters_disk,
                xi_disk,
            ):
                if value is not None:
                    value.flush()
            del checkpoints, checksums, gamma_disk, emission_disk, filters_disk, xi_disk
            for name in ("boundaries.npy", "checksums.npy"):
                (directory / name).unlink()
        likelihood = evidence_total
        summary = dict(
            log_likelihood=likelihood,
            occupancy=occupancy.tolist(),
            transition_counts=counts.tolist(),
            initial_probabilities=initial.tolist(),
            observed_exposure=exposure.tolist(),
            observed_bins=observed_bins,
            identity_overlap=(present @ present.T).tolist(),
            identity_overlap_connected=identity_overlap_connected(present @ present.T),
            transition_log_diagonal_sum=log_diag,
            lengths=reader.lengths,
            source_fingerprint=reader.fingerprint,
            metadata=dict(reader.metadata),
        )
        (root / "result.json").write_text(
            json.dumps(summary, indent=2, default=json_array_default) + "\n"
        )
        if retention == "disk":
            assert destination is not None
            root.rename(destination)
            result_path = destination
        else:
            shutil.rmtree(root)
            result_path = None
        return StreamingResult(
            likelihood,
            occupancy,
            counts,
            initial,
            exposure,
            observed_bins,
            present @ present.T,
            log_diag,
            reader.lengths,
            result_path,
        )
    except BaseException:  # Includes KeyboardInterrupt: T-scale scratch files.
        shutil.rmtree(root, ignore_errors=True)
        raise
