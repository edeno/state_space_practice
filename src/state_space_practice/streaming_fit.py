"""Frozen-E-step out-of-core EM, replayed GLMs and durable iteration restart."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import logsumexp
from numpy.typing import NDArray

from state_space_practice.discrete_transitions import (
    centered_softmax,
    centered_softmax_inverse,
    relabel_transition_weights,
)
from state_space_practice.em_driver import restore_attributes, snapshot_attributes
from state_space_practice.exceptions import NonFiniteLikelihoodError
from state_space_practice.fitted_state import is_set
from state_space_practice.recording_support import recording_support
from state_space_practice.recordings import (
    RecordingReader,
    identity_overlap_connected,
    read_mapped_block,
    recording_schema,
    write_mapped_block,
)
from state_space_practice.streaming_hmm import StreamingResult, infer_recording
from state_space_practice.switching_point_process import _ridged_newton_direction
from state_space_practice.utils import (
    typed_jit,
    validate_int,
    validate_scalar,
    zero_preserving_log,
)

if TYPE_CHECKING:
    from state_space_practice.multi_map_place_field import (
        GLMSolution,
        MultiMapPlaceFieldModel,
    )

logger = logging.getLogger(__name__)
InitialReader = Callable[[int, int, int], NDArray[np.float64]]


class GLMStatistics(NamedTuple):
    """Bounded neuron-block loss/gradient/curvature, exposure and count scale."""

    loss: Array
    gradient: Array
    curvature: Array
    exposure: Array
    spike_mass: Array


@typed_jit
def glm_block_statistics(
    z: Array, y: Array, mask: Array, gamma: Array, weights: Array, dt: float
) -> GLMStatistics:
    """Data terms only; each neuron/map prior is added after pooling all visits."""
    exposure = mask[:, :, None] * gamma[:, None, :]
    counts = jnp.where(mask, y, 0.0)
    eta = jnp.where(
        exposure > 0,
        jnp.einsum("tb,nbk->tnk", z, weights, precision=jax.lax.Precision.HIGHEST)
        + jnp.log(dt),
        0.0,
    )
    mu = jnp.exp(eta)
    loss = jnp.sum(exposure * (mu - counts[:, :, None] * eta), axis=0)
    gradient = jnp.einsum(
        "tb,tnk->nbk",
        z,
        exposure * (mu - counts[:, :, None]),
        precision=jax.lax.Precision.HIGHEST,
    )
    curvature = jnp.einsum(
        "tb,tnk,tc->nkbc", z, exposure * mu, z, precision=jax.lax.Precision.HIGHEST
    )
    return GLMStatistics(
        loss,
        gradient,
        curvature,
        exposure.sum(0),
        jnp.sum(exposure * counts[:, :, None], axis=0),
    )


@typed_jit
def _window_projection(z: Array, y: Array, mask: Array, penalty: Array) -> Array:
    rhs = jnp.einsum(
        "tb,tn->nb", z, jnp.where(mask, y, 0.0), precision=jax.lax.Precision.HIGHEST
    )
    ridge = penalty + 1e-6 * jnp.eye(z.shape[1])

    def common(_: None) -> Array:
        gram = z.T @ (mask[:, :1] * z) + ridge
        return cast(Array, jnp.linalg.solve(gram, rhs.T).T)

    def individual(_: None) -> Array:
        gram = (
            jnp.einsum(
                "tn,tb,tc->nbc",
                mask.astype(float),
                z,
                z,
                precision=jax.lax.Precision.HIGHEST,
            )
            + ridge[None]
        )
        return cast(Array, jax.vmap(jnp.linalg.solve)(gram, rhs))

    coefficients = jax.lax.cond(jnp.all(mask == mask[:, :1]), common, individual, None)
    return jnp.where((mask.sum(0) >= z.shape[1] + 1)[:, None], coefficients, jnp.nan)


@partial(typed_jit, static_argnames=("max_iter",))
def _solve_aggregated_fields(
    grid: Array,
    counts: Array,
    exposure: Array,
    weights: Array,
    penalty: Array,
    dt: float,
    *,
    max_iter: int,
    tol: float,
) -> GLMSolution:
    """Compile once per bounded solver shape, vectorizing only its neuron block."""
    from state_space_practice.multi_map_place_field import _weighted_poisson_glm_newton

    def neuron(y: Array, e: Array, w: Array) -> GLMSolution:
        return jax.vmap(
            lambda yy, ee, ww: _weighted_poisson_glm_newton(
                grid, yy, ee, penalty, ww, dt, max_iter=max_iter, tol=tol
            )
        )(y.T, e.T, w.T)

    return jax.vmap(neuron)(
        counts.transpose(1, 0, 2), exposure.transpose(1, 0, 2), weights
    )


def _cluster_features(x: NDArray[np.float64], k: int, seed: int) -> NDArray[np.float64]:
    valid_rows = np.isfinite(x).any(-1)
    x = x[valid_rows]
    if len(x) < k:
        raise ValueError(
            "Too few supported initialization windows; supply an initial reader"
        )
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    for iteration in range(50):
        common = np.isfinite(x[:, None]) & np.isfinite(centers[None])
        distances = np.where(common, x[:, None] - centers[None], 0.0) ** 2
        distances = distances.sum(-1) / np.maximum(common.sum(-1), 1)
        distances[common.sum(-1) == 0] = np.inf
        labels = distances.argmin(-1)
        updated = centers.copy()
        for state in range(k):
            members = x[labels == state]
            if len(members):
                valid = np.isfinite(members)
                mass = valid.sum(0)
                updated[state] = np.where(
                    mass > 0,
                    np.where(valid, members, 0).sum(0) / np.maximum(mass, 1),
                    np.nan,
                )
        if iteration and np.array_equal(updated, centers, equal_nan=True):
            break
        centers = updated
    return cast(NDArray[np.float64], centers)


def initialize_recording(
    model: MultiMapPlaceFieldModel,
    reader: RecordingReader,
    root: Path,
    *,
    chunk_size: int,
    max_init_windows: int,
    initial: InitialReader | None,
) -> list[Path]:
    """Bounded reservoir of within-visit windows; mask-aware spatial projections."""
    model.n_neurons_, model.n_basis_, model.n_time_ = (
        reader.n_neurons,
        reader.n_basis,
        sum(reader.lengths),
    )
    p = model._resolve_penalty(reader.n_basis)
    window = min(model.init_window_bins, chunk_size)
    windows_per_visit = np.array(
        [(length + window - 1) // window for length in reader.lengths]
    )
    offsets = np.r_[0, np.cumsum(windows_per_visit)]
    chosen = np.sort(
        np.random.default_rng(model.seed).choice(
            int(offsets[-1]), min(max_init_windows, int(offsets[-1])), replace=False
        )
    )
    exact_grid = reader.design_grid()
    anchor_ids: NDArray[np.int64] | None = None
    if exact_grid is not None and initial is None and model.n_maps > 1:
        candidates: set[int] = set()
        for index in chosen:
            visit = int(np.searchsorted(offsets[1:], index, side="right"))
            start = int(index - offsets[visit]) * window
            ids = reader.read_indices(
                visit, start, min(start + window, reader.lengths[visit])
            )
            assert ids is not None
            candidates.update(map(int, np.unique(ids)))
        candidates_array = np.array(sorted(candidates), dtype=np.int64)
        anchor_ids = np.sort(
            np.random.default_rng(model.seed + 1).choice(
                candidates_array, min(64, len(candidates_array)), replace=False
            )
        )

    def feature(visit: int, start: int, stop: int) -> NDArray[np.float64]:
        z = jnp.asarray(reader.read_design(visit, start, stop))
        feature_size = reader.n_basis if anchor_ids is None else len(anchor_ids)
        values = np.empty((reader.n_neurons, feature_size))
        ids = None if anchor_ids is None else reader.read_indices(visit, start, stop)
        for n in range(0, reader.n_neurons, model.neuron_batch_size):
            neurons = slice(n, min(n + model.neuron_batch_size, reader.n_neurons))
            block = reader.read_counts(visit, start, stop, neurons)
            coefficients = np.asarray(
                _window_projection(
                    z, jnp.asarray(block.counts), jnp.asarray(block.mask), p
                )
            )
            if anchor_ids is None:
                observed_strength = np.einsum(
                    "tn,tb->nb", block.mask.astype(float), np.asarray(z) ** 2
                )
                supported = observed_strength > 1e-8 * np.maximum(
                    observed_strength.max(1, keepdims=True), 1.0
                )
                values[neurons] = np.where(supported, coefficients, np.nan)
            else:
                assert exact_grid is not None and ids is not None
                projected = coefficients @ exact_grid[anchor_ids].T
                exposure = np.zeros((len(anchor_ids), neurons.stop - n))
                indices = np.searchsorted(anchor_ids, ids)
                valid = (indices < len(anchor_ids)) & (
                    anchor_ids[np.minimum(indices, len(anchor_ids) - 1)] == ids
                )
                np.add.at(exposure, indices[valid], block.mask[valid].astype(float))
                values[neurons] = np.where(exposure.T > 0, projected, np.nan)
        return cast(NDArray[np.float64], values.ravel())

    centers = None
    if model.n_maps > 1 and initial is None:
        samples = []
        for index in chosen:
            visit = int(np.searchsorted(offsets[1:], index, side="right"))
            start = int(index - offsets[visit]) * window
            samples.append(
                feature(visit, start, min(start + window, reader.lengths[visit]))
            )
        centers = _cluster_features(np.stack(samples), model.n_maps, model.seed)
    gram = np.zeros((reader.n_basis, reader.n_basis))
    constant_rhs = np.zeros(reader.n_basis)
    counts = np.zeros((reader.n_neurons, model.n_maps))
    exposure = np.zeros_like(counts)
    paths = []
    for visit, length in enumerate(reader.lengths):
        path = root / f"initial-{visit}.npy"
        gamma = np.lib.format.open_memmap(
            path, mode="w+", dtype=float, shape=(length, model.n_maps)
        )
        for start in range(0, length, window):
            stop = min(start + window, length)
            z = reader.read_design(visit, start, stop)
            if initial is not None:
                responsibilities = np.asarray(initial(visit, start, stop), dtype=float)
            elif centers is None:
                responsibilities = np.ones((stop - start, 1))
            else:
                f = feature(visit, start, stop)
                common = np.isfinite(centers) & np.isfinite(f)[None]
                distances = np.where(common, centers - f[None], 0) ** 2
                distances = distances.sum(-1) / np.maximum(common.sum(-1), 1)
                distances[common.sum(-1) == 0] = np.inf
                label = int(distances.argmin())
                probabilities = 0.05 / model.n_maps + 0.95 * np.eye(model.n_maps)[label]
                if not common.any():
                    probabilities = np.ones(model.n_maps) / model.n_maps
                responsibilities = np.broadcast_to(
                    probabilities, (stop - start, model.n_maps)
                )
            if (
                responsibilities.shape != (stop - start, model.n_maps)
                or not np.isfinite(responsibilities).all()
                or np.any(responsibilities < 0)
                or not np.allclose(responsibilities.sum(1), 1)
            ):
                raise ValueError(
                    "Initial reader must return normalized (C,K) responsibilities"
                )
            write_mapped_block(gamma, slice(start, stop), responsibilities)
            gram += z.T @ z
            constant_rhs += z.sum(0)
            for n in range(0, reader.n_neurons, model.neuron_batch_size):
                neurons = slice(n, min(n + model.neuron_batch_size, reader.n_neurons))
                block = reader.read_counts(visit, start, stop, neurons)
                exposure[neurons] += block.mask.T @ responsibilities
                counts[neurons] += (
                    np.where(block.mask, block.counts, 0).T @ responsibilities
                )
        gamma.flush()
        del gamma
        paths.append(path)
    direction = np.linalg.lstsq(gram, constant_rhs, rcond=None)[0]
    model.weights_ = jnp.asarray(
        np.einsum(
            "nk,b->nbk",
            np.where(
                exposure > 0, np.log((counts + 0.1) / (exposure + 0.1) / model.dt), 0.0
            ),
            direction,
        )
    )
    stay = model.init_transition_diag
    a = (
        np.ones((1, 1))
        if model.n_maps == 1
        else np.full((model.n_maps, model.n_maps), (1 - stay) / (model.n_maps - 1))
    )
    np.fill_diagonal(a, 1 if model.n_maps == 1 else stay)
    model.transition_matrix_ = jnp.asarray(a)
    model.init_map_prob_ = jnp.ones(model.n_maps) / model.n_maps
    u = None if not reader.n_covariates else np.zeros((1, reader.n_covariates))
    model._bind_transition_covariates(u, 1, reset=True)
    return paths


def update_recording_weights(
    model: MultiMapPlaceFieldModel,
    reader: RecordingReader,
    gamma_paths: list[Path],
    *,
    chunk_size: int,
    max_iter: int = 40,
    tol: float = 1e-8,
) -> None:
    """Replay frozen gamma for Newton/line search, or aggregate exact design rows."""
    p = model._resolve_penalty(reader.n_basis)
    grid = reader.design_grid()
    weights = np.asarray(model.weights_).copy()
    converged = np.zeros((reader.n_neurons, model.n_maps), bool)
    stalled = np.zeros_like(converged)
    support = np.zeros_like(converged)
    gamma_arrays = [
        np.load(path, mmap_mode="r", allow_pickle=False) for path in gamma_paths
    ]
    for n in range(0, reader.n_neurons, model.neuron_batch_size):
        neurons = slice(n, min(n + model.neuron_batch_size, reader.n_neurons))
        current = jnp.asarray(weights[neurons])
        if grid is not None:
            # Exact complete-row exposure/count sufficient statistics. No position binning.
            exposure = jnp.zeros((len(grid), neurons.stop - n, model.n_maps))
            count = jnp.zeros_like(exposure)
            for visit, length in enumerate(reader.lengths):
                for start in range(0, length, chunk_size):
                    stop = min(start + chunk_size, length)
                    ids = reader.read_indices(visit, start, stop)
                    if ids is None or np.any(ids < 0) or np.any(ids >= len(grid)):
                        raise ValueError("Reader exact row IDs are invalid")
                    block = reader.read_counts(visit, start, stop, neurons)
                    gamma = jnp.asarray(
                        read_mapped_block(gamma_arrays[visit], slice(start, stop))
                    )
                    contribution = jnp.asarray(block.mask)[:, :, None] * gamma[:, None]
                    exposure += jax.ops.segment_sum(
                        contribution, jnp.asarray(ids), num_segments=len(grid)
                    )
                    count += jax.ops.segment_sum(
                        contribution
                        * jnp.asarray(np.where(block.mask, block.counts, 0))[
                            :, :, None
                        ],
                        jnp.asarray(ids),
                        num_segments=len(grid),
                    )
            keep = exposure.sum(0) >= reader.n_basis + 1
            means = count / jnp.where(exposure > 0, exposure, 1)
            solution = _solve_aggregated_fields(
                jnp.asarray(grid),
                means,
                exposure,
                current,
                p,
                model.dt,
                max_iter=max_iter,
                tol=tol,
            )
            new_weights = solution.weights.transpose(0, 2, 1)
            current = jnp.where(keep[:, None], new_weights, current)
            converged[neurons] = np.asarray(solution.converged & keep)
            stalled[neurons] = np.asarray(solution.stalled & keep)
        else:

            def statistics(w: Array, neurons: slice = neurons) -> GLMStatistics:
                total = GLMStatistics(
                    jnp.zeros((len(w), model.n_maps)),
                    jnp.zeros_like(w),
                    jnp.zeros((len(w), model.n_maps, reader.n_basis, reader.n_basis)),
                    jnp.zeros((len(w), model.n_maps)),
                    jnp.zeros((len(w), model.n_maps)),
                )
                for visit, length in enumerate(reader.lengths):
                    for start in range(0, length, chunk_size):
                        stop = min(start + chunk_size, length)
                        block = reader.read_counts(visit, start, stop, neurons)
                        values = glm_block_statistics(
                            jnp.asarray(reader.read_design(visit, start, stop)),
                            jnp.asarray(block.counts),
                            jnp.asarray(block.mask),
                            jnp.asarray(
                                read_mapped_block(
                                    gamma_arrays[visit], slice(start, stop)
                                )
                            ),
                            w,
                            model.dt,
                        )
                        total = GLMStatistics(
                            *(a + b for a, b in zip(total, values, strict=True))
                        )
                return GLMStatistics(
                    total.loss + 0.5 * jnp.einsum("nbk,bc,nck->nk", w, p, w),
                    total.gradient + jnp.einsum("bc,nck->nbk", p, w),
                    total.curvature + p[None, None],
                    total.exposure,
                    total.spike_mass,
                )

            stats = statistics(current)
            keep = stats.exposure >= reader.n_basis + 1
            scale = 1 + stats.spike_mass
            for _ in range(max_iter):
                done = jnp.max(jnp.abs(stats.gradient), axis=1) <= tol * scale
                active = keep & ~done
                if not bool(jnp.any(active)):
                    break
                direction = jax.vmap(jax.vmap(_ridged_newton_direction))(
                    stats.curvature, stats.gradient.transpose(0, 2, 1)
                ).transpose(0, 2, 1)
                descent = jnp.sum(stats.gradient * direction, axis=1)
                alpha = jnp.ones(active.shape)
                accepted = ~active
                updated = current
                for _ in range(40):
                    trial = current - alpha[:, None] * direction
                    trial_stats = statistics(trial)
                    ok = (
                        jnp.isfinite(trial_stats.loss)
                        & (trial_stats.loss <= stats.loss - 1e-4 * alpha * descent)
                    ) & ~accepted
                    updated = jnp.where(ok[:, None], trial, updated)
                    accepted |= ok
                    if bool(jnp.all(accepted)):
                        break
                    alpha = jnp.where(accepted, alpha, alpha * 0.5)
                stalled[neurons] |= np.asarray(active & ~accepted)
                if bool(jnp.all(updated == current)):
                    break
                current = updated
                stats = statistics(current)
            converged[neurons] = np.asarray(
                (jnp.max(jnp.abs(stats.gradient), axis=1) <= tol * scale) & keep
            )
        support[neurons] = np.asarray(keep)
        weights[neurons] = np.asarray(current)
    model.weights_ = jnp.asarray(weights)
    model.glm_converged_ = jnp.asarray(converged)
    model.glm_stalled_ = jnp.asarray(stalled)
    model.glm_supported_ = jnp.asarray(support)


def _transition_prior(model: MultiMapPlaceFieldModel, result: StreamingResult) -> float:
    if not is_set(model, "transition_weights_"):
        return (
            0.0
            if not model.transition_pseudocount
            else float(
                model.transition_pseudocount
                * jnp.trace(zero_preserving_log(model.transition_matrix_))
            )
        )
    n_edges = sum(length - 1 for length in result.lengths)
    if not n_edges:
        return 0.0
    g = np.asarray(model.transition_weights_)
    full = np.concatenate([g, np.zeros((*g.shape[:2], 1))], axis=-1)
    full -= full[
        :,
        :,
        model._transition_penalty_reference : model._transition_penalty_reference + 1,
    ]
    return (
        model.transition_pseudocount * result.transition_log_diagonal_sum / n_edges
        - n_edges * model.transition_regularization * float(np.sum(full**2))
    )


@typed_jit
def _transition_statistics(
    coefficients: Array, design: Array, responses: Array
) -> tuple[Array, Array, Array]:
    """Multinomial row data terms, with a fixed final reference category."""
    logits = design @ coefficients
    full = jnp.concatenate([logits, jnp.zeros((len(logits), 1))], axis=-1)
    logp = full - logsumexp(full, axis=-1, keepdims=True)
    probabilities = jnp.exp(logp[:, :-1])
    mass = responses.sum(-1)
    loss = -jnp.sum(responses * logp)
    gradient = design.T @ (mass[:, None] * probabilities - responses[:, :-1])
    information = (
        jax.vmap(jnp.diag)(probabilities)
        - probabilities[:, :, None] * probabilities[:, None, :]
    ) * mass[:, None, None]
    hessian = jnp.einsum("ta,tij,tb->aibj", design, information, design).reshape(
        coefficients.size, coefficients.size
    )
    return loss, gradient, hessian


def update_recording_transitions(
    model: MultiMapPlaceFieldModel,
    reader: RecordingReader,
    result: StreamingResult,
    *,
    chunk_size: int,
) -> None:
    if not is_set(model, "transition_weights_"):
        counts = result.transition_counts + model.transition_pseudocount * np.eye(
            model.n_maps
        )
        totals = counts.sum(1, keepdims=True)
        model.transition_matrix_ = jnp.asarray(
            np.where(
                totals > 0,
                counts / np.where(totals > 0, totals, 1),
                np.asarray(model.transition_matrix_),
            )
        )
        return
    if model.n_maps == 1 or sum(reader.lengths) == len(reader.lengths):
        return
    assert result.path is not None
    r = model._transition_penalty_reference
    perm = np.r_[np.delete(np.arange(model.n_maps), r), r]
    inverse = np.argsort(perm)
    coefficients = np.concatenate(
        [
            np.asarray(
                centered_softmax_inverse(
                    model.transition_matrix_[perm][:, perm], minimum_probability=0.0
                )
            )[None],
            np.asarray(relabel_transition_weights(model.transition_weights_, perm)),
        ]
    )
    result_path = result.path
    n_edges = sum(length - 1 for length in reader.lengths)
    for source in range(model.n_maps):
        if result.transition_counts[perm[source]].sum() < coefficients.shape[0] + 1:
            continue

        def statistics(w: Array, source: int = source) -> tuple[Array, Array, Array]:
            loss = jnp.asarray(0.0)
            gradient = jnp.zeros_like(w)
            curvature = jnp.zeros((w.size, w.size))
            for visit, length in enumerate(reader.lengths):
                if length <= 1:
                    continue
                pairs = np.load(
                    result_path / f"visit-{visit}" / "pairwise.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                )
                for start in range(1, length, chunk_size):
                    stop = min(start + chunk_size, length)
                    u = reader.read_covariates(visit, start, stop)
                    assert u is not None
                    design = jnp.concatenate(
                        [jnp.ones((stop - start, 1)), jnp.asarray(u)], axis=1
                    )
                    q = read_mapped_block(
                        pairs, (slice(start - 1, stop - 1), perm[source])
                    )[:, perm].copy()
                    q[:, source] += model.transition_pseudocount / n_edges
                    ll, g, h = _transition_statistics(w, design, jnp.asarray(q))
                    loss += ll
                    gradient += g
                    curvature += h
            penalty = n_edges * model.transition_regularization
            loss += penalty * jnp.sum(w[1:] ** 2)
            gradient = gradient.at[1:].add(2 * penalty * w[1:])
            diagonal = jnp.concatenate(
                [jnp.zeros(w.shape[1]), jnp.full(w[1:].size, 2 * penalty)]
            )
            return loss, gradient, curvature + jnp.diag(diagonal)

        w = jnp.asarray(coefficients[:, source])
        for _ in range(100):
            loss, g, h = statistics(w)
            if float(jnp.max(jnp.abs(g))) <= 1e-8 * (
                1 + result.transition_counts[perm[source]].sum()
            ):
                break
            direction = _ridged_newton_direction(h, g.ravel()).reshape(w.shape)
            descent = jnp.sum(g * direction)
            alpha = 1.0
            updated = w
            for _ in range(40):
                trial = w - alpha * direction
                trial_loss = statistics(trial)[0]
                if bool(
                    jnp.isfinite(trial_loss)
                    & (trial_loss <= loss - 1e-4 * alpha * descent)
                ):
                    updated = trial
                    break
                alpha *= 0.5
            if bool(jnp.all(updated == w)):
                break
            w = updated
        coefficients[:, source] = np.asarray(w)
    model.transition_matrix_ = centered_softmax(jnp.asarray(coefficients[0]))[inverse][
        :, inverse
    ]
    model.transition_logits_ = centered_softmax_inverse(
        model.transition_matrix_, minimum_probability=0.0
    )
    model.transition_weights_ = relabel_transition_weights(
        jnp.asarray(coefficients[1:]), inverse
    )


def _configuration(
    model: MultiMapPlaceFieldModel,
    reader: RecordingReader,
    chunk_size: int,
    max_newton_iter: int,
    tol: float,
    max_init_windows: int,
    hmm_algorithm: str,
) -> dict[str, Any]:
    return dict(
        version=2,
        initialization="observed-row-anchors-v1",
        hmm_algorithm=hmm_algorithm,
        init_transition_diag=model.init_transition_diag,
        fingerprint=reader.fingerprint,
        schema=recording_schema(reader),
        lengths=list(reader.lengths),
        n_neurons=reader.n_neurons,
        n_basis=reader.n_basis,
        n_covariates=reader.n_covariates,
        n_maps=model.n_maps,
        dt=model.dt,
        penalty=np.asarray(model._resolve_penalty(reader.n_basis)).tolist(),
        transition_pseudocount=model.transition_pseudocount,
        transition_regularization=model.transition_regularization,
        seed=model.seed,
        init_window_bins=model.init_window_bins,
        max_init_windows=max_init_windows,
        chunk_size=chunk_size,
        neuron_batch_size=model.neuron_batch_size,
        batch_size=model.batch_size,
        max_newton_iter=max_newton_iter,
        tol=tol,
    )


def save_checkpoint(
    path: Path,
    model: MultiMapPlaceFieldModel,
    config: dict[str, Any],
    history: list[float],
    converged: bool,
) -> None:
    """Atomically publish accepted parameter state; never an in-progress M-step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {
        name: np.asarray(getattr(model, name))
        for name in (
            "weights_",
            "transition_matrix_",
            "init_map_prob_",
            "transition_weights_",
            "glm_converged_",
            "glm_stalled_",
            "glm_supported_",
        )
        if is_set(model, name)
    }
    values["manifest"] = np.asarray(
        json.dumps(
            dict(
                config=config,
                history=history,
                converged=converged,
                penalty_reference=model._transition_penalty_reference,
            )
        )
    )
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", delete=False
    ) as file:
        temporary = Path(file.name)
        np.savez(file, **cast(dict[str, Any], values))
        file.flush()
        import os

        os.fsync(file.fileno())
    temporary.replace(path)


def load_checkpoint(
    path: Path, model: MultiMapPlaceFieldModel, config: dict[str, Any]
) -> tuple[list[float], bool]:
    with np.load(path, allow_pickle=False) as saved:
        manifest = json.loads(str(saved["manifest"]))
        if manifest["config"] != config:
            raise ValueError(
                "Checkpoint configuration/source differs from recording or model"
            )
        # Restore a complete checkpoint-owned state, including absent optional
        # fields. Reusing a fitted model must equal restoring into a fresh one.
        model._bind_transition_covariates(None, 1, reset=True)
        for name in ("glm_converged_", "glm_stalled_", "glm_supported_"):
            if name not in saved.files and is_set(model, name):
                delattr(model, name)
        for name in saved.files:
            if name != "manifest":
                setattr(model, name, jnp.asarray(saved[name]))
        model._transition_penalty_reference = manifest["penalty_reference"]
        if is_set(model, "transition_weights_"):
            model._transition_covariates = jnp.zeros((1, config["n_covariates"]))
            model.transition_logits_ = centered_softmax_inverse(
                model.transition_matrix_, minimum_probability=0.0
            )
        model.recording_schema_ = config["schema"]
        model.n_neurons_, model.n_basis_, model.n_time_ = (
            config["n_neurons"],
            config["n_basis"],
            sum(config["lengths"]),
        )
        return list(manifest["history"]), bool(manifest["converged"])


def fit_recording(
    model: MultiMapPlaceFieldModel,
    reader: RecordingReader,
    *,
    work_dir: str | Path,
    chunk_size: int = 2048,
    max_iter: int = 50,
    max_newton_iter: int = 40,
    tol: float = 1e-6,
    max_init_windows: int = 128,
    initial: InitialReader | None = None,
    resume: bool = False,
    retain_posterior: bool = False,
    support_neurons: tuple[int, ...] = (),
    hmm_algorithm: Literal["sequential", "parallel"] = "sequential",
) -> MultiMapPlaceFieldModel:
    """Out-of-core fixed-K EM with durable accepted-iteration restart.

    ``max_iter`` is the total accepted iteration budget, including resumed ones.
    A mid-iteration interruption replays from the last atomic parameter checkpoint.
    Full arrays are exposed only through ``streaming_result_``, never dense attrs.
    EM is supported; large-recording SGD remains gated on checkpointed derivatives.
    """
    chunk_size = validate_int(chunk_size, "chunk_size", positive=True)
    max_iter = validate_int(max_iter, "max_iter", positive=True)
    max_newton_iter = validate_int(max_newton_iter, "max_newton_iter", positive=True)
    max_init_windows = validate_int(max_init_windows, "max_init_windows", positive=True)
    tol = validate_scalar(tol, "tol", positive=True)
    if is_set(model, "weights_") and (reader.n_neurons, reader.n_basis) != (
        model.n_neurons_,
        model.n_basis_,
    ):
        raise ValueError("Recording neuron/basis axes must match the fitted model")
    if hmm_algorithm not in ("sequential", "parallel"):
        raise ValueError("hmm_algorithm must be sequential or parallel")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = work / "checkpoint.npz"
    if checkpoint.exists() and not resume:
        raise FileExistsError("Checkpoint exists; use resume=True or another work_dir")
    if resume and not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    config = _configuration(
        model, reader, chunk_size, max_newton_iter, tol, max_init_windows, hmm_algorithm
    )
    original = snapshot_attributes(model, model._state_keys)
    scratch = Path(tempfile.mkdtemp(prefix="iteration-", dir=work))
    profile = {
        "initialization_seconds": 0.0,
        "initial_glm_seconds": 0.0,
        "e_step_seconds": 0.0,
        "m_step_seconds": 0.0,
        "final_inference_seconds": 0.0,
    }
    history: list[float] = []
    converged = False
    accepted_state = None
    result: StreamingResult | None = None
    try:
        if resume:
            history, converged = load_checkpoint(checkpoint, model, config)
            accepted_state = snapshot_attributes(model, model._state_keys)
        else:
            model.recording_schema_ = config["schema"]
            stage_start = time.perf_counter()
            paths = initialize_recording(
                model,
                reader,
                scratch,
                chunk_size=chunk_size,
                max_init_windows=max_init_windows,
                initial=initial,
            )
            profile["initialization_seconds"] = time.perf_counter() - stage_start
            stage_start = time.perf_counter()
            update_recording_weights(
                model, reader, paths, chunk_size=chunk_size, max_iter=max_newton_iter
            )

            profile["initial_glm_seconds"] = time.perf_counter() - stage_start

        def e_step(index: int) -> tuple[StreamingResult, float]:
            if reader.fingerprint != config["fingerprint"]:
                raise ValueError("Recording source changed during fitting")
            stage_start = time.perf_counter()
            result = infer_recording(
                model,
                reader,
                chunk_size=chunk_size,
                output=scratch / f"e-step-{index}",
                retention="disk",
                retain_pairwise=is_set(model, "transition_weights_"),
                algorithm=hmm_algorithm,
            )
            prior = -0.5 * float(
                jnp.einsum(
                    "nbk,bc,nck->",
                    model.weights_,
                    model._resolve_penalty(reader.n_basis),
                    model.weights_,
                )
            ) + _transition_prior(model, result)
            profile["e_step_seconds"] += time.perf_counter() - stage_start
            return result, result.log_likelihood + prior

        result, objective = e_step(max(len(history) - 1, 0))
        if history:
            if not np.isclose(objective, history[-1], rtol=1e-12, atol=1e-9):
                raise ValueError("Checkpoint objective failed deterministic replay")
        else:
            history.append(objective)
            save_checkpoint(checkpoint, model, config, history, False)
            accepted_state = snapshot_attributes(model, model._state_keys)
        while len(history) < max_iter and not converged:
            assert result.path is not None
            paths = [
                result.path / f"visit-{v}" / "smoothed.npy"
                for v in range(len(reader.lengths))
            ]
            stage_start = time.perf_counter()
            update_recording_weights(
                model, reader, paths, chunk_size=chunk_size, max_iter=max_newton_iter
            )
            update_recording_transitions(model, reader, result, chunk_size=chunk_size)
            model.init_map_prob_ = jnp.asarray(result.initial_probabilities.mean(0))
            profile["m_step_seconds"] += time.perf_counter() - stage_start
            try:
                next_result, next_objective = e_step(len(history))
            except NonFiniteLikelihoodError:
                assert accepted_state is not None
                restore_attributes(model, accepted_state)
                logger.warning(
                    "Streamed EM update produced nonfinite evidence; restored accepted parameters"
                )
                break
            if not np.isfinite(
                next_objective
            ) or next_objective < objective - 1e-10 * max(1, abs(objective)):
                assert accepted_state is not None
                restore_attributes(model, accepted_state)
                shutil.rmtree(
                    next_result.path or scratch / "unused", ignore_errors=True
                )
                logger.warning(
                    "Streamed EM update decreased the objective; restored accepted parameters"
                )
                break
            converged = abs(next_objective - objective) <= tol * (1 + abs(objective))
            history.append(next_objective)
            objective = next_objective
            shutil.rmtree(result.path, ignore_errors=True)
            result = next_result
            save_checkpoint(checkpoint, model, config, history, converged)
            accepted_state = snapshot_attributes(model, model._state_keys)
            logger.info(
                "Streamed EM accepted iteration %d objective %.6f",
                len(history),
                objective,
            )
        assert result is not None
        # One global display permutation; durable checkpoints keep stable optimization coordinates.
        order = np.argsort(-result.occupancy, kind="stable")
        model.weights_ = model.weights_[..., order]
        model.transition_matrix_ = model.transition_matrix_[order][:, order]
        model.init_map_prob_ = model.init_map_prob_[order]
        if is_set(model, "transition_weights_"):
            model.transition_weights_ = relabel_transition_weights(
                model.transition_weights_, order
            )
            model.transition_logits_ = centered_softmax_inverse(
                model.transition_matrix_, minimum_probability=0.0
            )
            model._transition_penalty_reference = int(
                np.flatnonzero(order == model._transition_penalty_reference)[0]
            )
        for name in ("glm_supported_", "glm_converged_", "glm_stalled_"):
            if is_set(model, name):
                setattr(model, name, getattr(model, name)[..., order])
        if support_neurons:
            assert result.path is not None
            support = recording_support(
                reader,
                [
                    result.path / f"visit-{v}" / "smoothed.npy"
                    for v in range(len(reader.lengths))
                ],
                support_neurons,
                dt=model.dt,
                chunk_size=chunk_size,
            )
            model.recording_support_ = replace(
                support,
                exposure_seconds=support.exposure_seconds[..., order],
                confident_seconds=support.confident_seconds[..., order],
                independent_visits=support.independent_visits[..., order],
            )
        elif is_set(model, "recording_support_"):
            del model.recording_support_
        model.sequence_lengths_ = jnp.asarray(reader.lengths)
        model.observed_exposure_ = jnp.asarray(result.observed_exposure[:, order])
        model.identity_overlap_ = jnp.asarray(result.identity_overlap)
        model.identity_overlap_connected_ = identity_overlap_connected(
            result.identity_overlap
        )
        if not model.identity_overlap_connected_:
            logger.warning(
                "Disconnected observed neuron populations: insufficient shared-map identity evidence across visits"
            )
        model._sequence_data = None
        model._sequence_was_batched = False
        model._sgd_n_time = result.observed_bins
        model._record_fit_result(
            history,
            converged,
            n_iter=len(history),
            log_likelihood=result.log_likelihood,
        )
        for name in (
            "smoothed_map_prob_",
            "filtered_map_prob_",
            "pairwise_map_prob_",
            "switch_probability_",
            "_training_log_emissions",
        ):
            if is_set(model, name):
                delattr(model, name)
        # Final inference uses displayed coordinates; publication is explicit and replaceable on resume.
        import uuid

        target = work / f"posterior-{uuid.uuid4().hex}"
        stage_start = time.perf_counter()
        if retain_posterior:
            model.streaming_result_ = infer_recording(
                model,
                reader,
                chunk_size=chunk_size,
                output=target if retain_posterior else None,
                retention="disk" if retain_posterior else "summary",
                algorithm=hmm_algorithm,
            )
        else:
            model.streaming_result_ = replace(
                result,
                occupancy=result.occupancy[order],
                transition_counts=result.transition_counts[order][:, order],
                initial_probabilities=result.initial_probabilities[:, order],
                observed_exposure=result.observed_exposure[:, order],
                path=None,
            )
        profile["final_inference_seconds"] = time.perf_counter() - stage_start
        model.streaming_profile_ = profile
        model._finalize_convergence(converged, max_iter)
    except BaseException:
        restore_attributes(model, original)
        raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return model
