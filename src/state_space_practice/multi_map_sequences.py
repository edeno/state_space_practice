"""Dense masked/independent-visit reference for shared place-field maps.

The legacy single, fully observed path remains in multi_map_place_field. This
module pools only emission statistics; HMM paths always restart per real visit.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from state_space_practice.discrete_transitions import (
    centered_softmax,
    centered_softmax_inverse,
    ignore_first_covariate_row,
    maximize_transition_coefficients,
    relabel_transition_weights,
    transition_matrix_stack,
)
from state_space_practice.em_driver import (
    restore_attributes,
    run_em,
    snapshot_attributes,
)
from state_space_practice.fitted_state import is_set
from state_space_practice.recordings import identity_overlap_connected
from state_space_practice.sequences import canonicalize_sequences, sequence_lengths
from state_space_practice.utils import (
    HMMPosterior,
    hmm_filter,
    hmm_forward_backward,
    validate_count_array,
    validate_finite_array,
    validate_int,
    validate_scalar,
    zero_preserving_log,
)

if TYPE_CHECKING:
    from state_space_practice.multi_map_place_field import MultiMapPlaceFieldModel
    from state_space_practice.sgd_fitting import SGDParams

logger = logging.getLogger(__name__)


class SequenceData(NamedTuple):
    """Canonical resident data: designs/counts/masks ``(S,T,*)``, lengths ``(S,)``."""

    design: Array
    counts: Array
    mask: Array
    lengths: Array
    covariates: Array | None
    penalty: Array


def prepare(
    model: MultiMapPlaceFieldModel,
    design: ArrayLike,
    counts: ArrayLike,
    obs_mask: ArrayLike | None,
    covariates: ArrayLike | None,
) -> SequenceData:
    raw = jnp.asarray(counts, dtype=float)
    if raw.ndim not in (2, 3):
        raise ValueError("spikes must have shape (T,N) or (S,T,N)")
    y, mask, batched = canonicalize_sequences(raw, obs_mask, n_obs=raw.shape[-1])
    z = jnp.asarray(design, dtype=float)
    if not batched:
        z = z[None]
    if z.ndim != 3 or z.shape[:2] != y.shape[:2] or not z.shape[-1]:
        raise ValueError("design must match counts with shape (T,B) or (S,T,B)")
    mask = jnp.ones(y.shape, dtype=bool) if mask is None else mask
    lengths = sequence_lengths(mask)
    if not bool(jnp.any(mask)):
        raise ValueError("At least one observed entry is required")
    # Fully missing designs may use NaN placeholders. No arithmetic sees them.
    z = jnp.where(jnp.any(mask, axis=-1)[..., None], z, 0.0)
    y = jnp.where(mask, y, 0.0)
    validate_finite_array("design_matrix", z)
    validate_count_array(y, "spikes")
    if is_set(model, "n_basis_") and (z.shape[-1], y.shape[-1]) != (
        model.n_basis_,
        model.n_neurons_,
    ):
        raise ValueError(
            "Design basis and neuron dimensions must match the fitted model"
        )
    u = None
    if covariates is not None:
        u = jnp.asarray(covariates, dtype=float)
        if not batched:
            u = u[None]
        if u.ndim != 3 or u.shape[:2] != y.shape[:2] or not u.shape[-1]:
            raise ValueError("transition_covariates must match (S,T,F) or (T,F)")
        u = ignore_first_covariate_row(u)
        u = jnp.where((jnp.arange(y.shape[1]) < lengths[:, None])[..., None], u, 0.0)
        validate_finite_array("transition_covariates", u)
    model._sequence_was_batched = batched
    return SequenceData(z, y, mask, lengths, u, model._resolve_penalty(z.shape[-1]))


def initial_responsibilities(
    model: MultiMapPlaceFieldModel,
    data: SequenceData,
    initial: ArrayLike | None,
) -> Array:
    """Mask-aware, within-visit window clustering; unsupported features stay NaN.

    Distances use only jointly observed neuron projections. Missing neurons are
    never imputed as observed zero rates. No window crosses a visit boundary.
    """
    s, t, n = data.counts.shape
    if initial is not None:
        gamma = jnp.asarray(initial, dtype=float)
        if not model._sequence_was_batched:
            gamma = gamma[None]
        real = np.arange(t) < np.asarray(data.lengths)[:, None]
        values = (
            np.asarray(gamma)[real]
            if gamma.shape == (s, t, model.n_maps)
            else np.array([np.nan])
        )
        if (
            gamma.shape != (s, t, model.n_maps)
            or not np.isfinite(values).all()
            or np.any(values < 0)
            or not np.allclose(values.sum(-1), 1)
        ):
            raise ValueError(
                "initial_responsibilities must be nonnegative probabilities matching (S,T,K) or (T,K)"
            )
        return jnp.where(real[..., None], gamma, 0.0)
    if model.n_maps == 1:
        return jnp.ones((s, t, 1))
    z, y, mask, p = map(np.asarray, (data.design, data.counts, data.mask, data.penalty))
    features, windows = [], []
    for visit, length in enumerate(np.asarray(data.lengths)):
        for start in range(0, int(length), model.init_window_bins):
            stop = min(start + model.init_window_bins, int(length))
            zb, mb, yb = (
                z[visit, start:stop],
                mask[visit, start:stop],
                y[visit, start:stop],
            )
            f = np.full((n, z.shape[-1]), np.nan)
            for neuron in range(n):
                observed = mb[:, neuron]
                if observed.sum() >= z.shape[-1] + 1:
                    zo = zb[observed]
                    f[neuron] = np.linalg.solve(
                        zo.T @ zo + p + 1e-6 * np.eye(z.shape[-1]),
                        zo.T @ yb[observed, neuron],
                    )
                    strength = (zo**2).sum(0)
                    f[neuron, strength <= 1e-8 * max(float(strength.max()), 1.0)] = (
                        np.nan
                    )
            if np.isfinite(f).any():
                features.append(f.ravel())
                windows.append((visit, start, stop))
    if len(features) < model.n_maps:
        raise ValueError(
            "Too few observed initialization windows; supply initial_responsibilities"
        )
    x = np.stack(features)
    rng = np.random.default_rng(model.seed)
    centers = x[rng.choice(len(x), model.n_maps, replace=False)].copy()
    labels = np.zeros(len(x), dtype=int)
    for _ in range(50):
        common = np.isfinite(x[:, None]) & np.isfinite(centers[None])
        distance = np.sum(
            np.where(common, x[:, None] - centers[None], 0.0) ** 2, axis=-1
        ) / np.maximum(common.sum(-1), 1)
        distance[common.sum(-1) == 0] = np.inf
        new_labels = distance.argmin(-1)
        if np.array_equal(labels, new_labels) and _:
            break
        labels = new_labels
        for k in range(model.n_maps):
            members = x[labels == k]
            if len(members):
                valid = np.isfinite(members)
                mass = valid.sum(0)
                centers[k] = np.where(
                    mass > 0,
                    np.where(valid, members, 0).sum(0) / np.maximum(mass, 1),
                    np.nan,
                )
    gamma_np = np.full((s, t, model.n_maps), 1 / model.n_maps)
    for label, (visit, start, stop) in zip(labels, windows, strict=True):
        gamma_np[visit, start:stop] = (
            0.05 / model.n_maps + 0.95 * np.eye(model.n_maps)[label]
        )
    return jnp.asarray(gamma_np)


def initialize(
    model: MultiMapPlaceFieldModel,
    data: SequenceData,
    gamma: Array,
    *,
    reset: bool = True,
) -> None:
    z = data.design.reshape(-1, data.design.shape[-1])
    y = data.counts.reshape(-1, data.counts.shape[-1])
    g = gamma.reshape(-1, model.n_maps)
    mask = data.mask.reshape(y.shape)
    for name in (
        "streaming_result_",
        "streaming_profile_",
        "recording_support_",
    ):
        if is_set(model, name):
            delattr(model, name)
    if reset:
        if is_set(model, "recording_schema_"):
            del model.recording_schema_
        model._initialize_parameters(z, y, g)
        direction = jnp.linalg.lstsq(z, jnp.ones(len(z)), rcond=None)[0]
        exposure = mask.T @ g
        count = jnp.einsum("tn,tk->nk", y, g)
        model.weights_ = jnp.einsum(
            "nk,b->nbk",
            jnp.where(
                exposure > 0, jnp.log((count + 0.1) / (exposure + 0.1) / model.dt), 0.0
            ),
            direction,
        )
    # Binding validates shapes/support without fabricating a transition between visits.
    u = (
        None
        if data.covariates is None
        else data.covariates.reshape(-1, data.covariates.shape[-1])
    )
    model._bind_transition_covariates(u, len(z), reset=reset)
    model.n_time_ = int(np.asarray(data.lengths).sum())
    model._sgd_n_time = int(np.count_nonzero(np.any(np.asarray(data.mask), axis=-1)))
    model._sequence_lengths_tuple = tuple(map(int, np.asarray(data.lengths)))
    model.sequence_lengths_ = data.lengths
    model._sequence_data = data
    present = jnp.any(data.mask, axis=1).astype(int)
    model.identity_overlap_ = present @ present.T
    model.identity_overlap_connected_ = identity_overlap_connected(
        np.asarray(model.identity_overlap_)
    )
    if len(present) > 1 and np.any(
        np.asarray(model.identity_overlap_)[np.triu_indices(len(present), 1)] == 0
    ):
        logger.warning(
            "Some visits have no jointly observed neurons; shared map identity is unsupported between disjoint populations"
        )


def update_weights(
    model: MultiMapPlaceFieldModel, data: SequenceData, gamma: Array, max_iter: int = 40
) -> None:
    from state_space_practice.multi_map_place_field import update_map_weights

    z = data.design.reshape(-1, data.design.shape[-1])
    y = data.counts.reshape(-1, data.counts.shape[-1])
    g = gamma.reshape(-1, model.n_maps)
    mask = data.mask.reshape(y.shape)
    solution = update_map_weights(
        z,
        y,
        g,
        data.penalty,
        model.weights_,
        model.dt,
        obs_mask=mask,
        max_iter=max_iter,
        neuron_batch_size=model.neuron_batch_size,
    )
    exposure = mask.T @ g
    keep = exposure >= model.n_basis_ + 1
    model.weights_ = jnp.where(keep[:, None], solution.weights, model.weights_)
    model.observed_exposure_ = exposure * model.dt
    model.glm_supported_ = keep
    model.glm_converged_ = solution.converged & keep
    model.glm_stalled_ = solution.stalled & keep


def emissions(
    model: MultiMapPlaceFieldModel, data: SequenceData, weights: Array
) -> Array:
    from state_space_practice.multi_map_place_field import per_map_log_likelihoods

    return jnp.stack(
        [
            per_map_log_likelihoods(
                z,
                y,
                weights,
                model.dt,
                obs_mask=m,
                batch_size=model.batch_size,
                neuron_batch_size=model.neuron_batch_size,
            )
            for z, y, m in zip(data.design, data.counts, data.mask, strict=True)
        ]
    )


def transitions(
    model: MultiMapPlaceFieldModel,
    data: SequenceData,
    baseline: Array,
    weights: Array | None,
) -> list[Array]:
    if weights is None:
        if data.covariates is not None:
            raise ValueError("This model has constant transitions")
        return [baseline] * data.design.shape[0]
    if data.covariates is None:
        raise ValueError(
            "transition_covariates are required for a covariate-transition model"
        )
    result = []
    for u in data.covariates:
        stack = transition_matrix_stack(baseline, u, weights)
        assert stack is not None
        result.append(stack[1:])
    return result


def real_edges(lengths: tuple[int, ...], stacks: list[Array]) -> Array:
    return jnp.concatenate(
        [a[: length - 1] for a, length in zip(stacks, lengths, strict=True)]
    )


def prior(
    model: MultiMapPlaceFieldModel,
    data: SequenceData,
    weights: Array,
    stacks: list[Array],
    transition_weights: Array | None,
) -> Array:
    value = -0.5 * jnp.einsum("nbk,bc,nck->", weights, data.penalty, weights)
    if transition_weights is not None:
        return value + model._transition_log_prior(
            real_edges(model._sequence_lengths_tuple, stacks), transition_weights
        )
    if model.transition_pseudocount:
        value += model.transition_pseudocount * jnp.trace(
            zero_preserving_log(stacks[0])
        )
    return value


def posterior(
    model: MultiMapPlaceFieldModel, data: SequenceData, pi: Array | None = None
) -> HMMPosterior:
    ll = emissions(model, data, model.weights_)
    model._training_log_emissions = ll if model._sequence_was_batched else ll[0]
    g = model.transition_weights_ if is_set(model, "transition_weights_") else None
    stacks = transitions(model, data, model.transition_matrix_, g)
    results = [
        hmm_forward_backward(
            model.init_map_prob_ if pi is None else pi, a, length_or_ll
        )
        for a, length_or_ll in zip(stacks, ll, strict=True)
    ]
    return HMMPosterior(
        jnp.stack([r.smoothed_prob for r in results]),
        jnp.stack([r.pairwise_prob for r in results]),
        jnp.stack([r.filtered_prob for r in results]),
        sum((r.log_likelihood for r in results), jnp.asarray(0.0)),
    )


def store_posterior(
    model: MultiMapPlaceFieldModel, data: SequenceData, result: HMMPosterior
) -> None:
    real = jnp.arange(data.counts.shape[1]) < data.lengths[:, None]
    gamma = jnp.where(real[..., None], result.smoothed_prob, 0.0)
    xi = jnp.where(real[:, 1:, None, None], result.pairwise_prob, 0.0)
    model.smoothed_map_prob_ = (
        result.smoothed_prob if model._sequence_was_batched else result.smoothed_prob[0]
    )
    model.filtered_map_prob_ = (
        result.filtered_prob if model._sequence_was_batched else result.filtered_prob[0]
    )
    model.pairwise_map_prob_ = xi if model._sequence_was_batched else xi[0]
    switches = jnp.where(real[:, 1:], 1 - jnp.trace(xi, axis1=-2, axis2=-1), 0.0)
    model.switch_probability_ = switches if model._sequence_was_batched else switches[0]
    model.log_likelihood_ = float(result.log_likelihood)
    model.observed_exposure_ = (
        jnp.einsum("stn,stk->nk", data.mask.astype(float), gamma) * model.dt
    )
    model.glm_supported_ = model.observed_exposure_ / model.dt >= model.n_basis_ + 1


def finalize(model: MultiMapPlaceFieldModel, data: SequenceData) -> None:
    real = jnp.arange(data.counts.shape[1]) < data.lengths[:, None]
    gamma = (
        model.smoothed_map_prob_
        if model._sequence_was_batched
        else model.smoothed_map_prob_[None]
    )
    order = jnp.asarray(
        np.argsort(-np.asarray((gamma * real[..., None]).sum((0, 1))), kind="stable")
    )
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
            np.flatnonzero(np.asarray(order) == model._transition_penalty_reference)[0]
        )
    for name in (
        "smoothed_map_prob_",
        "filtered_map_prob_",
        "_training_log_emissions",
        "glm_converged_",
        "glm_stalled_",
        "glm_supported_",
        "observed_exposure_",
    ):
        if is_set(model, name):
            setattr(model, name, getattr(model, name)[..., order])
    model.pairwise_map_prob_ = model.pairwise_map_prob_[..., order, :][..., order]


def fit(
    model: MultiMapPlaceFieldModel,
    design: ArrayLike,
    counts: ArrayLike,
    *,
    obs_mask: ArrayLike | None,
    covariates: ArrayLike | None,
    initial: ArrayLike | None,
    max_iter: int,
    max_newton_iter: int,
    tol: float,
) -> MultiMapPlaceFieldModel:
    max_iter = validate_int(max_iter, "max_iter", positive=True)
    max_newton_iter = validate_int(max_newton_iter, "max_newton_iter", positive=True)
    tol = validate_scalar(tol, "tol", positive=True)
    original = snapshot_attributes(model, model._state_keys)
    try:
        data = prepare(model, design, counts, obs_mask, covariates)
        gamma = initial_responsibilities(model, data, initial)
        initialize(model, data, gamma)
        update_weights(model, data, gamma, max_newton_iter)

        def e_step() -> float:
            result = posterior(model, data)
            store_posterior(model, data, result)
            tw = (
                model.transition_weights_
                if is_set(model, "transition_weights_")
                else None
            )
            stacks = transitions(model, data, model.transition_matrix_, tw)
            return float(
                result.log_likelihood + prior(model, data, model.weights_, stacks, tw)
            )

        def m_step() -> None:
            g = (
                model.smoothed_map_prob_
                if model._sequence_was_batched
                else model.smoothed_map_prob_[None]
            )
            update_weights(model, data, g, max_newton_iter)
            xi = (
                model.pairwise_map_prob_
                if model._sequence_was_batched
                else model.pairwise_map_prob_[None]
            )
            pairs = jnp.concatenate(
                [
                    x[: int(length_or_ll) - 1]
                    for x, length_or_ll in zip(
                        xi, np.asarray(data.lengths), strict=True
                    )
                ]
            )
            if is_set(model, "transition_weights_"):
                assert data.covariates is not None
                u = jnp.concatenate(
                    [
                        v[1 : int(length_or_ll)]
                        for v, length_or_ll in zip(
                            data.covariates, np.asarray(data.lengths), strict=True
                        )
                    ]
                )
                u = jnp.concatenate([jnp.zeros((1, u.shape[-1])), u])
                r = model._transition_penalty_reference
                perm = np.r_[np.delete(np.arange(model.n_maps), r), r]
                inverse = np.argsort(perm)
                a, tw, _ = maximize_transition_coefficients(
                    pairs[:, perm][:, :, perm],
                    model.transition_matrix_[perm][:, perm],
                    u,
                    relabel_transition_weights(model.transition_weights_, perm),
                    transition_prior=jnp.ones((model.n_maps, model.n_maps))
                    + model.transition_pseudocount * jnp.eye(model.n_maps),
                    l2_penalty=model.transition_regularization,
                )
                assert tw is not None
                model.transition_matrix_ = a[inverse][:, inverse]
                model.transition_weights_ = relabel_transition_weights(tw, inverse)
                model.transition_logits_ = centered_softmax_inverse(
                    model.transition_matrix_, minimum_probability=0.0
                )
            else:
                from state_space_practice.multi_map_place_field import (
                    _transition_matrix_map_estimate,
                )

                model.transition_matrix_ = _transition_matrix_map_estimate(
                    pairs, model.transition_matrix_, model.transition_pseudocount
                )
            model.init_map_prob_ = g[:, 0].mean(0)

        result = run_em(
            e_step,
            m_step,
            lambda: snapshot_attributes(model, model._state_keys),
            lambda state: restore_attributes(model, state),
            max_iter=max_iter,
            tol=tol,
            decrease_tol=1e-10,
            on_first_nonfinite="raise",
            logger=logger,
        )
        model._record_fit_result(
            result.log_likelihoods,
            result.converged,
            n_iter=len(result.log_likelihoods),
            log_likelihood=model.log_likelihood_,
        )
        finalize(model, data)
    except Exception:
        restore_attributes(model, original)
        raise
    return model


def sgd_loss(
    model: MultiMapPlaceFieldModel, params: SGDParams, data: SequenceData
) -> Array:
    g = params.get("transition_weights")
    a = (
        centered_softmax(params["transition_logits"])
        if g is not None
        else params["transition_matrix"]
    )
    stacks = transitions(model, data, a, g)
    ll = emissions(model, data, params["weights"])
    evidence = sum(
        (
            hmm_filter(params["init_map_prob"][0], a, length_or_ll)[1]
            for a, length_or_ll in zip(stacks, ll, strict=True)
        ),
        jnp.asarray(0.0),
    )
    return -evidence - prior(model, data, params["weights"], stacks, g)
