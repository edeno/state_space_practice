"""Small masked mechanism-comparison references and common predictive targets.

These analysis adapters retain independent visits and condition on observed position.
They do not turn a selected state count into a biological recurrence claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import logsumexp

from state_space_practice.fitted_state import is_set
from state_space_practice.multi_map_place_field import (
    MultiMapPlaceFieldModel,
    per_map_log_likelihoods,
    update_map_weights,
)
from state_space_practice.sequences import pad_sequences
from state_space_practice.utils import hmm_forward_backward

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ComparisonVisits:
    """Measured, unpadded visits on one neuron/basis axis; clocks are known inputs.

    Empty neural panels may be scored on a declared real visit. They have likelihood
    one and do not fabricate observations. Production fit adapters omit empty visits.
    """

    design: tuple[FloatArray, ...]
    counts: tuple[NDArray[Any], ...]
    masks: tuple[NDArray[np.bool_], ...]
    dt: float
    clocks: FloatArray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not self.design
            or len(self.design) != len(self.counts)
            or len(self.masks) != len(self.counts)
        ):
            raise ValueError("Supply matching nonempty visit lists")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be positive and finite")
        if (
            self.counts[0].ndim != 2
            or self.design[0].ndim != 2
            or min(self.counts[0].shape[1], self.design[0].shape[1]) < 1
        ):
            raise ValueError("Nonempty time/neuron/basis axes required")
        n, b = self.counts[0].shape[1], self.design[0].shape[1]
        for z, y, m in zip(self.design, self.counts, self.masks, strict=True):
            if (
                not len(y)
                or z.shape != (len(y), b)
                or y.shape != (len(y), n)
                or m.shape != y.shape
                or m.dtype != bool
            ):
                raise ValueError(
                    "Visits require common neuron/basis axes and boolean entry masks"
                )
            if (
                not np.isfinite(z[m.any(1)]).all()
                or not np.isfinite(y[m]).all()
                or np.any(y[m] < 0)
                or np.any(y[m] != np.floor(y[m]))
            ):
                raise ValueError(
                    "Observed designs/counts must be finite; counts nonnegative integer"
                )
        if (
            self.clocks.shape != (len(self.design),)
            or not np.isfinite(self.clocks).all()
            or np.any(np.diff(self.clocks) <= 0)
        ):
            raise ValueError("Visit clocks must be finite and strictly increasing")

    @property
    def n_neurons(self) -> int:
        return int(self.counts[0].shape[1])

    @property
    def n_basis(self) -> int:
        return int(self.design[0].shape[1])

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(map(len, self.counts))

    def take_visits(self, indices: tuple[int, ...]) -> ComparisonVisits:
        if (
            not indices
            or len(set(indices)) != len(indices)
            or min(indices) < 0
            or max(indices) >= len(self.design)
        ):
            raise ValueError("Unique in-range visit indices required")
        metadata = dict(self.metadata)
        for key in (
            "visit_ids",
            "timestamps",
            "geometry_epochs",
            "expression_clocks",
            "route_ids",
            "task_phases",
            "trial_blocks",
            "available_adjacencies",
            "visit_features",
            "matching_confidence",
        ):
            if key in metadata:
                metadata[key] = [metadata[key][v] for v in indices]
        if "drift_blocks" in metadata:
            blocks = [np.asarray(metadata["drift_blocks"][v]) for v in indices]
            first, last = (
                min(int(ids.min()) for ids in blocks),
                max(int(ids.max()) for ids in blocks),
            )
            metadata["drift_blocks"] = [ids - first for ids in blocks]
            metadata["drift_clocks"] = np.asarray(metadata["drift_clocks"])[
                first : last + 1
            ].copy()
        return ComparisonVisits(
            tuple(self.design[v] for v in indices),
            tuple(self.counts[v] for v in indices),
            tuple(self.masks[v] for v in indices),
            self.dt,
            self.clocks[list(indices)].copy(),
            metadata,
        )

    def take_neurons(self, indices: tuple[int, ...]) -> ComparisonVisits:
        if (
            not indices
            or len(set(indices)) != len(indices)
            or min(indices) < 0
            or max(indices) >= self.n_neurons
        ):
            raise ValueError("Unique in-range neuron indices required")
        metadata = dict(self.metadata)
        if "neuron_ids" in metadata:
            metadata["neuron_ids"] = [metadata["neuron_ids"][n] for n in indices]
        if "matching_confidence" in metadata:
            metadata["matching_confidence"] = np.asarray(
                metadata["matching_confidence"]
            )[:, indices].tolist()
        return ComparisonVisits(
            self.design,
            tuple(y[:, indices] for y in self.counts),
            tuple(m[:, indices] for m in self.masks),
            self.dt,
            self.clocks.copy(),
            metadata,
        )

    def dense_fit_inputs(self) -> tuple[FloatArray, NDArray[Any], NDArray[np.bool_]]:
        valid = [i for i, m in enumerate(self.masks) if m.any()]
        if not valid:
            raise ValueError("No observed training entries")
        y, mask = pad_sequences(
            [self.counts[i] for i in valid], [self.masks[i] for i in valid]
        )
        z = np.zeros((len(valid), y.shape[1], self.n_basis))
        for row, visit in enumerate(valid):
            observed = np.asarray(self.masks[visit].any(1), dtype=bool)
            z[row, : len(observed)] = np.where(observed[:, None], self.design[visit], 0)
        return z, np.asarray(y), np.asarray(mask)


@dataclass(frozen=True)
class ConditionalPrediction:
    """Joint sequence conditional score and A-only state probabilities."""

    log_likelihood: float
    observed_target_entries: int
    target_spikes: int
    conditioning_probabilities: tuple[FloatArray, ...]

    @property
    def nats_per_entry(self) -> float | None:
        return (
            self.log_likelihood / self.observed_target_entries
            if self.observed_target_entries
            else None
        )


def panel_masks(
    data: ComparisonVisits,
    conditioning: tuple[int, ...],
    target: tuple[int, ...],
    *,
    target_masks: tuple[NDArray[np.bool_], ...] | None = None,
) -> tuple[tuple[NDArray[np.bool_], ...], tuple[NDArray[np.bool_], ...]]:
    """Disjoint registered-cell panels; original missingness stays missing."""
    if (
        not target
        or len(set(conditioning)) != len(conditioning)
        or len(set(target)) != len(target)
        or set(conditioning) & set(target)
    ):
        raise ValueError(
            "Supply unique disjoint conditioning and nonempty target panels"
        )
    if (
        min((*conditioning, *target)) < 0
        or max((*conditioning, *target)) >= data.n_neurons
    ):
        raise ValueError("Neuron panel index is out of range")
    a, union = np.zeros(data.n_neurons, bool), np.zeros(data.n_neurons, bool)
    a[list(conditioning)] = True
    union[list((*conditioning, *target))] = True
    a_masks = tuple(m & a for m in data.masks)
    if target_masks is None:
        return a_masks, tuple(m & union for m in data.masks)
    if len(target_masks) != len(data.masks) or any(
        np.asarray(tm).shape != m.shape or np.asarray(tm).dtype != np.bool_
        for tm, m in zip(target_masks, data.masks, strict=True)
    ):
        raise ValueError("One Boolean target mask on each visit/neuron axis required")
    return a_masks, tuple(
        ma | (m & union & tm)
        for ma, m, tm in zip(a_masks, data.masks, target_masks, strict=True)
    )


def score_static_panels(
    model: MultiMapPlaceFieldModel,
    data: ComparisonVisits,
    conditioning: tuple[int, ...],
    target: tuple[int, ...],
    *,
    initial_probabilities: FloatArray | None = None,
    target_masks: tuple[NDArray[np.bool_], ...] | None = None,
) -> ConditionalPrediction:
    """Exact log p(A,B)-log p(A), with a fresh prior at each real visit.

    Target values cannot affect the A-only emission, posterior, or state assignment.
    Entirely missing A bins/visits retain the model's prior dynamics.
    """
    if is_set(model, "transition_weights_"):
        raise ValueError(
            "This reference requires explicit constant transition parameters"
        )
    if (
        model.weights_.shape[:2] != (data.n_neurons, data.n_basis)
        or model.dt != data.dt
    ):
        raise ValueError("Fitted fields must match visit neuron/basis/bin-width axes")
    a_masks, union_masks = panel_masks(
        data, conditioning, target, target_masks=target_masks
    )
    priors = (
        np.broadcast_to(
            np.asarray(model.init_map_prob_), (len(data.design), model.n_maps)
        )
        if initial_probabilities is None
        else np.asarray(initial_probabilities)
    )
    if (
        priors.shape != (len(data.design), model.n_maps)
        or np.any(priors < 0)
        or not np.isfinite(priors).all()
        or not np.allclose(priors.sum(1), 1)
    ):
        raise ValueError("One normalized initial probability per visit required")
    score, entries, spikes, probabilities = 0.0, 0, 0, []
    for z, y, m, ma, mu, pi in zip(
        data.design, data.counts, data.masks, a_masks, union_masks, priors, strict=True
    ):
        z = np.where(m.any(1)[:, None], z, 0)
        la = per_map_log_likelihoods(z, y, model.weights_, data.dt, obs_mask=ma)
        lab = per_map_log_likelihoods(z, y, model.weights_, data.dt, obs_mask=mu)
        a = hmm_forward_backward(pi, model.transition_matrix_, la)
        ab = hmm_forward_backward(pi, model.transition_matrix_, lab)
        score += float(ab.log_likelihood - a.log_likelihood)
        probabilities.append(np.asarray(a.smoothed_prob))
        mb = mu & ~ma
        entries += int(mb.sum())
        spikes += int(np.where(mb, y, 0).sum())
    return ConditionalPrediction(score, entries, spikes, tuple(probabilities))


@dataclass(frozen=True)
class VisitInitialRegression:
    """Regularized initial occupancy regression; one response per training visit."""

    coefficients: FloatArray
    mean: FloatArray
    scale: FloatArray
    regularization: float

    @classmethod
    def fit(
        cls,
        features: FloatArray,
        responsibilities: FloatArray,
        *,
        regularization: float = 1.0,
    ) -> VisitInitialRegression:
        h, r = np.asarray(features, float), np.asarray(responsibilities, float)
        if (
            h.ndim != 2
            or r.ndim != 2
            or len(h) != len(r)
            or not len(h)
            or not np.isfinite(h).all()
            or not np.isfinite(r).all()
            or np.any(r < 0)
            or not np.allclose(r.sum(1), 1)
            or regularization <= 0
        ):
            raise ValueError(
                "Finite visit features, probability responses and positive regularization required"
            )
        mean, scale = h.mean(0), h.std(0)
        scale = np.where(scale > 0, scale, 1)
        x = np.c_[np.ones(len(h)), (h - mean) / scale]
        shape = (x.shape[1], r.shape[1] - 1)
        if r.shape[1] == 1:
            return cls(np.zeros(shape), mean, scale, regularization)
        strength = np.r_[0.01, np.full(h.shape[1], regularization)][:, None]

        def objective(flat: FloatArray) -> tuple[float, FloatArray]:
            b = flat.reshape(shape)
            logits = np.c_[x @ b, np.zeros(len(h))]
            logp = logits - logsumexp(logits, axis=1, keepdims=True)
            loss = -float(np.sum(r * logp)) + 0.5 * float(np.sum(strength * b**2))
            gradient = x.T @ (np.exp(logp[:, :-1]) - r[:, :-1]) + strength * b
            return loss, gradient.ravel()

        result = minimize(
            objective,
            np.zeros(np.prod(shape)),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200},
        )
        if not result.success or not np.isfinite(result.fun):
            raise ValueError("Visit initial regression failed to converge")
        return cls(result.x.reshape(shape), mean, scale, regularization)

    def predict(self, features: FloatArray) -> FloatArray:
        values = np.asarray(features, float)
        if (
            values.ndim != 2
            or values.shape[1] != len(self.mean)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Visit features must match frozen training scaling")
        x = np.c_[np.ones(len(values)), (values - self.mean) / self.scale]
        logits = np.c_[x @ self.coefficients, np.zeros(len(values))]
        return cast(
            FloatArray, np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        )


@dataclass
class VisitMapReference:
    """Shared static templates with one latent state per independent visit."""

    model: MultiMapPlaceFieldModel
    history: list[float]
    converged: bool
    initial_regression: VisitInitialRegression | None = None

    @classmethod
    def fit(
        cls,
        data: ComparisonVisits,
        n_maps: int,
        *,
        penalty: float | FloatArray = 0.5,
        seed: int = 0,
        max_iter: int = 50,
        tol: float = 1e-6,
        visit_features: FloatArray | None = None,
    ) -> VisitMapReference:
        z, y, mask = data.dense_fit_inputs()
        if any(not m.any() for m in data.masks):
            raise ValueError(
                "Fixed-visit training requires one observed entry per visit"
            )
        model = MultiMapPlaceFieldModel(
            n_maps,
            data.dt,
            penalty=penalty,
            seed=seed,
            init_window_bins=min(data.lengths),
            transition_pseudocount=0.0,
        )
        model.fit(z, y, obs_mask=mask, max_iter=max_iter, tol=tol)
        model.transition_matrix_ = jnp.eye(n_maps)
        regression = None
        history: list[float] = []
        converged = False
        precision = np.asarray(model._resolve_penalty(data.n_basis))
        for _ in range(max_iter):
            pi = (
                np.broadcast_to(
                    np.asarray(model.init_map_prob_), (len(data.design), n_maps)
                )
                if regression is None
                else regression.predict(cast(FloatArray, visit_features))
            )
            values = np.stack(
                [
                    np.asarray(
                        per_map_log_likelihoods(
                            zz, yy, model.weights_, data.dt, obs_mask=mm
                        )
                    ).sum(0)
                    for zz, yy, mm in zip(
                        data.design, data.counts, data.masks, strict=True
                    )
                ]
            )
            joint = values + np.log(pi, out=np.full_like(pi, -np.inf), where=pi > 0)
            logz = logsumexp(joint, axis=1)
            objective = float(
                logz.sum()
                - 0.5
                * np.einsum(
                    "nbk,bc,nck->",
                    np.asarray(model.weights_),
                    precision,
                    np.asarray(model.weights_),
                )
            )
            if regression is not None:
                strength = np.r_[
                    0.01, np.full(len(regression.mean), regression.regularization)
                ]
                objective -= 0.5 * float(
                    np.sum(strength[:, None] * regression.coefficients**2)
                )
            if history and objective < history[-1] - 1e-8 * max(1, abs(history[-1])):
                raise ValueError("Fixed-visit EM objective decreased")
            history.append(objective)
            if len(history) > 1 and abs(history[-1] - history[-2]) <= tol * (
                1 + abs(history[-2])
            ):
                converged = True
                break
            responsibility = np.exp(joint - logz[:, None])
            gamma = np.concatenate(
                [
                    np.broadcast_to(r, (len(zz), n_maps))
                    for zz, r in zip(data.design, responsibility, strict=True)
                ]
            )
            solution = update_map_weights(
                jnp.asarray(
                    np.concatenate(
                        [
                            np.where(np.asarray(mm.any(1), dtype=bool)[:, None], zz, 0)
                            for zz, mm in zip(data.design, data.masks, strict=True)
                        ]
                    )
                ),
                jnp.asarray(np.concatenate(data.counts)),
                jnp.asarray(gamma),
                jnp.asarray(precision),
                model.weights_,
                data.dt,
                obs_mask=np.concatenate(data.masks),
            )
            model.weights_ = solution.weights
            model.init_map_prob_ = jnp.asarray(responsibility.mean(0))
            if visit_features is not None:
                regression = VisitInitialRegression.fit(visit_features, responsibility)
        # Recompute score after the last parameter update; no stale history entry.
        final_pi = (
            np.broadcast_to(
                np.asarray(model.init_map_prob_), (len(data.design), n_maps)
            )
            if regression is None
            else regression.predict(cast(FloatArray, visit_features))
        )
        final_ll = sum(
            float(
                logsumexp(
                    np.log(p, out=np.full_like(p, -np.inf), where=p > 0)
                    + np.asarray(
                        per_map_log_likelihoods(
                            zz, yy, model.weights_, data.dt, obs_mask=mm
                        )
                    ).sum(0)
                )
            )
            for zz, yy, mm, p in zip(
                data.design, data.counts, data.masks, final_pi, strict=True
            )
        )
        final_objective = final_ll - 0.5 * float(
            np.einsum(
                "nbk,bc,nck->",
                np.asarray(model.weights_),
                precision,
                np.asarray(model.weights_),
            )
        )
        if regression is not None:
            strength = np.r_[
                0.01, np.full(len(regression.mean), regression.regularization)
            ]
            final_objective -= 0.5 * float(
                np.sum(strength[:, None] * regression.coefficients**2)
            )
        if history and final_objective < history[-1] - 1e-8 * max(1, abs(history[-1])):
            raise ValueError("Final fixed-visit update decreased objective")
        if not history or final_objective != history[-1]:
            history.append(final_objective)
        # Expose a parameter snapshot, not the warm start's stale dense outputs.
        model = MultiMapPlaceFieldModel.from_parameters(
            model.weights_,
            jnp.eye(n_maps),
            model.init_map_prob_,
            data.dt,
            penalty=penalty,
            transition_pseudocount=0.0,
        )
        model.n_time_ = sum(data.lengths)
        model.log_likelihood_ = final_ll
        return cls(model, history, converged, regression)

    def predict(
        self,
        data: ComparisonVisits,
        conditioning: tuple[int, ...],
        target: tuple[int, ...],
        *,
        visit_features: FloatArray | None = None,
        target_masks: tuple[NDArray[np.bool_], ...] | None = None,
    ) -> ConditionalPrediction:
        pi = None
        if self.initial_regression is not None:
            if visit_features is None:
                raise ValueError(
                    "Visit-start features required for initial occupancy regression"
                )
            pi = self.initial_regression.predict(visit_features)
        return score_static_panels(
            self.model,
            data,
            conditioning,
            target,
            initial_probabilities=pi,
            target_masks=target_masks,
        )


@dataclass
class LocalMapReference:
    """Independent or small-group Poisson HMMs; no reusable whole-population state."""

    groups: tuple[tuple[int, ...], ...]
    models: tuple[MultiMapPlaceFieldModel, ...]

    @classmethod
    def fit(
        cls,
        data: ComparisonVisits,
        groups: tuple[tuple[int, ...], ...],
        *,
        penalty: float | FloatArray = 0.5,
        seed: int = 0,
        max_iter: int = 50,
    ) -> LocalMapReference:
        flat = [n for g in groups for n in g]
        if sorted(flat) != list(range(data.n_neurons)) or any(not g for g in groups):
            raise ValueError("Local groups must partition the registered neuron axis")
        models = []
        for index, group in enumerate(groups):
            local = data.take_neurons(group)
            z, y, mask = local.dense_fit_inputs()
            model = MultiMapPlaceFieldModel(
                2,
                data.dt,
                penalty=penalty,
                seed=seed + index,
                init_window_bins=min(200, min(data.lengths)),
                transition_pseudocount=1.0,
            )
            model.fit(z, y, obs_mask=mask, max_iter=max_iter)
            models.append(model)
        return cls(groups, tuple(models))

    def predict(
        self,
        data: ComparisonVisits,
        conditioning: tuple[int, ...],
        target: tuple[int, ...],
        *,
        target_masks: tuple[NDArray[np.bool_], ...] | None = None,
    ) -> ConditionalPrediction:
        panel_masks(data, conditioning, target, target_masks=target_masks)
        value, entries, spikes = 0.0, 0, 0
        for group, model in zip(self.groups, self.models, strict=True):
            a = tuple(i for i, n in enumerate(group) if n in conditioning)
            b = tuple(i for i, n in enumerate(group) if n in target)
            if not b:
                continue
            local_masks = (
                None
                if target_masks is None
                else tuple(m[:, group] for m in target_masks)
            )
            score = score_static_panels(
                model, data.take_neurons(group), a, b, target_masks=local_masks
            )
            value += score.log_likelihood
            entries += score.observed_target_entries
            spikes += score.target_spikes
        return ConditionalPrediction(value, entries, spikes, ())


def supported_return_diagnostic(
    training_occupancy: FloatArray,
    query_occupancy: FloatArray,
    *,
    predictive_gain: float | None,
    required_comparisons_resolved: bool,
    supported_entries: int,
    separation: float,
    margin: float = 0.002,
    confidence: float = 0.8,
    min_training_visits: int = 2,
    training_presence: NDArray[np.bool_] | None = None,
    training_path: FloatArray | None = None,
) -> dict[str, Any]:
    """Conservative predictive return rule, distinct from raw selected K.

    Occupancies come from A-only passes with frozen labels. A qualifying earlier
    map must have multiple confident training visits, an intervening different
    confidently visited map, and a confident later reappearance. Lack of usable
    competitors/support/labels is unresolved, never a successful negative control.
    """
    training, query = np.asarray(training_occupancy), np.asarray(query_occupancy)
    if (
        training.ndim != 2
        or query.ndim != 2
        or training.shape[1] != query.shape[1]
        or not len(training)
        or not len(query)
        or not np.isfinite(training).all()
        or not np.isfinite(query).all()
        or np.any(training < 0)
        or np.any(query < 0)
        or not np.allclose(training.sum(1), 1)
        or not np.allclose(query.sum(1), 1)
    ):
        raise ValueError(
            "Normalized visit occupancies on common frozen labels required"
        )
    if (
        not required_comparisons_resolved
        or supported_entries <= 0
        or predictive_gain is None
        or not np.isfinite(predictive_gain)
    ):
        return dict(status="unresolved", call=None, reason="comparison_or_support")
    if predictive_gain <= margin:
        return dict(
            status="resolved", call=False, reason="insufficient_predictive_gain"
        )
    if training.shape[1] < 2 or separation < 0.2:
        return dict(status="unresolved", call=None, reason="duplicate_or_single_map")
    presence = np.asarray(training_presence) if training_presence is not None else None
    if presence is not None and (
        presence.shape != training.shape or presence.dtype != bool
    ):
        raise ValueError("Training presence must represent independent visits × maps")
    path = training if training_path is None else np.asarray(training_path)
    if (
        path.ndim != 2
        or path.shape[1] != training.shape[1]
        or not len(path)
        or not np.isfinite(path).all()
        or np.any(path < 0)
        or not np.allclose(path.sum(1), 1)
    ):
        raise ValueError("Normalized observed training state path required")
    train_labels = np.argmax(path, axis=1)
    confident = path.max(1) >= confidence
    supported = (
        (
            np.bincount(
                np.argmax(training, axis=1)[training.max(1) >= confidence],
                minlength=training.shape[1],
            )
            >= min_training_visits
        )
        if presence is None
        else presence.sum(0) >= min_training_visits
    )
    for q, row in enumerate(query):
        k = int(row.argmax())
        if row[k] < confidence or not supported[k]:
            continue
        sequence = np.r_[train_labels, np.argmax(query[:q], axis=1)]
        known = np.r_[confident, query[:q].max(1) >= confidence]
        previous = np.flatnonzero(known & (sequence == k))
        if len(previous) and np.any(
            known[previous[-1] + 1 :] & (sequence[previous[-1] + 1 :] != k)
        ):
            return dict(
                status="resolved",
                call=True,
                reason="supported_predictive_return",
                returned_map=k,
                query_index=q,
            )
    return dict(status="unresolved", call=None, reason="no_qualified_return_labels")
