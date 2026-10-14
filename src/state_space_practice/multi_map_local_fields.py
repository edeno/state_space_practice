"""Count-observation local field and trial-pattern analysis adapters.

Supports/groups are learned from training. Field expression is distinct from
observation masks. The trial-pattern arm adapts the multiple-pattern observation
construction of Farhoodi et al. (2020) to Poisson counts, marginalizing unknown
patterns instead of classifying a target neuron's future trial.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path
from scipy.special import expit

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    ConditionalPrediction,
    panel_masks,
)
from state_space_practice.utils import hmm_forward_backward

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class LearnedFieldSupports:
    """Registered local footprints, estimated without query data or truth fields."""

    footprint: FloatArray  # physical node, neuron, field
    centers: NDArray[np.int64]
    width_cm: float

    @classmethod
    def fit(
        cls,
        grid: FloatArray,
        adjacency: FloatArray,
        training_log_rates: FloatArray,
        *,
        width_cm: float = 14.0,
        fields_per_neuron: int = 2,
    ) -> LearnedFieldSupports:
        if (
            width_cm <= 0
            or fields_per_neuron not in (1, 2)
            or training_log_rates.shape[0] != len(grid)
        ):
            raise ValueError(
                "One or two training-only fields on the registered grid required"
            )
        distances = shortest_path(adjacency, directed=False)
        eta = (
            training_log_rates.mean(-1)
            if training_log_rates.ndim == 3
            else training_log_rates
        )
        centers = np.zeros((eta.shape[1], fields_per_neuron), dtype=np.int64)
        footprint = np.zeros((len(grid), eta.shape[1], fields_per_neuron))
        for neuron in range(eta.shape[1]):
            candidates = eta[:, neuron].copy()
            for field in range(fields_per_neuron):
                center = int(candidates.argmax())
                centers[neuron, field] = center
                if not np.isfinite(candidates[center]):
                    continue
                footprint[:, neuron, field] = np.exp(
                    -0.5 * (distances[center] / width_cm) ** 2
                )
                candidates[distances[center] < 2 * width_cm] = -np.inf
        footprint.setflags(write=False)
        centers.setflags(write=False)
        return cls(footprint, centers, width_cm)

    def rows(self, indices: NDArray[np.int64]) -> FloatArray:
        if np.any(indices < 0) or np.any(indices >= len(self.footprint)):
            raise ValueError("Physical field indices must be registered nodes")
        return self.footprint[indices]


def _poisson_emissions(
    eta: jax.Array, y: NDArray[Any], m: NDArray[np.bool_], dt: float
) -> jax.Array:
    safe = jnp.where(jnp.asarray(m)[..., None], eta, 0)
    counts = jnp.asarray(np.where(m, y, 0))
    return jnp.sum(
        jnp.where(
            jnp.asarray(m)[..., None],
            counts[..., None] * (safe + np.log(dt))
            - dt * jnp.exp(safe)
            - jax.scipy.special.gammaln(counts[..., None] + 1),
            0,
        ),
        axis=1,
    )


def _expression_clocks(data: ComparisonVisits) -> FloatArray:
    clocks = np.asarray(data.metadata.get("expression_clocks", data.clocks), float)
    if (
        clocks.shape != data.clocks.shape
        or not np.isfinite(clocks).all()
        or np.any(clocks != np.round(clocks))
        or np.any(np.diff(clocks) < 1)
    ):
        raise ValueError(
            "Declared increasing integer expression clock required; use expression_clocks for observed-visit ordinals"
        )
    return clocks


def _clock_transitions(transition: FloatArray, clocks: FloatArray) -> FloatArray:
    if len(clocks) == 1:
        return transition
    return np.stack(
        [np.linalg.matrix_power(transition, int(delta)) for delta in np.diff(clocks)]
    )


@dataclass
class LocalFieldReference:
    """Visit-level local expression with optional duration-reinforced persistence.

    Every field has a low/high amplitude state; simultaneous fields of one cell
    can change independently. A group's states share a persistence-duration
    variable. Explicit integer expression clocks advance through missing visits;
    pass observed-visit ordinals in metadata["expression_clocks"]. This is a count-likelihood adaptation inspired by field retention
    models, not a reproduction of Chen et al.'s calcium-field classification.
    """

    base: MultiMapPlaceFieldModel
    groups: tuple[tuple[int, ...], ...]
    supports: LearnedFieldSupports
    parameters: tuple[FloatArray, ...]
    transitions: tuple[FloatArray, ...]
    patterns: tuple[FloatArray, ...]
    terminals: tuple[FloatArray, ...]
    converged: bool
    history_strength: float
    terminal_clock: float | None = None

    @classmethod
    def fit(
        cls,
        data: ComparisonVisits,
        base: MultiMapPlaceFieldModel,
        supports: LearnedFieldSupports,
        indices: tuple[NDArray[np.int64], ...],
        groups: tuple[tuple[int, ...], ...],
        *,
        penalty: float = 0.5,
        flip_probability: float = 0.15,
        history_strength: float = 0.0,
        max_iter: int = 150,
    ) -> LocalFieldReference:
        if (
            base.n_maps != 1
            or sorted(n for g in groups for n in g) != list(range(data.n_neurons))
            or len(indices) != len(data.design)
        ):
            raise ValueError(
                "One-map baseline and a partition of training cells required"
            )
        clocks = _expression_clocks(data)
        parameters = []
        matrices = []
        patterns = []
        terminals = []
        converged = True
        for group in groups:
            nf = supports.footprint.shape[-1]
            bits = len(group) * nf
            if bits > 4:
                raise ValueError(
                    "Exact local field groups support at most four binary fields"
                )
            combinations = np.asarray(list(product((0.0, 1.0), repeat=bits)))
            duration = 4 if history_strength else 1
            states = np.repeat(combinations, duration, axis=0)
            transition = np.zeros((len(states), len(states)))
            for source in range(len(states)):
                run = source % duration + 1
                flip = expit(
                    np.log(flip_probability / (1 - flip_probability))
                    - history_strength * (run - 1)
                )
                for pattern, combo in enumerate(combinations):
                    changes = combo != states[source]
                    probability = float(np.prod(np.where(changes, flip, 1 - flip)))
                    next_run = min(run + 1, duration) - 1 if not changes.any() else 0
                    transition[source, pattern * duration + next_run] += probability
            initial = np.zeros(len(states))
            initial[::duration] = 1 / len(combinations)
            zz = tuple(np.asarray(z) for z in data.design)
            yy = tuple(y[:, group] for y in data.counts)
            mm = tuple(m[:, group] for m in data.masks)
            fields = tuple(supports.rows(i)[:, group] for i in indices)
            offset = tuple(
                np.einsum("tb,nb->tn", z, np.asarray(base.weights_)[list(group), :, 0])
                for z in zz
            )

            context = (len(group), nf, states, offset, fields, yy, mm)

            def emissions(
                theta: jax.Array, context: tuple[Any, ...] = context
            ) -> jax.Array:
                size, nf, states, offset, fields, yy, mm = context
                intercept = theta[:size]
                amplitude = theta[size:].reshape(size, nf)
                signs = 2 * jnp.asarray(states).reshape(len(states), size, nf) - 1
                result = []
                for o, f, y, m in zip(offset, fields, yy, mm, strict=True):
                    eta = (
                        jnp.asarray(o)[..., None]
                        + intercept[None, :, None]
                        + jnp.einsum(
                            "tnf,nf,knf->tnk", jnp.asarray(f), amplitude, signs
                        )
                    )
                    result.append(_poisson_emissions(eta, y, m, data.dt).sum(0))
                return jnp.stack(result)

            clock_transition = _clock_transitions(transition, clocks)

            def objective(
                theta: jax.Array,
                emissions: Callable[[jax.Array], jax.Array] = emissions,
                initial: FloatArray = initial,
                transition: FloatArray = clock_transition,
            ) -> jax.Array:
                ell = emissions(theta)
                posterior = hmm_forward_backward(initial, transition, ell)
                return -posterior.log_likelihood + 0.5 * penalty * jnp.sum(theta**2)

            value_grad = jax.jit(jax.value_and_grad(objective))

            def evaluate(
                theta: FloatArray,
                value_grad: Callable[
                    [jax.Array], tuple[jax.Array, jax.Array]
                ] = value_grad,
            ) -> tuple[float, FloatArray]:
                value, gradient = value_grad(jnp.asarray(theta))
                return float(value), np.asarray(gradient)

            start = np.r_[np.zeros(len(group)), np.full(bits, 0.3)]
            fitted = minimize(
                evaluate,
                start,
                jac=True,
                method="L-BFGS-B",
                bounds=[(-5, 5)] * len(group) + [(0, 5)] * bits,
                options=dict(maxiter=max_iter, ftol=1e-10, gtol=1e-6),
            )
            converged &= bool(fitted.success and np.isfinite(fitted.fun))
            ell = np.asarray(emissions(jnp.asarray(fitted.x)))
            posterior = hmm_forward_backward(initial, clock_transition, ell)
            parameters.append(fitted.x)
            matrices.append(transition)
            patterns.append(states)
            terminals.append(np.asarray(posterior.filtered_prob[-1]))
        return cls(
            base,
            groups,
            supports,
            tuple(parameters),
            tuple(matrices),
            tuple(patterns),
            tuple(terminals),
            converged,
            history_strength,
            float(clocks[-1]),
        )

    def predict(
        self,
        data: ComparisonVisits,
        conditioning: tuple[int, ...],
        target: tuple[int, ...],
        *,
        indices: tuple[NDArray[np.int64], ...],
        target_masks: tuple[NDArray[np.bool_], ...] | None = None,
    ) -> ConditionalPrediction:
        a_masks, union = panel_masks(
            data, conditioning, target, target_masks=target_masks
        )
        clocks = _expression_clocks(data)
        steps = (
            1 if self.terminal_clock is None else int(clocks[0] - self.terminal_clock)
        )
        if steps < 1:
            raise ValueError("Expression forecast must follow the training clock")
        score = 0.0
        for group, theta, transition, states, terminal in zip(
            self.groups,
            self.parameters,
            self.transitions,
            self.patterns,
            self.terminals,
            strict=True,
        ):
            nf = self.supports.footprint.shape[-1]
            amplitude = theta[len(group) :].reshape(len(group), nf)
            signs = 2 * states.reshape(len(states), len(group), nf) - 1
            likelihoods = []
            for masks in (a_masks, union):
                ell: list[FloatArray] = []
                for z, y, m, idx in zip(
                    data.design, data.counts, masks, indices, strict=True
                ):
                    zz = np.where(
                        np.asarray(data.masks[len(ell)].any(1))[:, None], z, 0
                    )
                    base = np.einsum(
                        "tb,nb->tn",
                        zz,
                        np.asarray(self.base.weights_)[list(group), :, 0],
                    )
                    eta = (
                        base[..., None]
                        + theta[: len(group)][None, :, None]
                        + np.einsum(
                            "tnf,nf,knf->tnk",
                            self.supports.rows(idx)[:, group],
                            amplitude,
                            signs,
                        )
                    )
                    ell.append(
                        np.asarray(
                            _poisson_emissions(
                                jnp.asarray(eta), y[:, group], m[:, group], data.dt
                            )
                        ).sum(0)
                    )
                likelihoods.append(
                    float(
                        hmm_forward_backward(
                            terminal @ np.linalg.matrix_power(transition, steps),
                            _clock_transitions(transition, clocks),
                            np.stack(ell),
                        ).log_likelihood
                    )
                )
            score += likelihoods[1] - likelihoods[0]
        mb = tuple(mu & ~ma for ma, mu in zip(a_masks, union, strict=True))
        return ConditionalPrediction(
            score,
            sum(int(m.sum()) for m in mb),
            sum(
                int(np.where(m, y, 0).sum())
                for m, y in zip(mb, data.counts, strict=True)
            ),
            (),
        )


@dataclass
class TrialPatternReference:
    """Poisson trial-pattern mixture with a shared within-visit context HMM.

    Two cell-specific patterns per declared trial are marginalized jointly over time.
    Without trial metadata one whole-visit pattern is used. Context transitions
    continue at trial boundaries; only the pattern prior renews.
    The adaptation uses log-linked counts and omits the published fluorescence
    autoregression, so excluded target-history values cannot enter as predictors.
    """

    base: MultiMapPlaceFieldModel
    contrast: FloatArray | jax.Array
    intercept: FloatArray | jax.Array
    pattern_probabilities: FloatArray | jax.Array
    converged: bool = True

    @classmethod
    def fit(
        cls,
        data: ComparisonVisits,
        base: MultiMapPlaceFieldModel,
        *,
        penalty: float = 0.5,
        precision: FloatArray | None = None,
        max_iter: int = 150,
    ) -> TrialPatternReference:
        if data.n_neurons > 6:
            raise ValueError("Exact trial-pattern adapter supports at most six cells")
        weights = np.asarray(base.weights_)
        prior = (
            np.eye(data.n_basis) if precision is None else np.asarray(precision, float)
        )
        if (
            prior.shape != (data.n_basis, data.n_basis)
            or not np.isfinite(prior).all()
            or not np.allclose(prior, prior.T)
            or np.linalg.eigvalsh(prior).min() <= 0
        ):
            raise ValueError(
                "Proper coefficient precision on the supplied physical basis required"
            )
        # A symmetric zero contrast is a stationary point of the mixture. Seed
        # genuine trial variation from training residuals, in physical coordinates.
        directions = []
        for visit, (rows, counts, mask) in enumerate(
            zip(data.design, data.counts, data.masks, strict=True)
        ):
            safe = np.where(np.asarray(mask.any(1))[:, None], rows, 0)
            mean = data.dt * np.exp(np.einsum("tb,nbk->tnk", safe, weights)).mean(-1)
            blocks = np.asarray(
                data.metadata.get(
                    "trial_blocks", [np.zeros(len(z), int) for z in data.design]
                )[visit]
            )
            for block in np.unique(blocks):
                selected = blocks == block
                score = safe[selected].T @ np.where(
                    mask[selected], counts[selected] - mean[selected], 0
                )
                directions.append(np.linalg.solve(prior, score).T)
        directions_array = np.asarray(directions)
        strengths = np.einsum(
            "vnb,bc,vnc->vn", directions_array, prior, directions_array
        )
        chosen = directions_array[strengths.argmax(0), np.arange(data.n_neurons)]
        contrast = np.broadcast_to(chosen[:, :, None], weights.shape).copy()
        z = np.concatenate(
            [
                np.where(np.asarray(m.any(1))[:, None], rows, 0)
                for rows, m in zip(data.design, data.masks, strict=True)
            ]
        )
        masks = np.concatenate(data.masks)
        eta = np.einsum("tb,nbk->tnk", z, contrast)
        norm = np.sqrt(
            np.sum(np.where(masks[..., None], eta**2, 0), axis=(0, 2))
            / np.maximum(1, masks.sum(0) * base.n_maps)
        )
        contrast = np.divide(
            contrast,
            norm[:, None, None],
            out=np.zeros_like(contrast),
            where=norm[:, None, None] > 1e-8,
        )
        size = contrast.size

        def objective(theta: jax.Array) -> jax.Array:
            model = cls(
                base,
                theta[data.n_neurons : data.n_neurons + size].reshape(weights.shape),
                theta[: data.n_neurons],
                jax.nn.sigmoid(theta[data.n_neurons + size :]),
                True,
            )
            value = model._log_probability(data, data.masks)
            deformation = theta[data.n_neurons : data.n_neurons + size].reshape(
                weights.shape
            )
            energy = (
                jnp.sum(theta[: data.n_neurons] ** 2)
                + jnp.sum(theta[data.n_neurons + size :] ** 2)
                + jnp.einsum(
                    "nbk,bc,nck->", deformation, jnp.asarray(prior), deformation
                )
            )
            return -value + 0.5 * penalty * energy

        vg = jax.jit(jax.value_and_grad(objective))

        def evaluate(theta: FloatArray) -> tuple[float, FloatArray]:
            value, gradient = vg(jnp.asarray(theta))
            return float(value), np.asarray(gradient)

        start = np.r_[
            np.zeros(data.n_neurons),
            0.3 * contrast.ravel(),
            np.zeros(data.n_neurons),
        ]
        fitted = minimize(
            evaluate,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-5, 5)] * data.n_neurons
            + [(None, None)] * size
            + [(-5, 5)] * data.n_neurons,
            options=dict(maxiter=max_iter, ftol=1e-10, gtol=1e-6),
        )
        return cls(
            base,
            fitted.x[data.n_neurons : data.n_neurons + size].reshape(weights.shape),
            fitted.x[: data.n_neurons],
            expit(fitted.x[data.n_neurons + size :]),
            bool(fitted.success and np.isfinite(fitted.fun)),
        )

    def _log_probability(
        self, data: ComparisonVisits, masks: tuple[NDArray[np.bool_], ...]
    ) -> jax.Array:
        if data.n_neurons > 6:
            raise ValueError("Exact trial-pattern adapter supports at most six cells")
        patterns = jnp.asarray(list(product((0.0, 1.0), repeat=data.n_neurons)))
        q = jnp.asarray(self.pattern_probabilities)
        log_prior = jnp.sum(jnp.where(patterns > 0, jnp.log(q), jnp.log1p(-q)), axis=1)
        total = jnp.asarray(0.0)
        log_ac = jnp.where(
            jnp.asarray(self.base.transition_matrix_) > 0,
            jnp.log(jnp.asarray(self.base.transition_matrix_)),
            -jnp.inf,
        )
        log_pi = jnp.where(
            jnp.asarray(self.base.init_map_prob_) > 0,
            jnp.log(jnp.asarray(self.base.init_map_prob_)),
            -jnp.inf,
        )
        for visit, (z, y, m) in enumerate(
            zip(data.design, data.counts, masks, strict=True)
        ):
            zz = jnp.asarray(
                np.where(np.asarray(data.masks[visit].any(1))[:, None], z, 0)
            )
            blocks = np.asarray(
                data.metadata.get(
                    "trial_blocks", [np.zeros(len(x), int) for x in data.design]
                )[visit]
            )
            if (
                blocks.shape != (len(z),)
                or not np.issubdtype(blocks.dtype, np.integer)
                or np.any(np.diff(blocks) < 0)
            ):
                raise ValueError(
                    "Declared ordered trial blocks required on the real-visit axis"
                )

            def per_pattern(
                pattern: jax.Array,
                zz: jax.Array = zz,
                y: NDArray[Any] = y,
                m: NDArray[np.bool_] = m,
            ) -> jax.Array:
                weights = jnp.asarray(self.base.weights_) + (2 * pattern - 1)[
                    :, None, None
                ] * jnp.asarray(self.contrast)
                eta = (
                    jnp.einsum("tb,nbk->tnk", zz, weights)
                    + jnp.asarray(self.intercept)[None, :, None]
                )
                return _poisson_emissions(eta, y, m, data.dt)

            ell = jax.vmap(per_pattern)(patterns).transpose(1, 0, 2)
            first = log_prior[:, None] + log_pi[None] + ell[0]
            first_scale = jax.scipy.special.logsumexp(first)

            def step(
                alpha: jax.Array, inputs: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array]:
                emission, reset = inputs
                ongoing = jax.scipy.special.logsumexp(
                    alpha[:, :, None] + log_ac[None], axis=1
                )
                context = jax.scipy.special.logsumexp(alpha, axis=0)
                fresh = (
                    log_prior[:, None]
                    + jax.scipy.special.logsumexp(context[:, None] + log_ac, axis=0)[
                        None
                    ]
                )
                value = jnp.where(reset, fresh, ongoing) + emission
                scale = jax.scipy.special.logsumexp(value)
                return value - scale, scale

            _, scales = jax.lax.scan(
                step, first - first_scale, (ell[1:], jnp.asarray(np.diff(blocks) != 0))
            )
            total += first_scale + scales.sum()

        return total

    def predict(
        self,
        data: ComparisonVisits,
        conditioning: tuple[int, ...],
        target: tuple[int, ...],
        *,
        target_masks: tuple[NDArray[np.bool_], ...] | None = None,
    ) -> ConditionalPrediction:
        if data.metadata.get("continues_training", False):
            raise ValueError(
                "This independent-visit reference requires a fresh real boundary"
            )
        a, union = panel_masks(data, conditioning, target, target_masks=target_masks)
        mb = tuple(mu & ~ma for ma, mu in zip(a, union, strict=True))
        score = float(
            self._log_probability(data, union) - self._log_probability(data, a)
        )
        return ConditionalPrediction(
            score,
            sum(int(m.sum()) for m in mb),
            sum(
                int(np.where(m, y, 0).sum())
                for m, y in zip(mb, data.counts, strict=True)
            ),
            (),
        )
