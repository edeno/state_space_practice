"""Native-bin shared OU gain count reference with validated spatial quadrature.

The OU law is approximated by a finite grid; emissions are normalized Poisson
counts and the grid transition is stochastic. Context transitions/initials are
fixed to the training warm start, while fields are refit jointly with gain by EM.
This is a point-field analysis reference, not a field-uncertainty approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from numpy.typing import NDArray
from scipy.special import gammaln, ndtr

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    ConditionalPrediction,
    panel_masks,
)
from state_space_practice.utils import psd_solve, typed_jit

FloatArray = NDArray[np.float64]


def ou_grid(
    dt: float, tau: float, sigma: float, size: int = 64
) -> tuple[FloatArray, FloatArray, FloatArray]:
    if min(dt, tau, sigma) <= 0 or size < 8:
        raise ValueError(
            "Positive OU parameters and at least eight grid cells required"
        )
    grid = np.linspace(-5 * sigma, 5 * sigma, size)
    edges = np.r_[-np.inf, (grid[:-1] + grid[1:]) / 2, np.inf]
    rho = np.exp(-dt / tau)
    transition = np.diff(
        ndtr((edges[None] - rho * grid[:, None]) / (sigma * np.sqrt(1 - rho**2))),
        axis=1,
    )
    initial = np.diff(ndtr(edges / sigma))
    return grid, initial, transition


def gain_emissions(
    z: FloatArray,
    y: NDArray[Any],
    mask: NDArray[np.bool_],
    weights: FloatArray,
    dt: float,
    grid: FloatArray,
) -> FloatArray:
    eta = np.einsum(
        "tb,nbk->tnk",
        np.where(np.asarray(mask.any(1))[:, None], z, 0),
        weights,
        optimize=True,
    )
    yy = np.where(mask, y, 0)
    linear = np.sum(
        np.where(
            mask[..., None],
            yy[..., None] * (eta + np.log(dt)) - gammaln(yy[..., None] + 1),
            0,
        ),
        axis=1,
    )
    exposure = dt * np.sum(np.where(mask[..., None], np.exp(eta), 0), axis=1)
    return np.asarray(
        linear[..., None]
        + yy.sum(1)[:, None, None] * grid
        - exposure[..., None] * np.exp(grid),
        dtype=float,
    )


def gain_smooth(
    initial: FloatArray,
    transition: FloatArray,
    gain_initial: FloatArray,
    gain_transition: FloatArray,
    ell: FloatArray,
) -> tuple[float, FloatArray, FloatArray]:
    """Factorized forward/backward recursion; no dense (K M)^2 matrix."""
    offset = ell.max((1, 2))
    likelihood = np.exp(ell - offset[:, None, None])
    alpha = np.empty_like(ell)
    prior = initial[:, None] * gain_initial
    scales = np.empty(len(ell))
    for t in range(len(ell)):
        value = prior * likelihood[t]
        scales[t] = value.sum()
        if not np.isfinite(scales[t]) or scales[t] <= 0:
            raise FloatingPointError("Gain-grid forward likelihood underflow")
        alpha[t] = value / scales[t]
        prior = transition.T @ alpha[t] @ gain_transition
    beta = np.ones_like(alpha[-1])
    smooth = np.empty_like(alpha)
    for t in range(len(ell) - 1, -1, -1):
        gamma = alpha[t] * beta
        smooth[t] = gamma / gamma.sum()
        beta = transition @ (likelihood[t] * beta) @ gain_transition.T
        beta /= max(beta.max(), np.finfo(float).tiny)
    return float(np.sum(np.log(scales) + offset)), smooth, alpha


@partial(typed_jit, static_argnames=("max_iter", "neuron_batch_size"))
def gain_field_update(
    design: ArrayLike,
    counts: ArrayLike,
    map_mass: ArrayLike,
    gain_mass: ArrayLike,
    precision: ArrayLike,
    weights: ArrayLike,
    dt: float,
    *,
    max_iter: int = 50,
    tol: float = 1e-8,
    neuron_batch_size: int = 8,
) -> tuple[Array, Array]:
    """Exact field M-step given the joint map/gain posterior.

    For each neuron n and map k, minimizes the convex penalized Poisson loss
    ``sum_t a_t exp(z_t w) - b_t z_t w + w' P w / 2`` with exposure
    ``a_t = dt E[exp(g_t), s_t = k]`` and count weight ``b_t = y_tn P(s_t = k)``
    by line-searched Newton. Unobserved entries must have zero design rows or
    zero masses.

    Parameters
    ----------
    design : ArrayLike, shape (n_time, n_basis)
    counts : ArrayLike, shape (n_time, n_neurons)
        Counts with unobserved entries set to zero.
    map_mass, gain_mass : ArrayLike, shape (n_time, n_neurons, n_maps)
        Observed-entry posterior map probability and expected gain per map.
    precision : ArrayLike, shape (n_basis, n_basis)
        Proper field prior precision, shared by maps.
    weights : ArrayLike, shape (n_neurons, n_basis, n_maps)
        Starting weights.

    Returns
    -------
    weights : Array, shape (n_neurons, n_basis, n_maps)
    converged : Array of bool, shape (n_neurons, n_maps)
        Largest gradient entry at most ``tol * (1 + sum_t b_t)``.
    """
    z = jnp.asarray(design, float)
    p = jnp.asarray(precision, float)

    def solve(a: Array, b: Array, w0: Array) -> tuple[Array, Array]:
        scale = tol * (1.0 + jnp.sum(b))

        def rate(w: Array) -> Array:
            return jnp.where(a > 0, a * jnp.exp(z @ w), 0.0)

        def loss(w: Array) -> Array:
            return jnp.sum(rate(w) - b * (z @ w)) + 0.5 * w @ p @ w

        def gradient(w: Array) -> Array:
            return z.T @ (rate(w) - b) + p @ w

        def condition(carry: tuple[Array, Array, Array]) -> Array:
            _, iteration, done = carry
            return (iteration < max_iter) & ~done

        def step(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            w, iteration, _ = carry
            mu = rate(w)
            g = z.T @ (mu - b) + p @ w
            direction = psd_solve((z * mu[:, None]).T @ z + p, g)
            current, slope = loss(w), g @ direction

            def rejected(state: tuple[Array, Array]) -> Array:
                alpha, value = state
                return (
                    ~jnp.isfinite(value) | (value > current - 1e-4 * alpha * slope)
                ) & (alpha > 1e-10)

            def halve(state: tuple[Array, Array]) -> tuple[Array, Array]:
                alpha = 0.5 * state[0]
                return alpha, loss(w - alpha * direction)

            alpha, _ = jax.lax.while_loop(
                rejected, halve, (jnp.array(1.0), loss(w - direction))
            )
            new = w - alpha * direction
            return new, iteration + 1, jnp.max(jnp.abs(gradient(new))) <= scale

        start = (w0, jnp.array(0), jnp.max(jnp.abs(gradient(w0))) <= scale)
        w, _, done = jax.lax.while_loop(condition, step, start)
        return w, done

    def neuron(inputs: tuple[Array, Array, Array, Array]) -> tuple[Array, Array]:
        y, mass, gain, w = inputs
        a = dt * gain.T
        b = y[None] * mass.T
        solved, done = jax.vmap(solve)(a, b, w.T)
        return solved.T, done

    y = jnp.asarray(counts, float)
    return cast(
        tuple[Array, Array],
        jax.lax.map(
            neuron,
            (
                y.T,
                jnp.moveaxis(jnp.asarray(map_mass, float), 1, 0),
                jnp.moveaxis(jnp.asarray(gain_mass, float), 1, 0),
                jnp.asarray(weights, float),
            ),
            batch_size=neuron_batch_size,
        ),
    )


@dataclass
class GainGridReference:
    weights: NDArray[np.float64]
    initial: NDArray[np.float64]
    transition: NDArray[np.float64]
    grid: NDArray[np.float64]
    gain_initial: NDArray[np.float64]
    gain_transition: NDArray[np.float64]
    converged: bool
    objectives: list[float]
    tau: float = 3.0
    sigma: float = 0.6

    @classmethod
    def fit(
        cls,
        data: ComparisonVisits,
        base: MultiMapPlaceFieldModel,
        *,
        precision: FloatArray,
        tau: float = 3.0,
        sigma: float = 0.6,
        size: int = 64,
        max_iter: int = 40,
        tol: float = 1e-6,
    ) -> GainGridReference:
        grid, initial, transition = ou_grid(data.dt, tau, sigma, size)
        weights = np.asarray(base.weights_, float).copy()
        pi = np.asarray(base.init_map_prob_, float)
        ac = np.asarray(base.transition_matrix_, float)
        p = np.asarray(precision, float)
        if p.shape != (data.n_basis, data.n_basis) or np.linalg.eigvalsh(p).min() <= 0:
            raise ValueError("Proper field precision required")
        clean_z = [
            np.where(np.asarray(m.any(1))[:, None], z, 0)
            for z, m in zip(data.design, data.masks, strict=True)
        ]
        ys = [np.where(m, y, 0) for y, m in zip(data.counts, data.masks, strict=True)]
        history = []
        converged = False

        def e_step(
            weights: FloatArray,
        ) -> tuple[list[tuple[float, FloatArray, FloatArray]], float]:
            post = [
                gain_smooth(
                    pi,
                    ac,
                    initial,
                    transition,
                    gain_emissions(z, y, m, weights, data.dt, grid),
                )
                for z, y, m in zip(clean_z, ys, data.masks, strict=True)
            ]
            objective = sum(r[0] for r in post) - 0.5 * np.einsum(
                "nbk,bc,nck->", weights, p, weights
            )
            return post, float(objective)

        for _ in range(max_iter):
            post, objective = e_step(weights)
            history.append(objective)
            if len(history) > 1 and abs(history[-1] - history[-2]) <= tol * (
                1 + abs(history[-2])
            ):
                converged = True
                break
            observed = np.concatenate(data.masks)[..., None]
            solved, done = gain_field_update(
                np.concatenate(clean_z),
                np.concatenate(ys),
                observed * np.concatenate([r[1].sum(-1) for r in post])[:, None],
                observed
                * np.concatenate(
                    [np.einsum("tkm,m->tk", r[1], np.exp(grid)) for r in post]
                )[:, None],
                p,
                weights,
                data.dt,
            )
            if not bool(np.all(done)):
                raise FloatingPointError("Gain-grid field update did not converge")
            weights = np.asarray(solved, float)
        else:
            # The final M-step has no E-step yet; record the returned weights.
            history.append(e_step(weights)[1])
        return cls(
            weights, pi, ac, grid, initial, transition, converged, history, tau, sigma
        )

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
                "Independent-visit reference does not support continuous-chain queries"
            )
        ma, mab = panel_masks(data, conditioning, target, target_masks=target_masks)
        scores, probabilities = [], []
        entries = spikes = 0
        for z, y, a, ab in zip(data.design, data.counts, ma, mab, strict=True):
            outputs = [
                gain_smooth(
                    self.initial,
                    self.transition,
                    self.gain_initial,
                    self.gain_transition,
                    gain_emissions(z, y, mask, self.weights, data.dt, self.grid),
                )
                for mask in (a, ab)
            ]
            scores.append(outputs[1][0] - outputs[0][0])
            probabilities.append(outputs[0][1].sum(-1))
            bm = ab & ~a
            entries += int(bm.sum())
            spikes += int(np.where(bm, y, 0).sum())
        return ConditionalPrediction(sum(scores), entries, spikes, tuple(probabilities))
