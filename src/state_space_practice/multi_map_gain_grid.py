"""Native-bin shared OU gain count reference with validated spatial quadrature.

The OU law is approximated by a finite grid; emissions are normalized Poisson
counts and the grid transition is stochastic. Context transitions/initials are
fixed to the training warm start, while fields are refit jointly with gain by EM.
This is a point-field analysis reference, not a field-uncertainty approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import gammaln, ndtr

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    ConditionalPrediction,
    panel_masks,
)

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
            gc = [r[1].sum(-1) for r in post]
            eg = [np.einsum("tkm,m->tk", r[1], np.exp(grid)) for r in post]

            def loss(
                flat: FloatArray,
                shape: tuple[int, ...] = weights.shape,
                gc: list[FloatArray] = gc,
                eg: list[FloatArray] = eg,
            ) -> tuple[float, FloatArray]:
                w = flat.reshape(shape)
                value = 0.5 * np.einsum("nbk,bc,nck->", w, p, w)
                grad = np.einsum("bc,nck->nbk", p, w)
                for z, y, mask, g, gain in zip(
                    clean_z, ys, data.masks, gc, eg, strict=True
                ):
                    eta = np.einsum("tb,nbk->tnk", z, w, optimize=True)
                    mu = data.dt * np.exp(eta) * gain[:, None]
                    value += np.sum(
                        np.where(
                            mask[..., None], mu - y[..., None] * g[:, None] * eta, 0
                        )
                    )
                    grad += np.einsum(
                        "tb,tnk->nbk",
                        z,
                        np.where(mask[..., None], mu - y[..., None] * g[:, None], 0),
                        optimize=True,
                    )
                return float(value), grad.ravel()

            optimized = minimize(
                loss,
                weights.ravel(),
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=150, ftol=1e-10),
            )
            if not np.isfinite(optimized.fun):
                raise FloatingPointError("Nonfinite gain-grid field fit")
            weights = optimized.x.reshape(weights.shape)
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
