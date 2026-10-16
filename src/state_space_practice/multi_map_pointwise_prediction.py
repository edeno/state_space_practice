"""Per-bin held-out count prediction with Gaussian field uncertainty.

Each neuron's field under each map gets a Laplace (Gaussian) approximation
with the training map posterior held fixed. The expected complete-data
objective then separates into independent (neuron, map) penalized Poisson
GLMs. In a query bin the log rate is Gaussian, so each count's predictive
probability is a one-dimensional integral, computed by Gauss-Hermite
quadrature and mixed over supplied map probabilities.

Scores are per-bin marginals, not the joint probability of a neuron's whole
sequence, and the uncertainty in field and map that is shared across bins is
not propagated. They are proper scores for each count, so they also give
randomized probability integral transforms for calibration checks.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaincc, gammaln
from numpy.typing import ArrayLike, NDArray

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_place_field import (
    MultiMapPlaceFieldModel,
    update_map_weights,
    weighted_poisson_derivatives,
    weighted_poisson_objective,
)


class FieldPosterior(NamedTuple):
    """Gaussian approximation to each neuron's field under each map.

    Attributes
    ----------
    mean : NDArray, shape (n_neurons, n_basis, n_maps)
        Penalized-likelihood mode given the training map posterior.
    covariance : NDArray, shape (n_neurons, n_maps, n_basis, n_basis)
        Inverse curvature of the penalized objective at the mode.
    log_evidence : NDArray, shape (n_neurons, n_maps)
        Laplace log marginal likelihood of each neuron's training counts under
        each map, weighted by the training map posterior.
    """

    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]
    log_evidence: NDArray[np.float64]


class PointwisePrediction(NamedTuple):
    """Per-bin predictive scores; entries outside the target mask are NaN.

    Attributes
    ----------
    log_predictive, plug_in_log_predictive : NDArray, shape (n_time, n_neurons)
        Log predictive probability of each count with integrated or fixed fields.
    pit, plug_in_pit : NDArray, shape (n_time, n_neurons)
        Randomized probability integral transforms; uniform when calibrated.
    log_rate_sd : NDArray, shape (n_time, n_neurons)
        Predictive standard deviation of the log rate, mixed over maps.
    """

    log_predictive: NDArray[np.float64]
    plug_in_log_predictive: NDArray[np.float64]
    pit: NDArray[np.float64]
    plug_in_pit: NDArray[np.float64]
    log_rate_sd: NDArray[np.float64]


def field_posterior(
    model: MultiMapPlaceFieldModel,
    train: ComparisonVisits,
    precision: ArrayLike,
    *,
    max_newton_iter: int = 150,
) -> FieldPosterior:
    """Laplace approximation to the fields with the training map posterior fixed.

    The mode is re-solved at the model's final smoothed map posterior, so the
    mean and curvature belong to the same objective. A one-map model needs no
    training posterior, so it may come from ``from_parameters``.

    Parameters
    ----------
    model : MultiMapPlaceFieldModel
        Fitted model (or a one-map model with known weights).
    train : ComparisonVisits
        The training visits the model was fit on.
    precision : ArrayLike, shape (n_basis, n_basis)
        Field prior precision used in the fit.
    max_newton_iter : int
        Newton iterations for each (neuron, map) mode.
    """
    x, y, mask = train.dense_fit_inputs()
    n_neurons, n_basis, n_maps = model.weights_.shape
    design = jnp.asarray(x.reshape(-1, n_basis))
    counts = jnp.asarray(np.where(mask, y, 0).reshape(-1, n_neurons), float)
    observed = jnp.asarray(mask.reshape(-1, n_neurons), float)
    if n_maps == 1:
        responsibilities = jnp.ones((len(design), 1))
    else:
        responsibilities = jnp.asarray(model.smoothed_map_prob_).reshape(-1, n_maps)
    p = jnp.asarray(precision, float)
    solution = update_map_weights(
        design,
        counts,
        responsibilities,
        p,
        jnp.asarray(model.weights_),
        model.dt,
        max_iter=max_newton_iter,
        obs_mask=observed > 0,
    )
    if not bool(jnp.all(solution.converged)):
        raise ValueError("Field modes did not converge at the training posterior")

    def curvature(weights: jax.Array, y_n: jax.Array, gamma: jax.Array) -> jax.Array:
        return weighted_poisson_derivatives(weights, design, y_n, gamma, p, model.dt)[1]

    hessian = jax.vmap(
        lambda w_n, y_n, m_n: jax.vmap(
            lambda w_k, g_k: curvature(w_k, y_n, g_k * m_n), in_axes=(1, 1)
        )(w_n, responsibilities),
    )(solution.weights, counts.T, observed.T)
    identity = jnp.eye(n_basis)
    covariance = jax.vmap(jax.vmap(lambda h: jax.scipy.linalg.solve(h, identity)))(
        hessian
    )
    covariance = 0.5 * (covariance + jnp.swapaxes(covariance, -1, -2))

    def penalized(w_k: jax.Array, y_n: jax.Array, g: jax.Array) -> jax.Array:
        return weighted_poisson_objective(w_k, design, y_n, g, p, model.dt) + jnp.sum(
            g * gammaln(y_n + 1)
        )

    objective = jax.vmap(
        lambda w_n, y_n, m_n: jax.vmap(
            lambda w_k, g_k: penalized(w_k, y_n, g_k * m_n), in_axes=(1, 1)
        )(w_n, responsibilities),
    )(solution.weights, counts.T, observed.T)
    log_evidence = (
        -objective
        + 0.5 * jnp.linalg.slogdet(p)[1]
        - 0.5 * jnp.linalg.slogdet(hessian)[1]
    )
    return FieldPosterior(
        np.asarray(solution.weights, np.float64),
        np.asarray(covariance, np.float64),
        np.asarray(log_evidence, np.float64),
    )


def mean_level_precision(
    precision: ArrayLike, constant: ArrayLike, ridge: float = 1e-6
) -> NDArray[np.float64]:
    """Field precision that leaves each neuron's mean log rate almost unpenalized.

    The component along ``constant`` (design coefficients that add one to every
    log rate) is removed from ``precision`` and replaced by ``ridge``, so a
    neuron's mean level is set by its own training counts and carries over to
    untrained positions, while field shape keeps the prior.

    Returns
    -------
    NDArray, shape (n_basis, n_basis)
    """
    c = np.asarray(constant, float)
    c = c / np.linalg.norm(c)
    projector = np.eye(len(c)) - np.outer(c, c)
    shaped = projector @ np.asarray(precision, float) @ projector
    return np.asarray(shaped + ridge * np.outer(c, c), np.float64)


def population_prior_scale(
    model: MultiMapPlaceFieldModel,
    train: ComparisonVisits,
    precision: ArrayLike,
    scales: ArrayLike,
    *,
    max_newton_iter: int = 150,
) -> tuple[float, NDArray[np.float64]]:
    """Prior standard-deviation scale that maximizes the summed Laplace evidence.

    Each candidate ``s`` uses precision ``precision / s**2`` for every neuron,
    so the field-shape spread is learned from the whole population.

    Returns
    -------
    scale : float
        Candidate with the largest summed log evidence.
    log_evidence : NDArray, shape (n_scales,)
    """
    values = np.asarray(scales, float)
    p = np.asarray(precision, float)
    evidence = np.array(
        [
            field_posterior(
                model, train, p / s**2, max_newton_iter=max_newton_iter
            ).log_evidence.sum()
            for s in values
        ]
    )
    return float(values[np.argmax(evidence)]), evidence


def window_rows(
    design: ArrayLike,
    counts: ArrayLike,
    target: ArrayLike,
    map_prob: ArrayLike,
    keys: ArrayLike,
    dt: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Aggregate runs of consecutive bins that share a key, for window scoring.

    Returns the mean design row, summed counts, entries that are targets in
    every bin of the run, mean map probabilities and run durations, in the
    argument order of :func:`pointwise_predictive`.

    Parameters
    ----------
    design : ArrayLike, shape (n_time, n_basis)
    counts : ArrayLike, shape (n_time, n_neurons)
    target : ArrayLike of bool, shape (n_time, n_neurons)
    map_prob : ArrayLike, shape (n_time, n_maps)
    keys : ArrayLike, shape (n_time,)
        Run labels, for example spatial sector and travel condition.
    dt : float
        Bin width in seconds.
    """
    z, y, m, q, k = (np.asarray(a) for a in (design, counts, target, map_prob, keys))
    starts = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(k)])
    return (
        np.add.reduceat(z, starts, axis=0) / lengths[:, None],
        np.add.reduceat(y, starts, axis=0).astype(float),
        np.add.reduceat(m.astype(int), starts, axis=0) == lengths[:, None],
        np.add.reduceat(q, starts, axis=0) / lengths[:, None],
        lengths * dt,
    )


def _count_predictive(
    counts: jax.Array,
    mean: jax.Array,
    variance: jax.Array,
    map_prob: jax.Array,
    exposure: jax.Array,
    n_nodes: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Log pmf, pmf of count - 1 or less, and pmf, mixed over maps.

    ``counts`` is (T, N); ``mean`` and ``variance`` of the log rate are
    (T, N, K); ``map_prob`` is (T, K); ``exposure`` is (T,).
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    log_w = jnp.log(jnp.asarray(weights) / np.sqrt(2 * np.pi))
    eta = mean[..., None] + jnp.sqrt(variance)[..., None] * jnp.asarray(nodes)
    log_exposure = jnp.log(exposure)[:, None, None, None]
    rate = jnp.exp(eta + log_exposure)
    y = counts[..., None, None]
    log_pmf = y * (eta + log_exposure) - rate - gammaln(y + 1)
    log_mix = jnp.log(map_prob)[:, None, :, None] + log_w
    log_predictive = jax.scipy.special.logsumexp(log_mix + log_pmf, axis=(-2, -1))
    # P(Y <= y - 1 | rate) = Q(y, rate); zero at y = 0.
    below = jnp.where(y > 0, gammaincc(jnp.maximum(y, 1.0), rate), 0.0)
    cdf_below = jnp.sum(jnp.exp(log_mix) * below, axis=(-2, -1))
    return log_predictive, cdf_below, jnp.exp(log_predictive)


def pointwise_predictive(
    posterior: FieldPosterior,
    design: ArrayLike,
    counts: ArrayLike,
    target: ArrayLike,
    map_prob: ArrayLike,
    exposure: ArrayLike,
    *,
    seed: int = 0,
    n_nodes: int = 40,
) -> PointwisePrediction:
    """Score each target count with integrated and with fixed fields.

    Parameters
    ----------
    posterior : FieldPosterior
        Field approximation from :func:`field_posterior`.
    design : ArrayLike, shape (n_time, n_basis)
        Design row per bin, or the mean row over each window of summed counts.
    counts : ArrayLike, shape (n_time, n_neurons)
    target : ArrayLike of bool, shape (n_time, n_neurons)
        Entries to score.
    map_prob : ArrayLike, shape (n_time, n_maps)
        Map probabilities per bin, for example from a conditioning panel.
    exposure : ArrayLike, scalar or shape (n_time,)
        Seconds per row: the bin width, or each window's duration. Treating a
        window's rate as constant at its mean design row is exact when the
        design does not change within the window.
    seed : int
        Seed for the uniform draws that randomize the transforms.
    n_nodes : int
        Gauss-Hermite nodes per integral.
    """
    z = jnp.asarray(design, float)
    y = jnp.asarray(counts, float)
    q = jnp.asarray(map_prob, float)
    keep = np.asarray(target, bool)
    seconds = jnp.broadcast_to(jnp.asarray(exposure, float), (len(keep),))
    mean = jnp.einsum("tb,nbk->tnk", z, jnp.asarray(posterior.mean))
    variance = jnp.einsum("tb,nkbc,tc->tnk", z, jnp.asarray(posterior.covariance), z)
    variance = jnp.maximum(variance, 0.0)
    total_mean = jnp.einsum("tk,tnk->tn", q, mean)
    log_rate_sd = jnp.sqrt(
        jnp.maximum(
            jnp.einsum("tk,tnk->tn", q, variance + mean**2) - total_mean**2, 0.0
        )
    )
    uniform = np.random.default_rng(seed).random(keep.shape)

    def scored(var: jax.Array) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        log_p, below, p = _count_predictive(y, mean, var, q, seconds, n_nodes)
        pit = np.asarray(below + uniform * p)
        return (
            np.where(keep, np.asarray(log_p), np.nan),
            np.where(keep, np.clip(pit, 0.0, 1.0), np.nan),
        )

    log_p, pit = scored(variance)
    plug_log_p, plug_pit = scored(jnp.zeros_like(variance))
    return PointwisePrediction(
        log_p,
        plug_log_p,
        pit,
        plug_pit,
        np.where(keep, np.asarray(log_rate_sd), np.nan),
    )


def interval_coverage(pit: NDArray[np.float64], level: float = 0.9) -> float:
    """Fraction of finite transforms inside the central ``level`` interval."""
    values = pit[np.isfinite(pit)]
    tail = (1 - level) / 2
    return (
        float(np.mean((values >= tail) & (values <= 1 - tail)))
        if values.size
        else float("nan")
    )
