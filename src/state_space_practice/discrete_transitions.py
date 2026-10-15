"""Shared covariate-dependent discrete transitions with destination-bin timing.

The last state is the reference category. Covariate weights have shape
(F,S,S-1), and stacks (T,S,S) use row t for the transition into observation t;
row zero is the baseline and is ignored. Fixed paths preserve structural zeros.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.optimize
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from state_space_practice.utils import (
    contains_tracer,
    typed_jit,
    validate_scalar,
    validate_transition_matrix,
)


def centered_log_softmax(logits: ArrayLike) -> Array:
    """Centered log-softmax: last state is the reference category.

    Parameters
    ----------
    logits : ArrayLike, shape (..., n_states - 1)
        Unconstrained logits for states 0..S-2.

    Returns
    -------
    Array, shape (..., n_states)
        Log-probabilities for all S states.
    """
    logits = jnp.asarray(logits)
    full_logits = jnp.concatenate(
        [logits, jnp.zeros((*logits.shape[:-1], 1), dtype=logits.dtype)], axis=-1
    )
    return jax.nn.log_softmax(full_logits, axis=-1)


def centered_softmax(logits: ArrayLike) -> Array:
    """Centered softmax: last state is the reference category.

    Parameters
    ----------
    logits : ArrayLike, shape (..., n_states - 1)

    Returns
    -------
    Array, shape (..., n_states)
    """
    return jnp.exp(centered_log_softmax(logits))


def centered_softmax_inverse(
    probs: ArrayLike, *, minimum_probability: float = 1e-10
) -> Array:
    """Inverse of centered softmax: extract logits relative to last state.

    Parameters
    ----------
    probs : ArrayLike, shape (..., n_states)
        Probability vectors summing to 1.
    minimum_probability : float
        Legacy probability floor. Use zero for a validated positive baseline
        to retain even probabilities smaller than 1e-10 exactly.

    Returns
    -------
    Array, shape (..., n_states - 1)
        Logits relative to last state.
    """
    safe = jnp.clip(probs, minimum_probability, None)
    return jnp.log(safe[..., :-1]) - jnp.log(safe[..., -1:])


@typed_jit
def dirichlet_neg_log_likelihood(
    coefficients_flat: ArrayLike,
    design_matrix: ArrayLike,
    response: ArrayLike,
    alpha: ArrayLike,
    l2_penalty: float | Array = 1e-5,
) -> Array:
    """Negative expected complete log-likelihood for transition M-step.

    Computes a penalized multinomial cross-entropy loss.  The ``alpha``
    parameter adds ``(alpha - 1)`` pseudo-counts to each trial's expected
    counts, which acts as a Dirichlet-like smoothing term.

    Note: this is **not** a proper Dirichlet prior when transitions are
    covariate-dependent (multinomial-logit).  A Dirichlet prior is conjugate
    to a single probability vector, not to a sequence of softmax-
    parameterized probabilities.  The smoothing still regularizes the
    coefficients toward uniform transitions, but the resulting MAP estimate
    does not correspond to a Bayesian posterior under any Dirichlet prior.

    Parameters
    ----------
    coefficients_flat : ArrayLike, shape (n_coefficients * (n_states - 1),)
        Flattened regression coefficients for one from-state row.
    design_matrix : ArrayLike, shape (n_samples, n_coefficients)
    response : ArrayLike, shape (n_samples, n_states)
        Expected counts (from joint distribution) for this from-state.
    alpha : ArrayLike, shape (n_states,)
        Pseudo-count smoothing (acts like Dirichlet alpha for the
        intercept-only case, but is only an approximation when
        covariates are present).
    l2_penalty : float or Array
        L2 on non-intercept coefficients.

    Returns
    -------
    Array, shape ()
    """
    coefficients_flat = jnp.asarray(coefficients_flat)
    design_matrix = jnp.asarray(design_matrix)
    response = jnp.asarray(response)
    n_coefficients = design_matrix.shape[1]
    coefficients = coefficients_flat.reshape((n_coefficients, -1))
    log_probs = centered_log_softmax(design_matrix @ coefficients)

    n_samples = response.shape[0]
    prior = alpha - 1.0
    # Data term: average per sample.
    # Prior term: average log_probs over samples so the regularization
    # strength is constant regardless of dataset size.
    avg_log_probs = jnp.mean(log_probs, axis=0)  # (n_states,)
    neg_ll = -jnp.sum(response * log_probs) / n_samples - jnp.sum(prior * avg_log_probs)

    # L2 on non-intercept coefficients
    l2_term = l2_penalty * jnp.sum(coefficients[1:] ** 2)
    return neg_ll + l2_term


def validate_transition_inputs(
    discrete_transition_matrix: ArrayLike,
    transition_covariates: ArrayLike | None,
    transition_weights: ArrayLike | None,
    n_time: int,
) -> None:
    """Validate baseline (S,S), covariates (T,F) and weights (F,S,S-1).

    Both optional inputs must be supplied together. The covariate path needs
    a strictly positive baseline; the fixed path retains structural zeros.
    Static shapes are checked under tracing; finite-value checks are host-only.
    """
    if (transition_covariates is None) != (transition_weights is None):
        raise ValueError(
            "transition_covariates and transition_weights must both be given or both be None"
        )
    if transition_covariates is None:
        return
    z = jnp.asarray(discrete_transition_matrix)
    u = jnp.asarray(transition_covariates)
    g = jnp.asarray(transition_weights)
    if z.ndim != 2 or z.shape[0] != z.shape[1] or not z.shape[0]:
        raise ValueError("discrete_transition_matrix must have shape (S,S)")
    if n_time < 1 or u.ndim != 2 or u.shape[0] != n_time or not u.shape[1]:
        raise ValueError(
            "transition_covariates must have nonempty shape (n_time,n_features)"
        )
    if g.shape != (u.shape[1], z.shape[0], z.shape[0] - 1):
        raise ValueError("transition_weights must have shape (n_features,S,S-1)")
    if contains_tracer(z, u, g):
        return
    validate_transition_matrix(z)
    if np.any(np.asarray(z) <= 0):
        raise ValueError(
            "centered_softmax_inverse requires a strictly positive baseline; use fixed transitions for structural zeros"
        )
    if not np.isfinite(u).all() or not np.isfinite(g).all():
        raise ValueError("transition_covariates and transition_weights must be finite")


def ignore_first_covariate_row(transition_covariates: ArrayLike) -> Array:
    """Zero each sequence's row zero of covariates (..., T, F).

    Row zero never drives a transition, so its value may be undefined, e.g.
    the NaN first speed of a past-only movement feature.
    """
    return jnp.asarray(transition_covariates, dtype=float).at[..., 0, :].set(0.0)


def transition_logits_stack(
    baseline_logits: ArrayLike,
    transition_covariates: ArrayLike | None,
    transition_weights: ArrayLike | None,
    n_time: int,
) -> Array:
    """Build centered logits (T,S,S-1); row zero equals baseline (S,S-1).

    Covariates (T,F) drive destination bins and weights are (F,S,S-1).
    Row zero's covariate is ignored even when it is very large.
    """
    eta = jnp.asarray(baseline_logits)
    logits = jnp.broadcast_to(eta, (n_time, *eta.shape))
    if (transition_covariates is None) != (transition_weights is None):
        raise ValueError(
            "transition_covariates and transition_weights must both be given or both be None"
        )
    if transition_covariates is None:
        return logits
    effect = jnp.einsum(
        "tf,fij->tij",
        jnp.asarray(transition_covariates)[1:],
        jnp.asarray(transition_weights),
    )
    return logits.at[1:].add(effect)


def transition_matrix_stack(
    discrete_transition_matrix: ArrayLike,
    transition_covariates: ArrayLike | None = None,
    transition_weights: ArrayLike | None = None,
    *,
    n_time: int | None = None,
) -> Array | None:
    """Return transitions (T,S,S), or None for the unchanged fixed path.

    Baseline is (S,S), covariates are (T,F), weights are (F,S,S-1).
    Entry t drives the step into bin t; entry zero is exactly the baseline.
    """
    if n_time is None:
        n_time = (
            0 if transition_covariates is None else jnp.shape(transition_covariates)[0]
        )
    if transition_covariates is not None and jnp.ndim(transition_covariates) == 2:
        transition_covariates = ignore_first_covariate_row(transition_covariates)
    validate_transition_inputs(
        discrete_transition_matrix, transition_covariates, transition_weights, n_time
    )
    if transition_covariates is None:
        return None
    z = jnp.asarray(discrete_transition_matrix)
    logits = transition_logits_stack(
        centered_softmax_inverse(z, minimum_probability=0.0),
        transition_covariates,
        transition_weights,
        n_time,
    )
    return centered_softmax(logits).at[0].set(z)


def resolve_scan_transitions(
    discrete_transition_matrix: Array,
    transition_covariates: ArrayLike | None,
    transition_weights: ArrayLike | None,
    n_time: int,
) -> tuple[Array | None, Callable[[Array | None, Array], Array]]:
    """Resolve scan edges (T-1,S,S) and a per-step transition rule.

    Fixed input returns a None leaf and the original baseline object.
    Covariate input returns stack[1:] and a rule selecting the scanned matrix.
    The previous-mean argument is reserved for later recurrent transitions.
    """
    stack = transition_matrix_stack(
        discrete_transition_matrix,
        transition_covariates,
        transition_weights,
        n_time=n_time,
    )
    if stack is None:
        return None, lambda _step, _previous_mean: discrete_transition_matrix

    def at_step(step: Array | None, previous_mean: Array) -> Array:
        assert step is not None
        return step

    return stack[1:], at_step


@functools.partial(typed_jit, static_argnames=("maxiter", "gtol", "reject_worse"))
def optimize_transition_rows(
    x0_all: Array,
    response_all: Array,
    alpha_all: Array,
    design_all: Array,
    l2_penalty: Array,
    *,
    maxiter: int = 100,
    gtol: float | None = 1e-9,
    reject_worse: bool = True,
) -> Array:
    """BFGS for source rows with designs (S,N,C) and responses (S,N,S).

    Initial/final flattened coefficients are (S,C*(S-1)); alpha is (S,S).
    L2 is scalar and penalizes non-intercept coefficients only. With
    ``reject_worse``, a nonfinite or worse candidate keeps its warm start,
    allowing generalized EM rollback. ``gtol=None`` uses the BFGS default.
    """
    options: dict[str, Any] = {"maxiter": maxiter}
    if gtol is not None:
        options["gtol"] = gtol

    def one_row(x0: Array, response: Array, alpha: Array, design: Array) -> Array:
        def loss(coef: Array) -> Array:
            return dirichlet_neg_log_likelihood(
                coef, design, response, alpha, l2_penalty
            )

        result = jax.scipy.optimize.minimize(loss, x0, method="BFGS", options=options)
        if not reject_worse:
            return result.x
        accept = jnp.all(jnp.isfinite(result.x)) & (loss(result.x) <= loss(x0))
        return jnp.where(accept, result.x, x0)

    return jax.vmap(one_row)(x0_all, response_all, alpha_all, design_all)


def maximize_transition_coefficients(
    smoother_joint_discrete_state_prob: ArrayLike,
    discrete_transition_matrix: ArrayLike,
    transition_covariates: ArrayLike | None = None,
    transition_weights: ArrayLike | None = None,
    *,
    transition_prior: ArrayLike | None = None,
    l2_penalty: float = 1e-5,
) -> tuple[Array, Array | None, None]:
    """Fit baseline (S,S) and covariate weights (F,S,S-1) from xi (T-1,S,S).

    xi[t] pairs with covariate row t+1. Returns (baseline, weights, None);
    the final slot is reserved for the later continuous-state extension.
    With N edges, maximizes sum(xi*log T) + sum((alpha-1)*mean(log T))
    - N*l2*sum(weights**2). This is a covariate regularizer, with count-based
    Dirichlet MAP semantics only for an intercept-only design.
    Low-occupancy rows retain their previous coefficients. T=1 and S=1
    return unchanged parameters without an empty optimization.
    """
    # Imported here to avoid a cycle when switching filters consume this module.
    from state_space_practice.switching_kalman import (
        minimum_state_occupancy,
        warn_low_occupancy_states,
    )

    xi = jnp.asarray(smoother_joint_discrete_state_prob)
    z = jnp.asarray(discrete_transition_matrix)
    if xi.ndim != 3 or xi.shape[1:] != z.shape:
        raise ValueError("pairwise probabilities must have shape (T-1,S,S)")
    n_pairs, s, _ = xi.shape
    validate_transition_inputs(
        z, transition_covariates, transition_weights, n_pairs + 1
    )
    l2_penalty = validate_scalar(l2_penalty, "l2_penalty", nonnegative=True)
    alpha = (
        jnp.ones_like(z) if transition_prior is None else jnp.asarray(transition_prior)
    )
    if alpha.shape != z.shape or (
        not contains_tracer(alpha)
        and (not np.isfinite(alpha).all() or np.any(np.asarray(alpha) < 1))
    ):
        raise ValueError("transition_prior must be finite, >=1 and have shape (S,S)")
    if not contains_tracer(xi) and (
        not np.isfinite(xi).all() or np.any(np.asarray(xi) < 0)
    ):
        raise ValueError("pairwise probabilities must be finite and nonnegative")
    g = None if transition_weights is None else jnp.asarray(transition_weights)
    if n_pairs == 0 or s == 1:
        return z, g, None
    if transition_covariates is None:
        counts = xi.sum(0) + alpha - 1
        totals = counts.sum(1, keepdims=True)
        occupancy = xi.sum(axis=(0, 2))
        keep = occupancy >= minimum_state_occupancy(1)
        if not contains_tracer(occupancy):
            warn_low_occupancy_states(
                occupancy,
                minimum_state_occupancy(1),
                "maximize_transition_coefficients",
                "their transition logits kept their previous values",
                gate="transition design columns + 1",
            )
        updated = counts / jnp.where(totals > 0, totals, 1)
        return jnp.where(keep[:, None], updated, z), None, None
    eta = centered_softmax_inverse(z, minimum_probability=0.0)
    design = jnp.ones((n_pairs, 1), dtype=xi.dtype)
    coefficients = eta[None]
    if transition_covariates is not None:
        assert g is not None
        design = jnp.concatenate(
            [design, jnp.asarray(transition_covariates)[1:]], axis=1
        )
        coefficients = jnp.concatenate([coefficients, g], axis=0)
    c = design.shape[1]
    result = (
        optimize_transition_rows(
            coefficients.transpose(1, 0, 2).reshape(s, c * (s - 1)),
            xi.transpose(1, 0, 2),
            1 + (alpha - 1) / n_pairs,
            jnp.broadcast_to(design, (s, *design.shape)),
            jnp.asarray(l2_penalty),
        )
        .reshape(s, c, s - 1)
        .transpose(1, 0, 2)
    )
    occupancy = xi.sum(axis=(0, 2))
    keep = occupancy >= minimum_state_occupancy(c)
    result = jnp.where(keep[None, :, None], result, coefficients)
    if not contains_tracer(occupancy):
        warn_low_occupancy_states(
            occupancy,
            minimum_state_occupancy(c),
            "maximize_transition_coefficients",
            "their transition logits kept their previous values",
            gate="transition design columns + 1",
        )
    return centered_softmax(result[0]), None if g is None else result[1:], None


def relabel_transition_weights(
    transition_weights: ArrayLike, permutation: ArrayLike
) -> Array:
    """Relabel weights (F,S,S-1), rebasing the last destination category.

    permutation (S,) lists old state indices in the desired new order.
    Simply permuting the shortened destination axis would change the model.
    """
    g = jnp.asarray(transition_weights)
    perm = jnp.asarray(permutation, dtype=int)
    full = jnp.concatenate([g, jnp.zeros((*g.shape[:2], 1), dtype=g.dtype)], axis=-1)
    full = full[:, perm][:, :, perm]
    return full[:, :, :-1] - full[:, :, -1:]
