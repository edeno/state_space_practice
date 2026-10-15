"""Bounded Laplace/importance reference for shared fields and elapsed-time drift.

This analysis prototype integrates complete sequences. It carries one training
field draw and the same drift trajectory through all visits; only the discrete
chain resets at real visit boundaries. It is deliberately limited to small problems.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache, partial
from itertools import permutations
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, multivariate_t

from state_space_practice.fitted_state import is_set
from state_space_practice.multi_map_comparison import ComparisonVisits, panel_masks
from state_space_practice.multi_map_place_field import MultiMapPlaceFieldModel
from state_space_practice.utils import _hmm_logsumexp, hmm_forward_backward

FloatArray = NDArray[np.float64]


def field_clocks(data: ComparisonVisits) -> FloatArray:
    """Explicit drift blocks may subdivide a real visit without resetting its HMM."""
    values = np.asarray(data.metadata.get("drift_clocks", data.clocks), dtype=float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or np.any(np.diff(values) <= 0)
    ):
        raise ValueError("Drift clocks must be finite and strictly increasing")
    if "drift_blocks" in data.metadata:
        blocks = data.metadata["drift_blocks"]
        if len(blocks) != len(data.design):
            raise ValueError("One drift-block index sequence per real visit required")
        for z, indices in zip(data.design, blocks, strict=True):
            ids = np.asarray(indices)
            if (
                ids.shape != (len(z),)
                or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids < 0)
                or np.any(ids >= len(values))
                or np.any(np.diff(ids) < 0)
            ):
                raise ValueError("Ordered in-range drift-block indices required")
    elif len(values) != len(data.design):
        raise ValueError("Supply block indices for clocks inside a visit")
    return values


def _sequence_statistics(
    data: ComparisonVisits,
    weights: Any,
    transition: Any,
    initial: Any,
    masks: tuple[NDArray[np.bool_], ...] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable masked marginal probability, with visit-specific fields."""
    masks = data.masks if masks is None else masks
    w = jnp.asarray(weights)
    if w.ndim == 3:
        w = jnp.broadcast_to(w, (len(field_clocks(data)), *w.shape))
    rows = tuple(
        jnp.asarray(np.where(np.asarray(m.any(1), bool)[:, None], z, 0))
        for z, m in zip(data.design, data.masks, strict=True)
    )
    counts = tuple(
        jnp.asarray(np.where(mask, y, 0))
        for y, mask in zip(data.counts, masks, strict=True)
    )
    observed = tuple(jnp.asarray(mask) for mask in masks)
    ids = tuple(
        jnp.asarray(x)
        for x in data.metadata.get(
            "drift_blocks", [np.zeros(len(z), int) for z in data.design]
        )
    )
    return _array_sequence_statistics(
        w,
        rows,
        counts,
        observed,
        ids,
        jnp.asarray(transition),
        jnp.asarray(initial),
        data.dt,
        blocked="drift_blocks" in data.metadata,
        algorithm=data.metadata.get("field_probability_algorithm", "sequential"),
    )


def _array_sequence_statistics(
    w: jax.Array,
    rows: tuple[jax.Array, ...],
    counts: tuple[jax.Array, ...],
    masks: tuple[jax.Array, ...],
    ids: tuple[jax.Array, ...],
    a: jax.Array,
    pi: jax.Array,
    dt: float,
    *,
    blocked: bool,
    algorithm: str,
) -> tuple[jax.Array, jax.Array]:
    # Structural zeros stay impossible, including identity-transition visit maps.
    loga = jnp.log(jnp.where(a > 0, a, 1)) + jnp.where(a > 0, 0, -jnp.inf)
    logpi = jnp.log(jnp.where(pi > 0, pi, 1)) + jnp.where(pi > 0, 0, -jnp.inf)
    total = jnp.asarray(0.0)
    for visit, (zz, yy, mask) in enumerate(zip(rows, counts, masks, strict=True)):
        if blocked:
            selected = w[ids[visit]]
            eta = jnp.einsum("tb,tnbk->tnk", zz, selected)
        else:
            eta = jnp.einsum("tb,nbk->tnk", zz, w[visit])
        eta = jnp.where(jnp.asarray(mask)[..., None], eta, 0)
        terms = (
            yy[..., None] * (eta + jnp.log(dt))
            - dt * jnp.exp(eta)
            - jax.scipy.special.gammaln(yy[..., None] + 1)
        )
        ell = jnp.sum(jnp.where(jnp.asarray(mask)[..., None], terms, 0), axis=1)
        if algorithm == "parallel":
            # Exact scaled log-semiring product. Safe unreachable sums also
            # preserve derivatives for identity/zero-probability transitions.
            def product(
                left: tuple[jax.Array, jax.Array], right: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array]:
                x, sx = left
                y, sy = right
                matrix = _hmm_logsumexp(
                    x[..., :, :, None] + y[..., None, :, :], axis=-2
                )
                shift = jnp.max(matrix, axis=(-2, -1))
                return matrix - shift[..., None, None], sx + sy + shift

            operators = loga[None] + ell[:, None, :]
            operators = operators.at[0].set(
                jnp.broadcast_to(logpi[None] + ell[0], loga.shape)
            )
            matrices, scales = jax.lax.associative_scan(
                product, (operators, jnp.zeros(len(ell)))
            )
            alpha = matrices[-1, 0]
            total = total + scales[-1] + _hmm_logsumexp(alpha, axis=0)
            continue
        alpha = logpi + ell[0]

        def forward(previous: jax.Array, emission: jax.Array) -> tuple[jax.Array, None]:
            paths = previous[:, None] + loga
            reachable = jnp.isfinite(jnp.max(paths, axis=0))
            safe = jnp.where(reachable[None], paths, 0)
            current = (
                jnp.where(
                    reachable, jax.scipy.special.logsumexp(safe, axis=0), -jnp.inf
                )
                + emission
            )
            return current, None

        alpha, _ = jax.lax.scan(forward, alpha, ell[1:])
        total = total + jax.scipy.special.logsumexp(alpha)
    return total, jnp.exp(alpha - jax.scipy.special.logsumexp(alpha))


def sequence_log_probability(
    data: ComparisonVisits,
    weights: Any,
    transition: Any,
    initial: Any,
    masks: tuple[NDArray[np.bool_], ...] | None = None,
) -> jax.Array:
    """Marginal sequence probability with independent discrete visit boundaries."""
    return _sequence_statistics(data, weights, transition, initial, masks)[0]


def propagate_deviations(
    innovations: Any, elapsed: FloatArray, q: float, decay: float, initial: Any
) -> jax.Array:
    """Exact Gaussian random-walk/OU increments on known positive elapsed clocks."""
    intervals = np.asarray(elapsed, float)
    factors = np.exp(-decay * intervals)
    variance = (
        q * intervals
        if decay == 0
        else q * (-np.expm1(-2 * decay * intervals)) / (2 * decay)
    )

    def advance(
        previous: jax.Array, values: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        noise, factor, scale = values
        current = factor * previous + scale * noise
        return current, current

    _, result = jax.lax.scan(
        advance,
        jnp.asarray(initial),
        (
            jnp.asarray(innovations),
            jnp.asarray(factors),
            jnp.asarray(np.sqrt(variance)),
        ),
    )
    return result


def qualified_stationarity(result: Any, covariance: FloatArray) -> bool:
    """Accept a reported success, or a failed stop verified as roundoff-limited.

    A reported ``result.success`` is trusted as is; SciPy's function-tolerance
    stops can still leave a measurable gradient. An unsuccessful stop is
    accepted only when the covariance-scaled Newton step is below 1e-5 and
    its decrement below 2e-9. ``proposal_strategy="robust"`` applies the
    strict residual check to predictive proposal modes as well.
    """
    if result.success:
        return True
    if not np.isfinite(result.fun) or not np.isfinite(result.jac).all():
        return False
    step = covariance @ np.asarray(result.jac)
    return bool(
        np.max(np.abs(step)) <= 1e-5
        and abs(float(np.asarray(result.jac) @ step)) <= 2e-9
    )


def checked_covariance(hessian: FloatArray) -> FloatArray:
    """Reject saddle modes; never silently replace negative curvature by a ridge."""
    h = (hessian + hessian.T) / 2
    if not np.isfinite(h).all() or np.linalg.eigvalsh(h).min() <= 1e-8:
        raise ValueError("Laplace mode has non-positive or unresolved curvature")
    return np.linalg.solve(h, np.eye(len(h)))


def drift_modes(
    weights: FloatArray,
    *,
    kind: str,
    spatial_rank: int,
    spatial_operator: FloatArray | None = None,
    shared: bool = False,
    map_specific: bool = False,
    constant_coefficients: FloatArray | None = None,
) -> FloatArray:
    """Training-only deformation directions in fixed coefficient coordinates.

    Spatial deformations use periodic derivatives or a supplied geometry operator;
    directional modes change each neuron's heading modulation. One amplitude per
    neuron drives all of its map templates by default. ``map_specific=True``
    creates independent columns for each map. ``shared=True`` uses one
    population amplitude. Shared gain is a single population nuisance.
    """
    n, b, _ = weights.shape
    if kind not in ("spatial", "directional", "gain") or not 1 <= spatial_rank <= b:
        raise ValueError("Known drift kind and spatial rank required")
    rank = 1 if kind == "gain" else n
    modes = np.zeros((*weights.shape, rank))
    if kind == "gain":
        constant = (
            np.ones(spatial_rank)
            if constant_coefficients is None
            else np.asarray(constant_coefficients)
        )
        if constant.shape != (spatial_rank,) or not np.isfinite(constant).all():
            raise ValueError(
                "Finite physical constant direction on the spatial basis required"
            )
        modes[:, :spatial_rank, :, 0] = constant[None, :, None]
    else:
        for neuron in range(n):
            if kind == "spatial":
                for start in range(0, b - spatial_rank + 1, spatial_rank):
                    values = weights[neuron, start : start + spatial_rank]
                    deformation = (
                        (np.roll(values, -1, axis=0) - np.roll(values, 1, axis=0)) / 2
                        if spatial_operator is None
                        else np.asarray(spatial_operator) @ values
                    )
                    modes[neuron, start : start + spatial_rank, :, neuron] = deformation
            else:
                stop = min(3 * spatial_rank, b)
                modes[neuron, spatial_rank:stop, :, neuron] = weights[
                    neuron, spatial_rank:stop
                ]
            norm = float(np.sqrt(np.mean(modes[neuron, :, :, neuron] ** 2)))
            if norm > 1e-8 and not shared:
                modes[neuron, :, :, neuron] /= norm
    if shared and kind != "gain":
        modes = modes.sum(axis=-1, keepdims=True)
        norm = float(np.sqrt(np.mean(modes**2)))
        if norm > 1e-8:
            modes /= norm
    if map_specific and weights.shape[-1] > 1:
        independent = np.zeros((*weights.shape, modes.shape[-1] * weights.shape[-1]))
        for state in range(weights.shape[-1]):
            independent[
                :, :, state, state * modes.shape[-1] : (state + 1) * modes.shape[-1]
            ] = modes[:, :, state]
        return independent
    return modes


def laplace_log_evidence(
    objective: Callable[[jax.Array], jax.Array],
    dimension: int,
    *,
    max_iter: int = 100,
) -> tuple[float, FloatArray, bool]:
    """Laplace log of integral exp(-objective(u)) du / (2 pi)^(d/2), from u = 0.

    ``objective`` includes the standard normal prior's 0.5*|u|^2. Damped
    Newton shifts an indefinite Hessian until it is positive definite, so a
    nonconvex start still reaches a local mode. Convergence requires an
    undamped positive-definite step whose Newton decrement (predicted
    objective reduction) is within 1e-12 + 64 eps |f| nats, the roundoff floor.
    Returns (log evidence, mode, converged); a failed solve returns NaN.
    """
    if not dimension:
        return -float(objective(jnp.zeros(0))), np.zeros(0), True
    value_grad = jax.jit(jax.value_and_grad(objective))
    hessian = jax.jit(jax.hessian(objective))
    u = jnp.zeros(dimension)
    value, gradient = value_grad(u)
    converged = False
    for _ in range(max_iter):
        curvature = np.asarray(hessian(u))
        smallest = float(np.linalg.eigvalsh(curvature).min())
        shift = 0.0 if smallest > 0 else 1.0 - smallest
        step = jnp.linalg.solve(curvature + shift * np.eye(dimension), gradient)
        decrement = float(gradient @ step)
        if not np.isfinite(decrement):
            break
        floor = 1e-12 + 64 * np.finfo(float).eps * abs(float(value))
        if shift == 0 and decrement <= floor:
            converged = True
            break
        scale = 1.0
        while scale > 1e-10:
            trial_value, trial_gradient = value_grad(u - scale * step)
            if trial_value <= value - 1e-4 * scale * decrement:
                break
            scale *= 0.5
        else:
            break
        u, value, gradient = u - scale * step, trial_value, trial_gradient
    eigenvalues = np.linalg.eigvalsh(np.asarray(hessian(u)))
    if not converged or eigenvalues.min() <= 0:
        return float("nan"), np.asarray(u, float), False
    return (
        -float(value) - 0.5 * float(np.log(eigenvalues).sum()),
        np.asarray(u, float),
        True,
    )


@dataclass(frozen=True)
class FrozenFieldPrediction:
    """Held-out panel score with fields, past drift and transitions frozen.

    ``conditioning_innovations`` is the conditioning-only mode of the whitened
    future drift innovations, shape (n_query_clocks * n_modes,).
    """

    log_likelihood: float
    observed_target_entries: int
    conditioning_innovations: FloatArray
    converged: bool

    @property
    def nats_per_entry(self) -> float | None:
        return (
            self.log_likelihood / self.observed_target_entries
            if self.observed_target_entries
            else None
        )


@dataclass(frozen=True)
class IntegratedPrediction:
    log_likelihood: float
    observed_target_entries: int
    ess_conditioning: float
    ess_joint: float
    monte_carlo_se: float
    resolved: bool
    conditioning_latent_mean: FloatArray
    log_normalizer_conditioning: float
    log_normalizer_joint: float
    proposal_modes_conditioning: int
    proposal_modes_joint: int
    conditioning_probabilities: tuple[FloatArray, ...] = ()
    label_ambiguous_mass: float = 0.0

    @property
    def nats_per_entry(self) -> float | None:
        return (
            self.log_likelihood / self.observed_target_entries
            if self.observed_target_entries
            else None
        )


@dataclass
class GaussianIntegral:
    log_normalizer: float
    ess: float
    relative_se: float
    mean: FloatArray
    converged: bool
    proposal_modes: int
    samples: FloatArray
    normalized_weights: FloatArray
    log_normalized_weights: FloatArray
    mode_optimizer_diagnostics: tuple[dict[str, Any], ...] = ()
    proposal_metadata: dict[str, Any] = field(default_factory=dict)


class ProposalIntegrationError(ValueError):
    """Unqualified robust proposal, retaining executed and unexecuted starts."""

    def __init__(self, message: str, diagnostics: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.optimizer_diagnostics = tuple(deepcopy(diagnostics))


def _strict_proposal_stationarity(result: Any, covariance: FloatArray) -> bool:
    if not np.isfinite(result.fun) or not np.isfinite(result.jac).all():
        return False
    gradient = np.asarray(result.jac)
    step = covariance @ gradient
    return bool(np.max(np.abs(step)) <= 1e-5 and abs(float(gradient @ step)) <= 2e-9)


def _polish_proposal_mode(
    result: Any,
    covariance: FloatArray,
    evaluate: Callable[[FloatArray], tuple[float, FloatArray]],
    hessian: Callable[[Any], Any],
    *,
    strict: bool = False,
) -> tuple[Any, FloatArray, list[dict[str, float]]]:
    """Bounded exact Newton refinement after an unqualified L-BFGS-B stop.

    Keep the optimizer's success/status/message/iteration record unchanged. Only
    its point, objective and gradient advance; the existing strict roundoff-stop
    stationarity criterion must qualify the refined point. No curvature ridge.
    """
    refined = deepcopy(result)
    history: list[dict[str, float]] = []
    qualified = _strict_proposal_stationarity if strict else qualified_stationarity
    for _ in range(20):
        if qualified(refined, covariance):
            break
        direction = -(covariance @ np.asarray(refined.jac))
        decrement = -float(np.asarray(refined.jac) @ direction)
        if (
            not np.isfinite(direction).all()
            or not np.isfinite(decrement)
            or decrement <= 0
        ):
            break
        accepted = False
        for backtrack in range(20):
            scale = 0.5**backtrack
            point = refined.x + scale * direction
            if np.array_equal(point, refined.x):
                break
            value, gradient = evaluate(point)
            if (
                np.isfinite(value)
                and np.isfinite(gradient).all()
                and value < refined.fun
                and value <= refined.fun - 1e-4 * scale * decrement
            ):
                covariance = checked_covariance(np.asarray(hessian(jnp.asarray(point))))
                history.append(
                    dict(
                        objective=float(value),
                        step_scale=scale,
                        max_gradient=float(np.max(np.abs(gradient))),
                    )
                )
                refined.x, refined.fun, refined.jac = point, value, gradient
                accepted = True
                break
        if not accepted:
            break
    return refined, covariance, history


def _robust_proposal_mode(
    result: Any,
    evaluate: Callable[[FloatArray], tuple[float, FloatArray]],
    hessian: Callable[[Any], Any],
    record: dict[str, Any],
) -> tuple[Any, FloatArray]:
    """One exact trust-region fallback, then strict unregularized Newton checks."""
    raw = np.asarray(hessian(jnp.asarray(result.x)))
    record["original_endpoint"] = dict(
        point=np.asarray(result.x).copy(),
        gradient=np.asarray(result.jac).copy(),
        hessian_eigenvalues=np.linalg.eigvalsh((raw + raw.T) / 2)
        if np.isfinite(raw).all()
        else None,
    )
    covariance = None
    try:
        covariance = checked_covariance(raw)
    except ValueError as error:
        record["original_endpoint"]["curvature_error"] = str(error)
    record["fallback"] = dict(attempted=False)
    if not result.success or covariance is None:
        history: list[dict[str, Any]] = []

        def callback(point: FloatArray) -> None:
            history.append(dict(point=np.asarray(point).copy()))

        record["fallback"] = dict(
            attempted=True, method="trust-exact", max_iterations=50, history=history
        )
        result = minimize(
            evaluate,
            result.x,
            jac=True,
            hess=hessian,
            method="trust-exact",
            callback=callback,
            options={"maxiter": 50, "gtol": 1e-6},
        )
        record["fallback"].update(
            success=bool(result.success),
            status=int(result.status),
            message=str(result.message),
            iterations=int(result.nit),
            objective=float(result.fun),
            point=np.asarray(result.x).copy(),
            gradient=np.asarray(result.jac).copy(),
        )
        covariance = checked_covariance(np.asarray(hessian(jnp.asarray(result.x))))
    assert covariance is not None
    result, covariance, history = _polish_proposal_mode(
        result, covariance, evaluate, hessian, strict=True
    )
    record["polish_history"] = history
    record["strict_residual"] = dict(
        max_newton_step=float(np.max(np.abs(covariance @ result.jac))),
        squared_newton_decrement=float(
            np.asarray(result.jac) @ covariance @ np.asarray(result.jac)
        ),
    )
    if not _strict_proposal_stationarity(result, covariance):
        raise ValueError("Robust predictive proposal failed strict stationarity")
    return result, covariance


def affine_prior_proposal(
    mean: FloatArray, factor: FloatArray, dimension: int
) -> tuple[FloatArray, FloatArray]:
    """Map a proper standard-normal training prior into affine reference coordinates."""
    size = len(mean)
    if factor.shape != (size, size) or dimension < size:
        raise ValueError("Affine training prior dimension mismatch")
    inverse = np.linalg.solve(factor, np.eye(size))
    proposal_mean = np.zeros(dimension)
    proposal_mean[:size] = -inverse @ mean
    proposal_factor = np.eye(dimension)
    proposal_factor[:size, :size] = inverse
    return proposal_mean, proposal_factor


@lru_cache(maxsize=32)
def _importance_kernels(log_likelihood: Any) -> tuple[Any, Any, Any]:
    """Cache transforms by callable identity; numerical inputs remain arguments."""

    def objective(x: jax.Array, arguments: tuple[Any, ...]) -> jax.Array:
        return -jnp.asarray(log_likelihood(x, *arguments)) + 0.5 * jnp.sum(x * x)

    def likelihood(x: jax.Array, arguments: tuple[Any, ...]) -> jax.Array:
        return jnp.asarray(log_likelihood(x, *arguments))

    return (
        jax.jit(jax.value_and_grad(objective)),
        jax.jit(jax.hessian(objective)),
        jax.jit(jax.vmap(likelihood, in_axes=(0, None))),
    )


def gaussian_importance_integral(
    log_likelihood: Any,
    dimension: int,
    *,
    draws: int = 256,
    seed: int = 0,
    max_iter: int = 300,
    starts: tuple[FloatArray, ...] | None = None,
    defensive_mean: FloatArray | None = None,
    defensive_cholesky: FloatArray | None = None,
    arguments: tuple[Any, ...] = (),
    proposal_strategy: Literal["laplace", "robust"] = "laplace",
) -> GaussianIntegral:
    """Integrate against a standard normal prior using a normalized proposal.

    For FieldDriftReference, the supplied integrand includes the exact training
    posterior/reference correction; the reference normal is not the field prior.

    The default uses 90% mildly inflated modes and 10% defensive Gaussian prior.
    Opt-in ``robust`` uses 70% Gaussian modes, 20% covariance-matched Student-t
    modes (df=8), and the same 10% defensive prior, after strict mode qualification.
    The default defensive component is the standard-normal prior. Affine
    density-corrected callers must supply their actual prior in reference coordinates;
    a reference normal alone need not give finite importance-weight variance.
    Adaptation changes the integration proposal only. All density normalizers are
    retained. ESS/error describe this finite estimate and cannot prove mode coverage.
    """
    if proposal_strategy not in ("laplace", "robust"):
        raise ValueError("Known predictive proposal strategy required")
    robust = proposal_strategy == "robust"
    if dimension < 1 or draws < 32:
        raise ValueError("Positive dimension and at least 32 importance draws required")
    if (defensive_mean is None) != (defensive_cholesky is None):
        raise ValueError("Supply both defensive Gaussian mean and Cholesky factor")
    defensive_center = (
        np.zeros(dimension)
        if defensive_mean is None
        else np.asarray(defensive_mean, float)
    )
    defensive_factor = (
        np.eye(dimension)
        if defensive_cholesky is None
        else np.asarray(defensive_cholesky, float)
    )
    if (
        defensive_center.shape != (dimension,)
        or defensive_factor.shape != (dimension, dimension)
        or not np.isfinite(defensive_center).all()
        or not np.isfinite(defensive_factor).all()
        or np.any(np.diag(defensive_factor) <= 0)
        or not np.allclose(defensive_factor, np.tril(defensive_factor))
    ):
        raise ValueError(
            "Finite defensive Gaussian with positive triangular factor required"
        )

    # Legacy closures may capture an entire recording: retain no cache reference.
    value_grad, hessian_kernel, likelihood = (
        _importance_kernels(log_likelihood)
        if arguments
        else _importance_kernels.__wrapped__(log_likelihood)
    )

    def evaluate(x: FloatArray) -> tuple[float, FloatArray]:
        value, gradient = value_grad(jnp.asarray(x), arguments)
        return float(value), np.asarray(gradient, float)

    def hessian(x: Any) -> Any:
        return hessian_kernel(x, arguments)

    modes: list[tuple[FloatArray, FloatArray, float]] = []
    optimizer_diagnostics: list[dict[str, Any]] = []
    points = (np.zeros(dimension),) if starts is None else starts
    if robust:
        optimizer_diagnostics = [
            dict(index=i, initial_point=np.asarray(point).copy(), status="not_started")
            for i, point in enumerate(points)
        ]
    for index, point in enumerate(points):
        if np.asarray(point).shape != (dimension,):
            raise ValueError("Proposal start dimension mismatch")
        if robust:
            optimizer_diagnostics[index]["status"] = "optimizing"
        try:
            result = minimize(
                evaluate,
                point,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": max_iter, "ftol": 1e-10, "gtol": 1e-6},
            )
            if robust:
                optimizer_diagnostics[index].update(
                    original=dict(
                        success=bool(result.success),
                        status=int(result.status),
                        message=str(result.message),
                        iterations=int(result.nit),
                        objective=float(result.fun),
                        max_gradient=float(np.max(np.abs(result.jac))),
                    ),
                    original_endpoint=dict(
                        point=np.asarray(result.x).copy(),
                        gradient=np.asarray(result.jac).copy(),
                    ),
                )
            if not np.isfinite(result.fun):
                raise ValueError("Nonfinite predictive proposal objective")
        except Exception as error:
            if robust:
                optimizer_diagnostics[index].update(status="failed", error=str(error))
                raise ProposalIntegrationError(
                    str(error), optimizer_diagnostics
                ) from error
            raise
        if not robust:
            covariance = checked_covariance(np.asarray(hessian(jnp.asarray(result.x))))
        original = dict(
            success=bool(result.success),
            status=int(result.status),
            message=str(result.message),
            iterations=int(result.nit),
            objective=float(result.fun),
            max_gradient=float(np.max(np.abs(result.jac))),
        )
        if robust:
            record = optimizer_diagnostics[index]
            record.update(status="optimizing", original=original)
            try:
                result, covariance = _robust_proposal_mode(
                    result, evaluate, hessian, record
                )
            except Exception as error:
                record.update(status="failed", error=str(error))
                raise ProposalIntegrationError(
                    str(error), optimizer_diagnostics
                ) from error
            record.update(
                status="qualified",
                final_success=bool(result.success),
                final_max_gradient=float(np.max(np.abs(result.jac))),
            )
        else:
            history: list[dict[str, float]] = []
            if not qualified_stationarity(result, covariance):
                result, covariance, history = _polish_proposal_mode(
                    result, covariance, evaluate, hessian
                )
            if not qualified_stationarity(result, covariance):
                raise ValueError(
                    f"Predictive integration proposal failed to converge after {len(history)} Newton polishing steps"
                )
            optimizer_diagnostics.append(
                dict(
                    original=original,
                    polish_history=history,
                    final_success=bool(result.success),
                    final_max_gradient=float(np.max(np.abs(result.jac))),
                )
            )
        if any(
            float((result.x - mean) @ np.linalg.solve(cov, result.x - mean)) < 1
            for mean, cov, _ in modes
        ):
            continue
        log_mass = -float(result.fun) + float(
            np.log(np.diag(np.linalg.cholesky(covariance))).sum()
        )
        modes.append((result.x.copy(), 1.05 * covariance, log_mass))
    if not modes:
        raise ValueError("No qualified integration proposal")
    log_mixture_weights = np.array([mass for _, _, mass in modes]) - logsumexp(
        [mass for _, _, mass in modes]
    )
    mixture_weights = np.exp(log_mixture_weights)
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal((draws, dimension))
    gaussian_mass = 0.7 if robust else 0.9
    probabilities = (
        np.r_[gaussian_mass * mixture_weights, 0.2 * mixture_weights, 0.1]
        if robust
        else np.r_[0.9 * mixture_weights, 0.1]
    )
    choices = rng.choice(len(probabilities), size=draws, p=probabilities)
    for index, (mean, covariance, _) in enumerate(modes):
        selected = choices == index
        samples[selected] = samples[selected] @ np.linalg.cholesky(covariance).T + mean
    if robust:
        for index, (mean, covariance, _) in enumerate(modes):
            selected = choices == len(modes) + index
            noise = samples[selected] @ np.linalg.cholesky(0.75 * covariance).T
            samples[selected] = (
                noise / np.sqrt(rng.chisquare(8, size=selected.sum()) / 8)[:, None]
                + mean
            )
    selected = choices == len(modes) * (2 if robust else 1)
    samples[selected] = samples[selected] @ defensive_factor.T + defensive_center
    log_prior = -0.5 * np.sum(samples**2, axis=1) - 0.5 * dimension * np.log(2 * np.pi)
    components = [
        np.log(gaussian_mass)
        + log_weight
        + multivariate_normal.logpdf(samples, mean=mean, cov=covariance)
        for log_weight, (mean, covariance, _) in zip(
            log_mixture_weights, modes, strict=True
        )
    ]
    if robust:
        components.extend(
            np.log(0.2)
            + weight
            + multivariate_t.logpdf(samples, loc=mean, shape=0.75 * covariance, df=8)
            for weight, (mean, covariance, _) in zip(
                log_mixture_weights, modes, strict=True
            )
        )
    standardized = np.linalg.solve(defensive_factor, (samples - defensive_center).T).T
    defensive_density = (
        -0.5 * np.sum(standardized**2, axis=1)
        - 0.5 * dimension * np.log(2 * np.pi)
        - np.log(np.diag(defensive_factor)).sum()
    )
    log_proposal = logsumexp(
        np.stack([*components, np.log(0.1) + defensive_density]), axis=0
    )
    # A bounded vmap batch avoids an (all-draws,time,neuron,map) resident tensor.
    values = np.concatenate(
        [
            np.asarray(likelihood(jnp.asarray(samples[i : i + 16]), arguments))
            for i in range(0, draws, 16)
        ]
    )
    log_weights = values + log_prior - log_proposal
    if (
        np.isnan(log_weights).any()
        or np.isposinf(log_weights).any()
        or not np.isfinite(log_weights).any()
    ):
        raise ValueError("Nonfinite importance weights")
    logz = float(logsumexp(log_weights) - np.log(draws))
    normalized = np.exp(log_weights - logsumexp(log_weights))
    ess = float(1 / np.sum(normalized**2))
    relative_se = float(np.sqrt(max(0.0, draws / ess - 1) / (draws - 1)))
    proposal_metadata = dict(
        strategy=proposal_strategy,
        gaussian_mass=gaussian_mass,
        student_mass=0.2 if robust else 0.0,
        defensive_mass=0.1,
        student_df=8 if robust else None,
        student_scale_multiplier=0.75 if robust else None,
        component_kinds=["gaussian_mode"] * len(modes)
        + (["student_mode"] * len(modes) if robust else [])
        + ["defensive_prior"],
        component_weights=probabilities.tolist(),
    )
    return GaussianIntegral(
        logz,
        ess,
        relative_se,
        normalized @ samples,
        True,
        len(modes),
        samples,
        normalized,
        log_weights - logsumexp(log_weights),
        tuple(optimizer_diagnostics),
        proposal_metadata,
    )


def _mode_objective(
    x: jax.Array,
    rows: tuple[jax.Array, ...],
    counts: tuple[jax.Array, ...],
    masks: tuple[jax.Array, ...],
    ids: tuple[jax.Array, ...],
    transform: jax.Array,
    directions: jax.Array,
    rho: jax.Array,
    sd: jax.Array,
    transition: jax.Array,
    initial: jax.Array,
    dt: float,
    *,
    blocked: bool,
    algorithm: str,
) -> jax.Array:
    shape = directions.shape[:3]
    size = int(np.prod(shape))
    static = jnp.einsum("bc,nck->nbk", transform, x[:size].reshape(shape))
    innovations = x[size:].reshape(len(rho), directions.shape[-1])

    def step(
        previous: jax.Array, values: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        innovation, gain, scale = values
        current = gain * previous + scale * innovation
        return current, current

    _, dev = jax.lax.scan(step, jnp.zeros(directions.shape[-1]), (innovations, rho, sd))
    dev = jnp.concatenate([jnp.zeros((1, directions.shape[-1])), dev])
    weights = static[None] + jnp.einsum("nbkr,sr->snbk", directions, dev)
    return -_array_sequence_statistics(
        weights,
        rows,
        counts,
        masks,
        ids,
        transition,
        initial,
        dt,
        blocked=blocked,
        algorithm=algorithm,
    )[0] + 0.5 * jnp.sum(x**2)


_mode_value_grad = jax.jit(
    jax.value_and_grad(_mode_objective), static_argnames=("blocked", "algorithm")
)
_mode_hessian = jax.jit(
    jax.hessian(_mode_objective), static_argnames=("blocked", "algorithm")
)


@partial(jax.jit, static_argnames=("blocked", "algorithm"))
def _mode_hessian_vector(
    x: jax.Array, vector: jax.Array, *arguments: Any, blocked: bool, algorithm: str
) -> jax.Array:
    """Exact Hessian-vector product of the training objective, without the Hessian."""

    def gradient(y: jax.Array) -> jax.Array:
        result: jax.Array = jax.grad(_mode_objective)(
            y, *arguments, blocked=blocked, algorithm=algorithm
        )
        return result

    product: jax.Array = jax.jvp(gradient, (x,), (vector,))[1]
    return product


def _field_predictive_log_likelihood(
    x: jax.Array,
    train: Any,
    query: Any,
    mean: jax.Array,
    factor: jax.Array,
    transform: jax.Array,
    directions: jax.Array,
    train_rho: jax.Array,
    train_sd: jax.Array,
    future_rho: jax.Array,
    future_sd: jax.Array,
    transition: jax.Array,
    initial: jax.Array,
    dt: float,
    masks: Any,
    *,
    train_blocked: bool,
    query_blocked: bool,
    train_algorithm: str,
    query_algorithm: str,
    continues: bool,
) -> jax.Array:
    """Exact old predictive integrand with all fitted/data arrays supplied at runtime."""
    size, shape = len(mean), directions.shape[:3]
    field_size, rank = int(np.prod(shape)), directions.shape[-1]
    training = mean + factor @ x[:size]
    static = jnp.einsum("bc,nck->nbk", transform, training[:field_size].reshape(shape))
    noise = jnp.concatenate([training[field_size:], x[size:]]).reshape(
        len(train_rho) + len(future_rho), rank
    )

    def step(previous: jax.Array, values: Any) -> tuple[jax.Array, jax.Array]:
        innovation, rho, sd = values
        current = rho * previous + sd * innovation
        return current, current

    _, deviation = jax.lax.scan(
        step,
        jnp.zeros(rank),
        (
            noise,
            jnp.concatenate([train_rho, future_rho]),
            jnp.concatenate([train_sd, future_sd]),
        ),
    )
    deviation = jnp.concatenate([jnp.zeros((1, rank)), deviation])
    weights = static[None] + jnp.einsum("nbkr,sr->snbk", directions, deviation)
    split = len(train_rho) + 1
    training_ll, terminal = _array_sequence_statistics(
        weights[:split],
        train[0],
        train[1],
        train[2],
        train[3],
        transition,
        initial,
        dt,
        blocked=train_blocked,
        algorithm=train_algorithm,
    )
    if continues:
        initial = terminal @ transition
    query_ll = _array_sequence_statistics(
        weights[split:],
        query[0],
        query[1],
        masks,
        query[3],
        transition,
        initial,
        dt,
        blocked=query_blocked,
        algorithm=query_algorithm,
    )[0]
    correction = (
        training_ll
        - 0.5 * jnp.sum(training**2)
        + 0.5 * jnp.sum(x[:size] ** 2)
        + jnp.log(jnp.diag(factor)).sum()
    )
    return correction + query_ll


@lru_cache(maxsize=32)
def _field_predictive_function(
    train_blocked: bool,
    query_blocked: bool,
    train_algorithm: str,
    query_algorithm: str,
    continues: bool,
) -> Any:
    return partial(
        _field_predictive_log_likelihood,
        train_blocked=train_blocked,
        query_blocked=query_blocked,
        train_algorithm=train_algorithm,
        query_algorithm=query_algorithm,
        continues=continues,
    )


def _field_predictive_arguments(
    reference: Any, data: ComparisonVisits, factor: FloatArray
) -> tuple[Any, tuple[Any, ...]]:
    """Prepare arrays afresh; only structural flags select a cached callable."""
    training = reference.training_data
    shape = reference.model.weights_.shape
    if (
        data.n_neurons != shape[0]
        or data.n_basis != shape[1]
        or data.dt != reference.model.dt
        or field_clocks(data)[0] <= reference.training_clocks[-1]
    ):
        raise ValueError("Query must follow training on the same registered axes")
    continues = bool(data.metadata.get("continues_training", False))
    if continues and (len(training.design) != 1 or len(data.design) != 1):
        raise ValueError("Continuous-session adapter requires one real visit")

    def arrays(visits: ComparisonVisits) -> Any:
        return (
            tuple(
                jnp.asarray(np.where(np.asarray(m.any(1), bool)[:, None], z, 0))
                for z, m in zip(visits.design, visits.masks, strict=True)
            ),
            tuple(
                jnp.asarray(np.where(m, y, 0))
                for y, m in zip(visits.counts, visits.masks, strict=True)
            ),
            tuple(jnp.asarray(m) for m in visits.masks),
            tuple(
                jnp.asarray(x)
                for x in visits.metadata.get(
                    "drift_blocks", [np.zeros(len(z), int) for z in visits.design]
                )
            ),
        )

    def scales(delta: FloatArray) -> tuple[jax.Array, jax.Array]:
        decay, q = reference.mean_reversion, reference.q
        variance = (
            q * delta
            if decay == 0
            else q * (-np.expm1(-2 * decay * delta)) / (2 * decay)
        )
        return jnp.asarray(np.exp(-decay * delta)), jnp.asarray(np.sqrt(variance))

    function = _field_predictive_function(
        "drift_blocks" in training.metadata,
        "drift_blocks" in data.metadata,
        training.metadata.get("field_probability_algorithm", "sequential"),
        data.metadata.get("field_probability_algorithm", "sequential"),
        continues,
    )
    return function, (
        arrays(training),
        arrays(data),
        jnp.asarray(reference.posterior_mean),
        jnp.asarray(factor),
        jnp.asarray(reference.field_transform),
        jnp.asarray(reference.modes),
        *scales(np.diff(reference.training_clocks)),
        *scales(np.diff(np.r_[reference.training_clocks[-1], field_clocks(data)])),
        jnp.asarray(reference.model.transition_matrix_),
        jnp.asarray(reference.model.init_map_prob_),
        data.dt,
    )


@dataclass
class FieldDriftReference:
    """Proper-prior joint static-field and continuous drift analysis reference.

    q is innovation variance per unit of the supplied clock. Initial deviation is
    exactly zero; later real visits advance even for an inactive discrete map. The
    training Laplace proposal is frozen before query activity is read. Exact training
    likelihood/prior correction removes Gaussian training-posterior bias from scores.
    """

    model: MultiMapPlaceFieldModel
    modes: FloatArray
    q: float
    field_transform: FloatArray
    training_clocks: FloatArray
    posterior_mean: FloatArray
    posterior_covariance: FloatArray | None
    objective: float
    converged: bool
    training_data: ComparisonVisits
    mean_reversion: float = 0.0

    @classmethod
    def fit(
        cls,
        data: ComparisonVisits,
        model: MultiMapPlaceFieldModel,
        *,
        precision: FloatArray,
        modes: FloatArray | None = None,
        q: float = 0,
        max_iter: int = 150,
        max_parameters: int = 512,
        mean_reversion: float = 0.0,
        curvature: bool = True,
    ) -> FieldDriftReference:
        """Joint MAP of static fields and training drift innovations.

        With ``curvature=False`` the dense Hessian is skipped and
        ``posterior_covariance`` is None: L-BFGS is polished by truncated
        Newton on exact Hessian-vector products, the mode is accepted when
        its largest whitened gradient is at most 1e-4, and only mode-based
        methods (``predict_frozen_fields``, ``query_weights``) are available.
        """
        if is_set(model, "transition_weights_"):
            raise ValueError("Field reference requires explicit constant transitions")
        model = MultiMapPlaceFieldModel.from_parameters(
            model.weights_,
            model.transition_matrix_,
            model.init_map_prob_,
            model.dt,
            penalty=precision,
            transition_pseudocount=0.0,
        )
        data = ComparisonVisits(
            tuple(z.copy() for z in data.design),
            tuple(y.copy() for y in data.counts),
            tuple(m.copy() for m in data.masks),
            data.dt,
            data.clocks.copy(),
            deepcopy(data.metadata),
        )
        clocks = field_clocks(data)
        weights = np.asarray(model.weights_, float)
        n, b, k = weights.shape
        p = np.asarray(precision, float)
        if (
            (n, b) != (data.n_neurons, data.n_basis)
            or model.dt != data.dt
            or p.shape != (b, b)
            or not np.allclose(p, p.T)
            or np.linalg.eigvalsh(p).min() <= 0
            or not np.isfinite(q)
            or q < 0
            or not np.isfinite(mean_reversion)
            or mean_reversion < 0
        ):
            raise ValueError(
                "Matched fields, proper spatial precision and nonnegative q required"
            )
        directions = (
            np.zeros((*weights.shape, 0)) if modes is None else np.asarray(modes, float)
        )
        if (
            directions.ndim != 4
            or directions.shape[:3] != weights.shape
            or not np.isfinite(directions).all()
        ):
            raise ValueError("Finite neuron,basis,map,mode drift directions required")
        if q == 0:
            directions = directions[..., :0]
        transform = np.linalg.inv(np.linalg.cholesky(p).T)
        size = weights.size + (len(clocks) - 1) * directions.shape[-1]
        if size > max_parameters:
            raise ValueError(
                f"Bounded reference has {size} parameters; cap is {max_parameters}"
            )

        algorithm = data.metadata.get("field_probability_algorithm", "sequential")
        blocked = "drift_blocks" in data.metadata
        rows = tuple(
            jnp.asarray(np.where(np.asarray(m.any(1), bool)[:, None], z, 0))
            for z, m in zip(data.design, data.masks, strict=True)
        )
        counts = tuple(
            jnp.asarray(np.where(m, y, 0))
            for y, m in zip(data.counts, data.masks, strict=True)
        )
        masks = tuple(jnp.asarray(m) for m in data.masks)
        ids = tuple(
            jnp.asarray(x)
            for x in data.metadata.get(
                "drift_blocks", [np.zeros(len(z), int) for z in data.design]
            )
        )
        delta = np.diff(clocks)
        rho = np.exp(-mean_reversion * delta)
        sd = (
            np.sqrt(q * delta)
            if mean_reversion == 0
            else np.sqrt(
                q * (-np.expm1(-2 * mean_reversion * delta)) / (2 * mean_reversion)
            )
        )
        arguments = (
            rows,
            counts,
            masks,
            ids,
            jnp.asarray(transform),
            jnp.asarray(directions),
            jnp.asarray(rho),
            jnp.asarray(sd),
            jnp.asarray(model.transition_matrix_),
            jnp.asarray(model.init_map_prob_),
            data.dt,
        )
        initial = np.r_[
            np.einsum("bc,nck->nbk", np.linalg.inv(transform), weights).ravel(),
            np.zeros(size - weights.size),
        ]

        def evaluate(x: FloatArray) -> tuple[float, FloatArray]:
            value, gradient = _mode_value_grad(
                jnp.asarray(x), *arguments, blocked=blocked, algorithm=algorithm
            )
            return float(value), np.asarray(gradient, float)

        result = minimize(
            evaluate,
            initial,
            jac=True,
            method="L-BFGS-B",
            # Without curvature, run to roundoff, then polish below.
            options={
                "maxiter": max_iter,
                "ftol": 1e-10 if curvature else 0.0,
                "gtol": 1e-6,
            },
        )
        if not np.isfinite(result.fun):
            raise ValueError("Nonfinite training field/drift objective")
        if not curvature:
            # Field and drift coordinates are ill-conditioned; truncated Newton
            # on exact Hessian-vector products resolves the remaining gradient.
            result = minimize(
                lambda x: evaluate(x)[0],
                result.x,
                jac=lambda x: evaluate(x)[1],
                hessp=lambda x, v: np.asarray(
                    _mode_hessian_vector(
                        jnp.asarray(x),
                        jnp.asarray(v),
                        *arguments,
                        blocked=blocked,
                        algorithm=algorithm,
                    ),
                    float,
                ),
                method="trust-krylov",
                options={"gtol": 1e-7, "maxiter": max_iter},
            )
            if np.max(np.abs(result.jac)) > 1e-4:
                raise ValueError(
                    f"Training field/drift mode did not converge: {result.message}; max_gradient={float(np.max(np.abs(result.jac))):.6g}"
                )
            return cls(
                model,
                directions.copy(),
                q,
                transform,
                clocks.copy(),
                result.x.copy(),
                None,
                float(result.fun),
                True,
                data,
                mean_reversion,
            )
        covariance = checked_covariance(
            np.asarray(
                _mode_hessian(
                    jnp.asarray(result.x),
                    *arguments,
                    blocked=blocked,
                    algorithm=algorithm,
                )
            )
        )
        converged = qualified_stationarity(result, covariance)
        if not converged:
            raise ValueError(
                f"Training field/drift mode did not converge: {result.message}; max_gradient={float(np.max(np.abs(result.jac))):.6g}"
            )
        return cls(
            model,
            directions.copy(),
            q,
            transform,
            clocks.copy(),
            result.x.copy(),
            covariance,
            float(result.fun),
            converged,
            data,
            mean_reversion,
        )

    def _covariance_factor(self, operation: str) -> FloatArray:
        if self.posterior_covariance is None:
            raise ValueError(
                f"{operation} requires a reference fit with curvature=True"
            )
        return np.asarray(np.linalg.cholesky(self.posterior_covariance), np.float64)

    def training_draw_weights(self, whitened: Any) -> jax.Array:
        """Fields on training blocks for exact conditional terminal-state filtering."""
        shape = self.model.weights_.shape
        rank = self.modes.shape[-1]
        x = jnp.asarray(self.posterior_mean) + jnp.asarray(
            self._covariance_factor("training_draw_weights")
        ) @ jnp.asarray(whitened)
        static = jnp.einsum(
            "bc,nck->nbk",
            jnp.asarray(self.field_transform),
            x[: np.prod(shape)].reshape(shape),
        )
        innovations = x[np.prod(shape) :].reshape(len(self.training_clocks) - 1, rank)
        deviations = jnp.concatenate(
            [
                jnp.zeros((1, rank)),
                propagate_deviations(
                    innovations,
                    np.diff(self.training_clocks),
                    self.q,
                    self.mean_reversion,
                    jnp.zeros(rank),
                ),
            ]
        )
        return static[None] + jnp.einsum(
            "nbkr,sr->snbk", jnp.asarray(self.modes), deviations
        )

    def query_weights(self, data: ComparisonVisits, whitened: Any) -> jax.Array:
        clocks = field_clocks(data)
        if (
            data.n_neurons != self.model.weights_.shape[0]
            or data.n_basis != self.model.weights_.shape[1]
            or data.dt != self.model.dt
            or clocks[0] <= self.training_clocks[-1]
        ):
            raise ValueError("Query must follow training on the same registered axes")
        x = jnp.asarray(whitened)
        size, shape = len(self.posterior_mean), self.model.weights_.shape
        rank = self.modes.shape[-1]
        if x.shape != (size + rank * len(clocks),):
            raise ValueError("Query latent dimension mismatch")
        # Without curvature the training posterior is its mode: x[:size] is unused.
        factor = (
            np.zeros((size, size))
            if self.posterior_covariance is None
            else np.linalg.cholesky(self.posterior_covariance)
        )
        training = jnp.asarray(self.posterior_mean) + jnp.asarray(factor) @ x[:size]
        static = jnp.einsum(
            "bc,nck->nbk",
            jnp.asarray(self.field_transform),
            training[: np.prod(shape)].reshape(shape),
        )
        past = training[np.prod(shape) :].reshape(len(self.training_clocks) - 1, rank)
        history = propagate_deviations(
            past,
            np.diff(self.training_clocks),
            self.q,
            self.mean_reversion,
            jnp.zeros(rank),
        )
        last = history[-1] if len(self.training_clocks) > 1 else jnp.zeros(rank)
        elapsed = np.diff(np.r_[self.training_clocks[-1], clocks])
        future = x[size:].reshape(len(clocks), rank)
        deviation = propagate_deviations(
            future, elapsed, self.q, self.mean_reversion, last
        )
        return static[None] + jnp.einsum(
            "nbkr,sr->snbk", jnp.asarray(self.modes), deviation
        )

    def predict_frozen_fields(
        self,
        data: ComparisonVisits,
        conditioning: tuple[int, ...],
        target: tuple[int, ...],
        *,
        target_masks: tuple[NDArray[np.bool_], ...] | None = None,
        max_newton_iter: int = 100,
    ) -> FrozenFieldPrediction:
        """log p(target | conditioning) on query visits with fields frozen.

        Fields, past drift and transitions stay at the training mode, so field
        uncertainty is ignored; use ``predict`` where it matters (e.g. at
        unvisited positions). The map path is marginalized exactly. Future
        drift innovations, a few dimensions per query visit, are integrated
        under their standard normal prior by Laplace's method, separately for
        log p(A) and log p(A, B), each from the local mode reached from the
        prior mean (see ``laplace_log_evidence``). Without drift (q=0) the score
        is an exact HMM likelihood ratio. ``converged`` is False, with a NaN
        score, when either solve fails to reach a positive-definite mode.
        """
        conditioning_masks, union = panel_masks(
            data, conditioning, target, target_masks=target_masks
        )
        size = len(self.posterior_mean)
        n_future = self.modes.shape[-1] * len(field_clocks(data))
        # The training latent stays at its mode, so its covariance factor only
        # enters a term that cancels between log p(A) and log p(A, B).
        likelihood, arguments = _field_predictive_arguments(self, data, np.eye(size))

        def log_evidence(
            masks: tuple[NDArray[np.bool_], ...],
        ) -> tuple[float, FloatArray, bool]:
            m = tuple(jnp.asarray(x) for x in masks)

            def objective(u: jax.Array) -> jax.Array:
                x = jnp.concatenate([jnp.zeros(size), u])
                value: jax.Array = 0.5 * jnp.sum(u**2) - likelihood(x, *arguments, m)
                return value

            return laplace_log_evidence(objective, n_future, max_iter=max_newton_iter)

        conditioning_mass, innovations, conditioning_ok = log_evidence(
            conditioning_masks
        )
        joint_mass, _, joint_ok = log_evidence(union)
        entries = sum(
            int((mu & ~ma).sum())
            for ma, mu in zip(conditioning_masks, union, strict=True)
        )
        return FrozenFieldPrediction(
            joint_mass - conditioning_mass,
            entries,
            innovations,
            conditioning_ok and joint_ok,
        )

    def _integrated_states(
        self,
        data: ComparisonVisits,
        masks: tuple[NDArray[np.bool_], ...],
        integral: GaussianIntegral,
    ) -> tuple[tuple[FloatArray, ...], float]:
        """A-only field/state average, with labels aligned on training predictions."""
        size = len(self.posterior_mean)
        reference = jnp.asarray(self.model.weights_)
        training_z = jnp.asarray(
            np.concatenate(
                [
                    np.where(np.asarray(m.any(1), dtype=bool)[:, None], z, 0)
                    for z, m in zip(
                        self.training_data.design, self.training_data.masks, strict=True
                    )
                ]
            )
        )
        training_mask = jnp.asarray(np.concatenate(self.training_data.masks))
        reference_eta = jnp.einsum("tb,nbk->tnk", training_z, reference)

        def probabilities(x: jax.Array) -> tuple[tuple[jax.Array, ...], jax.Array]:
            training_weights = self.training_draw_weights(x[:size])
            prediction = jnp.einsum("tb,nbk->tnk", training_z, training_weights[0])
            orders = jnp.asarray(list(permutations(range(self.model.n_maps))))
            costs = jnp.stack(
                [
                    jnp.sum(
                        jnp.where(
                            training_mask[..., None],
                            (prediction[..., order] - reference_eta) ** 2,
                            0,
                        )
                    )
                    / jnp.maximum(1, training_mask.sum())
                    for order in orders
                ]
            )
            order = orders[jnp.argmin(costs)]
            ambiguous = (
                jnp.asarray(False)
                if self.model.n_maps == 1
                else jnp.sort(costs)[1] - jnp.min(costs) < 0.04
            )
            initial = self.model.init_map_prob_
            if data.metadata.get("continues_training", False):
                _, terminal = _sequence_statistics(
                    self.training_data,
                    training_weights,
                    self.model.transition_matrix_,
                    initial,
                )
                initial = terminal @ self.model.transition_matrix_
            fields = self.query_weights(data, x)
            result = []
            for v, (z, y, m) in enumerate(
                zip(data.design, data.counts, masks, strict=True)
            ):
                zz = jnp.asarray(
                    np.where(
                        np.asarray(data.masks[v].any(1), dtype=bool)[:, None], z, 0
                    )
                )
                if "drift_blocks" in data.metadata:
                    eta = jnp.einsum(
                        "tb,tnbk->tnk",
                        zz,
                        fields[jnp.asarray(data.metadata["drift_blocks"][v])],
                    )
                else:
                    eta = jnp.einsum("tb,nbk->tnk", zz, fields[v])
                eta = jnp.where(jnp.asarray(m)[..., None], eta, 0)
                yy = jnp.asarray(np.where(m, y, 0))
                ell = jnp.sum(
                    jnp.where(
                        jnp.asarray(m)[..., None],
                        yy[..., None] * (eta + np.log(data.dt))
                        - data.dt * jnp.exp(eta)
                        - jax.scipy.special.gammaln(yy[..., None] + 1),
                        0,
                    ),
                    axis=1,
                )
                gamma = hmm_forward_backward(
                    initial, self.model.transition_matrix_, ell
                ).smoothed_prob
                result.append(gamma[:, order])
            return tuple(result), ambiguous

        evaluate = jax.jit(jax.vmap(probabilities))
        totals = [np.zeros((len(z), self.model.n_maps)) for z in data.design]
        ambiguous_mass = 0.0
        for start in range(0, len(integral.samples), 16):
            block = integral.samples[start : start + 16]
            probability, ambiguous = evaluate(jnp.asarray(block))
            weights = integral.normalized_weights[start : start + len(block)]
            ambiguous_mass += float(weights @ np.asarray(ambiguous))
            for v, gamma in enumerate(probability):
                values = np.where(weights[:, None, None] > 0, np.asarray(gamma), 0)
                if not np.isfinite(values).all():
                    raise ValueError(
                        "Nonfinite positive-weight conditional state sample"
                    )
                totals[v] += np.einsum("d,dtk->tk", weights, values)
        return tuple(totals), ambiguous_mass

    def predict(
        self,
        data: ComparisonVisits,
        conditioning: tuple[int, ...],
        target: tuple[int, ...],
        *,
        draws: int = 256,
        seed: int = 0,
        min_ess: float = 16,
        collect_state_probabilities: bool = False,
        target_masks: tuple[NDArray[np.bool_], ...] | None = None,
        proposal_strategy: Literal["laplace", "robust"] = "laplace",
    ) -> IntegratedPrediction:
        """Integrated log p(target | conditioning) with field/trajectory uncertainty.

        ``resolved`` requires both importance integrals to reach ``min_ess``.
        Map-label ambiguity is checked only with
        ``collect_state_probabilities=True``; otherwise ``label_ambiguous_mass``
        is reported as 0.0 without a check, so for K >= 2 ``resolved`` does
        not certify label alignment.
        """
        a, union = panel_masks(data, conditioning, target, target_masks=target_masks)
        dimension = len(self.posterior_mean) + self.modes.shape[-1] * len(
            field_clocks(data)
        )

        size = len(self.posterior_mean)
        posterior_factor = np.asarray(
            self._covariance_factor("predict"), dtype=np.float64
        )
        defensive_mean, defensive_factor = affine_prior_proposal(
            self.posterior_mean, posterior_factor, dimension
        )
        starts = [np.zeros(dimension)]
        shape = self.model.weights_.shape
        if shape[-1] > 3:
            raise ValueError(
                "Integrated multi-mode reference currently supports K <= 3"
            )
        for order in list(permutations(range(shape[-1])))[1:]:
            swapped = self.posterior_mean.copy()
            swapped[: np.prod(shape)] = (
                swapped[: np.prod(shape)].reshape(shape)[..., order].ravel()
            )
            starts.append(
                np.r_[
                    np.linalg.solve(posterior_factor, swapped - self.posterior_mean),
                    np.zeros(dimension - size),
                ]
            )

        likelihood, arguments = _field_predictive_arguments(
            self, data, posterior_factor
        )

        first = gaussian_importance_integral(
            likelihood,
            dimension,
            draws=draws,
            seed=seed,
            starts=tuple(starts),
            defensive_mean=defensive_mean,
            defensive_cholesky=defensive_factor,
            arguments=(*arguments, tuple(jnp.asarray(m) for m in a)),
            proposal_strategy=proposal_strategy,
        )
        joint = gaussian_importance_integral(
            likelihood,
            dimension,
            draws=draws,
            seed=seed + 1,
            starts=tuple(starts),
            defensive_mean=defensive_mean,
            defensive_cholesky=defensive_factor,
            arguments=(*arguments, tuple(jnp.asarray(m) for m in union)),
            proposal_strategy=proposal_strategy,
        )
        probabilities, ambiguous = (
            self._integrated_states(data, a, first)
            if collect_state_probabilities
            else ((), 0.0)
        )
        error = float(np.hypot(first.relative_se, joint.relative_se))
        return IntegratedPrediction(
            joint.log_normalizer - first.log_normalizer,
            sum(int((mu & ~ma).sum()) for ma, mu in zip(a, union, strict=True)),
            first.ess,
            joint.ess,
            error,
            first.ess >= min_ess and joint.ess >= min_ess and ambiguous <= 0.05,
            first.mean,
            first.log_normalizer,
            joint.log_normalizer,
            first.proposal_modes,
            joint.proposal_modes,
            probabilities,
            ambiguous,
        )
