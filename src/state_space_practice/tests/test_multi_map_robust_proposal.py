"""One frozen robust proposal: known integrals, normalized density and fail-closed modes."""

import sys
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.optimize import OptimizeResult
from scipy.special import gammaln, logsumexp
from scipy.stats import multivariate_normal, multivariate_t, poisson

from state_space_practice import multi_map_field_uncertainty as module


def capture_integral(likelihood, dimension, **kwargs):
    captured = {}
    old = sys.getprofile()

    def profile(frame, event, arg):
        if (
            event == "return"
            and frame.f_code is module.gaussian_importance_integral.__code__
        ):
            captured.update(frame.f_locals)

    sys.setprofile(profile)
    try:
        result = module.gaussian_importance_integral(likelihood, dimension, **kwargs)
    finally:
        sys.setprofile(old)
    return result, captured


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_robust_full_density_matches_independent_scipy_components(dimension):
    precision = np.eye(dimension) * 0.7 + np.full((dimension, dimension), 0.2)
    center = np.linspace(-0.2, 0.4, dimension)

    def likelihood(x):
        delta = x - jnp.asarray(center)
        return -0.5 * delta @ jnp.asarray(precision) @ delta

    result, saved = capture_integral(
        likelihood, dimension, proposal_strategy="robust", draws=512, seed=890
    )
    samples, modes = saved["samples"], saved["modes"]
    probabilities = np.exp(saved["log_mixture_weights"])
    components = []
    for index, (weight, (mean, covariance, _)) in enumerate(
        zip(probabilities, modes, strict=True)
    ):
        components.append(
            np.log(0.7 * weight)
            + multivariate_normal.logpdf(samples, mean=mean, cov=covariance)
        )
        student_scale = (8 - 2) / 8 * covariance
        delta = samples - mean
        quadratic = np.einsum("di,ij,dj->d", delta, np.linalg.inv(student_scale), delta)
        manual_t = (
            gammaln((8 + dimension) / 2)
            - gammaln(4)
            - dimension / 2 * np.log(8 * np.pi)
            - 0.5 * np.linalg.slogdet(student_scale)[1]
            - (8 + dimension) / 2 * np.log1p(quadratic / 8)
        )
        assert_allclose(
            saved["components"][len(modes) + index] - np.log(0.2 * weight),
            manual_t,
            atol=1e-12,
        )
        assert_allclose(student_scale * 8 / (8 - 2), covariance, atol=1e-15)
        components.append(
            np.log(0.2 * weight)
            + multivariate_t.logpdf(samples, loc=mean, shape=student_scale, df=8)
        )
    components.append(
        np.log(0.1)
        + multivariate_normal.logpdf(
            samples,
            mean=saved["defensive_center"],
            cov=saved["defensive_factor"] @ saved["defensive_factor"].T,
        )
    )
    expected = logsumexp(np.stack(components), axis=0)
    assert_allclose(saved["log_proposal"], expected, atol=1e-12)
    weights = (
        saved["values"]
        - 0.5 * np.sum(samples**2, axis=1)
        - 0.5 * dimension * np.log(2 * np.pi)
        - expected
    )
    assert_allclose(result.log_normalizer, logsumexp(weights) - np.log(512), atol=1e-12)
    assert_allclose(
        result.log_normalized_weights, weights - logsumexp(weights), atol=1e-12
    )
    metadata = result.proposal_metadata
    assert metadata["student_df"] == 8 and metadata["student_scale_multiplier"] == 0.75
    assert_allclose(sum(metadata["component_weights"]), 1)
    total = precision + np.eye(dimension)
    exact = -0.5 * np.linalg.slogdet(total)[
        1
    ] - 0.5 * center @ precision @ np.linalg.solve(total, center)
    assert abs(result.log_normalizer - exact) <= max(0.08, 4 * result.relative_se)
    assert result.ess >= 16


def test_robust_poisson_integral_matches_independent_quadrature():
    def likelihood(x):
        eta = x[0] + np.log(0.4)
        return 3 * eta - jnp.exp(eta) - gammaln(4)

    expected, error = quad(
        lambda x: (
            np.exp(-x * x / 2) / np.sqrt(2 * np.pi) * poisson.pmf(3, 0.4 * np.exp(x))
        ),
        -12,
        12,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    assert error < 1e-10
    result = module.gaussian_importance_integral(
        likelihood, 1, proposal_strategy="robust", draws=512, seed=891
    )
    assert abs(result.log_normalizer - np.log(expected)) <= max(
        0.1, 4 * result.relative_se
    )
    assert result.ess >= 16


def test_robust_curved_target_has_known_unit_normalizer():
    # Triangular transformation (u,v)->(u, .5u²+.75v) has Jacobian .75.
    def likelihood(x):
        v = (x[1] - 0.5 * x[0] ** 2) / 0.75
        return -0.5 * (x[0] ** 2 + v**2) - np.log(0.75) + 0.5 * jnp.sum(x**2)

    result = module.gaussian_importance_integral(
        likelihood, 2, proposal_strategy="robust", draws=512, seed=892
    )
    assert abs(result.log_normalizer) <= max(0.2, 4 * result.relative_se)
    assert result.ess >= 16


def test_omitted_strategy_is_bitwise_equal_to_explicit_legacy_without_robust_calls(
    monkeypatch,
):
    original = module.minimize

    def minimize(*args, **kwargs):
        assert kwargs["method"] == "L-BFGS-B"
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "minimize", minimize)
    monkeypatch.setattr(
        module,
        "multivariate_t",
        SimpleNamespace(
            logpdf=lambda *args, **kwargs: pytest.fail("legacy path used Student-t")
        ),
    )

    def likelihood(x):
        return -0.5 * jnp.sum((x - 0.3) ** 2)

    first = module.gaussian_importance_integral(likelihood, 2, draws=512, seed=893)
    second = module.gaussian_importance_integral(
        likelihood, 2, draws=512, seed=893, proposal_strategy="laplace"
    )
    assert_array_equal(first.samples, second.samples)
    assert_array_equal(first.log_normalized_weights, second.log_normalized_weights)
    assert first.log_normalizer == second.log_normalizer


def test_success_flag_with_large_residual_requires_real_polishing(monkeypatch):
    def minimize(*args, **kwargs):
        assert kwargs["method"] == "L-BFGS-B"
        return OptimizeResult(
            x=np.ones(1),
            fun=0.5,
            jac=np.ones(1),
            success=True,
            status=0,
            message="fabricated success",
            nit=1,
        )

    monkeypatch.setattr(module, "minimize", minimize)
    result = module.gaussian_importance_integral(
        lambda x: jnp.asarray(0.0), 1, proposal_strategy="robust", draws=512
    )
    row = result.mode_optimizer_diagnostics[0]
    assert row["original"]["success"] is True
    assert_array_equal(row["original_endpoint"]["point"], [1])
    assert row["polish_history"]
    assert row["strict_residual"]["max_newton_step"] <= 1e-5
    assert abs(row["strict_residual"]["squared_newton_decrement"]) <= 2e-9


def test_stalled_success_cannot_bypass_strict_residual(monkeypatch):
    monkeypatch.setattr(
        module,
        "minimize",
        lambda *args, **kwargs: OptimizeResult(
            x=np.ones(1),
            fun=0.5,
            jac=np.ones(1),
            success=True,
            status=0,
            message="fabricated success",
            nit=1,
        ),
    )
    monkeypatch.setattr(
        module,
        "_polish_proposal_mode",
        lambda result, cov, *args, **kwargs: (result, cov, []),
    )
    with pytest.raises(
        module.ProposalIntegrationError, match="strict stationarity"
    ) as caught:
        module.gaussian_importance_integral(
            lambda x: jnp.asarray(0.0), 1, proposal_strategy="robust", draws=512
        )
    assert caught.value.optimizer_diagnostics[0]["status"] == "failed"


@pytest.mark.parametrize("failure", ["exception", "nonfinite"])
def test_robust_start_failure_preserves_failed_and_unexecuted_records(
    monkeypatch, failure
):
    def minimize(*args, **kwargs):
        if failure == "exception":
            raise RuntimeError("forced optimizer exception")
        return OptimizeResult(
            x=np.ones(1),
            fun=np.nan,
            jac=np.ones(1),
            success=False,
            status=1,
            message="nonfinite",
            nit=1,
        )

    monkeypatch.setattr(module, "minimize", minimize)
    with pytest.raises(module.ProposalIntegrationError) as caught:
        module.gaussian_importance_integral(
            lambda x: jnp.asarray(0.0),
            1,
            starts=(np.zeros(1), np.ones(1)),
            proposal_strategy="robust",
            draws=512,
        )
    rows = caught.value.optimizer_diagnostics
    assert [row["status"] for row in rows] == ["failed", "not_started"]
    if failure == "nonfinite":
        assert_array_equal(rows[0]["original_endpoint"]["point"], [1])


def test_indefinite_start_uses_bounded_exact_fallback_and_no_start_is_dropped(
    monkeypatch,
):
    original = module.minimize

    def minimize(evaluate, point, **kwargs):
        if kwargs["method"] == "L-BFGS-B":
            value, gradient = evaluate(point)
            return OptimizeResult(
                x=np.asarray(point),
                fun=value,
                jac=gradient,
                success=False,
                status=1,
                message="iteration limit",
                nit=300,
            )
        assert kwargs["method"] == "trust-exact" and kwargs["options"]["maxiter"] == 50
        return original(evaluate, point, **kwargs)

    def likelihood(x):
        objective = (x[0] ** 2 - 1) ** 2 + 0.1 * x[0] ** 2
        return -objective + 0.5 * jnp.sum(x**2)

    monkeypatch.setattr(module, "minimize", minimize)
    with pytest.raises(module.ProposalIntegrationError, match="curvature") as caught:
        module.gaussian_importance_integral(
            likelihood,
            1,
            starts=(np.array([0.3]), np.zeros(1), np.array([1.5])),
            draws=512,
            proposal_strategy="robust",
        )
    rows = caught.value.optimizer_diagnostics
    assert [row["status"] for row in rows] == ["qualified", "failed", "not_started"]
    assert rows[0]["fallback"]["attempted"]
    assert rows[0]["fallback"]["iterations"] <= 50
    assert rows[0]["original_endpoint"]["hessian_eigenvalues"][0] < 0
    assert rows[1]["fallback"]["attempted"]


def test_robust_dynamic_arguments_update_without_new_kernel_identity():
    def likelihood(x, center):
        return -0.5 * jnp.sum((x - center) ** 2)

    kernels = module._importance_kernels(likelihood)
    first = module.gaussian_importance_integral(
        likelihood,
        1,
        arguments=(jnp.zeros(1),),
        proposal_strategy="robust",
        draws=512,
        seed=894,
    )
    second = module.gaussian_importance_integral(
        likelihood,
        1,
        arguments=(jnp.ones(1),),
        proposal_strategy="robust",
        draws=512,
        seed=894,
    )
    assert module._importance_kernels(likelihood) is kernels
    assert_allclose(first.log_normalizer, -0.5 * np.log(2), atol=0.1)
    assert_allclose(second.log_normalizer, -0.5 * np.log(2) - 0.25, atol=0.1)
    assert first.log_normalizer != second.log_normalizer


def test_field_predict_explicitly_forwards_strategy_to_both_normalizers(monkeypatch):
    from dataclasses import replace

    from state_space_practice import MultiMapPlaceFieldModel
    from state_space_practice.multi_map_comparison import ComparisonVisits

    train = ComparisonVisits(
        (np.ones((3, 1)),),
        (np.ones((3, 2)),),
        (np.ones((3, 2), bool),),
        0.2,
        np.array([0.0]),
    )
    model = MultiMapPlaceFieldModel.from_parameters(
        np.zeros((2, 1, 1)), [[1]], [1], 0.2
    )
    reference = module.FieldDriftReference(
        model,
        np.zeros((2, 1, 1, 0)),
        0.0,
        np.eye(1),
        train.clocks,
        np.zeros(2),
        np.eye(2),
        0.0,
        True,
        train,
    )
    strategies = []

    def integral(likelihood, dimension, **kwargs):
        strategies.append(kwargs["proposal_strategy"])
        return module.GaussianIntegral(
            0.0,
            100.0,
            0.01,
            np.zeros(dimension),
            True,
            1,
            np.zeros((32, dimension)),
            np.full(32, 1 / 32),
            np.full(32, -np.log(32)),
        )

    monkeypatch.setattr(module, "gaussian_importance_integral", integral)
    reference.predict(
        replace(train, clocks=np.array([1.0])), (0,), (1,), proposal_strategy="robust"
    )
    assert strategies == ["robust", "robust"]
