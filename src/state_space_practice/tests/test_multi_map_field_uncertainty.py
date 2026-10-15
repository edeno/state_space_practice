"""Independent quadrature, derivatives, field-sharing and elapsed-time checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    score_static_panels,
)
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    affine_prior_proposal,
    checked_covariance,
    gaussian_importance_integral,
    laplace_log_evidence,
    sequence_log_probability,
)


def tiny_data():
    y = (np.array([[0, 1], [1, 0], [0, 1], [1, 1]]), np.array([[1, 0], [0, 2], [1, 1]]))
    return ComparisonVisits(
        tuple(np.ones((len(v), 1)) for v in y),
        y,
        tuple(np.ones(v.shape, bool) for v in y),
        0.2,
        np.array([0.0, 2.0]),
    )


def _runtime_reference(k, q, *, blocked=False, continues=False):
    from dataclasses import replace

    train = tiny_data()
    query = replace(tiny_data(), clocks=np.array([5.0, 8.0]))
    metadata = {"field_probability_algorithm": "parallel"}
    if blocked:
        metadata |= {
            "drift_blocks": [np.array([0, 0, 1, 1]), np.array([2, 2, 2])],
            "drift_clocks": np.array([0.0, 1.0, 2.0]),
        }
    train = replace(train, metadata=metadata)
    query = replace(
        query,
        metadata=metadata
        | ({"drift_clocks": np.array([5.0, 6.0, 8.0])} if blocked else {}),
    )
    if continues:
        train, query = train.take_visits((0,)), query.take_visits((0,))
        query.metadata["continues_training"] = True
    weights = np.linspace(-0.1, 0.4, 2 * k).reshape(2, 1, k)
    model = MultiMapPlaceFieldModel.from_parameters(
        weights,
        [[1.0]] if k == 1 else [[0.8, 0.2], [0.15, 0.85]],
        [1.0] if k == 1 else [0.55, 0.45],
        0.2,
    )
    clocks = np.asarray(train.metadata.get("drift_clocks", train.clocks))
    rank = int(q > 0)
    mean = np.r_[weights.ravel(), np.full((len(clocks) - 1) * rank, 0.05)]
    reference = FieldDriftReference(
        model,
        np.full((*weights.shape, rank), 0.12),
        q,
        np.eye(1),
        clocks,
        mean,
        np.eye(len(mean)) * 0.08,
        0.0,
        True,
        train,
        0.15,
    )
    return reference, query


def _legacy_predictive_closure(reference, data, masks):
    """The pre-cache implementation, deliberately using the original methods."""
    from state_space_practice.multi_map_field_uncertainty import _sequence_statistics

    size = len(reference.posterior_mean)
    factor = np.linalg.cholesky(reference.posterior_covariance)

    def likelihood(x):
        training = (
            jnp.asarray(reference.posterior_mean) + jnp.asarray(factor) @ x[:size]
        )
        ll, terminal = _sequence_statistics(
            reference.training_data,
            reference.training_draw_weights(x[:size]),
            reference.model.transition_matrix_,
            reference.model.init_map_prob_,
        )
        correction = (
            ll
            - 0.5 * jnp.sum(training**2)
            + 0.5 * jnp.sum(x[:size] ** 2)
            + float(np.log(np.diag(factor)).sum())
        )
        initial = reference.model.init_map_prob_
        if data.metadata.get("continues_training", False):
            initial = terminal @ reference.model.transition_matrix_
        return correction + sequence_log_probability(
            data,
            reference.query_weights(data, x),
            reference.model.transition_matrix_,
            initial,
            masks,
        )

    return likelihood


@pytest.mark.parametrize(
    "k,q,blocked,continues",
    [
        (1, 0, False, False),
        (2, 0, False, False),
        (1, 0.2, False, False),
        (2, 0.2, False, False),
        (2, 0.2, True, False),
        (2, 0.2, False, True),
    ],
)
def test_dynamic_predictive_kernel_matches_legacy_value_gradient_hessian(
    k, q, blocked, continues
):
    from state_space_practice.multi_map_field_uncertainty import (
        _field_predictive_arguments,
    )

    reference, data = _runtime_reference(k, q, blocked=blocked, continues=continues)
    function, args = _field_predictive_arguments(
        reference, data, np.linalg.cholesky(reference.posterior_covariance)
    )
    masks = tuple(m & np.array([True, False])[None] for m in data.masks)
    args = (*args, tuple(jnp.asarray(m) for m in masks))
    x = jnp.linspace(
        -0.1,
        0.1,
        len(reference.posterior_mean)
        + reference.modes.shape[-1]
        * len(np.asarray(data.metadata.get("drift_clocks", data.clocks))),
    )
    legacy = _legacy_predictive_closure(reference, data, masks)

    def current(x):
        return function(x, *args)

    assert_allclose(current(x), legacy(x), rtol=1e-11, atol=1e-11)
    assert_allclose(jax.grad(current)(x), jax.grad(legacy)(x), rtol=1e-10, atol=1e-11)
    assert_allclose(
        jax.hessian(current)(x), jax.hessian(legacy)(x), rtol=1e-9, atol=1e-10
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "query_counts",
        "query_masks",
        "train_counts",
        "train_masks",
        "mean",
        "factor",
        "transform",
        "modes",
        "transition",
        "initial",
        "clock",
        "q",
    ],
)
def test_cached_predictive_arrays_do_not_capture_same_shape_values(mutation):
    from dataclasses import replace

    from state_space_practice.multi_map_field_uncertainty import (
        _field_predictive_arguments,
        _importance_kernels,
    )

    reference, data = _runtime_reference(2, 0.2)
    factor = np.linalg.cholesky(reference.posterior_covariance)
    function, args = _field_predictive_arguments(reference, data, factor)
    kernel = _importance_kernels(function)[0]
    x = jnp.linspace(-0.1, 0.1, len(reference.posterior_mean) + 2)
    kernel(x, (*args, tuple(jnp.asarray(m) for m in data.masks)))
    if mutation.endswith("counts") or mutation.endswith("masks"):
        target = data if mutation.startswith("query") else reference.training_data
        field = "counts" if mutation.endswith("counts") else "masks"
        values = [v.copy() for v in getattr(target, field)]
        values[0][0, 0] = values[0][0, 0] + 2 if field == "counts" else False
        target = replace(target, **{field: tuple(values)})
        if mutation.startswith("query"):
            data = target
        else:
            reference.training_data = target
    elif mutation == "mean":
        reference.posterior_mean = reference.posterior_mean + 0.3
    elif mutation == "factor":
        reference.posterior_covariance = reference.posterior_covariance * 1.7
    elif mutation == "transform":
        reference.field_transform = reference.field_transform * 1.4
    elif mutation == "modes":
        reference.modes = reference.modes * 1.8
    elif mutation == "transition":
        reference.model.transition_matrix_ = np.array([[0.65, 0.35], [0.3, 0.7]])
    elif mutation == "initial":
        reference.model.init_map_prob_ = np.array([0.7, 0.3])
    elif mutation == "clock":
        data = replace(data, clocks=data.clocks + 3)
    else:
        reference.q = 0.4
    current, new_args = _field_predictive_arguments(
        reference, data, np.linalg.cholesky(reference.posterior_covariance)
    )
    assert current is function
    actual, gradient = kernel(x, (*new_args, tuple(jnp.asarray(m) for m in data.masks)))
    legacy = _legacy_predictive_closure(reference, data, data.masks)
    assert_allclose(actual, -legacy(x) + 0.5 * jnp.sum(x**2), rtol=1e-11, atol=1e-11)
    assert_allclose(gradient, -jax.grad(legacy)(x) + x, rtol=1e-10, atol=1e-11)


def test_affine_prior_draws_recover_original_training_and_future_innovations():
    mean = np.array([1.5, -0.8])
    factor = np.array([[0.3, 0.0], [0.2, 0.7]])
    center, prior_factor = affine_prior_proposal(mean, factor, 4)
    noise = np.random.default_rng(1301).normal(size=(100, 4))
    reference = center + noise @ prior_factor.T
    assert_allclose(mean + reference[:, :2] @ factor.T, noise[:, :2], atol=1e-14)
    assert_allclose(reference[:, 2:], noise[:, 2:], atol=1e-14)


def test_newton_polish_recovers_ill_conditioned_gaussian_after_lbfgs_limit(monkeypatch):
    from copy import deepcopy

    from state_space_practice import multi_map_field_uncertainty as module

    precision = jnp.diag(jnp.array([1e-3, 1e3]))
    center = jnp.array([1.5, -0.7])

    def likelihood(x):
        delta = x - center
        return -0.5 * delta @ precision @ delta + 0.5 * x @ x

    original_minimize, stops = module.minimize, []

    def capture(*args, **kwargs):
        result = original_minimize(*args, **kwargs)
        stops.append((result, deepcopy(result)))
        return result

    monkeypatch.setattr(module, "minimize", capture)
    estimate = gaussian_importance_integral(
        likelihood, 2, max_iter=1, draws=4096, seed=4601
    )
    original, snapshot = stops[0]
    assert not original.success and original.nit == 1
    assert_array_equal(original.x, snapshot.x)
    assert original.status == snapshot.status and original.message == snapshot.message
    diagnostic = estimate.mode_optimizer_diagnostics[0]
    assert not diagnostic["original"]["success"] and not diagnostic["final_success"]
    assert 1 <= len(diagnostic["polish_history"]) <= 20
    assert_allclose(
        estimate.log_normalizer, 0.0, atol=max(0.01, 4 * estimate.relative_se)
    )
    assert estimate.ess > 1000


def test_newton_polish_poisson_matches_quadrature_and_backtracks(monkeypatch):
    from scipy.integrate import quad
    from scipy.optimize import brentq

    from state_space_practice import multi_map_field_uncertainty as module

    counts = np.array([10, 10, 10])

    def likelihood(x):
        eta = 0.3 + 0.8 * x[0]
        return jnp.sum(
            jnp.asarray(counts) * (eta + np.log(0.2))
            - 0.2 * jnp.exp(eta)
            - jax.scipy.special.gammaln(jnp.asarray(counts) + 1)
        )

    original_minimize = module.minimize

    def limited(*args, **kwargs):
        kwargs["options"] = kwargs["options"] | {"maxls": 1}
        return original_minimize(*args, **kwargs)

    monkeypatch.setattr(module, "minimize", limited)
    estimate = gaussian_importance_integral(
        likelihood, 1, max_iter=1, starts=(np.array([-8.0]),), draws=4096, seed=4602
    )
    history = estimate.mode_optimizer_diagnostics[0]["polish_history"]
    assert history and any(row["step_scale"] < 1 for row in history)
    assert np.all(np.diff([row["objective"] for row in history]) < 0)
    mode = brentq(lambda x: x + 0.8 * (0.6 * np.exp(0.3 + 0.8 * x) - 30), -10, 10)

    def log_joint(x):
        return float(
            poisson.logpmf(counts, 0.2 * np.exp(0.3 + 0.8 * x)).sum() - 0.5 * x**2
        )

    offset = log_joint(mode)
    value = quad(lambda x: np.exp(log_joint(x) - offset), -15, 15, epsabs=1e-11)[0]
    exact = np.log(value) + offset - 0.5 * np.log(2 * np.pi)
    assert_allclose(
        estimate.log_normalizer, exact, atol=max(0.01, 4 * estimate.relative_se)
    )


def test_newton_polish_preserves_rejection_for_stall_and_negative_curvature():
    from scipy.optimize import OptimizeResult

    from state_space_practice.multi_map_field_uncertainty import (
        _polish_proposal_mode,
        qualified_stationarity,
    )

    result = OptimizeResult(
        x=np.array([0.0]),
        fun=1.0,
        jac=np.array([1.0]),
        success=False,
        status=1,
        message="retained failure",
        nit=1,
        nfev=2,
    )
    stalled, _, history = _polish_proposal_mode(
        result, np.eye(1), lambda x: (1.0, np.ones(1)), lambda x: np.eye(1)
    )
    assert not qualified_stationarity(stalled, np.eye(1)) and not history
    assert stalled.message == "retained failure" and not stalled.success
    with pytest.raises(ValueError, match="non-positive"):
        _polish_proposal_mode(
            result, np.eye(1), lambda x: (0.0, np.ones(1)), lambda x: -np.eye(1)
        )


def test_newton_polish_is_never_used_for_already_qualified_mode(monkeypatch):
    from state_space_practice import multi_map_field_uncertainty as module

    monkeypatch.setattr(
        module,
        "_polish_proposal_mode",
        lambda *a: pytest.fail("qualified mode must remain unchanged"),
    )
    estimate = gaussian_importance_integral(
        lambda x: -0.5 * x[0] ** 2, 1, draws=128, seed=4603
    )
    assert not estimate.mode_optimizer_diagnostics[0]["polish_history"]


def test_defensive_field_prior_bounds_weights_for_the_zero_count_tail_failure():
    from scipy.integrate import quad
    from scipy.special import lambertw
    from scipy.stats import norm

    precision, exposure = 0.5, 4.0
    map_weight = -float(lambertw(exposure / precision).real)
    mean = np.array([np.sqrt(precision) * map_weight])
    factor = np.array([[1 / np.sqrt(1 - map_weight)]])
    center, prior_factor = affine_prior_proposal(mean, factor, 1)

    def corrected_density(x):
        theta = jnp.asarray(mean) + jnp.asarray(factor) @ x
        return (
            -exposure * jnp.exp(theta[0] / np.sqrt(precision))
            - 0.5 * jnp.sum(theta**2)
            + 0.5 * jnp.sum(x**2)
            + np.log(factor[0, 0])
        )

    integral = gaussian_importance_integral(
        corrected_density,
        1,
        draws=4096,
        seed=1302,
        defensive_mean=center,
        defensive_cholesky=prior_factor,
    )
    # q >= 0.1 * original_prior, and the count probability is <=1. Recover
    # unnormalized weights from the public normalizer and normalized weights.
    maximum = integral.normalized_weights.max() * 4096 * np.exp(integral.log_normalizer)
    assert maximum <= 10 + 1e-10
    exact = quad(
        lambda theta: (
            norm.pdf(theta) * np.exp(-exposure * np.exp(theta / np.sqrt(precision)))
        ),
        -12,
        12,
        epsabs=1e-11,
    )[0]
    assert abs(integral.log_normalizer - np.log(exact)) <= 4 * integral.relative_se
    # The old local/reference mixture is too narrow in this fixture's tail.
    assert 1 / factor[0, 0] ** 2 > 2 * 1.05


def test_joint_sequence_kernel_matches_hmm_and_verified_derivatives():
    data = tiny_data()
    model = MultiMapPlaceFieldModel.from_parameters(
        np.log([[[1.0, 4.0]], [[2.0, 8.0]]]), [[0.9, 0.1], [0.2, 0.8]], [0.4, 0.6], 0.2
    )
    w = jnp.asarray(model.weights_)
    exact = score_static_panels(model, data, (), (0, 1)).log_likelihood
    assert_allclose(
        sequence_log_probability(
            data, w, model.transition_matrix_, model.init_map_prob_
        ),
        exact,
        atol=1e-12,
    )

    def objective(flat):
        return sequence_log_probability(
            data, flat.reshape(w.shape), model.transition_matrix_, model.init_map_prob_
        )

    x = np.asarray(w).ravel()
    gradient = np.asarray(jax.grad(objective)(jnp.asarray(x)))
    hessian = np.asarray(jax.hessian(objective)(jnp.asarray(x)))
    epsilon = 1e-4
    numeric = np.column_stack(
        [
            (
                np.asarray(jax.grad(objective)(jnp.asarray(x + epsilon * e)))
                - np.asarray(jax.grad(objective)(jnp.asarray(x - epsilon * e)))
            )
            / (2 * epsilon)
            for e in np.eye(len(x))
        ]
    )
    assert np.isfinite(gradient).all()
    assert_allclose(hessian, numeric, rtol=1e-6, atol=1e-7)


def test_importance_matches_independent_normal_poisson_quadrature():
    # One whole-sequence random log rate, shared across its bins.
    counts = np.array([0, 1, 0])
    sigma = 0.45

    def likelihood(x):
        eta = 0.7 + sigma * x[0]
        return jnp.sum(
            jnp.asarray(counts) * (eta + np.log(0.2))
            - 0.2 * jnp.exp(eta)
            - jax.scipy.special.gammaln(jnp.asarray(counts) + 1)
        )

    nodes, weights = hermgauss(100)
    values = poisson.logpmf(
        counts[None], 0.2 * np.exp(0.7 + sigma * np.sqrt(2) * nodes[:, None])
    ).sum(1)
    exact = logsumexp(values + np.log(weights)) - 0.5 * np.log(np.pi)
    estimate = gaussian_importance_integral(likelihood, 1, draws=4096, seed=233)
    assert_allclose(
        estimate.log_normalizer, exact, atol=max(0.01, 4 * estimate.relative_se)
    )
    assert estimate.ess > 1000
    # Drawing an independent field per bin changes the scientific distribution.
    wrong = sum(
        logsumexp(
            poisson.logpmf(c, 0.2 * np.exp(0.7 + sigma * np.sqrt(2) * nodes))
            + np.log(weights)
        )
        - 0.5 * np.log(np.pi)
        for c in counts
    )
    assert abs(exact - wrong) > 0.002


def test_field_uncertainty_survives_unobserved_component_and_zero_drift_nests():
    data = tiny_data()
    expanded = ComparisonVisits(
        tuple(np.c_[z, np.zeros(len(z))] for z in data.design),
        data.counts,
        data.masks,
        data.dt,
        data.clocks,
    )
    static = MultiMapPlaceFieldModel(1, data.dt, penalty=np.eye(2)).fit(
        *expanded.dense_fit_inputs()[:2], obs_mask=expanded.dense_fit_inputs()[2]
    )
    ref = FieldDriftReference.fit(
        expanded,
        static,
        precision=np.eye(2),
        modes=np.ones((*static.weights_.shape, 1)),
        q=0,
    )
    assert ref.modes.shape[-1] == 0
    assert_allclose(
        ref.posterior_covariance[np.ix_([1, 3], [1, 3])], np.eye(2), atol=1e-12
    )
    query = ComparisonVisits(
        (np.array([[1.0, 0.0], [0.0, 1.0]]),),
        (np.array([[0, 1], [1, 0]]),),
        (np.ones((2, 2), bool),),
        data.dt,
        np.array([3.0]),
    )
    zero = np.zeros(len(ref.posterior_mean))
    fields = np.asarray(ref.query_weights(query, zero))
    assert_allclose(fields[0], static.weights_, atol=1e-6)
    # Change target activity; the independent A-only integral stays bitwise identical.
    score = ref.predict(query, (0,), (1,), draws=128, seed=44)
    changed = ComparisonVisits(
        query.design, (np.array([[0, 4], [1, 2]]),), query.masks, query.dt, query.clocks
    )
    other = ref.predict(changed, (0,), (1,), draws=128, seed=44)
    assert_array_equal(score.conditioning_latent_mean, other.conditioning_latent_mean)
    assert score.log_normalizer_conditioning == other.log_normalizer_conditioning
    assert score.log_likelihood != other.log_likelihood


def test_elapsed_drift_anchor_inactive_map_and_curvature_failure():
    data = tiny_data()
    model = MultiMapPlaceFieldModel(1, 0.2).fit(
        *data.dense_fit_inputs()[:2], obs_mask=data.dense_fit_inputs()[2]
    )
    ref = FieldDriftReference.fit(
        data,
        model,
        precision=np.eye(1),
        modes=np.ones((*model.weights_.shape, 1)),
        q=0.25,
    )
    query = ComparisonVisits(
        (np.ones((1, 1)), np.ones((1, 1))),
        (np.zeros((1, 2), int), np.zeros((1, 2), int)),
        (np.ones((1, 2), bool), np.ones((1, 2), bool)),
        0.2,
        np.array([3.0, 7.0]),
    )
    size = len(ref.posterior_mean)
    zero = np.zeros(size + 2)
    baseline = np.asarray(ref.query_weights(query, zero))
    draw = zero.copy()
    draw[-2:] = 1
    changed = np.asarray(ref.query_weights(query, draw))
    assert_allclose(changed[0] - baseline[0], 0.5)
    assert_allclose(changed[1] - baseline[1], 1.5)
    with pytest.raises(ValueError, match="curvature"):
        checked_covariance(np.diag([1.0, -0.01]))
    with pytest.raises(ValueError, match="cap"):
        FieldDriftReference.fit(data, model, precision=np.eye(1), max_parameters=1)


def test_drift_blocks_change_fields_without_resetting_discrete_chain():
    from itertools import product

    from state_space_practice.multi_map_field_uncertainty import field_clocks

    data = ComparisonVisits(
        (np.ones((3, 1)),),
        (np.array([[0], [2], [1]]),),
        (np.ones((3, 1), bool),),
        0.1,
        np.array([0.0]),
        {"drift_clocks": [0.0, 1.0], "drift_blocks": [np.array([0, 1, 1])]},
    )
    weights = np.log(np.array([[[[1.0, 8.0]]], [[[3.0, 10.0]]]]))
    transition = np.array([[0.8, 0.2], [0.1, 0.9]])
    terms = []
    for states in product(range(2), repeat=3):
        probability = (
            0.5 * transition[states[0], states[1]] * transition[states[1], states[2]]
        )
        term = np.log(probability)
        for t in range(3):
            block = int(t > 0)
            term += poisson.logpmf(
                data.counts[0][t, 0], 0.1 * np.exp(weights[block, 0, 0, states[t]])
            )
        terms.append(term)
    assert_allclose(
        sequence_log_probability(data, weights, transition, [0.5, 0.5]),
        logsumexp(terms),
        atol=1e-12,
    )
    assert_array_equal(field_clocks(data), [0.0, 1.0])
    invalid = ComparisonVisits(
        data.design,
        data.counts,
        data.masks,
        data.dt,
        data.clocks,
        {"drift_clocks": [0.0, 1.0], "drift_blocks": [[0, 2, 2]]},
    )
    with pytest.raises(ValueError, match="in-range"):
        field_clocks(invalid)


def test_spatial_prior_coordinate_rotation_preserves_laplace_prediction():
    rng = np.random.default_rng(911)
    z = (rng.normal(size=(10, 2)),)
    y = (rng.poisson(0.4, size=(10, 2)),)
    m = (np.ones(y[0].shape, bool),)
    d = ComparisonVisits(z, y, m, 0.2, np.array([0.0]))
    rotate, _ = np.linalg.qr(rng.normal(size=(2, 2)))
    precision = np.array([[1.5, 0.3], [0.3, 0.7]])
    first_model = MultiMapPlaceFieldModel(1, 0.2, penalty=precision).fit(z[0], y[0])
    first = FieldDriftReference.fit(d, first_model, precision=precision)
    changed_d = ComparisonVisits((z[0] @ rotate,), y, m, 0.2, np.array([0.0]))
    changed_precision = rotate.T @ precision @ rotate
    changed_model = MultiMapPlaceFieldModel.from_parameters(
        np.einsum("bc,nck->nbk", rotate.T, np.asarray(first_model.weights_)),
        [[1]],
        [1],
        0.2,
        penalty=changed_precision,
    )
    changed = FieldDriftReference.fit(
        changed_d, changed_model, precision=changed_precision
    )
    covariance = (
        np.kron(np.eye(2), first.field_transform)
        @ first.posterior_covariance
        @ np.kron(np.eye(2), first.field_transform).T
    )
    rotated_covariance = (
        np.kron(np.eye(2), changed.field_transform)
        @ changed.posterior_covariance
        @ np.kron(np.eye(2), changed.field_transform).T
    )
    rotation = np.kron(np.eye(2), rotate)
    assert_allclose(covariance, rotation @ rotated_covariance @ rotation.T, atol=1e-7)


def test_masked_extreme_log_rate_has_finite_zero_derivatives():
    data = ComparisonVisits(
        (np.ones((1, 1)),),
        (np.array([[0.0, np.nan]]),),
        (np.array([[True, False]]),),
        0.1,
        np.array([0.0]),
    )

    def f(x):
        return sequence_log_probability(data, x.reshape(2, 1, 1), [[1.0]], [1.0])

    weights = jnp.array([0.0, 1000.0])
    assert_allclose(f(weights), -0.1)
    assert_allclose(jax.grad(f)(weights), [-0.1, 0.0])
    assert_allclose(jax.hessian(f)(weights), [[-0.1, 0.0], [0.0, 0.0]])


def test_inactive_structural_zero_map_still_accumulates_elapsed_drift():
    data = tiny_data()
    weights = np.ones((2, 1, 2))
    model = MultiMapPlaceFieldModel.from_parameters(weights, np.eye(2), [1.0, 0.0], 0.2)
    modes = np.zeros((*weights.shape, 1))
    modes[:, :, 1, 0] = 1
    ref = FieldDriftReference.fit(data, model, precision=np.eye(1), modes=modes, q=0.25)
    query = ComparisonVisits(
        (np.ones((1, 1)),),
        (np.zeros((1, 2)),),
        (np.ones((1, 2), bool),),
        0.2,
        np.array([6.0]),
    )
    draw = np.zeros(len(ref.posterior_mean) + 1)
    first = np.asarray(ref.query_weights(query, draw))
    draw[-1] = 1
    second = np.asarray(ref.query_weights(query, draw))
    assert_allclose(second[..., 0] - first[..., 0], 0)
    assert_allclose(second[..., 1] - first[..., 1], 1)


def test_end_to_end_training_and_future_integral_matches_scalar_quadrature():
    from scipy.integrate import quad
    from scipy.optimize import brentq

    train_y = np.tile([[1, 2], [0, 1], [1, 0], [1, 1]], (50, 1))
    data = ComparisonVisits(
        (np.ones((len(train_y), 1)),),
        (train_y,),
        (np.ones(train_y.shape, bool),),
        0.2,
        np.array([0.0]),
    )
    model = MultiMapPlaceFieldModel(1, 0.2, penalty=1.0).fit(data.design[0], train_y)
    ref = FieldDriftReference.fit(data, model, precision=np.eye(1))
    query_y = np.array([[0, 1], [1, 2], [0, 0]])
    query = ComparisonVisits(
        (np.ones((3, 1)),),
        (query_y,),
        (np.ones(query_y.shape, bool),),
        0.2,
        np.array([1.0]),
    )
    sy = train_y[:, 1].sum()
    exposure = len(train_y) * 0.2
    mode = brentq(lambda w: sy - exposure * np.exp(w) - w, -10, 10)
    h = 1 + exposure * np.exp(mode)

    def log_training(w):
        return sy * w - exposure * np.exp(w) - 0.5 * w**2

    offset = log_training(mode)
    lower, upper = mode - 12 / np.sqrt(h), mode + 12 / np.sqrt(h)
    normalizer = quad(
        lambda w: np.exp(log_training(w) - offset), lower, upper, epsabs=1e-12
    )[0]
    numerator = quad(
        lambda w: np.exp(
            log_training(w)
            - offset
            + poisson.logpmf(query_y[:, 1], 0.2 * np.exp(w)).sum()
        ),
        lower,
        upper,
        epsabs=1e-12,
    )[0]
    exact = np.log(numerator / normalizer)
    assert_allclose(ref.posterior_mean[1], mode, atol=1e-7)
    assert_allclose(ref.posterior_covariance[1, 1], 1 / h, atol=1e-9)
    prediction = ref.predict(query, (0,), (1,), draws=4096, seed=322)
    assert_allclose(
        prediction.log_likelihood, exact, atol=max(0.01, 4 * prediction.monte_carlo_se)
    )


def test_weak_training_prior_correction_removes_laplace_predictive_bias():
    from scipy.integrate import quad
    from scipy.optimize import brentq

    data = ComparisonVisits(
        (np.ones((2, 1)),),
        (np.zeros((2, 1)),),
        (np.ones((2, 1), bool),),
        1.0,
        np.array([0.0]),
    )
    model = MultiMapPlaceFieldModel(1, 1.0, penalty=0.1).fit(
        data.design[0], data.counts[0]
    )
    ref = FieldDriftReference.fit(data, model, precision=np.array([[0.1]]))
    query = ComparisonVisits(
        (np.ones((1, 1)),),
        (np.array([[4]]),),
        (np.ones((1, 1), bool),),
        1.0,
        np.array([1.0]),
    )
    mode = brentq(lambda w: -2 * np.exp(w) - 0.1 * w, -20, 0)

    def logp(w):
        return -2 * np.exp(w) - 0.05 * w**2

    offset = logp(mode)
    normalizer = quad(lambda w: np.exp(logp(w) - offset), -40, 10, epsabs=1e-13)[0]
    numerator = quad(
        lambda w: np.exp(logp(w) - offset + poisson.logpmf(4, np.exp(w))),
        -40,
        10,
        epsabs=1e-13,
    )[0]
    exact = np.log(numerator / normalizer)
    assert_allclose(exact, -6.836812, atol=1e-6)
    prediction = ref.predict(query, (), (0,), draws=8192, seed=430)
    assert prediction.resolved
    assert_allclose(
        prediction.log_likelihood, exact, atol=max(0.025, 4 * prediction.monte_carlo_se)
    )


def test_normalized_two_mode_proposal_matches_independent_integral():
    def likelihood(x):
        component = (
            -0.5 * ((x[0] - jnp.array([-3.0, 3.0])) / 0.4) ** 2
            - jnp.log(0.4)
            - 0.5 * np.log(2 * np.pi)
            - np.log(2)
        )
        return (
            jax.scipy.special.logsumexp(component)
            + 0.5 * x[0] ** 2
            + 0.5 * np.log(2 * np.pi)
        )

    result = gaussian_importance_integral(
        likelihood, 1, starts=(np.array([-3.0]), np.array([3.0])), draws=4096, seed=405
    )
    assert result.proposal_modes == 2
    assert_allclose(result.log_normalizer, 0.0, atol=max(0.02, 4 * result.relative_se))
    assert abs(result.mean[0]) < 0.15


def test_visit_subsets_keep_elapsed_blocks_and_reindex_together():
    data = tiny_data()
    metadata = {
        "drift_blocks": [np.array([0, 0, 1, 1]), np.array([2, 3, 3])],
        "drift_clocks": np.array([0.0, 1.0, 2.0, 3.0]),
    }
    blocked = ComparisonVisits(
        data.design, data.counts, data.masks, data.dt, data.clocks, metadata
    )
    subset = blocked.take_visits((1,))
    from state_space_practice.multi_map_field_uncertainty import field_clocks

    assert_array_equal(field_clocks(subset), [2.0, 3.0])
    assert_array_equal(subset.metadata["drift_blocks"][0], [0, 1, 1])


def test_ou_gain_has_exact_elapsed_variance_and_forgets_overnight_level():
    from state_space_practice.multi_map_field_uncertainty import propagate_deviations

    q, decay = 0.216, 1 / 3.0
    clocks = np.array([2.0, 86400.0])
    one = np.array([[1.0], [0.0]])
    values = np.asarray(propagate_deviations(one, clocks, q, decay, np.array([0.0])))
    expected = np.sqrt(q * (-np.expm1(-2 * decay * 2)) / (2 * decay))
    assert_allclose(values[0], expected)
    assert_allclose(values[1], 0, atol=1e-12)
    two = np.array([[0.0], [1.0]])
    second = np.asarray(propagate_deviations(two, clocks, q, decay, np.array([0.0])))
    assert_allclose(second[1], np.sqrt(q / (2 * decay)))
    random_walk = np.asarray(
        propagate_deviations(
            np.ones((2, 1)), np.array([2.0, 3.0]), 0.25, 0.0, np.array([0.0])
        )
    )
    assert_allclose(random_walk[:, 0], [np.sqrt(0.5), np.sqrt(0.5) + np.sqrt(0.75)])


def test_uncertain_state_average_is_conditioning_only_and_normalized():
    train_y = (
        np.tile([0.0, 0.0], (30, 1)),
        np.tile([2.0, 1.0], (30, 1)),
        np.tile([0.0, 0.0], (30, 1)),
        np.tile([2.0, 1.0], (30, 1)),
    )
    train = ComparisonVisits(
        tuple(np.ones((30, 1)) for _ in train_y),
        train_y,
        tuple(np.ones(y.shape, bool) for y in train_y),
        0.2,
        np.arange(4, dtype=float),
    )
    warm = MultiMapPlaceFieldModel.from_parameters(
        np.log([[[0.2, 10.0]], [[0.3, 5.0]]]),
        [[0.97, 0.03], [0.03, 0.97]],
        [0.5, 0.5],
        0.2,
    )
    ref = FieldDriftReference.fit(train, warm, precision=np.array([[0.5]]))
    query = ComparisonVisits(
        (np.ones((3, 1)),),
        (np.array([[0.0, 1.0], [2.0, 0.0], [1.0, 1.0]]),),
        (np.ones((3, 2), bool),),
        0.2,
        np.array([4.0]),
    )
    first = ref.predict(
        query, (0,), (1,), draws=256, seed=501, collect_state_probabilities=True
    )
    changed = ComparisonVisits(
        query.design,
        (np.array([[0.0, 4.0], [2.0, 3.0], [1.0, 2.0]]),),
        query.masks,
        0.2,
        query.clocks,
    )
    second = ref.predict(
        changed, (0,), (1,), draws=256, seed=501, collect_state_probabilities=True
    )
    assert_array_equal(
        first.conditioning_probabilities[0], second.conditioning_probabilities[0]
    )
    assert_allclose(first.conditioning_probabilities[0].sum(1), 1.0, atol=1e-12)
    assert first.conditioning_probabilities[0].shape == (3, 2)
    assert first.log_likelihood != second.log_likelihood


def test_extreme_posterior_weights_remain_available_for_joint_log_scores():
    # Two equally sized half-prior regions: after training, positive draws have
    # e^-2000 mass. Query data reverse the preference by e^3000. Floating weights
    # underflow, but the predictive probability is analytically e^-2000.
    estimate = gaussian_importance_integral(
        lambda x: jnp.where(x[0] >= 0, -2000.0, 0.0), 1, draws=4096, seed=2004
    )
    log_query = np.where(estimate.samples[:, 0] >= 0, 0.0, -3000.0)
    score = logsumexp(estimate.log_normalized_weights + log_query)
    assert abs(score + 2000) < 0.2
    positive = estimate.samples[:, 0] >= 0
    assert np.all(estimate.normalized_weights[positive] == 0)
    assert np.isfinite(estimate.log_normalized_weights[positive]).all()


def test_parallel_whole_visit_density_gradient_hessian_and_zero_edges():
    from dataclasses import replace

    data = tiny_data()
    parallel = replace(
        data, metadata=data.metadata | dict(field_probability_algorithm="parallel")
    )
    w = jnp.log(jnp.array([[[1.0, 4.0]], [[2.0, 8.0]]]))
    for transition in (jnp.array([[0.9, 0.1], [0.2, 0.8]]), jnp.eye(2)):
        for pi in (jnp.array([0.4, 0.6]), jnp.array([1.0, 0.0])):

            def sequential(x, transition=transition, pi=pi):
                return sequence_log_probability(
                    data, x.reshape(w.shape), transition, pi
                )

            def concurrent(x, transition=transition, pi=pi):
                return sequence_log_probability(
                    parallel, x.reshape(w.shape), transition, pi
                )

            x = w.ravel()
            assert_allclose(concurrent(x), sequential(x), atol=1e-12)
            assert_allclose(
                jax.grad(concurrent)(x), jax.grad(sequential)(x), atol=1e-12
            )
            assert_allclose(
                jax.hessian(concurrent)(x), jax.hessian(sequential)(x), atol=1e-11
            )


def _panel_scores(reference, query, u, panel):
    """NumPy forward-algorithm log-likelihoods of query visits for latents (G, D)."""
    size = len(reference.posterior_mean)
    latents = np.c_[np.zeros((len(u), size)), u]
    fields = np.asarray(
        jax.vmap(lambda x: reference.query_weights(query, x))(jnp.asarray(latents))
    )
    log_transition = np.log(np.asarray(reference.model.transition_matrix_))
    initial = np.asarray(reference.model.init_map_prob_)
    total = np.zeros(len(u))
    for v, (z, y, m) in enumerate(
        zip(query.design, query.counts, query.masks, strict=True)
    ):
        rate = query.dt * np.exp(np.einsum("tb,gnbk->gtnk", z, fields[:, v]))
        mask = (m & np.isin(np.arange(m.shape[1]), panel)[None])[..., None]
        emission = np.where(mask, poisson.logpmf(y[..., None], rate), 0).sum(2)
        log_alpha = np.log(initial) + emission[:, 0]
        for t in range(1, emission.shape[1]):
            log_alpha = (
                logsumexp(log_alpha[..., None] + log_transition, axis=1)
                + emission[:, t]
            )
        total += logsumexp(log_alpha, axis=1)
    return total


def _panel_score(reference, query, u, panel):
    return float(_panel_scores(reference, query, np.asarray(u)[None], panel)[0])


def _laplace_oracle(reference, query, panel):
    """Laplace log evidence from a scipy mode and finite-difference Hessian."""
    n_future = reference.modes.shape[-1] * len(query.clocks)
    if not n_future:
        return _panel_score(reference, query, np.zeros(0), panel), np.zeros(0)
    h, eye = 1e-4, np.eye(n_future)

    def f(w):
        points = np.atleast_2d(w)
        return 0.5 * np.sum(points**2, 1) - _panel_scores(
            reference, query, points, panel
        )

    def value_and_gradient(w):
        values = f(np.r_[w[None], w + h * eye, w - h * eye])
        return values[0], (values[1 : n_future + 1] - values[n_future + 1 :]) / (2 * h)

    w = minimize(value_and_gradient, np.zeros(n_future), jac=True, method="BFGS").x
    signs = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    corners = np.array(
        [
            [w + a * h * eye[i] + b * h * eye[j] for a, b in signs]
            for i in range(n_future)
            for j in range(n_future)
        ]
    )
    values = f(corners.reshape(-1, n_future)).reshape(n_future, n_future, 4)
    hessian = (values[..., 0] - values[..., 1] - values[..., 2] + values[..., 3]) / (
        4 * h * h
    )
    return -float(f(w)[0]) - 0.5 * np.linalg.slogdet(hessian)[1], w


@pytest.mark.parametrize("k,q", [(1, 0.0), (2, 0.0), (1, 0.3), (2, 0.3)])
def test_frozen_field_prediction_matches_independent_laplace(k, q):
    reference, query = _runtime_reference(k, q)
    prediction = reference.predict_frozen_fields(query, (0,), (1,))
    joint, _ = _laplace_oracle(reference, query, (0, 1))
    conditioning, mode = _laplace_oracle(reference, query, (0,))
    assert prediction.converged
    assert len(prediction.conditioning_innovations) == (2 if q else 0)
    assert_allclose(prediction.conditioning_innovations, mode, atol=1e-5)
    assert_allclose(prediction.log_likelihood, joint - conditioning, atol=1e-6)
    assert prediction.observed_target_entries == sum(len(y) for y in query.counts)
    if q:
        assert np.max(np.abs(prediction.conditioning_innovations)) > 1e-4


def test_frozen_field_drift_laplace_tracks_quadrature():
    reference, query = _runtime_reference(2, 0.3)
    nodes, weights = hermgauss(30)
    u = np.sqrt(2) * np.stack(np.meshgrid(nodes, nodes, indexing="ij"), -1).reshape(
        -1, 2
    )
    log_w = np.log(np.outer(weights, weights).ravel() / np.pi)

    def log_evidence(panel):
        return logsumexp(log_w + _panel_scores(reference, query, u, panel))

    exact = log_evidence((0, 1)) - log_evidence((0,))
    prediction = reference.predict_frozen_fields(query, (0,), (1,))
    assert_allclose(prediction.log_likelihood, exact, atol=1e-3)


def test_frozen_field_drift_mode_never_reads_the_target_panel():
    reference, query = _runtime_reference(2, 0.3)
    changed = ComparisonVisits(
        query.design,
        tuple(np.c_[y[:, 0], y[:, 1] + 3] for y in query.counts),
        query.masks,
        query.dt,
        query.clocks,
        query.metadata,
    )
    first = reference.predict_frozen_fields(query, (0,), (1,))
    second = reference.predict_frozen_fields(changed, (0,), (1,))
    assert_array_equal(first.conditioning_innovations, second.conditioning_innovations)
    assert first.log_likelihood != second.log_likelihood


def test_laplace_evidence_reaches_mode_from_indefinite_start():
    # Separable double well, tilted: the Hessian at zero is -2 I.
    def objective(u):
        return jnp.sum(u**4 / 4 - u**2 + 0.5 * u)

    log_mass, mode, converged = laplace_log_evidence(objective, 2)
    roots = np.roots([1, 0, -2, 0.5])
    expected = roots.real[np.argmin(roots.real)]  # first-order condition
    assert converged
    assert_allclose(mode, expected, atol=1e-10)
    curvature = 3 * expected**2 - 2
    assert_allclose(
        log_mass,
        -2 * (expected**4 / 4 - expected**2 + 0.5 * expected) - np.log(curvature),
        rtol=1e-8,
    )


def test_laplace_evidence_reports_failure_without_a_mode():
    log_mass, _, converged = laplace_log_evidence(
        lambda u: -jnp.sum(u**2) + 0.1 * jnp.sum(u), 2, max_iter=20
    )
    assert not converged
    assert np.isnan(log_mass)


def test_curvature_free_fit_keeps_mode_and_frozen_field_scores():
    from dataclasses import replace

    train = tiny_data()
    static = MultiMapPlaceFieldModel(1, train.dt, penalty=np.eye(1)).fit(
        *train.dense_fit_inputs()[:2], obs_mask=train.dense_fit_inputs()[2]
    )
    kwargs = dict(precision=np.eye(1), modes=np.ones((2, 1, 1, 1)), q=0.3)
    full = FieldDriftReference.fit(train, static, **kwargs)
    light = FieldDriftReference.fit(train, static, curvature=False, **kwargs)
    assert light.posterior_covariance is None
    assert_allclose(light.posterior_mean, full.posterior_mean, atol=1e-5)
    query = replace(tiny_data(), clocks=np.array([5.0, 8.0]))
    expected = full.predict_frozen_fields(query, (0,), (1,))
    # The training covariance never enters the frozen-field score.
    assert (
        replace(full, posterior_covariance=None)
        .predict_frozen_fields(query, (0,), (1,))
        .log_likelihood
        == expected.log_likelihood
    )
    assert_allclose(
        light.predict_frozen_fields(query, (0,), (1,)).log_likelihood,
        expected.log_likelihood,
        atol=1e-5,
    )
    with pytest.raises(ValueError, match="curvature=True"):
        light.predict(query, (0,), (1,), draws=16)


def test_training_hessian_vector_product_matches_dense_hessian(monkeypatch):
    from state_space_practice import multi_map_field_uncertainty as module

    captured = {}
    original = module._mode_value_grad

    def spy(x, *arguments, **flags):
        captured.update(arguments=arguments, flags=flags)
        return original(x, *arguments, **flags)

    train = tiny_data()
    static = MultiMapPlaceFieldModel(2, train.dt, penalty=np.eye(1)).fit(
        *train.dense_fit_inputs()[:2], obs_mask=train.dense_fit_inputs()[2]
    )
    monkeypatch.setattr(module, "_mode_value_grad", spy)
    FieldDriftReference.fit(
        train,
        static,
        precision=np.eye(1),
        modes=np.ones((2, 1, 2, 1)),
        q=0.3,
        curvature=False,
    )
    arguments, flags = captured["arguments"], captured["flags"]
    rng = np.random.default_rng(5)
    x, v = rng.normal(size=(2, 5)) * 0.3
    dense = np.asarray(module._mode_hessian(jnp.asarray(x), *arguments, **flags))
    product = module._mode_hessian_vector(
        jnp.asarray(x), jnp.asarray(v), *arguments, **flags
    )
    assert_allclose(product, dense @ v, rtol=1e-10, atol=1e-12)
