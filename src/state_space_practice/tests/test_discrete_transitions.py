"""Independent numerical checks for covariate-dependent HMM transitions."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from state_space_practice.contingency_belief import (
    compute_input_output_transition_matrix,
)
from state_space_practice.discrete_transitions import (
    centered_softmax_inverse,
    maximize_transition_coefficients,
    relabel_transition_weights,
    resolve_scan_transitions,
    transition_matrix_stack,
    validate_transition_inputs,
)
from state_space_practice.utils import hmm_viterbi


@pytest.fixture
def transition_problem():
    rng = np.random.default_rng(42)
    z = rng.dirichlet(np.ones(3), size=3)
    u = rng.normal(size=(9, 2))
    g = rng.normal(size=(2, 3, 2))
    return z, u, g


def test_stack_matches_independent_softmax_and_legacy_io_helper(transition_problem):
    z, u, g = transition_problem
    stack = np.asarray(transition_matrix_stack(z, u, g))
    np.testing.assert_array_equal(stack[0], z)
    np.testing.assert_allclose(stack.sum(2), 1, atol=1e-12)
    assert np.ptp(stack[1:, 0, 0]) > 0.1
    eta = np.log(z[:, :-1]) - np.log(z[:, -1:])
    for t in range(1, len(u)):
        logits = np.column_stack([eta + np.einsum("f,fij->ij", u[t], g), np.zeros(3)])
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        np.testing.assert_allclose(stack[t], probs, atol=1e-12)
        np.testing.assert_allclose(
            stack[t],
            compute_input_output_transition_matrix(eta, np.moveaxis(g, 0, -1), u[t]),
            atol=1e-12,
        )


def test_ignored_covariate_and_single_state_are_exact(transition_problem):
    z, u, g = transition_problem
    original = transition_matrix_stack(z, u, g)
    u[0] = 1e100
    np.testing.assert_array_equal(transition_matrix_stack(z, u, g), original)
    np.testing.assert_array_equal(transition_matrix_stack(z, u[:1], g), z[None])
    np.testing.assert_array_equal(
        transition_matrix_stack(np.ones((1, 1)), u, np.empty((2, 1, 0))),
        np.ones((9, 1, 1)),
    )


def test_zero_weights_preserve_very_small_positive_probabilities():
    z = np.array([[1e-15, 1 - 1e-15], [0.4, 0.6]])
    stack = transition_matrix_stack(z, np.ones((5, 1)), np.zeros((1, 2, 1)))
    np.testing.assert_allclose(
        stack, np.broadcast_to(z, (5, 2, 2)), rtol=1e-12, atol=1e-20
    )


def test_fixed_scan_keeps_baseline_identity(transition_problem):
    z, _, _ = transition_problem
    baseline = jnp.asarray(z)
    edges, rule = resolve_scan_transitions(baseline, None, None, 8)
    assert edges is None
    assert rule(None, jnp.zeros((1, 3))) is baseline
    assert transition_matrix_stack(baseline) is None


@pytest.mark.parametrize(
    "case",
    [
        "unpaired_u",
        "unpaired_g",
        "length",
        "vector",
        "features",
        "nan_u",
        "nan_g",
        "zero",
    ],
)
def test_validation_rejects_bad_inputs(transition_problem, case):
    z, u, g = transition_problem
    if case == "unpaired_u":
        g = None
    elif case == "unpaired_g":
        u = None
    elif case == "length":
        u = u[:-1]
    elif case == "vector":
        u = u[:, 0]
    elif case == "features":
        g = g[:1]
    elif case == "nan_u":
        u[3, 0] = np.nan
    elif case == "nan_g":
        g[0, 1, 1] = np.nan
    else:
        z = np.eye(3)
    with pytest.raises(ValueError):
        validate_transition_inputs(z, u, g, 9)


def test_traced_stack_has_finite_nonzero_gradient(transition_problem):
    z, u, g = transition_problem
    gradient = jax.jit(
        jax.grad(lambda coef: transition_matrix_stack(z, u, coef)[3, 0, 1])
    )(g)
    assert np.isfinite(gradient).all()
    assert np.linalg.norm(gradient) > 0.01


def test_relabeling_rebases_reference_category(transition_problem):
    z, u, g = transition_problem
    perm = np.array([2, 0, 1])
    old = np.asarray(transition_matrix_stack(z, u, g))
    new = transition_matrix_stack(
        z[perm][:, perm], u, relabel_transition_weights(g, perm)
    )
    np.testing.assert_allclose(new, old[:, perm][:, :, perm], atol=1e-12)


def test_intercept_update_equals_count_map_with_pseudocounts():
    rng = np.random.default_rng(8)
    xi = rng.dirichlet(np.ones(4), size=30).reshape(30, 2, 2)
    z = np.array([[0.8, 0.2], [0.3, 0.7]])
    alpha = np.ones((2, 2)) + 5 * np.eye(2)
    updated, g, _ = maximize_transition_coefficients(xi, z, transition_prior=alpha)
    counts = xi.sum(0) + alpha - 1
    expected = counts / counts.sum(1, keepdims=True)
    np.testing.assert_allclose(updated, expected, atol=1e-7)
    assert np.linalg.norm(expected - xi.sum(0) / xi.sum((0, 2))[:, None]) > 0.05
    assert g is None


def test_covariate_m_step_matches_scipy_with_same_unaveraged_objective():
    rng = np.random.default_rng(22)
    u = rng.normal(size=(121, 2))
    z = np.array([[0.8, 0.2], [0.3, 0.7]])
    g = rng.normal(size=(2, 2, 1)) * 0.3
    xi = rng.dirichlet(np.ones(4), size=120).reshape(120, 2, 2)
    # A planted effect in expected pair counts provides a nontrivial optimum.
    logits = 0.8 * u[1:, 0]
    p = 1 / (1 + np.exp(-logits))
    xi[:, 0, :] = 0.55 * np.column_stack([p, 1 - p])
    xi[:, 1, :] = 0.45 * np.column_stack([1 - p, p])
    alpha = np.ones((2, 2)) + 2 * np.eye(2)
    l2 = 0.002
    new_z, new_g, _ = maximize_transition_coefficients(
        xi, z, u, g, transition_prior=alpha, l2_penalty=l2
    )
    design = np.column_stack([np.ones(120), u[1:]])
    for row in range(2):

        def objective(c, row=row):
            logits = np.column_stack([design @ c, np.zeros(120)])
            logp = logits - np.logaddexp(logits[:, :1], logits[:, 1:])
            return (
                -np.sum(xi[:, row] * logp)
                - np.sum((alpha[row] - 1) * logp.mean(0))
                + 120 * l2 * np.sum(c[1:] ** 2)
            )

        independent = minimize(
            objective, np.zeros(3), method="BFGS", options={"gtol": 1e-8}
        )
        fitted = np.r_[
            np.asarray(centered_softmax_inverse(new_z))[row, 0],
            np.asarray(new_g)[:, row, 0],
        ]
        np.testing.assert_allclose(fitted, independent.x, atol=2e-6)
        assert abs(fitted[1]) > 0.5


def test_low_occupancy_and_no_edges_keep_parameters(caplog):
    z = np.array([[0.8, 0.2], [0.3, 0.7]])
    xi = np.tile(np.array([[0.3, 0.69999], [0.000005, 0.000005]]), (12, 1, 1))
    new_z, _, _ = maximize_transition_coefficients(xi, z)
    np.testing.assert_allclose(new_z[1], z[1], atol=1e-15)
    assert abs(new_z[0, 0] - z[0, 0]) > 0.1
    assert "maximize_transition_coefficients" in caplog.text
    unchanged, _, _ = maximize_transition_coefficients(np.empty((0, 2, 2)), z)
    np.testing.assert_array_equal(unchanged, z)


def test_intercept_only_update_preserves_structural_zeros():
    z = np.eye(2)
    xi = np.tile(np.diag([0.5, 0.5]), (10, 1, 1))
    updated, _, _ = maximize_transition_coefficients(xi, z)
    np.testing.assert_array_equal(updated, z)


@pytest.mark.parametrize("t", [1, 6])
def test_viterbi_stack_matches_enumeration_and_ignores_row_zero(t):
    rng = np.random.default_rng(6)
    pi = np.array([0.7, 0.3])
    stack = rng.dirichlet(np.ones(2), size=(t, 2))
    emissions = rng.normal(size=(t, 2))
    paths = np.asarray(list(product(range(2), repeat=t)))
    scores = [
        np.log(pi[path[0]])
        + sum(emissions[n, s] for n, s in enumerate(path))
        + sum(np.log(stack[n, path[n - 1], path[n]]) for n in range(1, t))
        for path in paths
    ]
    expected = paths[np.argmax(scores)]
    np.testing.assert_array_equal(hmm_viterbi(pi, stack, emissions), expected)
    stack[0] = [[1, 0], [0, 1]]
    np.testing.assert_array_equal(hmm_viterbi(pi, stack, emissions), expected)
    with pytest.raises(ValueError, match="ignored row zero"):
        hmm_viterbi(pi, stack[1:], emissions)


def test_viterbi_repeated_stack_is_bit_identical_to_static():
    z = np.array([[0.91, 0.09], [0.24, 0.76]])
    emission = np.random.default_rng(1).normal(size=(8, 2))
    pi = np.array([0.8, 0.2])
    np.testing.assert_array_equal(
        hmm_viterbi(pi, z, emission), hmm_viterbi(pi, np.tile(z, (8, 1, 1)), emission)
    )


def test_low_occupancy_warning_names_the_transition_gate(caplog):
    xi = np.zeros((10, 2, 2))
    xi[:, 0, 0] = 1.0
    maximize_transition_coefficients(xi, np.array([[0.9, 0.1], [0.2, 0.8]]))
    assert "transition design columns + 1" in caplog.text
    assert "n_cont_states" not in caplog.text
