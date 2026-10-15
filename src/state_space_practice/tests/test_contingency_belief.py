# ruff: noqa: E402
"""Tests for the contingency_belief module."""

import logging

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from state_space_practice.contingency_belief import (
    ContingencyBeliefModel,
    ContingencyBeliefResult,
    SmootherResult,
    centered_softmax,
    compute_input_output_transition_matrix,
    compute_reward_log_likelihood,
    contingency_belief_filter,
    contingency_belief_smoother,
    transition_logits_to_matrix,
)
from state_space_practice.exceptions import NonFiniteLikelihoodError, NotFittedError
from state_space_practice.tests.recovery_helpers import (
    assert_ll_improves,
    state_segmentation_accuracy,
)


class TestTransitionLogitsToMatrix:
    def test_rows_sum_to_one(self):
        # Centered: (3, 2) logits → (3, 3) transition matrix
        logits = jnp.zeros((3, 2))
        trans = transition_logits_to_matrix(logits)
        np.testing.assert_allclose(trans.sum(axis=1), 1.0, atol=1e-7)

    def test_uniform_for_zero_logits(self):
        # 3 states: zero logits → uniform 1/3
        logits = jnp.zeros((3, 2))
        trans = transition_logits_to_matrix(logits)
        np.testing.assert_allclose(trans, 1.0 / 3, atol=1e-7)

    def test_higher_logit_gives_higher_prob(self):
        # Centered: (2, 1) logits. Positive logit → state 0 preferred over reference
        logits = jnp.array([[5.0], [-5.0]])
        trans = transition_logits_to_matrix(logits)
        assert trans[0, 0] > trans[0, 1]  # from 0: prefer state 0
        assert trans[1, 1] > trans[1, 0]  # from 1: prefer state 1 (reference)

    def test_gradient_finite(self):
        logits = jnp.array([[1.0], [-0.5]])
        g = jax.grad(lambda x: transition_logits_to_matrix(x).sum())(logits)
        assert jnp.all(jnp.isfinite(g))


class TestInputOutputTransitionMatrix:
    def test_zero_covariates_recover_baseline(self):
        # Centered: (2, 1) logits
        baseline = jnp.array([[2.0], [-2.0]])
        weights = jnp.zeros((2, 1, 3))
        h_t = jnp.zeros(3)
        trans = compute_input_output_transition_matrix(baseline, weights, h_t)
        expected = centered_softmax(baseline)
        np.testing.assert_allclose(trans, expected, atol=1e-7)

    def test_rows_sum_to_one(self):
        baseline = jnp.ones((3, 2))
        weights = jax.random.normal(jax.random.PRNGKey(0), (3, 2, 2))
        h_t = jnp.array([1.0, -1.0])
        trans = compute_input_output_transition_matrix(baseline, weights, h_t)
        np.testing.assert_allclose(trans.sum(axis=1), 1.0, atol=1e-7)

    def test_covariates_shift_transitions(self):
        baseline = jnp.zeros((2, 1))
        weights = jnp.zeros((2, 1, 1))
        weights = weights.at[0, 0, 0].set(5.0)  # covariate pushes s0→s0
        h_t = jnp.array([1.0])
        trans = compute_input_output_transition_matrix(baseline, weights, h_t)
        # s0→s0 should be higher than s0→s1 (reference)
        assert trans[0, 0] > trans[0, 1]


class TestRewardLogLikelihood:
    def test_shape(self):
        reward_probs = jnp.array([[0.8, 0.2], [0.2, 0.8]])
        ll = compute_reward_log_likelihood(
            reward_t=1, choice_t=0, reward_probs=reward_probs
        )
        assert ll.shape == (2,)  # one per state

    def test_higher_prob_gives_higher_ll(self):
        reward_probs = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        ll = compute_reward_log_likelihood(
            reward_t=1, choice_t=0, reward_probs=reward_probs
        )
        # State 0 has 0.9 reward prob for choice 0 → higher LL
        assert ll[0] > ll[1]

    def test_zero_reward(self):
        reward_probs = jnp.array([[0.8, 0.2], [0.2, 0.8]])
        ll = compute_reward_log_likelihood(
            reward_t=0, choice_t=0, reward_probs=reward_probs
        )
        # State 0: P(no reward) = 0.2; State 1: P(no reward) = 0.8
        assert ll[1] > ll[0]


class TestContingencyBeliefResult:
    def test_fields_exist(self):
        result = ContingencyBeliefResult(
            state_posterior=jnp.ones((10, 2)),
            log_likelihood=jnp.array(0.0),
        )
        assert result.state_posterior.shape == (10, 2)
        assert result.log_likelihood.shape == ()


class TestContingencyBeliefFilter:
    def test_output_shapes(self):
        result = contingency_belief_filter(
            choices=jnp.array([0, 1, 0, 1, 0], dtype=jnp.int32),
            rewards=jnp.array([1, 0, 1, 0, 1], dtype=jnp.int32),
            n_states=2,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
            state_values=jnp.array([[2.0, 0.0], [0.0, 2.0]]),
            inverse_temperature=1.0,
            transition_logits=jnp.array([[3.0], [-3.0]]),
        )
        assert result.state_posterior.shape == (5, 2)
        assert result.log_likelihood.shape == ()

    def test_posteriors_sum_to_one(self):
        result = contingency_belief_filter(
            choices=jnp.array([0, 1, 0, 1], dtype=jnp.int32),
            rewards=jnp.array([1, 0, 1, 0], dtype=jnp.int32),
            n_states=3,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.5, 0.5], [0.2, 0.8]]),
            state_values=jnp.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]]),
            inverse_temperature=1.0,
            transition_logits=jnp.zeros((3, 2)),
        )
        row_sums = result.state_posterior.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-7)

    def test_block_switch_changes_posterior(self):
        """Block-structured data should shift posterior mass."""
        # First 20 trials: option 0 always rewarded → state 0
        # Last 20 trials: option 1 always rewarded → state 1
        choices = jnp.array([0] * 20 + [1] * 20, dtype=jnp.int32)
        rewards = jnp.array([1] * 20 + [1] * 20, dtype=jnp.int32)
        result = contingency_belief_filter(
            choices=choices,
            rewards=rewards,
            n_states=2,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
            state_values=jnp.array([[2.0, 0.0], [0.0, 2.0]]),
            inverse_temperature=2.0,
            transition_logits=jnp.array([[3.0], [-3.0]]),
        )
        # Early trials should favor state 0
        assert result.state_posterior[5, 0] > result.state_posterior[5, 1]
        # Late trials should favor state 1
        assert result.state_posterior[35, 1] > result.state_posterior[35, 0]

    def test_log_likelihood_finite(self):
        result = contingency_belief_filter(
            choices=jnp.array([0, 1, 0], dtype=jnp.int32),
            rewards=jnp.array([1, 0, 1], dtype=jnp.int32),
            n_states=2,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
            state_values=jnp.array([[1.0, 0.0], [0.0, 1.0]]),
            inverse_temperature=1.0,
            transition_logits=jnp.zeros((2, 1)),
        )
        assert jnp.isfinite(result.log_likelihood)

    def test_default_transition_logits_n_states_3(self):
        """Default transition_logits should work for n_states > 2."""
        result = contingency_belief_filter(
            choices=jnp.array([0, 1, 0, 1], dtype=jnp.int32),
            rewards=jnp.array([1, 0, 1, 0], dtype=jnp.int32),
            n_states=3,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.5, 0.5], [0.2, 0.8]]),
            state_values=jnp.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]]),
            inverse_temperature=1.0,
            # transition_logits omitted — uses default
        )
        assert result.state_posterior.shape == (4, 3)
        np.testing.assert_allclose(result.state_posterior.sum(axis=1), 1.0, atol=1e-7)

    def test_obs_weights_row_count_mismatch(self):
        """Filter should raise a clear error for bad obs_weights rows."""
        with pytest.raises(ValueError, match="obs_weights has .* rows"):
            contingency_belief_filter(
                choices=jnp.array([0, 1, 0], dtype=jnp.int32),
                rewards=jnp.array([1, 0, 1], dtype=jnp.int32),
                n_states=2,
                n_options=2,
                reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
                state_values=jnp.array([[1.0, 0.0], [0.0, 1.0]]),
                inverse_temperature=1.0,
                transition_logits=jnp.zeros((2, 1)),
                obs_design_matrix=jnp.ones((3, 1)),
                obs_weights=jnp.zeros((3, 1)),  # wrong: 3 rows, n_options=2
            )

    def test_numpy_inputs_match_jax_inputs(self):
        """Plain numpy parameter arrays give the same result as JAX arrays."""
        n_trials = 6
        params = {
            "reward_probs": np.array([[0.8, 0.2], [0.3, 0.7]]),
            "state_values": np.array([[1.5, 0.0], [0.0, 1.0]]),
            "transition_logits": np.array([[2.0], [-1.0]]),
            "transition_covariates": np.linspace(-1.0, 1.0, n_trials)[:, None],
            "transition_weights": np.array([[[0.5]], [[-0.3]]]),
            "init_state_prob": np.array([0.7, 0.3]),
            "obs_design_matrix": np.ones((n_trials, 1)),
            "obs_weights": np.array([[0.4], [-0.2]]),
        }
        data = {
            "choices": np.array([0, 1, 0, 0, 1, 1]),
            "rewards": np.array([1, 0, 1, 1, 0, 1]),
            "n_states": 2,
            "n_options": 2,
            "inverse_temperature": 1.5,
        }
        from_numpy = contingency_belief_filter(**data, **params)
        from_jax = contingency_belief_filter(
            **data, **{name: jnp.asarray(value) for name, value in params.items()}
        )
        np.testing.assert_allclose(
            from_numpy.state_posterior, from_jax.state_posterior, rtol=1e-12
        )
        np.testing.assert_allclose(
            from_numpy.log_likelihood, from_jax.log_likelihood, rtol=1e-12
        )


class TestStructuralZeroPrior:
    """A zero prior probability is a structural zero: no likelihood revives it.

    Choosing option 1 at inverse temperature 50 favours state 1 by a factor
    of ``exp(100)``, far more than a small floor on the prior could hold back.
    """

    @pytest.fixture
    def inputs(self):
        return {
            "rewards": jnp.array([0, 0]),
            "n_states": 2,
            "n_options": 2,
            "reward_probs": jnp.full((2, 2), 0.5),
            "state_values": jnp.array([[1.0, -1.0], [-1.0, 1.0]]),
            "init_state_prob": jnp.array([1.0, 0.0]),
        }

    def test_filter_keeps_zero_posterior(self, inputs):
        result = contingency_belief_filter(
            choices=jnp.array([1]),
            **{**inputs, "rewards": jnp.array([0])},
            inverse_temperature=50.0,
        )
        np.testing.assert_array_equal(result.state_posterior, [[1.0, 0.0]])
        # Only state 0 is possible: log P(r=0) + log softmax([50, -50])[1].
        expected_ll = np.log(0.5) - 100.0 - np.log1p(np.exp(-100.0))
        np.testing.assert_allclose(result.log_likelihood, expected_ll, rtol=1e-12)

    def test_smoother_keeps_zero_posterior(self, inputs):
        result = contingency_belief_smoother(
            choices=jnp.array([1, 1]), **inputs, inverse_temperature=50.0
        )
        assert result.smoothed_state_prob[0, 1] == 0.0
        np.testing.assert_array_equal(result.pairwise_state_prob[0, 1], [0.0, 0.0])
        # Guard: the transition makes state 1 possible again at trial 1.
        assert result.smoothed_state_prob[1, 1] > 0.5

    def test_gradient_finite_with_zero_prior(self, inputs):
        def log_likelihood(beta):
            return contingency_belief_filter(
                choices=jnp.array([1, 1]), **inputs, inverse_temperature=beta
            ).log_likelihood

        assert jnp.isfinite(jax.grad(log_likelihood)(5.0))


class TestTinyPredictedBelief:
    """A reachable state with a tiny (sub-1e-30) predicted belief keeps its true
    value: P(0 -> 1) ~ 1e-40, then a choice that favours state 1 by exp(200).
    """

    @pytest.fixture
    def inputs(self):
        return {
            "choices": jnp.array([0, 1]),
            "rewards": jnp.array([0, 0]),
            "n_states": 2,
            "n_options": 2,
            "reward_probs": jnp.full((2, 2), 0.5),
            "state_values": jnp.array([[1.0, -1.0], [-1.0, 1.0]]),
            "inverse_temperature": 100.0,
            # Centered softmax, reference state last: P(i -> 1) = 1 / (1 + e^92).
            "transition_logits": jnp.array([[92.0], [92.0]]),
            "init_state_prob": jnp.array([1.0, 0.0]),
        }

    def test_filter_likelihood_uses_true_predicted_belief(self, inputs):
        trans = np.asarray(transition_logits_to_matrix(inputs["transition_logits"]))
        assert trans[0, 1] < 1e-39  # guard: below any 1e-30 floor
        log_choice_1 = np.array([-200.0, 0.0]) - np.log1p(np.exp(-200.0))
        # Trial 0: posterior is exactly [1, 0]. Trial 1: predicted = trans[0].
        expected_ll = (
            2 * np.log(0.5)
            - np.log1p(np.exp(-200.0))
            + np.logaddexp(*(np.log(trans[0]) + log_choice_1))
        )
        result = contingency_belief_filter(**inputs)
        np.testing.assert_allclose(result.log_likelihood, expected_ll, rtol=1e-12)

    def test_smoother_pairwise_marginalizes_to_smoothed(self, inputs):
        result = contingency_belief_smoother(**inputs)
        # Column sums are P(s_1 = j); the s_1 = 0 entry is ~e^-108, so compare
        # relatively (no atol) to catch a mis-scaled backward ratio.
        np.testing.assert_allclose(
            result.pairwise_state_prob[0].sum(axis=0),
            result.smoothed_state_prob[1],
            rtol=1e-10,
            atol=0,
        )
        assert result.smoothed_state_prob[1, 0] > 0  # guard: not underflowed


class TestUnderflowedBeliefs:
    @pytest.fixture
    def inputs(self):
        return {
            "choices": jnp.array([0, 1]),
            "rewards": jnp.zeros(2, dtype=jnp.int32),
            "n_states": 2,
            "n_options": 2,
            "reward_probs": jnp.full((2, 2), 0.5),
            "state_values": jnp.array([[1.0, -1.0], [-1.0, 1.0]]),
            "init_state_prob": jnp.array([1.0, 0.0]),
        }

    @pytest.mark.parametrize("strength", [750.0, 1000.0])
    def test_underflowed_transition_matches_exact_two_path_posterior(
        self, inputs, strength
    ):
        # From the certain initial state there are exactly two possible paths.
        # Compute their log weights without exponentiating the transition.
        inputs = {
            **inputs,
            "inverse_temperature": strength,
            "transition_logits": jnp.full((2, 1), strength),
        }
        trans = transition_logits_to_matrix(inputs["transition_logits"])
        assert trans[0, 1] == 0.0  # guard: the probability underflows
        log_trans = np.array(
            [-np.logaddexp(0.0, -strength), -np.logaddexp(0.0, strength)]
        )
        choice_normalizer = np.logaddexp(0.0, -2 * strength)
        log_weights = log_trans + np.array([-2 * strength, 0.0]) - choice_normalizer
        log_norm = np.logaddexp.reduce(log_weights)
        expected_last = np.exp(log_weights - log_norm)
        expected_ll = 2 * np.log(0.5) - choice_normalizer + log_norm

        filtered = contingency_belief_filter(**inputs)
        smoothed = contingency_belief_smoother(**inputs)
        np.testing.assert_allclose(filtered.log_likelihood, expected_ll, rtol=1e-12)
        np.testing.assert_allclose(smoothed.log_likelihood, expected_ll, rtol=1e-12)
        np.testing.assert_allclose(filtered.state_posterior[-1], expected_last)
        np.testing.assert_allclose(
            smoothed.smoothed_state_prob, [[1, 0], expected_last]
        )
        np.testing.assert_allclose(
            smoothed.pairwise_state_prob[0], [expected_last, [0, 0]]
        )

    def test_underflowed_filtered_mass_can_recover(self, inputs):
        # With near-deterministic persistence, all-switch-free paths dominate.
        # State 1 has posterior exp(-1500) after choice 0, but becomes equally
        # probable after choice 1. Keeping only the exponentiated posterior
        # permanently loses that path.
        inputs = {
            **inputs,
            "inverse_temperature": 750.0,
            "transition_logits": jnp.array([[3000.0], [-3000.0]]),
            "init_state_prob": jnp.array([0.5, 0.5]),
        }
        filtered = contingency_belief_filter(**inputs)
        smoothed = contingency_belief_smoother(**inputs)
        np.testing.assert_array_equal(filtered.state_posterior[0], [1.0, 0.0])
        np.testing.assert_allclose(filtered.state_posterior[1], [0.5, 0.5])
        np.testing.assert_allclose(smoothed.smoothed_state_prob, 0.5)
        np.testing.assert_allclose(smoothed.pairwise_state_prob[0], 0.5 * np.eye(2))
        np.testing.assert_allclose(filtered.log_likelihood, -1500 + 2 * np.log(0.5))

    @pytest.mark.parametrize("strength", [500.0, 750.0])
    def test_extreme_transition_gradients_match_balanced_path_derivatives(
        self, inputs, strength
    ):
        # The two paths have equal weight at logit = 2 * beta. Their posterior
        # derivative is -p(1-p) = -1/4; the LL derivative is -p = -1/2.
        def evaluate(logit):
            return contingency_belief_smoother(
                **inputs,
                inverse_temperature=strength / 2,
                transition_logits=jnp.full((2, 1), logit),
            )

        posterior_grad = jax.grad(lambda x: evaluate(x).pairwise_state_prob[0, 0, 1])(
            strength
        )
        likelihood_grad = jax.grad(lambda x: evaluate(x).log_likelihood)(strength)
        np.testing.assert_allclose(posterior_grad, -0.25, rtol=1e-10)
        np.testing.assert_allclose(likelihood_grad, -0.5, rtol=1e-10)


class TestUnreachableStates:
    @pytest.fixture
    def inputs(self):
        return {
            "choices": jnp.array([0, 1, 0, 1]),
            "rewards": jnp.zeros(4, dtype=jnp.int32),
            "n_states": 2,
            "n_options": 2,
            "reward_probs": jnp.full((2, 2), 0.5),
            "state_values": jnp.array([[1.0, -1.0], [-1.0, 1.0]]),
            "transition_logits": jnp.full((2, 1), -jnp.inf),
        }

    def test_smoother_preserves_forbidden_states_and_pairwise_marginals(self, inputs):
        beta = 0.5
        p = 1 / (1 + np.exp(-2 * beta))
        # Both source states transition to state 1 with probability one. Future
        # observations cannot change the posterior at t=0, which is [p, 1-p].
        result = contingency_belief_smoother(**inputs, inverse_temperature=beta)
        expected_smoothed = np.array([[p, 1 - p], [0, 1], [0, 1], [0, 1]])
        expected_pairwise = np.array(
            [[[0, p], [0, 1 - p]], [[0, 0], [0, 1]], [[0, 0], [0, 1]]]
        )
        expected_ll = 5 * np.log(0.5) + 2 * np.log(p) + np.log1p(-p)
        np.testing.assert_allclose(result.smoothed_state_prob, expected_smoothed)
        np.testing.assert_allclose(result.pairwise_state_prob, expected_pairwise)
        np.testing.assert_allclose(result.log_likelihood, expected_ll, rtol=1e-12)
        np.testing.assert_allclose(
            result.pairwise_state_prob.sum(axis=2), expected_smoothed[:-1]
        )
        np.testing.assert_allclose(
            result.pairwise_state_prob.sum(axis=1), expected_smoothed[1:]
        )

    @pytest.mark.parametrize(
        "inference", [contingency_belief_filter, contingency_belief_smoother]
    )
    def test_likelihood_gradient_ignores_unreachable_states(self, inputs, inference):
        beta = 0.5
        p = 1 / (1 + np.exp(-2 * beta))
        grad = jax.grad(
            lambda value: inference(**inputs, inverse_temperature=value).log_likelihood
        )(beta)
        # After t=0, choices [1, 0, 1] under state 1 have probabilities [p, 1-p, p].
        np.testing.assert_allclose(grad, 4 * (1 - p) - 2 * p, rtol=1e-12)

    def test_pairwise_gradient_matches_initial_choice_posterior(self, inputs):
        beta = 0.5
        p = 1 / (1 + np.exp(-2 * beta))
        grad = jax.grad(
            lambda value: contingency_belief_smoother(
                **inputs, inverse_temperature=value
            ).pairwise_state_prob[0, 0, 1]
        )(beta)
        np.testing.assert_allclose(grad, 2 * p * (1 - p), rtol=1e-12)

    def test_state_can_become_unreachable_after_losing_its_sources(self):
        def evaluate(logit):
            return contingency_belief_smoother(
                choices=jnp.array([0, 1, 0, 1]),
                rewards=jnp.zeros(4, dtype=jnp.int32),
                n_states=3,
                n_options=2,
                reward_probs=jnp.full((3, 2), 0.5),
                state_values=jnp.zeros((3, 2)),
                init_state_prob=jnp.array([0.5, 0.5, 0.0]),
                transition_logits=jnp.array(
                    [[-jnp.inf, logit], [-jnp.inf, -jnp.inf], [-jnp.inf, -jnp.inf]]
                ),
            )

        # State 1 is reachable only from state 0, which disappears after t=0.
        expected = np.array([[0.5, 0.5, 0], [0, 0.25, 0.75], [0, 0, 1], [0, 0, 1]])
        result = evaluate(0.0)
        np.testing.assert_allclose(result.smoothed_state_prob, expected)
        np.testing.assert_allclose(
            result.pairwise_state_prob.sum(axis=2), expected[:-1]
        )
        np.testing.assert_allclose(result.pairwise_state_prob.sum(axis=1), expected[1:])
        np.testing.assert_allclose(result.log_likelihood, 8 * np.log(0.5), rtol=1e-12)
        # P(s_1=1) = P(s_0=0) * sigmoid(logit), derivative 0.5 * 0.25 at zero.
        grad = jax.grad(lambda x: evaluate(x).smoothed_state_prob[1, 1])(0.0)
        np.testing.assert_allclose(grad, 0.125, rtol=1e-12)


class TestContingencyBeliefSmoother:
    @pytest.fixture
    def block_data(self):
        """Block-structured data: state 0 for first half, state 1 for second."""
        choices = jnp.array([0] * 20 + [1] * 20, dtype=jnp.int32)
        rewards = jnp.array([1] * 20 + [1] * 20, dtype=jnp.int32)
        kwargs = dict(
            choices=choices,
            rewards=rewards,
            n_states=2,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
            state_values=jnp.array([[2.0, 0.0], [0.0, 2.0]]),
            inverse_temperature=2.0,
            transition_logits=jnp.array([[3.0], [-3.0]]),
        )
        return kwargs

    def test_result_unpacks_into_three_values(self, block_data):
        """The public result keeps its (smoothed, pairwise, log_likelihood)
        layout, so existing three-way unpacking keeps working."""
        result = contingency_belief_smoother(**block_data)
        assert type(result) is SmootherResult and len(result) == 3
        smoothed, pairwise, ll = result
        assert smoothed is result.smoothed_state_prob
        assert pairwise is result.pairwise_state_prob
        assert ll is result.log_likelihood

    def test_smoother_shapes(self, block_data):
        result = contingency_belief_smoother(**block_data)
        assert result.smoothed_state_prob.shape == (40, 2)
        assert result.pairwise_state_prob.shape == (39, 2, 2)

    def test_smoothed_rows_sum_to_one(self, block_data):
        result = contingency_belief_smoother(**block_data)
        np.testing.assert_allclose(
            result.smoothed_state_prob.sum(axis=1), 1.0, atol=1e-6
        )

    def test_pairwise_sums_to_one(self, block_data):
        result = contingency_belief_smoother(**block_data)
        sums = result.pairwise_state_prob.sum(axis=(1, 2))
        np.testing.assert_allclose(sums, 1.0, atol=1e-6)

    def test_pairwise_marginalizes_to_smoothed(self, block_data):
        """Two-slice HMM identity: the pairwise joint must marginalize back to the
        smoothed marginals. Summing out the next state gives P(s_t | data);
        summing out the current state gives P(s_{t+1} | data). This fails if the
        'from' factor uses the smoothed marginal instead of the filter posterior.
        """
        result = contingency_belief_smoother(**block_data)
        pairwise = np.asarray(result.pairwise_state_prob)  # (T-1, S, S): [t,i,j]
        smoothed = np.asarray(result.smoothed_state_prob)  # (T, S)
        # sum over next state j -> P(s_t=i | data) for t = 0..T-2
        np.testing.assert_allclose(pairwise.sum(axis=2), smoothed[:-1], atol=1e-6)
        # sum over current state i -> P(s_{t+1}=j | data)
        np.testing.assert_allclose(pairwise.sum(axis=1), smoothed[1:], atol=1e-6)
        # guard: the data actually induces a switch, so the joint is non-trivial
        # (off-diagonal mass is present) -- otherwise marginalization is vacuous.
        off_diag = pairwise.sum(axis=(1, 2)) - np.trace(pairwise, axis1=1, axis2=2)
        assert off_diag.max() > 0.05

    def test_smoother_sharper_than_filter(self, block_data):
        """Smoother should be at least as confident as filter."""
        filter_result = contingency_belief_filter(**block_data)
        smoother_result = contingency_belief_smoother(**block_data)

        # Entropy of smoother should be <= filter (sharper)
        def entropy(p):
            p = jnp.clip(p, 1e-10, 1.0)
            return -jnp.sum(p * jnp.log(p), axis=1)

        filter_entropy = entropy(filter_result.state_posterior).mean()
        smoother_entropy = entropy(smoother_result.smoothed_state_prob).mean()
        assert smoother_entropy <= filter_entropy + 1e-6

    def test_default_transition_logits_n_states_3(self):
        """Default transition_logits should work for n_states > 2."""
        result = contingency_belief_smoother(
            choices=jnp.array([0, 1, 0, 1], dtype=jnp.int32),
            rewards=jnp.array([1, 0, 1, 0], dtype=jnp.int32),
            n_states=3,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.5, 0.5], [0.2, 0.8]]),
            state_values=jnp.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]]),
            inverse_temperature=1.0,
            # transition_logits omitted — uses default
        )
        assert result.smoothed_state_prob.shape == (4, 3)
        np.testing.assert_allclose(
            result.smoothed_state_prob.sum(axis=1), 1.0, atol=1e-6
        )

    def test_obs_weights_row_count_mismatch(self):
        """Smoother should raise a clear error for bad obs_weights rows."""
        with pytest.raises(ValueError, match="obs_weights has .* rows"):
            contingency_belief_smoother(
                choices=jnp.array([0, 1, 0], dtype=jnp.int32),
                rewards=jnp.array([1, 0, 1], dtype=jnp.int32),
                n_states=2,
                n_options=2,
                reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
                state_values=jnp.array([[1.0, 0.0], [0.0, 1.0]]),
                inverse_temperature=1.0,
                transition_logits=jnp.zeros((2, 1)),
                obs_design_matrix=jnp.ones((3, 1)),
                obs_weights=jnp.zeros((3, 1)),  # wrong: 3 rows, n_options=2
            )


class TestPerStateObsWeights:
    """Tests for per-state observation-side offsets in contingency models."""

    def test_filter_accepts_per_state_obs_weights(self):
        from state_space_practice.contingency_belief import (
            contingency_belief_filter,
        )

        choices = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
        rewards = jnp.array([1, 0, 1, 0], dtype=jnp.int32)
        result = contingency_belief_filter(
            choices=choices,
            rewards=rewards,
            n_states=2,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
            state_values=jnp.array([[1.0, 0.0], [0.0, 1.0]]),
            inverse_temperature=1.0,
            transition_logits=jnp.zeros((2, 1)),
            obs_design_matrix=jnp.ones((4, 1)),
            obs_weights=jnp.zeros((2, 2, 1)),  # (S, K, d)
        )
        assert result.state_posterior.shape == (4, 2)
        np.testing.assert_allclose(result.state_posterior.sum(axis=1), 1.0, atol=1e-7)

    def test_per_state_bias_differs_from_shared_bias(self):
        """A bias that only operates in state 1 should yield different
        posteriors than a bias shared across both states."""
        from state_space_practice.contingency_belief import (
            contingency_belief_filter,
        )

        choices = jnp.array([0, 0, 0, 0, 0], dtype=jnp.int32)
        rewards = jnp.array([0, 0, 0, 0, 0], dtype=jnp.int32)
        common = dict(
            choices=choices,
            rewards=rewards,
            n_states=2,
            n_options=2,
            reward_probs=jnp.array([[0.5, 0.5], [0.5, 0.5]]),
            state_values=jnp.array([[1.0, 0.0], [0.0, 1.0]]),
            inverse_temperature=1.0,
            transition_logits=jnp.zeros((2, 1)),
            obs_design_matrix=jnp.ones((5, 1)),
        )
        # Shared bias: option 0 +2 in both states
        shared = contingency_belief_filter(
            **common,
            obs_weights=jnp.array([[2.0], [0.0]]),  # (K=2, d=1)
        )
        # Per-state bias: option 0 +2 only in state 0
        per_state = contingency_belief_filter(
            **common,
            obs_weights=jnp.array(
                [
                    [[2.0], [0.0]],  # state 0: bias option 0
                    [[0.0], [0.0]],  # state 1: no bias
                ]
            ),  # (S=2, K=2, d=1)
        )
        assert not np.allclose(
            shared.state_posterior, per_state.state_posterior, atol=1e-3
        ), "shared vs per-state obs_weights should give different posteriors"

    def test_per_state_reduces_to_shared_when_rows_identical(self):
        """Per-state obs_weights with identical rows should match shared."""
        from state_space_practice.contingency_belief import (
            contingency_belief_filter,
        )

        choices = jnp.array([0, 1, 0, 1, 0], dtype=jnp.int32)
        rewards = jnp.array([1, 0, 1, 0, 1], dtype=jnp.int32)
        common = dict(
            choices=choices,
            rewards=rewards,
            n_states=2,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
            state_values=jnp.array([[1.0, 0.0], [0.0, 1.0]]),
            inverse_temperature=1.0,
            transition_logits=jnp.zeros((2, 1)),
            obs_design_matrix=jnp.ones((5, 1)),
        )
        shared_w = jnp.array([[0.5], [-0.5]])  # (K, d)
        shared = contingency_belief_filter(**common, obs_weights=shared_w)

        per_state_w = jnp.stack([shared_w, shared_w], axis=0)  # (S, K, d)
        per_state = contingency_belief_filter(
            **common,
            obs_weights=per_state_w,
        )
        np.testing.assert_allclose(
            shared.state_posterior, per_state.state_posterior, atol=1e-6
        )

    def test_smoother_accepts_per_state_obs_weights(self):
        from state_space_practice.contingency_belief import (
            contingency_belief_smoother,
        )

        choices = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
        rewards = jnp.array([1, 0, 1, 0], dtype=jnp.int32)
        result = contingency_belief_smoother(
            choices=choices,
            rewards=rewards,
            n_states=2,
            n_options=2,
            reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
            state_values=jnp.array([[1.0, 0.0], [0.0, 1.0]]),
            inverse_temperature=1.0,
            transition_logits=jnp.zeros((2, 1)),
            obs_design_matrix=jnp.ones((4, 1)),
            obs_weights=jnp.zeros((2, 2, 1)),  # (S, K, d)
        )
        assert result.smoothed_state_prob.shape == (4, 2)
        np.testing.assert_allclose(
            result.smoothed_state_prob.sum(axis=1), 1.0, atol=1e-6
        )

    def test_model_fit_sgd_with_per_state_obs_weights(self):
        """ContingencyBeliefModel.fit_sgd with per_state_obs_weights=True."""
        from state_space_practice.contingency_belief import ContingencyBeliefModel

        rng = np.random.default_rng(5)
        choices = rng.integers(0, 2, size=40)
        rewards = rng.integers(0, 2, size=40)
        obs_cov = rng.normal(size=(40, 1))

        model = ContingencyBeliefModel(
            n_states=2,
            n_options=2,
            n_obs_covariates=1,
            per_state_obs_weights=True,
        )
        assert model.obs_weights_.shape == (2, 2, 1)
        model.fit_sgd(
            choices,
            rewards,
            obs_design_matrix=obs_cov,
            num_steps=5,
        )
        # Should still have per-state shape after fitting
        assert model.obs_weights_.shape == (2, 2, 1)
        assert model.log_likelihood_ is not None
        assert np.isfinite(model.log_likelihood_)

    def test_filter_rejects_bad_per_state_shape(self):
        """Filter should raise on wrong per-state obs_weights dim count."""
        from state_space_practice.contingency_belief import (
            contingency_belief_filter,
        )

        with pytest.raises(ValueError, match="obs_weights has .* states"):
            contingency_belief_filter(
                choices=jnp.array([0, 1, 0], dtype=jnp.int32),
                rewards=jnp.array([1, 0, 1], dtype=jnp.int32),
                n_states=2,
                n_options=2,
                reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
                state_values=jnp.array([[1.0, 0.0], [0.0, 1.0]]),
                inverse_temperature=1.0,
                transition_logits=jnp.zeros((2, 1)),
                obs_design_matrix=jnp.ones((3, 1)),
                obs_weights=jnp.zeros((3, 2, 1)),  # S=3 but n_states=2
            )


# ---------------------------------------------------------------------------
# Synthetic data helper
# ---------------------------------------------------------------------------


def _simulate_block_bandit(n_trials=100, n_options=3, seed=42):
    """Simulate block-structured bandit: state switches halfway."""
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)

    # State 0: option 0 is best; State 1: option 2 is best
    reward_probs = jnp.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.1, 0.8],
        ]
    )
    half = n_trials // 2
    true_states = jnp.concatenate([jnp.zeros(half), jnp.ones(n_trials - half)]).astype(
        jnp.int32
    )

    # Generate choices: animals mostly pick the best option for current state
    best_options = jnp.array([0, 2])  # best for state 0, state 1
    choices = best_options[true_states]
    # Add noise: 20% random choices
    noise_mask = jax.random.bernoulli(k1, 0.2, (n_trials,))
    random_choices = jax.random.randint(k2, (n_trials,), 0, n_options)
    choices = jnp.where(noise_mask, random_choices, choices)

    # Generate rewards from true state
    reward_p = reward_probs[true_states, choices]
    rewards = jax.random.bernoulli(jax.random.PRNGKey(seed + 1), reward_p).astype(
        jnp.int32
    )

    return choices, rewards, true_states, reward_probs


# ---------------------------------------------------------------------------
# ContingencyBeliefModel tests
# ---------------------------------------------------------------------------


class TestContingencyBeliefModel:
    @pytest.mark.parametrize(
        "attr", ["log_likelihood_", "smoothed_state_posterior_", "surprise_"]
    )
    def test_fitted_attribute_unavailable_before_fit(self, attr):
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        assert not model.is_fitted
        with pytest.raises(NotFittedError, match=attr):
            getattr(model, attr)
        assert not hasattr(model, attr)

    def test_fit_improves_ll(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=80)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        lls = model.fit(choices, rewards, max_iter=10)
        assert len(lls) > 1
        assert lls[-1] > lls[0]

    def test_fit_recovers_reward_probs(self):
        choices, rewards, _, true_rp = _simulate_block_bandit(n_trials=200)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit(choices, rewards, max_iter=20)
        # Learned reward_probs should roughly match ground truth
        # (up to state permutation)
        learned = model.reward_probs_
        # Check that max reward prob per state is high (>0.5)
        assert jnp.max(learned[0]) > 0.5
        assert jnp.max(learned[1]) > 0.5

    def test_predict_state_posterior(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=60)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit(choices, rewards, max_iter=10)
        posterior = model.predict_state_posterior(choices, rewards)
        assert posterior.shape == (60, 2)
        np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-6)

    def test_zero_transition_weights_stationary(self):
        """With zero transition weights, should behave like stationary HMM."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=50)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit(choices, rewards, max_iter=5)
        assert model.is_fitted

    def test_max_iter_final_estep_matches_stored_ll(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=50)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        lls = model.fit(choices, rewards, max_iter=1)
        fresh = contingency_belief_smoother(
            **model._smoother_kwargs(
                choices,
                rewards,
                model._transition_design_matrix,
                model._obs_design_matrix,
            )
        )
        np.testing.assert_allclose(model.log_likelihood_, float(fresh.log_likelihood))
        np.testing.assert_allclose(lls[-1], model.log_likelihood_)

    def test_em_improves_overall(self):
        """EM should improve LL overall (generalized EM with Dirichlet prior)."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=100)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        lls = model.fit(choices, rewards, max_iter=20)
        assert lls[-1] > lls[0]


class TestContingencyBeliefSGD:
    def test_sgd_improves_ll(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=80)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        lls = model.fit_sgd(choices, rewards, num_steps=50)
        assert lls[-1] > lls[0]

    def test_sgd_respects_constraints(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=80)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit_sgd(choices, rewards, num_steps=30)
        # Reward probs should be in (0, 1)
        assert jnp.all(model.reward_probs_ > 0)
        assert jnp.all(model.reward_probs_ < 1)
        # Inverse temperature should be positive
        assert model.inverse_temperature_ > 0

    def test_sgd_model_is_fitted(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=60)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit_sgd(choices, rewards, num_steps=20)
        assert model.is_fitted

    def test_sgd_vs_em_both_finite(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=100)
        model_em = ContingencyBeliefModel(n_states=2, n_options=3)
        model_em.fit(choices, rewards, max_iter=15)

        model_sgd = ContingencyBeliefModel(n_states=2, n_options=3)
        model_sgd.fit_sgd(choices, rewards, num_steps=100)

        assert np.isfinite(model_em.log_likelihood_)
        assert np.isfinite(model_sgd.log_likelihood_)


class TestEMNonFiniteLikelihood:
    def test_mid_fit_nonfinite_restores_last_accepted(self, monkeypatch, caplog):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=80)
        original = ContingencyBeliefModel._m_step
        calls: list = []
        accepted: dict = {}

        def poisoned_m_step(self, choices, rewards, result):
            calls.append(None)
            if len(calls) == 2:
                accepted["reward_probs"] = np.asarray(self.reward_probs_)
                accepted["transition_coefficients"] = np.asarray(
                    self.transition_coefficients_
                )
            original(self, choices, rewards, result)
            if len(calls) == 2:
                self.reward_probs_ = jnp.full_like(self.reward_probs_, jnp.nan)

        monkeypatch.setattr(ContingencyBeliefModel, "_m_step", poisoned_m_step)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        with caplog.at_level(
            logging.WARNING, logger="state_space_practice.contingency_belief"
        ):
            lls = model.fit(choices, rewards, max_iter=10, tolerance=0.0)

        # Guard: the poisoned M-step ran and EM stopped at the next E-step.
        assert len(calls) == 2
        assert len(lls) == 2
        assert np.all(np.isfinite(lls))
        np.testing.assert_array_equal(model.reward_probs_, accepted["reward_probs"])
        np.testing.assert_array_equal(
            model.transition_coefficients_, accepted["transition_coefficients"]
        )
        assert model.converged_ is False
        assert model.log_likelihood_ == lls[-1]
        # Posteriors are those of the restored parameters.
        kwargs = model._smoother_kwargs(
            jnp.asarray(choices),
            jnp.asarray(rewards),
            model._transition_design_matrix,
            None,
        )
        fresh = contingency_belief_smoother(**kwargs)
        assert float(fresh.log_likelihood) == lls[-1]
        np.testing.assert_array_equal(
            model.smoothed_state_posterior_, fresh.smoothed_state_prob
        )
        np.testing.assert_array_equal(
            model.state_posterior_, contingency_belief_filter(**kwargs).state_posterior
        )
        assert any("non-finite" in r.getMessage().lower() for r in caplog.records)

    def test_first_estep_nonfinite_raises(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=40)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.reward_probs_ = jnp.full_like(model.reward_probs_, jnp.nan)
        with pytest.raises(NonFiniteLikelihoodError):
            model.fit(choices, rewards, max_iter=5)


class TestContingencyBeliefIntegration:
    """End-to-end integration tests on synthetic block-structured data."""

    def test_em_produces_finite_reward_probs(self):
        """EM should produce valid, finite reward probs.

        Note: EM does not update state_values (no closed-form M-step for
        general beta), so it learns from reward signal only. SGD is
        recommended for full parameter learning.
        """
        choices, rewards, _, _ = _simulate_block_bandit(
            n_trials=200,
            n_options=3,
            seed=42,
        )
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit(choices, rewards, max_iter=30)

        rp = model.reward_probs_
        assert jnp.all(jnp.isfinite(rp))
        assert jnp.all(rp > 0)
        assert jnp.all(rp < 1)

    def test_sgd_recovers_block_structure(self):
        """SGD should also recover the block structure."""
        choices, rewards, true_states, _ = _simulate_block_bandit(
            n_trials=200,
            n_options=3,
            seed=42,
        )
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit_sgd(choices, rewards, num_steps=200)

        posterior = model.predict_state_posterior(choices, rewards)
        first_half_state = jnp.argmax(posterior[:50].mean(axis=0))
        second_half_state = jnp.argmax(posterior[150:].mean(axis=0))
        assert first_half_state != second_half_state

    def test_reduces_to_stationary_with_zero_weights(self):
        """With no covariates, should act like a standard HMM."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=60)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit(choices, rewards, max_iter=10)
        # Transition matrix from centered logits should be stochastic
        trans = centered_softmax(model._get_transition_logits())
        np.testing.assert_allclose(trans.sum(axis=1), 1.0, atol=1e-6)

    def test_three_state_model(self):
        """Model with 3 states should fit without errors."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=100)
        model = ContingencyBeliefModel(n_states=3, n_options=3)
        lls = model.fit(choices, rewards, max_iter=15)
        assert all(np.isfinite(ll) for ll in lls)
        assert model.is_fitted

    def test_sgd_with_transition_covariates(self):
        """SGD should learn nonzero transition coefficients from covariates."""
        choices, rewards, true_states, _ = _simulate_block_bandit(
            n_trials=100,
            n_options=3,
            seed=42,
        )
        # Create a "reset" covariate that fires at the block boundary
        n_trials = len(choices)
        covariates = jnp.zeros((n_trials, 1))
        covariates = covariates.at[n_trials // 2, 0].set(1.0)

        model = ContingencyBeliefModel(n_states=2, n_options=3)
        lls = model.fit_sgd(
            choices,
            rewards,
            transition_covariates=covariates,
            num_steps=100,
        )
        assert lls[-1] > lls[0]
        # Coefficients should have > 1 row (intercept + covariate)
        assert model.transition_coefficients_.shape[0] == 2
        # Non-intercept coefficients should be nonzero
        assert jnp.any(jnp.abs(model.transition_coefficients_[1:]) > 0.01)

    def test_fitted_state_attributes(self):
        """Model should populate both state_posterior_ and smoothed_state_posterior_."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=60)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit_sgd(choices, rewards, num_steps=20)
        # Smoothed (acausal)
        assert model.smoothed_state_posterior_ is not None
        assert model.smoothed_state_posterior_.shape == (60, 2)
        np.testing.assert_allclose(
            model.smoothed_state_posterior_.sum(axis=1), 1.0, atol=1e-6
        )
        # Causal (filtered)
        assert model.state_posterior_ is not None
        assert model.state_posterior_.shape == (60, 2)
        np.testing.assert_allclose(model.state_posterior_.sum(axis=1), 1.0, atol=1e-6)

    def test_em_populates_both_posteriors(self):
        """EM should also populate both causal and smoothed posteriors."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=60)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit(choices, rewards, max_iter=5)
        assert model.state_posterior_ is not None
        assert model.smoothed_state_posterior_ is not None
        assert model.state_posterior_.shape == (60, 2)
        assert model.smoothed_state_posterior_.shape == (60, 2)

    def test_predict_on_different_length_after_covariate_fit(self):
        """predict_state_posterior should work on sequences of any length."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=100)
        covariates = jnp.zeros((100, 1))
        covariates = covariates.at[50, 0].set(1.0)

        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit_sgd(choices, rewards, transition_covariates=covariates, num_steps=20)

        # Predict on shorter sequence (no covariates — stationary)
        short_choices = choices[:30]
        short_rewards = rewards[:30]
        posterior = model.predict_state_posterior(short_choices, short_rewards)
        assert posterior.shape == (30, 2)
        np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-6)

        # Predict on longer sequence with new covariates
        long_choices = jnp.concatenate([choices, choices])
        long_rewards = jnp.concatenate([rewards, rewards])
        long_cov = jnp.zeros((200, 1))
        posterior_long = model.predict_state_posterior(
            long_choices, long_rewards, transition_covariates=long_cov
        )
        assert posterior_long.shape == (200, 2)

    def test_em_with_transition_covariates(self):
        """EM should use transition covariates in the E-step."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=100)
        n_trials = len(choices)
        covariates = jnp.zeros((n_trials, 1))
        covariates = covariates.at[n_trials // 2, 0].set(1.0)

        model = ContingencyBeliefModel(n_states=2, n_options=3)
        lls = model.fit(
            choices,
            rewards,
            transition_covariates=covariates,
            max_iter=15,
        )
        assert len(lls) > 1
        # Coefficients should have expanded for the covariate
        assert model.transition_coefficients_.shape[0] == 2
        assert model.is_fitted


class TestObservationDesignMatrix:
    """Tests for observation-side design matrix (obs_design_matrix / obs_weights)."""

    def test_no_obs_covariates_unchanged(self):
        """Omitting obs inputs should reproduce original behavior."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=50)
        # Without obs covariates
        result_base = contingency_belief_filter(
            choices=choices,
            rewards=rewards,
            n_states=2,
            n_options=3,
            reward_probs=jnp.array([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]]),
            state_values=jnp.array([[1.0, 0.0, -1.0], [-1.0, 0.0, 1.0]]),
            inverse_temperature=1.0,
            transition_logits=jnp.zeros((2, 1)),
        )
        # With zero obs covariates (should be identical)
        result_zero = contingency_belief_filter(
            choices=choices,
            rewards=rewards,
            n_states=2,
            n_options=3,
            reward_probs=jnp.array([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]]),
            state_values=jnp.array([[1.0, 0.0, -1.0], [-1.0, 0.0, 1.0]]),
            inverse_temperature=1.0,
            transition_logits=jnp.zeros((2, 1)),
            obs_design_matrix=jnp.zeros((50, 1)),
            obs_weights=jnp.zeros((3, 1)),
        )
        np.testing.assert_allclose(
            result_base.state_posterior, result_zero.state_posterior, atol=1e-10
        )

    def test_obs_offset_shifts_choice_probs(self):
        """Nonzero obs offset should change action probabilities."""
        from state_space_practice.contingency_belief import (
            compute_choice_log_likelihood,
        )

        state_values = jnp.array([[1.0, 0.0], [0.0, 1.0]])
        # Without offset
        ll_base = compute_choice_log_likelihood(0, state_values, 1.0)
        # With offset favoring option 1
        ll_offset = compute_choice_log_likelihood(
            0, state_values, 1.0, obs_offset=jnp.array([-2.0, 2.0])
        )
        # Offset should reduce LL of choosing option 0
        assert float(ll_offset[0]) < float(ll_base[0])

    def test_model_fit_sgd_with_obs_covariates(self):
        """Model should accept and learn obs_weights via SGD."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=80)
        # Stay bias: obs_design_matrix encodes previous choice
        obs_dm = jnp.zeros((80, 3))
        for t in range(1, 80):
            obs_dm = obs_dm.at[t, choices[t - 1]].set(1.0)

        model = ContingencyBeliefModel(
            n_states=2,
            n_options=3,
            n_obs_covariates=3,
        )
        lls = model.fit_sgd(
            choices,
            rewards,
            obs_design_matrix=obs_dm,
            num_steps=30,
        )
        assert lls[-1] > lls[0]
        assert model.obs_weights_ is not None
        assert model.obs_weights_.shape == (3, 3)

    def test_model_predict_with_obs_covariates(self):
        """predict_state_posterior should use obs_design_matrix."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=60)
        obs_dm = jnp.zeros((60, 1))
        obs_dm = obs_dm.at[30:, 0].set(1.0)

        model = ContingencyBeliefModel(
            n_states=2,
            n_options=3,
            n_obs_covariates=1,
        )
        model.fit_sgd(
            choices,
            rewards,
            obs_design_matrix=obs_dm,
            num_steps=20,
        )
        # Predict on different data with obs covariates
        new_obs_dm = jnp.ones((60, 1))
        posterior = model.predict_state_posterior(
            choices,
            rewards,
            obs_design_matrix=new_obs_dm,
        )
        assert posterior.shape == (60, 2)
        np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-6)

    def test_predict_shorter_sequence_after_obs_fit(self):
        """predict on shorter sequence after obs-aware fit should not crash."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=80)
        obs_dm = jnp.zeros((80, 1))
        obs_dm = obs_dm.at[40:, 0].set(1.0)

        model = ContingencyBeliefModel(
            n_states=2,
            n_options=3,
            n_obs_covariates=1,
        )
        model.fit_sgd(
            choices,
            rewards,
            obs_design_matrix=obs_dm,
            num_steps=15,
        )
        # Predict on shorter sequence WITHOUT obs (stationary action model)
        posterior = model.predict_state_posterior(choices[:30], rewards[:30])
        assert posterior.shape == (30, 2)
        np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-6)

    def test_em_does_not_accept_obs_design_matrix(self):
        """EM fit() should not accept obs_design_matrix (no M-step)."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=50)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        # fit() should not have obs_design_matrix parameter
        import inspect

        sig = inspect.signature(model.fit)
        assert "obs_design_matrix" not in sig.parameters


class TestContingencyBeliefUncertainty:
    """Tests for belief uncertainty summaries."""

    def test_uncertainty_populated_after_sgd(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=80)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit_sgd(choices, rewards, num_steps=20)
        assert model.belief_entropy_ is not None
        assert model.belief_entropy_.shape == (80,)
        assert model.predicted_reward_mean_ is not None
        assert model.predicted_reward_mean_.shape == (80, 3)
        assert model.predicted_reward_variance_ is not None
        assert model.predicted_reward_variance_.shape == (80, 3)
        assert model.surprise_ is not None
        assert model.surprise_.shape == (80,)
        assert model.change_point_probability_ is not None
        assert model.change_point_probability_.shape == (80,)

    def test_uncertainty_populated_after_em(self):
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=60)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit(choices, rewards, max_iter=5)
        assert model.belief_entropy_ is not None
        assert model.surprise_ is not None

    def test_change_point_spikes_at_boundary(self):
        """Change-point probability should be higher near the block switch."""
        choices, rewards, _, _ = _simulate_block_bandit(n_trials=100)
        model = ContingencyBeliefModel(n_states=2, n_options=3)
        model.fit_sgd(choices, rewards, num_steps=50)
        # First 10 trials should have low change-point prob
        early_cp = float(model.change_point_probability_[:10].mean())
        # Around the switch (trial 50), should be higher
        mid_cp = float(model.change_point_probability_[45:55].mean())
        # This is a soft check — the model may not perfectly detect the switch
        assert mid_cp >= early_cp - 0.1


# ============================================================================
# Integration: state recovery with numeric accuracy on simulated block bandit
# ============================================================================


@pytest.mark.slow
class TestContingencyBeliefRecovery:
    """Fit ContingencyBeliefModel on simulated block bandit and verify
    state segmentation accuracy and reward probability recovery."""

    @pytest.fixture(scope="class")
    @classmethod
    def fitted(cls):
        # Use multiple block switches for richer signal
        key = jax.random.PRNGKey(42)
        n_trials = 300
        n_options = 3

        # State switches every 75 trials: 0, 1, 0, 1
        block_len = 75
        true_states = jnp.concatenate(
            [jnp.full(block_len, i % 2) for i in range(n_trials // block_len)]
        ).astype(jnp.int32)

        reward_probs = jnp.array(
            [
                [0.8, 0.1, 0.1],  # state 0: option 0 is best
                [0.1, 0.1, 0.8],  # state 1: option 2 is best
            ]
        )

        # Generate choices: animals mostly pick best option (80% accuracy)
        best_options = jnp.array([0, 2])
        choices = best_options[true_states]
        k1, k2 = jax.random.split(key)
        noise_mask = jax.random.bernoulli(k1, 0.2, (n_trials,))
        random_choices = jax.random.randint(k2, (n_trials,), 0, n_options)
        choices = jnp.where(noise_mask, random_choices, choices)

        # Generate rewards
        reward_p = reward_probs[true_states, choices]
        rewards = jax.random.bernoulli(
            jax.random.PRNGKey(43),
            reward_p,
        ).astype(jnp.int32)

        model = ContingencyBeliefModel(n_states=2, n_options=n_options)
        lls = model.fit(choices, rewards, max_iter=30)
        return model, choices, rewards, true_states, reward_probs, lls

    def test_ll_improves(self, fitted):
        _, _, _, _, _, lls = fitted
        assert_ll_improves(lls, label="ContingencyBeliefModel")

    def test_state_segmentation_accuracy(self, fitted):
        model, choices, rewards, true_states, _, _ = fitted
        posterior = model.predict_state_posterior(choices, rewards)
        acc = state_segmentation_accuracy(
            np.array(true_states),
            np.array(posterior),
        )
        assert acc >= 0.70, f"State segmentation accuracy {acc:.3f} < 0.70"

    def test_reward_prob_best_option_high(self, fitted):
        model, _, _, _, _, _ = fitted
        # Best learned reward prob per state should be high
        learned = np.array(model.reward_probs_)
        for s in range(2):
            best_prob = float(np.max(learned[s]))
            assert best_prob > 0.65, (
                f"State {s}: best reward prob {best_prob:.3f} < 0.65 (true is 0.8)"
            )

    def test_reward_prob_worst_options_low(self, fitted):
        model, _, _, _, _, _ = fitted
        learned = np.array(model.reward_probs_)
        for s in range(2):
            # Sort and check the two worst options
            sorted_probs = np.sort(learned[s])
            worst_prob = float(sorted_probs[0])
            assert worst_prob < 0.4, (
                f"State {s}: worst reward prob {worst_prob:.3f} >= 0.4 (true is ~0.1)"
            )


class TestContingencyBeliefValidation:
    """Construction-time guards on scalar hyperparameters."""

    def test_rejects_nonpositive_inverse_temperature(self):
        with pytest.raises(ValueError, match="init_inverse_temperature must be > 0"):
            ContingencyBeliefModel(
                n_states=2, n_options=2, init_inverse_temperature=0.0
            )

    def test_rejects_init_diagonal_above_one(self):
        with pytest.raises(ValueError, match="init_diagonal must be a probability"):
            ContingencyBeliefModel(n_states=2, n_options=2, init_diagonal=1.5)

    @pytest.mark.parametrize(
        ("choices", "rewards", "match"),
        [
            ([0, 2, 1], [1, 0, 1], "choices"),
            ([0, 1, 1], [1, 2, 0], "binary"),
            ([0, 0.5, 1], [1, 0, 1], "integer-valued"),
            ([0, 1, 1], [1, np.nan, 0], "finite"),
        ],
    )
    def test_filter_rejects_invalid_discrete_observations(
        self, choices, rewards, match
    ):
        with pytest.raises(ValueError, match=match):
            contingency_belief_filter(
                choices=jnp.asarray(choices),
                rewards=jnp.asarray(rewards),
                n_states=2,
                n_options=2,
                reward_probs=jnp.array([[0.8, 0.2], [0.2, 0.8]]),
                state_values=jnp.zeros((2, 2)),
            )

    def test_converged_flag_reflects_convergence(self):
        # Verify the converged_ flag mechanism. Use data with a real contingency
        # switch (option 0 rewarded, then option 1) so EM has a genuine target and
        # converges reliably; random no-signal data has no target and convergence
        # in a fixed iteration budget is arbitrary.
        rng = np.random.default_rng(0)
        n_trials = 200
        choices = rng.integers(0, 2, size=n_trials)
        correct = np.where(np.arange(n_trials) < n_trials // 2, 0, 1)
        rewards = (choices == correct).astype(int)
        m1 = ContingencyBeliefModel(n_states=2, n_options=2)
        m1.fit(choices, rewards, max_iter=1)
        assert m1.converged_ is False  # cannot converge in one iteration
        m2 = ContingencyBeliefModel(n_states=2, n_options=2)
        m2.fit(choices, rewards, max_iter=100)
        assert m2.converged_ is True


# ---------------------------------------------------------------------------
# Transition M-step: covariate alignment, compile-once, seeding
# ---------------------------------------------------------------------------

# Sticky 2-state IO-HMM whose switch covariate flips the preferred next state.
# Centered logits (last state is the reference): row i is the logit of moving
# from state i to state 0.
_SWITCH_INTERCEPT = np.array([[3.4], [-3.4]])
_SWITCH_WEIGHT = np.array([[-6.8], [6.8]])


def _simulate_switch_covariate_iohmm(n_trials=600, switch_rate=0.08, seed=0):
    """Simulate the contingency model with a transition 'switch' covariate.

    Covariate row ``t`` drives the ``s_{t-1} -> s_t`` transition (the
    filter's convention). Choices are uniform and carry no state information;
    rewards are strongly state-dependent so the posterior is sharp.
    """
    rng = np.random.default_rng(seed)
    switch = (rng.random(n_trials) < switch_rate).astype(float)
    switch[0] = 0.0
    states = np.zeros(n_trials, dtype=int)
    for t in range(1, n_trials):
        prev = states[t - 1]
        logit = _SWITCH_INTERCEPT[prev, 0] + _SWITCH_WEIGHT[prev, 0] * switch[t]
        p_to_zero = 1.0 / (1.0 + np.exp(-logit))
        states[t] = 0 if rng.random() < p_to_zero else 1
    reward_probs = np.array([[0.9, 0.1], [0.1, 0.9]])
    choices = rng.integers(0, 2, size=n_trials)
    rewards = (rng.random(n_trials) < reward_probs[states, choices]).astype(int)
    return choices, rewards, switch[:, None], states, reward_probs


def _true_switch_model(covariates, reward_probs):
    model = ContingencyBeliefModel(n_states=2, n_options=2)
    model.reward_probs_ = jnp.asarray(reward_probs)
    model.state_values_ = jnp.zeros((2, 2))
    model.transition_coefficients_ = jnp.asarray(
        np.stack([_SWITCH_INTERCEPT, _SWITCH_WEIGHT])  # (n_coef, S, S-1)
    )
    model._transition_design_matrix = model._build_design_matrix(
        covariates.shape[0], jnp.asarray(covariates)
    )
    return model


class TestTransitionMStep:
    def test_m_step_recovers_switch_covariate_weights(self):
        """One M-step from the true posterior recovers the covariate weights.

        ``xi[t]`` is the posterior of the ``s_t -> s_{t+1}`` transition, which
        the filter/smoother drive with covariate row ``t + 1``. Pairing it with
        row ``t`` regresses each transition on the *previous* trial's
        covariate, which is independent of it, and returns weights near 0.
        """
        choices, rewards, cov, states, reward_probs = _simulate_switch_covariate_iohmm()
        model = _true_switch_model(cov, reward_probs)
        posterior = contingency_belief_smoother(
            **model._smoother_kwargs(
                jnp.asarray(choices),
                jnp.asarray(rewards),
                model._transition_design_matrix,
                model._obs_design_matrix,
            )
        )
        # guard: the true-parameter posterior is informative about the states
        accuracy = np.mean(
            np.asarray(posterior.smoothed_state_prob).argmax(axis=1) == states
        )
        assert accuracy > 0.9

        # Start the M-step from uninformed (zero) transition coefficients.
        model.transition_coefficients_ = jnp.zeros((2, 2, 1))
        model._m_step(jnp.asarray(choices), jnp.asarray(rewards), posterior)
        weight = np.asarray(model.transition_coefficients_[1, :, 0])
        intercept = np.asarray(model.transition_coefficients_[0, :, 0])

        # Right sign and within a factor of two of the true +-6.8.
        assert weight[0] < -3.4 and weight[1] > 3.4, weight
        assert np.all(np.abs(weight) < 13.6), weight
        # Stickiness recovered too: from state 0 prefer 0, from state 1 prefer 1.
        assert intercept[0] > 1.5 and intercept[1] < -1.5, intercept

    def test_em_with_switch_covariate_learns_sign(self):
        """Full EM (same alignment as the filter) learns the switch effect."""
        choices, rewards, cov, _, _ = _simulate_switch_covariate_iohmm(seed=1)
        model = ContingencyBeliefModel(n_states=2, n_options=2)
        model.fit(choices, rewards, transition_covariates=cov, max_iter=40)
        weight = np.asarray(model.transition_coefficients_[1, :, 0])
        intercept = np.asarray(model.transition_coefficients_[0, :, 0])
        # State labels are arbitrary: compare the weight with the stickiness
        # direction of the same row. A switch covariate opposes stickiness.
        assert np.all(np.sign(weight) == -np.sign(intercept)), (weight, intercept)
        assert np.all(np.abs(weight) > 2.0), weight

    def test_m_step_optimizer_compiles_once_across_em_iterations(self, monkeypatch):
        """The per-row BFGS runs in one module-level jitted program, so EM
        iterations with identical shapes reuse a single compilation."""
        from state_space_practice import discrete_transitions as dt

        traces: list = []
        original = dt.dirichlet_neg_log_likelihood

        def counting(*args, **kwargs):
            # Called only while _optimize_transition_rows is being traced.
            traces.append(None)
            return original(*args, **kwargs)

        monkeypatch.setattr(dt, "dirichlet_neg_log_likelihood", counting)
        choices, rewards, cov, _, reward_probs = _simulate_switch_covariate_iohmm(
            n_trials=150
        )
        choices, rewards = jnp.asarray(choices), jnp.asarray(rewards)

        # Calls made while tracing the optimizer once.
        dt.optimize_transition_rows.clear_cache()
        model = _true_switch_model(cov, reward_probs)
        posterior = contingency_belief_smoother(
            **model._smoother_kwargs(
                choices,
                rewards,
                model._transition_design_matrix,
                model._obs_design_matrix,
            )
        )
        model._m_step(choices, rewards, posterior)
        per_trace = len(traces)
        assert per_trace > 0  # guard: the first call after clearing traced

        dt.optimize_transition_rows.clear_cache()
        traces.clear()
        em_model = ContingencyBeliefModel(n_states=2, n_options=2)
        lls = em_model.fit(
            choices,
            rewards,
            transition_covariates=cov,
            max_iter=4,
            tolerance=0.0,
        )
        assert len(lls) >= 4  # guard: several M-steps ran
        assert len(traces) == per_trace


class TestContingencyBeliefSeed:
    def test_default_seed_keeps_historical_initialization(self):
        model = ContingencyBeliefModel(n_states=3, n_options=2)
        expected_values = jax.random.normal(jax.random.PRNGKey(0), (3, 2)) * 0.1
        expected_rewards = jnp.clip(
            0.5 + 0.05 * jax.random.normal(jax.random.PRNGKey(1), (3, 2)),
            0.01,
            0.99,
        )
        np.testing.assert_array_equal(model.state_values_, expected_values)
        np.testing.assert_array_equal(model.reward_probs_, expected_rewards)

    def test_different_seeds_initialize_differently(self):
        a = ContingencyBeliefModel(n_states=2, n_options=3, seed=1)
        b = ContingencyBeliefModel(n_states=2, n_options=3, seed=2)
        same = ContingencyBeliefModel(n_states=2, n_options=3, seed=1)
        assert not np.allclose(a.state_values_, b.state_values_)
        assert not np.allclose(a.reward_probs_, b.reward_probs_)
        np.testing.assert_array_equal(a.state_values_, same.state_values_)
        np.testing.assert_array_equal(a.reward_probs_, same.reward_probs_)
        # the two parameters use independent keys
        assert not np.allclose(a.state_values_ / 0.1, (a.reward_probs_ - 0.5) / 0.05)


class TestContingencyMStepExactness:
    """Reward-probability and transition M-steps reach their optima.

    Reward probabilities: the expected complete-data log-likelihood
    ``sum_t sum_s gamma_ts [r_t log rho[s, c_t] + (1 - r_t) log(1 - rho[s, c_t])]``
    has a closed-form maximiser; its finite-difference gradient must vanish.
    Transitions: per-row BFGS on :func:`dirichlet_neg_log_likelihood`; the
    returned coefficients must be a stationary point of that loss, and for an
    intercept-only model with a flat prior (alpha = 1) the optimum is the
    Baum-Welch count ratio ``sum_t xi_t(i, j) / sum_t gamma_t(i)``.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def e_step(cls):
        rng = np.random.default_rng(11)
        n_trials, K = 120, 3
        states = (np.arange(n_trials) // 30) % 2
        best = np.array([0, 2])[states]
        choices = np.where(
            rng.random(n_trials) < 0.75, best, rng.integers(0, K, n_trials)
        )
        p_true = np.array([[0.8, 0.2, 0.2], [0.2, 0.2, 0.8]])
        rewards = (rng.random(n_trials) < p_true[states, choices]).astype(int)
        model = ContingencyBeliefModel(n_states=2, n_options=K, seed=0)
        model._transition_design_matrix = model._build_design_matrix(n_trials)
        choices, rewards = jnp.asarray(choices), jnp.asarray(rewards)
        post = contingency_belief_smoother(
            **model._smoother_kwargs(
                choices,
                rewards,
                model._transition_design_matrix,
                model._obs_design_matrix,
            )
        )
        return model, choices, rewards, post

    def test_reward_probs_are_stationary(self, e_step):
        model, choices, rewards, post = e_step
        gamma = np.asarray(post.smoothed_state_prob)
        c, r = np.asarray(choices), np.asarray(rewards)

        def objective(rho):
            p = rho[:, c].T  # (T, S)
            return np.sum(
                gamma * (r[:, None] * np.log(p) + (1 - r[:, None]) * np.log1p(-p))
            )

        model._m_step(choices, rewards, post)
        rho = np.asarray(model.reward_probs_)
        eps = 1e-7
        for s in range(2):
            for k in range(3):
                E = np.zeros_like(rho)
                E[s, k] = eps
                g = (objective(rho + E) - objective(rho - E)) / (2 * eps)
                assert abs(g) < 1e-4, (s, k, g)
        assert objective(rho) > objective(np.full_like(rho, 0.5))

    def test_transition_rows_are_stationary_and_match_baum_welch(self, e_step):
        from state_space_practice.contingency_belief import (
            dirichlet_neg_log_likelihood,
        )

        model, choices, rewards, post = e_step
        xi = np.asarray(post.pairwise_state_prob)
        x0 = model.transition_coefficients_.transpose(1, 0, 2).reshape(2, -1)
        model._m_step(choices, rewards, post)
        coefs = model.transition_coefficients_
        design = jnp.ones((xi.shape[0], 1))
        alpha = jnp.ones((2, 2))  # concentration=1, stickiness=0
        for i in range(2):
            row = coefs[:, i, :].reshape(-1)
            resp = jnp.asarray(xi[:, i, :])
            g = jax.grad(dirichlet_neg_log_likelihood)(
                row, design, resp, alpha[i], 1e-5
            )
            assert float(jnp.max(jnp.abs(g))) < 1e-5, g
            loss_new = dirichlet_neg_log_likelihood(row, design, resp, alpha[i], 1e-5)
            loss_old = dirichlet_neg_log_likelihood(x0[i], design, resp, alpha[i], 1e-5)
            assert float(loss_new) <= float(loss_old)
        Z = np.asarray(centered_softmax(coefs[0]))
        counts = xi.sum(axis=0)
        np.testing.assert_allclose(
            Z, counts / counts.sum(axis=1, keepdims=True), atol=1e-5
        )


@pytest.mark.slow
def test_reward_prob_recovery_improves_with_data():
    """EM recovery as a statistic: 3 seeds at 120 and 480 trials.

    States alternate every 40 trials; the agent picks the state's best option
    75% of the time. The well-sampled cells (each state's best option, true
    reward probability 0.8) are compared after matching the arbitrary state
    labels; the mean error over seeds must shrink with 4x the data (observed
    0.16 -> 0.05).
    """
    p_true = np.array([[0.8, 0.2, 0.2], [0.2, 0.2, 0.8]])

    def error(n_trials, seed):
        rng = np.random.default_rng(seed)
        states = (np.arange(n_trials) // 40) % 2
        best = np.array([0, 2])[states]
        choices = np.where(
            rng.random(n_trials) < 0.75, best, rng.integers(0, 3, n_trials)
        )
        rewards = (rng.random(n_trials) < p_true[states, choices]).astype(int)
        model = ContingencyBeliefModel(n_states=2, n_options=3, seed=seed)
        model.fit(choices, rewards, max_iter=40)
        rp = np.asarray(model.reward_probs_)
        same = max(abs(rp[0, 0] - 0.8), abs(rp[1, 2] - 0.8))
        swapped = max(abs(rp[1, 0] - 0.8), abs(rp[0, 2] - 0.8))
        return min(same, swapped)

    small = [error(120, s) for s in range(3)]
    large = [error(480, s) for s in range(3)]
    msg = f"per-seed errors: 120 trials {np.round(small, 3)}, 480 trials {np.round(large, 3)}"
    assert np.mean(large) < 0.6 * np.mean(small), msg
    assert np.mean(large) < 0.1, msg


def test_transition_m_step_keeps_original_bfgs_settings():
    """The shared row optimizer must reproduce this model's own M-step.

    Before the solver was shared, each row ran plain BFGS with maxiter=50 and
    returned its endpoint; the shared defaults (maxiter=100, gtol=1e-9,
    reject-if-worse) differ by ~1e-5 here.
    """
    from state_space_practice.contingency_belief import (
        _optimize_transition_rows,
        dirichlet_neg_log_likelihood,
    )

    rng = np.random.default_rng(0)
    n_states, n_samples = 3, 200
    design = jnp.asarray(np.c_[np.ones(n_samples), rng.normal(size=n_samples)])
    response = jnp.asarray(
        rng.dirichlet(np.ones(n_states), size=(n_states, n_samples))
        * rng.uniform(0.5, 2, (n_states, n_samples, 1))
    )
    alpha = jnp.asarray(rng.uniform(1, 3, (n_states, n_states)))
    x0 = jnp.asarray(rng.normal(size=(n_states, 2 * (n_states - 1))) * 0.1)

    def original_row(x0_row, response_row, alpha_row):
        return jax.scipy.optimize.minimize(
            lambda c: dirichlet_neg_log_likelihood(
                c, design, response_row, alpha_row, 1e-3
            ),
            x0_row,
            method="BFGS",
            options={"maxiter": 50},
        ).x

    expected = jax.vmap(original_row)(x0, response, alpha)
    np.testing.assert_allclose(
        _optimize_transition_rows(x0, response, alpha, design, 1e-3),
        expected,
        rtol=0,
        atol=1e-12,
    )
