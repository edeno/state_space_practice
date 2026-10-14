"""Independent predictive enumeration, visit boundaries and nuisance nesting."""

from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logsumexp
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    LocalMapReference,
    VisitInitialRegression,
    VisitMapReference,
    score_static_panels,
)


def enumerate_likelihood(rates, y, mask, pi, transition, dt):
    terms = []
    for path in product(range(len(pi)), repeat=len(y)):
        prior = pi[path[0]]
        for t in range(1, len(y)):
            prior *= transition[path[t - 1], path[t]]
        if prior == 0:
            continue
        term = np.log(prior)
        for t, state in enumerate(path):
            term += poisson.logpmf(y[t, mask[t]], dt * rates[t, mask[t], state]).sum()
        terms.append(term)
    return logsumexp(terms)


def test_masked_conditional_sequence_ratio_matches_independent_enumeration():
    w = np.log(np.array([[[2.0, 9.0]], [[7.0, 1.5]], [[3.0, 5.0]]]))
    pi = np.array([0.3, 0.7])
    a = np.array([[0.8, 0.2], [0.1, 0.9]])
    z = (np.ones((3, 1)), np.ones((2, 1)))
    y = (
        np.array([[0.0, 1.0, 2.0], [1.0, np.nan, 0.0], [0.0, 2.0, 1.0]]),
        np.array([[2.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
    )
    masks = [np.ones(c.shape, bool) for c in y]
    masks[0][1, 1] = False
    data = ComparisonVisits(z, y, tuple(masks), 0.2, np.array([0.0, 3.0]))
    model = MultiMapPlaceFieldModel.from_parameters(w, a, pi, 0.2)
    score = score_static_panels(model, data, (0,), (1, 2))
    expected = 0
    for x, c, m in zip(z, y, masks, strict=True):
        rates = np.exp(np.einsum("tb,nbk->tnk", x, w))
        ma = m.copy()
        ma[:, 1:] = False
        expected += enumerate_likelihood(
            rates, c, m, pi, a, 0.2
        ) - enumerate_likelihood(rates, c, ma, pi, a, 0.2)
    assert_allclose(score.log_likelihood, expected, rtol=1e-12, atol=1e-12)
    assert score.observed_target_entries == 9
    changed = tuple(
        np.where(m & (np.arange(3) > 0), np.nan_to_num(c) + 3, c)
        for c, m in zip(y, masks, strict=True)
    )
    other = score_static_panels(
        model,
        ComparisonVisits(z, changed, tuple(masks), 0.2, data.clocks),
        (0,),
        (1, 2),
    )
    assert other.log_likelihood != score.log_likelihood
    for first, second in zip(
        score.conditioning_probabilities, other.conditioning_probabilities, strict=True
    ):
        assert_array_equal(first, second)
    # Neither inference nor count arithmetic can use an arbitrary masked value.
    values = [c.copy() for c in y]
    values[0][~masks[0]] = 999999
    inert = score_static_panels(
        model,
        ComparisonVisits(z, tuple(values), tuple(masks), 0.2, data.clocks),
        (0,),
        (1, 2),
    )
    assert_array_equal(inert.log_likelihood, score.log_likelihood)


def test_restricted_targets_keep_all_conditioning_information_and_match_paths():
    weights = np.log(np.array([[[2.0, 9.0]], [[7.0, 1.5]]]))
    transition = np.array([[0.85, 0.15], [0.2, 0.8]])
    pi = np.array([0.4, 0.6])
    counts = np.array([[2, 30], [0, 1], [1, 40]])
    data = ComparisonVisits(
        (np.ones((3, 1)),), (counts,), (np.ones((3, 2), bool),), 0.2, np.array([0.0])
    )
    model = MultiMapPlaceFieldModel.from_parameters(weights, transition, pi, 0.2)
    restricted = (np.array([[False, False], [False, True], [False, False]]),)
    scored = score_static_panels(model, data, (0,), (1,), target_masks=restricted)
    a = np.zeros((3, 2), bool)
    a[:, 0] = True
    union = a | restricted[0]
    rates = np.broadcast_to(np.exp(weights[:, 0]), (3, 2, 2))
    expected = enumerate_likelihood(
        rates, counts, union, pi, transition, 0.2
    ) - enumerate_likelihood(rates, counts, a, pi, transition, 0.2)
    assert_allclose(scored.log_likelihood, expected, atol=1e-12)
    assert scored.observed_target_entries == 1
    changed = counts.copy()
    changed[[0, 2], 1] = [3000, 4000]
    other = score_static_panels(
        model,
        ComparisonVisits(data.design, (changed,), data.masks, data.dt, data.clocks),
        (0,),
        (1,),
        target_masks=restricted,
    )
    assert_array_equal(scored.log_likelihood, other.log_likelihood)
    assert_array_equal(
        scored.conditioning_probabilities, other.conditioning_probabilities
    )
    # Restricting A as well would discard informative counts at the first/last bin.
    original = score_static_panels(model, data, (0,), (1,))
    assert_array_equal(
        scored.conditioning_probabilities, original.conditioning_probabilities
    )
    empty = score_static_panels(
        model, data, (0,), (1,), target_masks=(np.zeros_like(counts, dtype=bool),)
    )
    assert_allclose(empty.log_likelihood, 0, atol=1e-12)
    assert empty.nats_per_entry is None


def test_conditional_target_distribution_is_normalized_and_missing_a_predicts():
    model = MultiMapPlaceFieldModel.from_parameters(
        np.log([[[1.0, 5.0]], [[2.0, 8.0]]]), [[0.9, 0.1], [0.2, 0.8]], [0.4, 0.6], 0.1
    )
    scores = []
    for count in range(40):
        data = ComparisonVisits(
            (np.ones((1, 1)),),
            (np.array([[1, count]]),),
            (np.ones((1, 2), bool),),
            0.1,
            np.array([0.0]),
        )
        scores.append(score_static_panels(model, data, (0,), (1,)).log_likelihood)
    assert_allclose(np.exp(scores).sum(), 1.0, atol=1e-12)
    data = ComparisonVisits(
        (np.ones((2, 1)),),
        (np.array([[np.nan, 0.0], [np.nan, 1.0]]),),
        (np.array([[False, True], [False, True]]),),
        0.1,
        np.array([0.0]),
    )
    result = score_static_panels(model, data, (0,), (1,))
    assert_allclose(result.conditioning_probabilities[0][0], [0.4, 0.6], atol=1e-12)
    assert_allclose(
        result.conditioning_probabilities[0][1],
        np.array([0.4, 0.6]) @ np.array([[0.9, 0.1], [0.2, 0.8]]),
        atol=1e-12,
    )


def test_independent_visit_reset_differs_from_naive_concatenation():
    model = MultiMapPlaceFieldModel.from_parameters(
        np.log([[[0.1, 20.0]], [[0.2, 12.0]]]),
        [[0.999, 0.001], [0.001, 0.999]],
        [0.9, 0.1],
        0.2,
    )
    z = (np.ones((4, 1)), np.ones((4, 1)))
    y = (np.zeros((4, 2), int), np.full((4, 2), 3, int))
    data = ComparisonVisits(
        z, y, tuple(np.ones(c.shape, bool) for c in y), 0.2, np.array([0.0, 1.0])
    )
    separate = score_static_panels(model, data, (0,), (1,)).log_likelihood
    joined = ComparisonVisits(
        (np.concatenate(z),),
        (np.concatenate(y),),
        (np.ones((8, 2), bool),),
        0.2,
        np.array([0.0]),
    )
    assert (
        abs(separate - score_static_panels(model, joined, (0,), (1,)).log_likelihood)
        > 1e-3
    )


@pytest.mark.slow
def test_fixed_visit_map_k1_nests_static_glm_and_scores_identity_transition():
    rng = np.random.default_rng(845)
    z = (
        np.c_[np.ones(80), np.linspace(-1, 1, 80)],
        np.c_[np.ones(60), np.linspace(-1, 1, 60)],
    )
    y = tuple(rng.poisson(0.4, size=(len(x), 2)) for x in z)
    masks = tuple(np.ones(c.shape, bool) for c in y)
    data = ComparisonVisits(z, y, masks, 0.2, np.array([0.0, 1.0]))
    ref = VisitMapReference.fit(data, 1, penalty=0.5, max_iter=20)
    dense = MultiMapPlaceFieldModel(1, 0.2, penalty=0.5).fit(
        *data.dense_fit_inputs()[:2], obs_mask=data.dense_fit_inputs()[2]
    )
    assert ref.converged
    assert_allclose(ref.model.weights_, dense.weights_, rtol=1e-8, atol=1e-8)
    expected = sum(
        poisson.logpmf(
            c[:, 1], 0.2 * np.exp(x @ np.asarray(ref.model.weights_)[1, :, 0])
        ).sum()
        for x, c in zip(z, y, strict=True)
    )
    assert_allclose(ref.predict(data, (0,), (1,)).log_likelihood, expected, rtol=1e-12)
    assert np.min(np.diff(ref.history)) >= -1e-8


def test_visit_initial_regression_uses_one_response_and_frozen_train_scaling():
    h = np.c_[np.repeat([0.0, 1.0], 8), np.arange(16)]
    r = np.tile([0.9, 0.1], (16, 1))
    r[8:] = [0.15, 0.85]
    model = VisitInitialRegression.fit(h, r)
    probabilities = model.predict(h)
    assert probabilities[:8, 0].mean() > 0.8
    assert probabilities[8:, 1].mean() > 0.75
    before = model.mean.copy()
    model.predict(np.full((2, 2), 1000.0))
    assert_array_equal(model.mean, before)
    assert_allclose(probabilities.sum(1), 1.0, atol=1e-12)
    assert_array_equal(VisitInitialRegression.fit(h, np.ones((16, 1))).predict(h), 1.0)


@pytest.mark.slow
def test_local_group_scores_factor_without_target_leakage():
    rng = np.random.default_rng(455)
    z = tuple(np.ones((50, 1)) for _ in range(2))
    y = tuple(rng.poisson(0.5, size=(50, 4)) for _ in range(2))
    data = ComparisonVisits(
        z, y, tuple(np.ones(c.shape, bool) for c in y), 0.2, np.array([0.0, 1.0])
    )
    ref = LocalMapReference.fit(data, ((0, 1), (2, 3)), max_iter=10)
    value = ref.predict(data, (0, 2), (1, 3)).log_likelihood
    expected = sum(
        score_static_panels(model, data.take_neurons(group), (0,), (1,)).log_likelihood
        for group, model in zip(ref.groups, ref.models, strict=True)
    )
    assert_allclose(value, expected, rtol=1e-12)
    with pytest.raises(ValueError, match="partition"):
        LocalMapReference.fit(data, ((0, 1), (1, 2, 3)))


def test_return_rule_has_positive_negative_and_unresolved_controls():
    from state_space_practice.multi_map_comparison import supported_return_diagnostic

    train = np.array([[0.99, 0.01], [0.02, 0.98], [0.98, 0.02], [0.01, 0.99]])
    query = np.array([[0.01, 0.99], [0.99, 0.01]])
    options = dict(
        predictive_gain=0.02,
        required_comparisons_resolved=True,
        supported_entries=200,
        separation=0.7,
    )
    positive = supported_return_diagnostic(train, query, **options)
    assert positive["call"] is True
    negative = supported_return_diagnostic(
        train, query, **(options | {"predictive_gain": 0.001})
    )
    assert negative["call"] is False
    for changes in (
        {"required_comparisons_resolved": False},
        {"supported_entries": 0},
        {"separation": 0.01},
    ):
        result = supported_return_diagnostic(train, query, **(options | changes))
        assert result["status"] == "unresolved"
        assert result["call"] is None
    # A one-time training state is insufficiently independently supported.
    assert supported_return_diagnostic(train[:2], query, **options)["call"] is None


def test_fixed_visit_training_keeps_fully_missing_nan_design_gap_inert():
    y = (np.zeros((12, 2)), np.ones((12, 2)))
    z = [np.ones((12, 1)), np.ones((12, 1))]
    m = [np.ones((12, 2), bool), np.ones((12, 2), bool)]
    z[0][4] = np.nan
    m[0][4] = False
    data = ComparisonVisits(tuple(z), y, tuple(m), 0.2, np.array([0.0, 1.0]))
    model = VisitMapReference.fit(data, 2, max_iter=30)
    assert np.isfinite(model.model.weights_).all()
    z[0][4] = 9e9
    changed = VisitMapReference.fit(
        ComparisonVisits(tuple(z), y, tuple(m), 0.2, data.clocks), 2, max_iter=30
    )
    assert_array_equal(model.model.weights_, changed.model.weights_)
