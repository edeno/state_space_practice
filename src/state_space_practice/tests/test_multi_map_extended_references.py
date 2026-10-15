"""Independent path/integral controls for Phase 3's new count adapters."""

from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import gamma, poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    score_static_panels,
)
from state_space_practice.multi_map_diagnostics import (
    SharedMapSupport,
    chronological_state_summary,
    learned_local_groups,
)
from state_space_practice.multi_map_gamma_fields import GammaFieldReference
from state_space_practice.multi_map_local_fields import (
    LearnedFieldSupports,
    LocalFieldReference,
    TrialPatternReference,
)


def visits(y, clocks=None, mask=None):
    return ComparisonVisits(
        tuple(np.ones((len(x), 1)) for x in y),
        tuple(y),
        tuple(np.ones(x.shape, bool) for x in y) if mask is None else tuple(mask),
        0.2,
        np.arange(len(y), dtype=float) if clocks is None else np.array(clocks),
    )


def test_gamma_sequence_matches_independent_integral_and_preserves_posterior():
    train = visits([np.array([[0, 1], [1, 0]])])
    labels = (np.zeros((2, 1), int),)
    model = GammaFieldReference.fit(train, labels, shape=1.3, rate=0.8)
    query = visits([np.array([[1, 0], [0, 2], [1, 1]])], [2])
    contexts = (np.zeros((3, 1), int),)
    score = model.predict(query, (0,), (1,), contexts=contexts)
    a, b = model.at((0,))
    exact = quad(
        lambda rate: (
            gamma.pdf(rate, a[1], scale=1 / b[1])
            * poisson.pmf(query.counts[0][:, 1], 0.2 * rate).prod()
        ),
        0,
        np.inf,
        epsabs=1e-11,
    )[0]
    assert_allclose(score.log_likelihood, np.log(exact), atol=1e-10)
    wrong = sum(
        np.log(
            quad(
                lambda rate, count=y: (
                    gamma.pdf(rate, a[1], scale=1 / b[1])
                    * poisson.pmf(count, 0.2 * rate)
                ),
                0,
                np.inf,
            )[0]
        )
        for y in query.counts[0][:, 1]
    )
    assert abs(wrong - score.log_likelihood) > 0.001
    before = model.at((0,))
    updated = model.adapt(query, contexts)
    assert_array_equal(before, model.at((0,)))
    assert updated.at((0,))[0][1] == a[1] + 3
    assert model.predictive_distribution((99,), 0.2)["directly_supported"].sum() == 0


def test_gamma_missing_zero_and_historical_per_cell_support():
    train = visits(
        [np.array([[0, 999], [0, 999]])],
        mask=[np.array([[True, False], [True, False]])],
    )
    model = GammaFieldReference.fit(train, (np.zeros((2, 1), int),), discount_rate=2)
    distribution = model.predictive_distribution((0,), 0.2, clock=10)
    assert_array_equal(distribution["directly_supported"], [True, False])
    assert_allclose(distribution["field_mean"][0], 0.5 / 0.5)
    assert np.isfinite(distribution["count_mean"]).all()
    query = visits([np.array([[0, 9]])], [11])
    empty = (np.zeros((1, 2), bool),)
    assert (
        model.predict(
            query, (0,), (1,), contexts=(np.zeros((1, 1), int),), target_masks=empty
        ).log_likelihood
        == 0
    )


def test_shared_map_domain_is_exact_and_training_only():
    data = visits([np.zeros((4, 2), int), np.zeros((4, 2), int)])
    labels = tuple(np.array([[0], [0], [1], [1]]) for _ in range(2))
    probabilities = tuple(
        np.array([[1, 0], [0, 1], [1, 0], [0, 1]], float) for _ in range(2)
    )
    support = SharedMapSupport.fit(data, labels, probabilities, seconds=0.4, visits=2)
    masks = support.target_masks(data, labels)
    assert all(m.all() for m in masks)
    other = tuple(np.array([[0], [2], [1], [1]]) for _ in range(2))
    assert not support.target_masks(data, other)[0][1].any()
    assert_allclose(
        support.separation(np.array([[[0, 1]], [[0, 2]]], float), (0, 1)),
        [np.sqrt(2.5)],
    )
    no_overlap = tuple(
        np.array([[1, 0], [1, 0], [0, 1], [0, 1]], float) for _ in range(2)
    )
    disjoint = SharedMapSupport.fit(data, labels, no_overlap, seconds=0.2, visits=2)
    assert not any(m.any() for m in disjoint.target_masks(data, labels))
    assert disjoint.separation(np.zeros((2, 1, 2)), (0, 1)) == [None]


def test_calendar_returns_censor_boundaries_and_observation_gaps():
    data = visits([np.zeros((5, 1), int), np.zeros((3, 1), int)], [0, 30])
    probabilities = (np.eye(2)[[0, 0, 1, 1, 1]], np.eye(2)[[0, 0, 1]])
    result = chronological_state_summary(
        data,
        probabilities,
        observed=(np.array([1, 1, 0, 1, 1], bool), np.ones(3, bool)),
    )
    assert result["returns"][0]["map"] == 0
    assert result["returns"][0]["calendar_gap_days"] > 29
    assert result["returns"][0]["transition_time_in_gap"] is None
    segments = result["dwell_segments"]
    assert segments[0]["left_censored"] and segments[0]["right_censored"]
    assert segments[1]["left_censored"] and segments[1]["right_censored"]
    assert not result["overnight_transition_times_imputed"]


def test_training_groups_and_multifield_supports_use_only_registered_training():
    r = np.array([[1, 2, 0], [2, 4, 1], [3, 6, 0], [4, 8, 1]], float)
    assert learned_local_groups(r, max_group_size=2) == ((0, 1), (2,))
    grid = np.c_[np.arange(6) * 20, np.zeros(6)]
    adjacency = np.diag(np.full(5, 20), 1) + np.diag(np.full(5, 20), -1)
    rates = np.array([[5], [1], [0], [1], [4], [1]], float)
    support = LearnedFieldSupports.fit(
        grid, adjacency, rates, width_cm=10, fields_per_neuron=2
    )
    assert_array_equal(support.centers, [[0, 4]])
    assert support.footprint[0, 0, 1] < 1e-5


def enumerate_hmm(rates, y, mask, pi, transition, dt):
    values = []
    for path in product(range(len(pi)), repeat=len(y)):
        prob = pi[path[0]]
        for t in range(1, len(y)):
            prob *= transition[path[t - 1], path[t]]
        if prob == 0:
            continue
        values.append(
            np.log(prob)
            + sum(
                poisson.logpmf(y[t, mask[t]], dt * rates[t, mask[t], state]).sum()
                for t, state in enumerate(path)
            )
        )
    return logsumexp(values)


def test_trial_pattern_integrates_one_pattern_per_trial_and_context_path():
    base = MultiMapPlaceFieldModel.from_parameters(
        np.log([[[1, 4]], [[3, 2]]]), [[0.8, 0.2], [0.1, 0.9]], [0.4, 0.6], 0.2
    )
    contrast = np.array([[[0.3, -0.2]], [[0.1, 0.5]]])
    model = TrialPatternReference(base, contrast, np.zeros(2), np.array([0.3, 0.7]))
    data = visits([np.array([[1, 0], [0, 1], [2, 0]])], [2])
    mask = np.array([[False, True], [False, True], [False, False]])
    restricted = (mask,)
    scores = []
    for m in (
        np.c_[np.ones(3, bool), np.zeros(3, bool)],
        np.c_[np.ones(3, bool), mask[:, 1]],
    ):
        values = []
        for pattern in product((0, 1), repeat=2):
            bits = np.array(pattern)
            prior = np.prod(
                np.where(
                    bits, model.pattern_probabilities, 1 - model.pattern_probabilities
                )
            )
            rates = np.broadcast_to(
                np.exp(base.weights_ + (2 * bits - 1)[:, None, None] * contrast)[:, 0],
                (3, 2, 2),
            )
            values.append(
                np.log(prior)
                + enumerate_hmm(
                    rates,
                    data.counts[0],
                    m,
                    base.init_map_prob_,
                    base.transition_matrix_,
                    0.2,
                )
            )
        scores.append(logsumexp(values))
    assert_allclose(
        model.predict(data, (0,), (1,), target_masks=restricted).log_likelihood,
        scores[1] - scores[0],
        atol=1e-11,
    )
    zero = TrialPatternReference(
        base, np.zeros_like(contrast), np.zeros(2), np.array([0.3, 0.7])
    )
    assert_allclose(
        zero.predict(data, (0,), (1,)).log_likelihood,
        score_static_panels(base, data, (0,), (1,)).log_likelihood,
        atol=1e-11,
    )


def test_local_field_conditional_prediction_matches_visit_pattern_paths():
    base = MultiMapPlaceFieldModel.from_parameters(
        np.log([[[2]], [[3]]]), [[1]], [1], 0.2
    )
    supports = LearnedFieldSupports(np.ones((1, 2, 1)), np.zeros((2, 1), int), 10.0)
    patterns = np.array(list(product((0.0, 1.0), repeat=2)))
    transition = np.full((4, 4), 0.1)
    np.fill_diagonal(transition, 0.7)
    theta = np.array([0.1, -0.1, 0.4, 0.7])
    terminal = np.array([0.1, 0.2, 0.3, 0.4])
    model = LocalFieldReference(
        base,
        ((0, 1),),
        supports,
        (theta,),
        (transition,),
        (patterns,),
        (terminal,),
        True,
        0.0,
    )
    data = visits([np.array([[0, 1], [1, 0]]), np.array([[1, 2]])], [2, 3])
    actual = model.predict(
        data, (0,), (1,), indices=tuple(np.zeros(len(y), int) for y in data.counts)
    ).log_likelihood
    values = []
    for use_b in (False, True):
        terms = []
        for path in product(range(4), repeat=2):
            prior = (terminal @ transition)[path[0]] * transition[path[0], path[1]]
            value = np.log(prior)
            for v, state in enumerate(path):
                rates = np.exp(
                    np.asarray(base.weights_)[:, 0, 0]
                    + theta[:2]
                    + theta[2:] * (2 * patterns[state] - 1)
                )
                neurons = [0, 1] if use_b else [0]
                value += poisson.logpmf(
                    data.counts[v][:, neurons], 0.2 * rates[neurons]
                ).sum()
            terms.append(value)
        values.append(logsumexp(terms))
    assert_allclose(actual, values[1] - values[0], atol=1e-11)


def test_trial_boundary_renews_patterns_and_keeps_context_transition():
    base = MultiMapPlaceFieldModel.from_parameters(
        np.log([[[1, 4]], [[3, 2]]]), [[0.9, 0.1], [0.2, 0.8]], [0.6, 0.4], 0.2
    )
    contrast = np.array([[[0.3, -0.2]], [[0.1, 0.5]]])
    q = np.array([0.3, 0.7])
    model = TrialPatternReference(base, contrast, np.zeros(2), q)
    data = visits([np.array([[1, 0], [0, 1], [2, 1]])], [1])
    data.metadata["trial_blocks"] = [np.array([0, 0, 1])]
    expected = []
    for used in ((0,), (0, 1)):
        terms = []
        for patterns in product(list(product((0, 1), repeat=2)), repeat=2):
            prior = np.prod(
                [np.prod(np.where(np.array(bits), q, 1 - q)) for bits in patterns]
            )
            for states in product((0, 1), repeat=3):
                lp = np.log(prior * base.init_map_prob_[states[0]])
                for t, k in enumerate(states):
                    bits = np.asarray(patterns[int(t == 2)])
                    rate = np.exp(
                        np.asarray(base.weights_)[:, 0, k]
                        + (2 * bits - 1) * contrast[:, 0, k]
                    )
                    lp += poisson.logpmf(
                        data.counts[0][t, list(used)], 0.2 * rate[list(used)]
                    ).sum()
                    if t:
                        lp += np.log(base.transition_matrix_[states[t - 1], k])
                terms.append(lp)
        expected.append(logsumexp(terms))
    assert_allclose(
        model.predict(data, (0,), (1,)).log_likelihood,
        expected[1] - expected[0],
        atol=1e-11,
    )


def test_separation_uses_physical_rms_without_cancelling_rows():
    data = ComparisonVisits(
        (np.array([[1.0], [-1.0], [1.0], [-1.0]]),) * 2,
        (np.zeros((4, 1), int),) * 2,
        (np.ones((4, 1), bool),) * 2,
        0.2,
        np.array([0.0, 1.0]),
    )
    ctx = (np.zeros((4, 1), int),) * 2
    g = (np.array([[1, 0], [1, 0], [0, 1], [0, 1]], float),) * 2
    support = SharedMapSupport.fit(data, ctx, g, seconds=0.4, visits=2)
    assert_allclose(support.separation(np.array([[[0.0, 2.0]]]), (0,)), [2.0])


def test_learned_trial_shapes_are_invariant_to_physical_basis_reflection():
    rng = np.random.default_rng(2009)
    z = np.c_[np.ones(50), np.linspace(-1, 1, 50)]
    w = np.array([[[0.5], [0.8]], [[0.6], [-0.4]]])
    base = MultiMapPlaceFieldModel.from_parameters(w, [[1]], [1], 0.2)
    y = tuple(
        rng.poisson(0.2 * np.exp(z @ w[:, :, 0].T + change)) for change in (-0.4, 0.4)
    )
    data = ComparisonVisits(
        (z, z), y, (np.ones((50, 2), bool),) * 2, 0.2, np.array([0.0, 1.0])
    )
    learned = TrialPatternReference.fit(data, base, max_iter=300)
    reflection = np.diag([-1.0, 1.0])
    transformed = ComparisonVisits(
        tuple(a @ reflection for a in data.design),
        data.counts,
        data.masks,
        0.2,
        data.clocks,
    )
    other_base = MultiMapPlaceFieldModel.from_parameters(
        np.einsum("ab,nbk->nak", reflection, w), [[1]], [1], 0.2
    )
    other = TrialPatternReference.fit(transformed, other_base, max_iter=300)
    assert learned.converged and other.converged
    assert_allclose(
        learned.predict(data, (0,), (1,)).log_likelihood,
        other.predict(transformed, (0,), (1,)).log_likelihood,
        atol=1e-7,
    )


def test_trial_patterns_escape_the_symmetric_zero_rate_baseline():
    rng = np.random.default_rng(145)
    counts = tuple(rng.poisson(rate, size=(30, 1)) for rate in (0.2, 1.8, 0.2, 1.8))
    data = ComparisonVisits(
        (np.ones((30, 1)),) * 4,
        counts,
        (np.ones((30, 1), bool),) * 4,
        1.0,
        np.arange(4, dtype=float),
    )
    base = MultiMapPlaceFieldModel.from_parameters(np.zeros((1, 1, 1)), [[1]], [1], 1.0)
    model = TrialPatternReference.fit(data, base, max_iter=300)
    flat = TrialPatternReference(
        base, np.zeros((1, 1, 1)), np.zeros(1), np.array([0.5])
    )
    assert model.converged and abs(np.asarray(model.contrast)[0, 0, 0]) > 0.5
    assert (
        float(model._log_probability(data, data.masks))
        > float(flat._log_probability(data, data.masks)) + 20
    )
