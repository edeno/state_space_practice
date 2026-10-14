"""Bounded Q2 orchestration and independent numerical gates; no model fits."""

import importlib.util
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import IntegratedPrediction

NOTEBOOKS = Path(__file__).resolve().parents[3] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
SPEC = importlib.util.spec_from_file_location(
    "phase3_q2", NOTEBOOKS / "multi_map_phase3_q2.py"
)
assert SPEC is not None and SPEC.loader is not None
q2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q2)


def prediction(**changes):
    values = dict(
        log_likelihood=-100.0,
        observed_target_entries=2000,
        ess_conditioning=100.0,
        ess_joint=100.0,
        monte_carlo_se=0.5,
        resolved=True,
        conditioning_latent_mean=np.zeros(1),
        log_normalizer_conditioning=-50.0,
        log_normalizer_joint=-150.0,
        proposal_modes_conditioning=1,
        proposal_modes_joint=1,
    )
    return IntegratedPrediction(**(values | changes))


def test_confirmation_requires_predeclared_numerics_source_and_affordable_seed_block(
    tmp_path,
):
    sources = {"numeric.py": "source"}
    with pytest.raises(ValueError, match="freeze"):
        q2.validate_request("mixed", 4300, "confirmation", sources)
    path = tmp_path / "freeze.json"
    frozen = dict(
        protocol_sha256=q2.digest(q2.PROTOCOL),
        source_inventory_sha256=q2.digest(sources),
        confirmation_seeds=[4300],
    )
    path.write_text(json.dumps(frozen))
    assert q2.validate_request("return", 4300, "confirmation", sources, path)
    with pytest.raises(ValueError, match="seed blocks"):
        q2.validate_request("mixed", 4301, "confirmation", sources, path)
    with pytest.raises(ValueError, match="identical protocol"):
        q2.validate_request(
            "mixed", 4300, "confirmation", {"numeric.py": "changed"}, path
        )
    with pytest.raises(ValueError, match="one complete mixed"):
        q2.validate_request("return", 4201, "validation", sources)
    with pytest.raises(ValueError, match="disjoint seed"):
        q2.validate_request("mixed", 4201, "confirmation", sources, path)


def test_warm_selection_uses_eligible_training_objective_only():
    rows = [
        dict(
            k=2,
            start=0,
            status="fit",
            converged=True,
            glm_converged=[True, True],
            glm_supported=[True, True],
            training_objective=-10,
        ),
        dict(
            k=2,
            start=1,
            status="fit",
            converged=True,
            glm_converged=[True, False],
            glm_supported=[True, True],
            training_objective=10000,
        ),
    ]
    assert q2.choose_warm(rows, 2)["start"] == 0
    rows[0]["glm_supported"] = [False, True]
    rows[0]["glm_converged"] = [True, False]
    assert q2.choose_warm(rows, 2) is None


def test_prior_only_boundary_requires_supported_convergence_and_valid_boolean_masks():
    row = dict(
        k=2,
        status="fit",
        converged=True,
        glm_converged=[True, False],
        glm_supported=[True, False],
        training_objective=-10,
    )
    assert q2.warm_eligible(row)
    for changes in [
        dict(glm_supported=[False, False]),
        dict(glm_supported=[True]),
        dict(glm_supported=[1, 0]),
        dict(glm_converged=[False, False]),
        dict(converged=False),
    ]:
        assert not q2.warm_eligible(row | changes)
    model = SimpleNamespace(
        n_maps=2,
        glm_supported_=np.array([[True, False], [True, False]]),
        init_map_prob_=np.array([1.0, 0.0]),
        transition_matrix_=np.eye(2),
        smoothed_map_prob_=np.tile([1.0, 0.0], (3, 1)),
    )
    diagnostics = q2.boundary_diagnostics(model)
    assert diagnostics["prior_only_field_count"] == 2
    assert diagnostics["prior_only_maps"] == [1]
    np.testing.assert_array_equal(diagnostics["reachable_maps"], [True, False])
    np.testing.assert_array_equal(diagnostics["effective_training_bins_by_map"], [3, 0])


def test_training_selection_objective_matches_enumerated_masked_hmm_and_prior():
    weights = np.log(np.array([[[1.0, 5.0]], [[2.0, 3.0]]]))
    transition, initial = np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([0.4, 0.6])
    model = MultiMapPlaceFieldModel.from_parameters(weights, transition, initial, 0.2)
    y = np.array([[0, 1], [2, 0], [1, 1]])
    mask = np.array([[True, False], [True, True], [False, True]])
    rates = np.exp(weights[:, 0]).T
    terms = []
    for states in itertools.product(range(2), repeat=3):
        value = np.log(initial[states[0]])
        for t, state in enumerate(states):
            mean = 0.2 * rates[state]
            value += np.sum((y[t] * np.log(mean) - mean - gammaln(y[t] + 1))[mask[t]])
            if t:
                value += np.log(transition[states[t - 1], state])
        terms.append(value)
    likelihood, penalty, objective = q2.training_objective(
        model, np.ones((3, 1)), y, mask, np.array([[0.5]])
    )
    assert likelihood == pytest.approx(logsumexp(terms), abs=1e-10)
    assert penalty == pytest.approx(0.25 * np.square(weights).sum())
    assert objective == pytest.approx(logsumexp(terms) - penalty)


def test_map_specific_coordinated_drift_has_independent_map_columns():
    weights = np.random.default_rng(71).normal(size=(4, 16, 2))
    model = MultiMapPlaceFieldModel.from_parameters(
        weights, [[0.9, 0.1], [0.1, 0.9]], [0.5, 0.5], 0.2
    )
    modes = q2.coordinated_modes(model, 4)
    assert modes.shape == (4, 16, 2, 4)
    assert np.all(modes[:, :, 1, [0, 2]] == 0)
    assert np.all(modes[:, :, 0, [1, 3]] == 0)
    assert np.linalg.norm(modes[:, :, 0, 0]) > 0
    assert np.linalg.norm(modes[:, :, 1, 1]) > 0


@pytest.mark.parametrize(
    "changes",
    [
        dict(ess_joint=2),
        dict(monte_carlo_se=3),
        dict(log_normalizer_joint=-151),
        dict(log_normalizer_conditioning=float("nan")),
        dict(observed_target_entries=1999),
    ],
)
def test_low_ess_large_error_inconsistent_normalizers_or_targets_are_unresolved(
    changes,
):
    assert not q2.prediction_record(prediction(**changes), 2000)["numerical_resolved"]


def test_label_ambiguity_does_not_invalidate_permutation_invariant_density():
    row = q2.prediction_record(
        prediction(resolved=False, label_ambiguous_mass=0.6), 2000
    )
    assert row["numerical_resolved"]
    assert not row["api_resolved"]
    assert row["label_ambiguous_mass"] == 0.6


def test_independent_repeat_disagreement_prevents_qualified_ranking():
    a = q2.prediction_record(prediction(), 2000)
    b = q2.prediction_record(
        prediction(log_likelihood=-110, log_normalizer_joint=-160), 2000
    )
    assert a["numerical_resolved"] and b["numerical_resolved"]
    assert not q2.repeat_check([a, b])["resolved"]
    assert not q2.repeat_check([a])["resolved"]


def test_repeat_combination_pools_both_normalizers_before_conditional_ratio():
    first = q2.prediction_record(
        prediction(
            log_likelihood=-2, log_normalizer_conditioning=0, log_normalizer_joint=-2
        ),
        2000,
    )
    second = q2.prediction_record(
        prediction(
            log_likelihood=-3, log_normalizer_conditioning=100, log_normalizer_joint=97
        ),
        2000,
    )
    combined = q2.combine_repeats([first, second])
    assert combined["log_likelihood"] == pytest.approx(
        logsumexp([-2, 97]) - logsumexp([0, 100])
    )
    assert combined["log_likelihood"] != pytest.approx(-2.5)


def scored_families(values):
    families = {}
    for name, score in zip(q2.FAMILIES, values, strict=True):
        repeats = [
            q2.prediction_record(
                prediction(
                    log_likelihood=score * 2000, log_normalizer_joint=-50 + score * 2000
                ),
                2000,
            )
            for _ in range(2)
        ]
        families[name] = dict(
            status="completed",
            folds=[
                dict(repeats=repeats, repeat_agreement=q2.repeat_check(repeats))
                for _ in range(2)
            ],
        )
    return families


def test_missing_family_support_or_target_mismatch_forces_abstention():
    families = scored_families([-2, -1.5, -1.8, -1.0])
    assert (
        q2.comparison_summary(families, [0.95, 0.95], [2000, 2000])[
            "best_predictive_family"
        ]
        == "drift_k2"
    )
    for coverage, entries in [
        ([0.5, 0.95], [2000, 2000]),
        ([0.95, 0.95], [2000, 1000]),
    ]:
        row = q2.comparison_summary(families, coverage, entries)
        assert row["status"] == "unresolved" and row["best_predictive_family"] is None
    del families["drift_k1"]
    assert (
        q2.comparison_summary(families, [0.95, 0.95], [2000, 2000])[
            "best_predictive_family"
        ]
        is None
    )


def test_competitive_scores_within_margin_and_mc_error_do_not_force_a_family():
    row = q2.comparison_summary(
        scored_families([-2, -1, -1.01, -0.998]), [0.95, 0.95], [2000, 2000]
    )
    assert row["status"] == "resolved_predictive_comparison"
    assert row["best_predictive_family"] is None
    assert set(row["competitive_families"]) == {"static_k2", "drift_k2"}


def test_runner_excludes_reserved_visits_from_fitting_and_invalidates_changed_source(
    tmp_path, monkeypatch
):
    data = ComparisonVisits(
        tuple(np.ones((8, 1)) for _ in range(8)),
        tuple(np.full((8, 4), value) for value in (0, 1, 2, 3, 999, 999, 6, 7)),
        tuple(np.ones((8, 4), bool) for _ in range(8)),
        0.2,
        np.arange(8.0),
    )
    seen = []

    class NoFit:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, x, y, **kwargs):
            seen.append(np.unique(y).tolist())
            raise RuntimeError("Intentional no-fit boundary check")

    sources = iter([{"source.py": "before"}, {"source.py": "after"}])
    monkeypatch.setattr(q2, "source_hashes", lambda: next(sources))
    monkeypatch.setattr(
        q2, "simulate_mechanism", lambda config: SimpleNamespace(observations=object())
    )
    monkeypatch.setattr(
        q2,
        "measured_design",
        lambda *args: (data, SimpleNamespace(n_spatial_basis=1), np.eye(1)),
    )
    monkeypatch.setattr(q2, "support_masks", lambda *args, **kwargs: (data.masks, {}))
    monkeypatch.setattr(q2, "MultiMapPlaceFieldModel", NoFit)
    output = tmp_path / "result.json"
    result = q2.run("mixed", 4201, "validation", output)
    assert seen == [[0, 1, 2, 3]] * 4
    assert result["reserved_visits_used"] is False
    query = data.take_visits((6, 7))
    query.metadata["field_probability_algorithm"] = "parallel"
    assert result["query_measured_sha256"] == q2.measured_hash(query)
    assert result["status"] == "invalid_mutating_source"
    assert result["comparison"]["best_predictive_family"] is None
    assert set(result["comparison"]["failed_or_missing_families"]) == set(q2.FAMILIES)
    assert len(result["warm_attempts"]) == 4
    assert all(row["status"] == "failed" for row in result["warm_attempts"])
    assert json.loads(output.read_text())["status"] == "invalid_mutating_source"
    with pytest.raises(ValueError, match="already exists"):
        q2.run("mixed", 4201, "validation", output)
