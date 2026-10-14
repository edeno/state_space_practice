"""Question1 checks: measured-only inference, honest support, and endpoint returns.

These use fixed, analytically specified fields, not fitted synthetic ground truth.
Optimizer quality belongs to the timed development experiment, not these tests.
"""

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_diagnostics import SharedMapSupport

NOTEBOOKS = Path(__file__).resolve().parents[3] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
SPEC = importlib.util.spec_from_file_location(
    "phase3_q1", NOTEBOOKS / "multi_map_phase3_q1.py"
)
assert SPEC is not None and SPEC.loader is not None
q1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q1)


def fixed_experiment(*, persistence=False, unknown=False):
    states = [0, 1, 0, 1, 0, 1, 1, 1 if persistence else 0]
    counts = tuple(np.full((12, 4), 1 if k == 0 else 10, float) for k in states)
    masks = tuple(np.ones((12, 4), bool) for _ in states)
    data = ComparisonVisits(
        tuple(np.ones((12, 1)) for _ in states),
        counts,
        masks,
        1.0,
        np.arange(8, dtype=float),
        metadata={"visit_ids": [f"visit-{v}" for v in range(8)]},
    )
    weights = np.broadcast_to(np.log([1.0, 10.0]), (4, 1, 2)).copy()
    model = MultiMapPlaceFieldModel.from_parameters(
        weights, np.array([[0.99, 0.01], [0.01, 0.99]]), [0.5, 0.5], 1.0
    )
    null = MultiMapPlaceFieldModel.from_parameters(
        np.full((4, 1, 1), np.log(5.5)), [[1.0]], [1.0], 1.0
    )
    contexts = tuple(np.full((12, 1), int(unknown and v == 7), int) for v in range(8))
    train = data.take_visits((0, 1, 2, 3))
    probabilities = tuple(
        np.broadcast_to(np.eye(2)[k], (12, 2)).copy() for k in states[:4]
    )
    support = SharedMapSupport.fit(train, contexts[:4], probabilities)
    return data, contexts, train, probabilities, {1: null, 2: model}, support


def evaluate(fixture):
    data, contexts, train, probabilities, models, support = fixture
    return q1.evaluate_arm(
        data,
        contexts,
        train,
        probabilities,
        models,
        support,
        [1.0, 1.0],
        {"agreement": 1.0, "compared_fraction": 1.0},
        tuple(np.zeros(12, bool) for _ in range(8)),
    )


def test_endpoint_return_requires_observed_intervening_template_and_endpoint():
    a = np.tile([0.99, 0.01], (30, 1))
    b = a[:, ::-1]
    visible = (np.ones(30, bool), np.ones(30, bool))
    assert q1.endpoint_return(0, (b, a), visible)["status"] == "observed_return"
    assert (
        q1.endpoint_return(0, (b, b), visible)["status"]
        == "no_observed_return_persistence"
    )
    assert (
        q1.endpoint_return(0, (a, a), visible)["status"]
        == "unresolved_no_observed_intervening_template"
    )
    # A single confident B bin is not an observed sustained intervening template.
    one_b = a.copy()
    one_b[0] = b[0]
    assert (
        q1.endpoint_return(0, (one_b, a), visible)["status"]
        == "unresolved_no_observed_intervening_template"
    )
    assert (
        q1.endpoint_return(0, (b, a), (visible[0], np.zeros(30, bool)))["status"]
        == "unresolved_endpoint_expression"
    )


def test_high_fraction_fragmented_bins_are_not_sustained_observed_expression():
    a = np.tile([0.99, 0.01], (300, 1))
    b = a[:, ::-1].copy()
    # 90% B occupancy, but only0.9s runs: no3second observed expression.
    b[::10] = a[0]
    visible = (np.ones(300, bool), np.ones(300, bool))
    event = q1.endpoint_return(0, (b, a), visible, dt=0.1)
    assert event["intervening_expression_fraction"] == 0.9
    assert_allclose(event["longest_intervening_expression_seconds"], 0.9)
    assert event["status"] == "unresolved_no_observed_intervening_template"


@pytest.mark.parametrize("persistence", [False, True])
def test_same_early_templates_distinguish_return_from_persistence(persistence):
    result = evaluate(fixed_experiment(persistence=persistence))
    assert result["decision"] == (
        "no_observed_return_persistence" if persistence else "observed_return"
    )
    for fold in result["folds"]:
        contrast = fold["forced_endpoint_templates"][
            "anchor_minus_other_nats_per_entry"
        ]
        assert contrast < 0 if persistence else contrast > 0
        assert fold["event"]["transition_time_in_gap"] is None
        assert all(fold["gates"].values())


def test_query_target_spikes_never_change_conditioning_paths():
    fixture = fixed_experiment()
    original = evaluate(fixture)
    data, *rest = fixture
    counts = tuple(y.copy() for y in data.counts)
    # Fold0 conditions on neurons0/2; only its target cells1/3 change.
    counts[-1][:, (1, 3)] = 10
    changed = evaluate((replace(data, counts=counts), *rest))
    for a, b in zip(
        original["folds"][0]["conditioning_probabilities"],
        changed["folds"][0]["conditioning_probabilities"],
        strict=True,
    ):
        assert_array_equal(a, b)
    assert changed["folds"][0]["event"]["status"] == "observed_return"
    assert not changed["folds"][0]["gates"]["heldout_template_contrast"]
    assert changed["folds"][0]["decision"] == "unresolved_failed_gate"
    assert (
        changed["folds"][0]["forced_endpoint_templates"][
            "anchor_minus_other_nats_per_entry"
        ]
        < 0
    )


def test_common_training_support_abstains_on_unknown_context_even_strong_truth():
    result = evaluate(fixed_experiment(unknown=True))
    assert result["decision"] == "unresolved_failed_gate"
    for fold in result["folds"]:
        assert fold["coverage_by_query_visit"] == [1.0, 0.0]
        assert not fold["gates"]["shared_training_support"]
        assert fold["forced_endpoint_templates"]["anchor"]["entries"] == 0
        assert not fold["eligible_bins"][-1].any()


def test_query_counts_cannot_define_training_support():
    fixture = fixed_experiment()
    data, contexts, _, _, _, support = fixture
    before = support.target_masks(data.take_visits((6, 7)), contexts[6:8])
    changed = replace(data, counts=tuple(np.full_like(y, 10000) for y in data.counts))
    after = support.target_masks(changed.take_visits((6, 7)), contexts[6:8])
    for a, b in zip(before, after, strict=True):
        assert_array_equal(a, b)
    assert sum(m.sum() for m in before) == 96


def test_label_permutation_agreement_does_not_require_arbitrary_map_numbers():
    labels = (np.tile([0.99, 0.01], (12, 1)), np.tile([0.01, 0.99], (12, 1)))
    result = q1.alignment_agreement(labels, tuple(g[:, ::-1] for g in labels))
    assert result == {
        "agreement": 1.0,
        "compared_bins": 24,
        "compared_fraction": 1.0,
        "permutation": [1, 0],
    }
    uncertain = tuple(np.full_like(g, 0.5) for g in labels)
    assert q1.alignment_agreement(labels, uncertain)["agreement"] == 0


def test_aligned_single_confident_bin_cannot_qualify_uncertain_initialization():
    fixture = fixed_experiment()
    first = (np.tile([0.99, 0.01], (200, 1)),)
    second = (np.full((200, 2), 0.5),)
    second[0][0] = first[0][0]
    agreement = q1.alignment_agreement(first, second)
    assert agreement["agreement"] == 1.0
    assert agreement["compared_bins"] == 1
    assert agreement["compared_fraction"] == 0.005
    data, contexts, train, probabilities, models, support = fixture
    result = q1.evaluate_arm(
        data,
        contexts,
        train,
        probabilities,
        models,
        support,
        [1.0, 1.0],
        agreement,
        tuple(np.zeros(12, bool) for _ in range(8)),
    )
    assert result["decision"] == "unresolved_failed_gate"
    assert all(not fold["gates"]["aligned_initializations"] for fold in result["folds"])


def test_generator_matched_prefix_and_stable_truth_separate_from_measured_inputs():
    cfg = q1.config(dict(seed=3100, n_neurons=4, bins_per_visit=64, spatial_rank=3))
    arms, truth = q1.generate(cfg)
    for arm in q1.ARMS:
        obs = arms[arm]
        assert len(obs.counts) == 8
        assert "states" not in obs.metadata and "truth" not in obs.metadata
        assert_array_equal(obs.position[7], arms["return"].position[7])
        assert_array_equal(obs.heading[7], arms["return"].heading[7])
        assert_array_equal(obs.stationary[7], arms["return"].stationary[7])
        if q1.FAMILIES[arm] == "early_abab":
            for v in range(6):
                assert_array_equal(obs.counts[v], arms["return"].counts[v])
    assert not np.array_equal(
        arms["stable_sampling"].counts[1], arms["return"].counts[1]
    )
    assert all(np.all(s == 0) for s in truth["stable_sampling"]["cell_states"])
    assert np.all(truth["return"]["cell_states"][6] == 1)
    assert np.all(truth["return"]["cell_states"][7] == 0)
    assert np.all(truth["persistence"]["cell_states"][7] == 1)
    assert_array_equal(arms["return"].counts[7], arms["unsupported_domain"].counts[7])
    assert arms["unsupported_domain"].metadata["geometry_epochs"][-1] == 1


def test_fitter_receives_only_training_measured_arrays_and_declared_precision(
    monkeypatch,
):
    fixture = fixed_experiment()
    train = fixture[2]
    calls = []
    sentinel = object()

    class FakeModel:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def fit(self, x, y, **kwargs):
            assert x.shape == (4, 12, 1)
            assert y.shape == (4, 12, 4)
            assert set(kwargs) == {"obs_mask", "max_iter", "max_newton_iter"}
            assert_allclose(y[:, 0, 0], [1, 10, 1, 10])
            return sentinel

    monkeypatch.setattr(q1, "MultiMapPlaceFieldModel", FakeModel)
    result = q1.fit_candidate(
        train, np.eye(1), k=2, penalty=0.5, start=1, cfg=q1.config(dict(seed=3100))
    )
    assert result is sentinel
    assert calls[0][0] == (2, 1.0)
    assert_allclose(calls[0][1]["penalty"], [[0.5]])


def test_failed_fit_journals_are_retained_and_not_silently_retried(
    monkeypatch, tmp_path
):
    data = fixed_experiment()[0]
    result = {"attempts": []}
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("deliberate optimizer failure")

    monkeypatch.setattr(q1, "fit_candidate", fail)
    cfg = q1.config(dict(seed=3100))
    path = tmp_path / "journal.json"
    assert q1.fit_family(data, np.eye(1), cfg, result, path, "early_abab") is None
    assert len(calls) == 8
    assert len(result["attempts"]) == 8
    saved = json.loads(path.read_text())
    assert all(
        row["status"] == "failed" and "deliberate optimizer failure" in row["error"]
        for row in saved["attempts"]
    )
    assert q1.fit_family(data, np.eye(1), cfg, result, path, "early_abab") is None
    assert len(calls) == 8


def test_resume_rejects_config_or_source_changes_before_generating(
    monkeypatch, tmp_path
):
    path = tmp_path / "journal.json"
    q1.save(path, {"identity_sha256": "different", "status": "completed"})
    monkeypatch.setattr(q1, "source_hashes", lambda: {"source.py": "abc"})
    monkeypatch.setattr(
        q1, "generate", lambda _: pytest.fail("must reject before generation")
    )
    with pytest.raises(ValueError, match="identical config"):
        q1.run(q1.config(dict(seed=3100)), path)


def test_stable_null_does_not_count_abstention_as_negative_control_success():
    fixture = fixed_experiment()
    data, contexts, train, _, models, _ = fixture
    # Identical K1/K2 rate laws give exact predictive equality, a real negative.
    weights = np.full((4, 1, 2), np.log(5.5))
    models[2] = MultiMapPlaceFieldModel.from_parameters(
        weights, [[0.9, 0.1], [0.1, 0.9]], [0.5, 0.5], 1.0
    )
    fitted = dict(train=train, models=models)
    stable = q1.stable_evaluation(fitted, data, contexts, None)
    assert stable["negative_control_pass"]
    assert stable["decision"] == "no_evidence_for_distinct_training_templates"
    unsupported = list(contexts)
    unsupported[-1] = np.ones_like(unsupported[-1])
    unknown = q1.stable_evaluation(fitted, data, tuple(unsupported), None)
    assert not unknown["negative_control_pass"]
    assert unknown["decision"] == "unresolved_stable_null"


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"seed": 2200},
        {"seed": 3100, "draws": 8},
        {"seed": 3100, "role": "final"},
        {"seed": 3100, "role": "confirmation"},
        {"seed": 3300, "role": "development"},
    ],
)
def test_config_rejects_unfrozen_unknown_or_old_seed_requests(raw):
    with pytest.raises(ValueError):
        q1.config(raw)
