"""Analysis acceptance rules use measured information and real independent visits."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    supported_return_diagnostic,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)


@pytest.fixture(scope="module")
def analysis():
    path = (
        Path(__file__).resolve().parents[3]
        / "notebooks/multi_map_mechanism_validation.py"
    )
    spec = spec_from_file_location("mechanism_analysis_test", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nondefault_count_width_and_strict_training_registration_support(analysis):
    experiment = simulate_mechanism(
        MechanismConfig(dt=0.2, n_neurons=4, bins_per_visit=200)
    )
    obs = experiment.observations
    data, _, _ = analysis.measured_design(obs, 1, "elapsed")
    assert data.dt == 0.2
    obs.metadata["matching_confidence"][:4] = np.full((4, 4), 0.94).tolist()
    masks, report = analysis.support_masks(obs, data.masks, threshold=0.98)
    assert np.asarray(report["training_seconds"]).sum() == 0
    assert report["supported_cells"] == 0
    assert not any(m.any() for m in masks[4:])


def test_pooled_position_support_does_not_qualify_an_unobserved_map(analysis):
    design = tuple(np.ones((20, 1)) for _ in range(4))
    counts = tuple(np.zeros((20, 2)) for _ in range(4))
    masks = tuple(np.ones((20, 2), bool) for _ in range(4))
    train = ComparisonVisits(design, counts, masks, 0.1, np.arange(4, dtype=float))
    obs = SimpleNamespace(
        grid_position=np.ones((64, 2)),
        location_bins=tuple(np.full(20, 0 if v % 2 == 0 else 32) for v in range(7)),
        stationary=tuple(np.zeros(20, bool) for _ in range(7)),
        heading=tuple(np.zeros(20) for _ in range(7)),
    )
    train_g = tuple(
        np.tile([1.0, 0.0] if v % 2 == 0 else [0.0, 1.0], (20, 1)) for v in range(4)
    )
    final_g = (np.tile([1.0, 0.0], (20, 1)), np.tile([0.0, 1.0], (20, 1)))
    # Visit5 at location32 is assigned map0; visit6 at location0 is assigned map1.
    # Both locations are pooled-supported, but neither field × map is trained there.
    result = analysis.map_support_fraction(
        obs, train, train_g, final_g, (1,), masks[:2]
    )
    assert result["primary_target_entries"] == 40
    assert result["map_qualified_target_entries"] == 0


def test_binwise_returns_count_independent_map_visits_not_bins():
    occupancy = np.full((4, 2), 0.5)
    presence = np.ones((4, 2), bool)
    path = np.tile([[0.99, 0.01], [0.01, 0.99]], (5, 1))
    query = np.array([[0.98, 0.02], [0.01, 0.99]])
    options = dict(
        predictive_gain=0.03,
        required_comparisons_resolved=True,
        supported_entries=200,
        separation=0.6,
        training_presence=presence,
        training_path=path,
    )
    assert supported_return_diagnostic(occupancy, query, **options)["call"] is True
    presence[1:] = False
    assert supported_return_diagnostic(occupancy, query, **options)["call"] is None
    assert_array_equal(presence.sum(0), [1, 1])


def test_location_partition_is_not_a_shared_map_contrast(analysis):
    train = ComparisonVisits(
        tuple(np.ones((20, 1)) for _ in range(4)),
        tuple(np.zeros((20, 2)) for _ in range(4)),
        tuple(np.ones((20, 2), bool) for _ in range(4)),
        0.1,
        np.arange(4, dtype=float),
    )
    obs = SimpleNamespace(
        grid_position=np.ones((64, 2)),
        location_bins=tuple(np.full(20, 0 if v % 2 == 0 else 32) for v in range(7)),
        stationary=tuple(np.zeros(20, bool) for _ in range(7)),
        heading=tuple(np.zeros(20) for _ in range(7)),
    )
    probabilities = tuple(
        np.tile([1.0, 0.0] if v % 2 == 0 else [0.0, 1.0], (20, 1)) for v in range(7)
    )
    result = analysis.map_support_fraction(
        obs, train, probabilities[:4], probabilities[5:], (1,), train.masks[:2]
    )
    # Each assigned map is well trained at its own location, but neither location
    # supplies a contrast between maps. Repeating laps cannot repair that absence.
    assert result["assigned_map_qualified_target_entries"] == 40
    assert result["assigned_map_fraction"] == 1
    assert result["map_qualified_target_entries"] == 0
    assert result["fraction"] == 0

    obs.location_bins = tuple(np.zeros(20, int) for _ in range(7))
    balanced = analysis.map_support_fraction(
        obs, train, probabilities[:4], probabilities[5:], (1,), train.masks[:2]
    )
    assert balanced["map_qualified_target_entries"] == 40
    assert balanced["fraction"] == 1


def test_real_short_runner_dispatch_reaches_predictive_scoring(analysis, monkeypatch):
    # Exercise actual fits/dispatch without duplicating the scorer or mocking success.
    monkeypatch.setitem(analysis.PROTOCOL, "k", [1])
    monkeypatch.setitem(analysis.PROTOCOL, "penalties", [0.5])
    monkeypatch.setitem(analysis.PROTOCOL, "starts", [0])
    result = analysis.evaluate_record(
        MechanismConfig(seed=1000, n_neurons=2, spatial_rank=2, bins_per_visit=160),
        continuous=False,
    )
    static = [a for a in result["attempts"] if a["name"].startswith("static-")]
    assert len(static) == 2
    assert all("validation" in a for a in static)
    assert all("NameError" not in a.get("error", "") for a in result["attempts"])
    assert all(len(a["validation"]["folds"]) == 2 for a in static)


def test_fitted_return_workflow_collects_only_final_integrated_states(analysis):
    # Dispatch is explicit in the public scores adapter; numerical internals are
    # exercised independently by the uncertain-state posterior test.
    from types import SimpleNamespace

    calls = []

    class Integral:
        def predict(self, data, a, b, **kwargs):
            calls.append(kwargs["collect_state_probabilities"])
            return SimpleNamespace(
                log_likelihood=-1.0,
                observed_target_entries=10,
                nats_per_entry=-0.1,
                resolved=True,
                ess_conditioning=100.0,
                ess_joint=100.0,
                monte_carlo_se=0.001,
                proposal_modes_conditioning=1,
                proposal_modes_joint=1,
                conditioning_probabilities=(np.ones((len(data.design[0]), 1)),),
                label_ambiguous_mass=0.0,
            )

    counts = (np.zeros((3, 2)),)
    data = ComparisonVisits(
        (np.ones((3, 1)),), counts, (np.ones((3, 2), bool),), 0.1, np.array([0.0])
    )
    ordinary = analysis.scores(Integral(), data, seed=1, integrated=True)
    assert calls == [False, False]
    collected = analysis.scores(
        Integral(), data, seed=1, integrated=True, collect_states=True
    )
    assert calls == [False, False, True, True]
    assert len(collected["folds"][0]["conditioning_probabilities"]) == 1
    assert ordinary["folds"][0]["conditioning_probabilities"] == ()


def test_replay_rejects_mutated_support_metadata_and_source(analysis, monkeypatch):
    from dataclasses import asdict

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "notebooks"))
    import multi_map_shared_support_qualification as qualifier

    config = MechanismConfig(n_neurons=2, spatial_rank=2, bins_per_visit=160)
    experiment = simulate_mechanism(config)
    record = dict(
        source_changed_during_run=False,
        config=asdict(config),
        protocol=dict(analysis.PROTOCOL),
        input_sha256=analysis.measured_input_sha256(experiment.observations),
        selected={"static-h1-k2": {"name": "static-h1-k2-p0.5-s0"}},
    )
    # Metadata can change exposure/identity qualification without changing any
    # count or design row. Frozen score equality alone cannot detect that change.
    experiment.observations.metadata["matching_confidence"][0][0] = 0.5
    monkeypatch.setattr(qualifier, "simulate_mechanism", lambda _: experiment)
    with pytest.raises(ValueError, match="measured input hash mismatch"):
        qualifier.qualify(record)
    record["source_changed_during_run"] = True
    with pytest.raises(ValueError, match="changing or incomplete source"):
        qualifier.qualify(record)
