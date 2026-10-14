"""Failure observer preserves numerical calls, samples, errors and helper state."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from state_space_practice.multi_map_comparison import ComparisonVisits

NOTEBOOKS = Path(__file__).resolve().parents[3] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
SPEC = importlib.util.spec_from_file_location(
    "q2_failure_diagnose", NOTEBOOKS / "multi_map_phase3_q2_failure_diagnose.py"
)
assert SPEC is not None and SPEC.loader is not None
diagnose = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnose)


@pytest.mark.parametrize("dynamic_arguments", [False, True])
def test_observer_preserves_exact_integral_samples_weights_and_restores_profile(
    tmp_path,
    dynamic_arguments,
):
    module = diagnose.uncertainty
    original_helpers = {
        name: getattr(module, name)
        for name in (
            "minimize",
            "checked_covariance",
            "qualified_stationarity",
            "gaussian_importance_integral",
            "_importance_kernels",
        )
    }

    def likelihood(x, center=0.7):
        return -0.5 * (x[0] - center) ** 2

    kwargs = {"arguments": (np.asarray(0.7),)} if dynamic_arguments else {}
    baseline = module.gaussian_importance_integral(
        likelihood, 1, draws=128, seed=81, **kwargs
    )
    result, output = {}, tmp_path / "observed.json"
    original_profile = sys.getprofile()
    with diagnose.Observer(result, output).installed():
        observed = module.gaussian_importance_integral(
            likelihood, 1, draws=128, seed=81, **kwargs
        )
    assert sys.getprofile() is original_profile
    for name, helper in original_helpers.items():
        assert getattr(module, name) is helper
    assert observed.log_normalizer == baseline.log_normalizer
    assert observed.ess == baseline.ess
    assert_array_equal(observed.samples, baseline.samples)
    assert_array_equal(observed.normalized_weights, baseline.normalized_weights)
    assert_array_equal(observed.log_normalized_weights, baseline.log_normalized_weights)
    row = result["normalizers"][0]
    assert row["panel"] == "A" and row["status"] == "completed"
    assert row["sampling_reached"] and "observer_errors" not in result
    with np.load(row["arrays_path"], allow_pickle=False) as captured:
        assert_array_equal(captured["samples"], baseline.samples)
        assert_allclose(
            captured["log_weights"],
            captured["values"] + captured["log_prior"] - captured["log_proposal"],
            atol=0,
        )
        assert_array_equal(captured["normalized"], baseline.normalized_weights)
    assert row["arrays_sha256"] == diagnose.file_sha(Path(row["arrays_path"]))


def test_curvature_rejection_is_unchanged_and_prechecker_eigenvalues_survive(tmp_path):
    module = diagnose.uncertainty

    def likelihood(x):
        # Proper two-well target; zero is a stationary saddle of the objective.
        return -0.25 * (x[0] ** 2 - 1) ** 2 + 0.5 * x[0] ** 2

    with pytest.raises(ValueError) as baseline:
        module.gaussian_importance_integral(likelihood, 1, draws=64, seed=81)
    result, original = {}, module.checked_covariance
    with pytest.raises(ValueError) as observed:
        with diagnose.Observer(result, tmp_path / "curvature.json").installed():
            module.gaussian_importance_integral(likelihood, 1, draws=64, seed=81)
    assert str(observed.value) == str(baseline.value)
    assert module.checked_covariance is original
    row = result["normalizers"][0]
    assert row["status"] == "failed" and not row["sampling_reached"]
    optimizer = row["optimizers"][0]
    assert optimizer[
        "success"
    ]  # SciPy stops at zero gradient; curvature still rejects.
    curvature = optimizer["curvatures"][0]
    assert_allclose(curvature["eigenvalues"], [-1.0])
    assert_allclose(curvature["gradient_negative_eigenspace_projections"], [0.0])
    assert curvature["accepted"] is False


def test_tail_summary_exposes_single_draw_dominance_and_component_mass():
    values = dict(
        normalized=np.array([0.98, 0.01, 0.01]),
        choices=np.array([0, 1, 1]),
        modes=[(np.zeros(1), np.eye(1), 0.0)],
        values=np.array([10.0, 0.0, 0.0]),
        log_prior=np.array([-2.0, -1.0, -1.0]),
        log_proposal=np.array([-1.0, -1.0, -1.0]),
        log_weights=np.array([9.0, 0.0, 0.0]),
    )
    summary = diagnose.tail_summary(values)
    assert summary["top1_mass"] == 0.98 and summary["draws_for_95percent_mass"] == 1
    assert_allclose(summary["components"][0]["target_mass"], 0.98)
    assert_allclose(summary["components"][1]["target_mass"], 0.02)
    assert summary["logweight_decomposition_max_error"] == 0


def test_original_prediction_match_requires_exact_failure_or_tight_all_scalar_agreement():
    failed = dict(status="failed", error="original curvature error")
    assert diagnose.replay_agreement(failed, failed)["matched"]
    assert not diagnose.replay_agreement(failed, dict(failed, error="different"))[
        "matched"
    ]
    replay = dict(
        status="completed",
        log_likelihood=-4.0,
        log_a=-8.0,
        log_ab=-12.0,
        ess_a=2.0,
        ess_ab=3.0,
        mc_se_nats=0.2,
        entries=40,
        resolved=False,
    )
    original = dict(
        status="completed",
        log_likelihood=-4.0,
        log_normalizer_conditioning=-8.0,
        log_normalizer_joint=-12.0,
        ess_conditioning=2.0,
        ess_joint=3.0,
        mc_se_nats=0.2,
        entries=40,
        api_resolved=False,
    )
    assert diagnose.replay_agreement(replay, original)["matched"]
    assert not diagnose.replay_agreement(dict(replay, ess_ab=3.01), original)["matched"]
    assert not diagnose.replay_agreement(dict(replay, ess_ab=float("nan")), original)[
        "matched"
    ]


def test_reconstruction_verifies_mask_and_parameter_hash_without_fitting(
    monkeypatch, tmp_path
):
    sources = {"source.py": "frozen"}
    module = diagnose.uncertainty
    data = ComparisonVisits(
        tuple(np.ones((4, 1)) for _ in range(8)),
        tuple(np.zeros((4, 4)) for _ in range(8)),
        tuple(np.ones((4, 4), bool) for _ in range(8)),
        0.2,
        np.arange(8, dtype=float),
        {"field_probability_algorithm": "parallel"},
    )
    train, query = data.take_visits((0, 1, 2, 3)), data.take_visits((6, 7))
    model = diagnose.MultiMapPlaceFieldModel.from_parameters(
        np.zeros((4, 1, 2)), np.eye(2), [0.5, 0.5], 0.2
    )
    reference = module.FieldDriftReference(
        model,
        np.zeros((4, 1, 2, 4)),
        0.2,
        np.eye(1),
        train.clocks,
        np.zeros(20),
        np.eye(20),
        0.0,
        True,
        train,
    )
    parameters = diagnose.reference_parameters(reference)
    monkeypatch.setattr(diagnose, "source_hashes", lambda: sources)
    monkeypatch.setattr(diagnose, "validate_request", lambda *a: "freeze")
    monkeypatch.setattr(
        diagnose,
        "simulate_mechanism",
        lambda *a: SimpleNamespace(observations=object()),
    )
    monkeypatch.setattr(diagnose, "measured_design", lambda *a: (data, None, np.eye(1)))
    monkeypatch.setattr(diagnose, "support_masks", lambda *a, **k: (data.masks, {}))
    monkeypatch.setattr(
        diagnose.MultiMapPlaceFieldModel,
        "fit",
        lambda *a, **k: pytest.fail("no EM refits"),
    )
    monkeypatch.setattr(
        module.FieldDriftReference,
        "fit",
        lambda *a, **k: pytest.fail("no field refits"),
    )
    result = dict(
        schema=diagnose.SCHEMA,
        status="completed",
        role="confirmation",
        seed=4300,
        scenario="return",
        protocol=diagnose.PROTOCOL,
        protocol_sha256=diagnose.digest(diagnose.PROTOCOL),
        source_hashes=sources,
        ending_source_hashes=sources,
        source_inventory_sha256=diagnose.digest(sources),
        source_unchanged_during_run=True,
        freeze_sha256="freeze",
        identity_sha256=diagnose.digest(
            dict(
                scenario="return",
                seed=4300,
                role="confirmation",
                protocol=diagnose.PROTOCOL,
                sources=sources,
            )
        ),
        training_measured_sha256=diagnose.measured_hash(train),
        query_measured_sha256=diagnose.measured_hash(query),
        target_masks_sha256=diagnose.digest(data.masks[6:8]),
        families={
            "drift_k2": dict(
                status="completed",
                parameters=parameters,
                training_objective=0.0,
                frozen_parameters_sha256=diagnose.digest(parameters),
                frozen_parameters_unchanged=True,
            )
        },
    )
    path = tmp_path / "journal.json"
    diagnose.save(path, result)
    _, restored, _, _ = diagnose.reconstruct(
        path, tmp_path / "freeze.json", "drift_k2", 0, [71]
    )
    assert diagnose.digest(diagnose.reference_parameters(restored)) == diagnose.digest(
        parameters
    )
    result["target_masks_sha256"] = "tampered"
    diagnose.save(path, result)
    with pytest.raises(ValueError, match="target mask"):
        diagnose.reconstruct(path, tmp_path / "freeze.json", "drift_k2", 0, [71])
    assert json.loads(path.read_text())["target_masks_sha256"] == "tampered"
