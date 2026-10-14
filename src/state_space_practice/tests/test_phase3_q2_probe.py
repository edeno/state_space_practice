"""Cheap guards for the one-job Q2 numerical canary; no model fits."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

NOTEBOOKS = Path(__file__).resolve().parents[3] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
SPEC = importlib.util.spec_from_file_location(
    "phase3_q2_probe", NOTEBOOKS / "multi_map_phase3_q2_probe.py"
)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 4101},
        {"draws": 32},
        {"role": "confirmation"},
        {"scenario": "return"},
        {"unknown": 1},
    ],
)
def test_one_job_protocol_cannot_silently_expand_or_change(change):
    with pytest.raises(ValueError, match="fixed"):
        probe.config(change)
    assert probe.config({}) == probe.CONFIG


def test_shared_modes_couple_heldout_panels_within_each_map():
    weights = np.random.default_rng(81).normal(size=(4, 17, 2))
    modes = probe.shared_modes(weights, 4)
    assert modes.shape == (4, 17, 2, 4)
    for column, state in enumerate((0, 1, 0, 1)):
        # Every map-specific amplitude affects all cells, so A can inform B.
        assert np.all(np.linalg.norm(modes[:, :, state, column], axis=1) > 0)
        assert_allclose(modes[:, :, 1 - state, column], 0)
    # Directional deformation leaves spatial intercept/stationary/speed alone.
    assert_allclose(modes[:, :4, :, 2:], 0)
    assert_allclose(modes[:, 12:, :, 2:], 0)


def test_static_warm_start_requires_glm_convergence_and_support():
    model = SimpleNamespace(
        converged_=True,
        glm_converged_=np.ones((4, 2), bool),
        glm_supported_=np.ones((4, 2), bool),
    )
    assert probe.eligible(model)
    model.glm_converged_[0, 1] = False
    assert not probe.eligible(model)
    model.glm_converged_[0, 1] = True
    model.glm_supported_[0, 1] = False
    assert not probe.eligible(model)


def test_measured_fixture_exposes_only_training_and_validation_not_heldout():
    train, validation, heading, precision, masks, _ = probe.measured_fixture(
        probe.CONFIG
    )
    assert train.lengths == (1200,) * 4
    assert validation.lengths == (1200,) * 2
    assert train.n_basis == 17 and heading.n_spatial_basis == 4
    assert precision.shape == (17, 17)
    assert train.metadata["field_probability_algorithm"] == "parallel"
    assert validation.metadata["visit_ids"] == ["visit-4", "visit-5"]
    assert len(masks) == 2 and all(m.shape == (1200, 4) for m in masks)
    assert all(m.dtype == np.bool_ for m in masks)
    assert "states" not in train.metadata and "truth" not in train.metadata
    # These hashes include clocks/algorithm/missingness, not heldout count values.
    assert probe.data_hash(train) != probe.data_hash(validation)


def test_existing_receipt_cannot_be_overwritten(tmp_path):
    output = tmp_path / "probe.json"
    output.write_text("retained failure")
    with pytest.raises(ValueError, match="Preserve"):
        probe.run(probe.CONFIG, output)
    assert output.read_text() == "retained failure"


def test_integral_trace_preserves_arguments_results_errors_and_restores_helper(
    monkeypatch, tmp_path
):
    calls = []
    answer = SimpleNamespace(
        log_normalizer=-7.2, ess=80.0, relative_se=0.04, proposal_modes=2
    )

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        if kwargs.get("seed") == 72:
            raise ValueError("deliberate failed AB proposal")
        return answer

    module = probe.uncertainty
    monkeypatch.setattr(module, "gaussian_importance_integral", original)
    result, path, integrand = {}, tmp_path / "trace.json", object()
    with pytest.raises(ValueError, match="failed AB"):
        with probe.normalizer_trace(result, path):
            assert (
                module.gaussian_importance_integral(integrand, 156, draws=512, seed=71)
                is answer
            )
            module.gaussian_importance_integral(integrand, 156, draws=512, seed=72)
    assert module.gaussian_importance_integral is original
    assert calls == [
        ((integrand, 156), {"draws": 512, "seed": 71}),
        ((integrand, 156), {"draws": 512, "seed": 72}),
    ]
    assert result["normalizers"][0]["panel"] == "A"
    assert result["normalizers"][0]["log_normalizer"] == answer.log_normalizer
    assert result["normalizers"][1]["panel"] == "AB"
    assert result["normalizers"][1]["status"] == "failed"
