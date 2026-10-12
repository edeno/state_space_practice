"""Degraded predictions must fail the physical/state recovery checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from state_space_practice.simulate.multi_map_evaluation import (
    field_negative_control,
    rate_nrmse,
    state_negative_control,
)


def test_neuron_reassignment_and_rate_amplitude_errors_are_detected():
    x = np.linspace(0, 1, 40)
    truth = 0.2 + 15 * np.stack(
        [np.exp(-(((x - 0.15) / 0.1) ** 2)), np.exp(-(((x - 0.8) / 0.1) ** 2))], axis=1
    )
    results = field_negative_control(truth, truth)
    assert results["rate_nrmse"] == 0
    assert results["neuron_reassigned_rate_nrmse"] > 1
    # Correlation alone would miss this amplitude error.
    assert_allclose(rate_nrmse(truth * 2, truth), 1.0)
    assert rate_nrmse(truth, truth, support=np.zeros(len(x), dtype=bool)) is None
    with pytest.raises(ValueError):
        rate_nrmse(truth, truth, support=np.ones(3, dtype=bool))


def test_state_inversion_cannot_be_hidden_by_realigning_test_labels():
    states = np.repeat([0, 1, 0], 20).astype(np.int64)
    probabilities = np.where(states == 1, 0.95, 0.05)
    results = state_negative_control(probabilities, states)
    assert results["accuracy"] == 1
    assert results["inverted_accuracy"] == 0
    assert_allclose(results["brier"], 0.0025)
    assert_allclose(results["inverted_brier"], 0.9025)
    with pytest.raises(ValueError):
        state_negative_control(probabilities + 2, states)


def test_validation_runner_help_stays_executable():
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "notebooks/multi_map_place_field_validation.py"),
            "--help",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--basis-worker" in result.stdout
    assert "--profile-worker" in result.stdout
