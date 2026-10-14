"""The diagnostic observes unchanged stationarity decisions and restores helpers."""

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
    "phase3_q2_diagnose", NOTEBOOKS / "multi_map_phase3_q2_diagnose.py"
)
assert SPEC is not None and SPEC.loader is not None
diagnose = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnose)


def test_stationarity_trace_preserves_rejection_and_records_conditioning(
    monkeypatch, tmp_path
):
    calls = []

    def original(result, covariance):
        calls.append((result, covariance))
        return False

    module = diagnose.uncertainty
    monkeypatch.setattr(module, "qualified_stationarity", original)
    optimizer = SimpleNamespace(
        jac=np.array([0.01, 0.02]),
        x=np.array([1.0, -1.0]),
        nit=300,
        nfev=315,
        success=False,
        message="iteration limit",
        fun=12.0,
    )
    covariance = np.diag([10.0, 0.5])
    result = dict(normalizers=[dict(panel="A")])
    with pytest.raises(ValueError, match="preserved failure"):
        with diagnose.stationarity_trace(result, tmp_path / "trace.json"):
            assert not module.qualified_stationarity(optimizer, covariance)
            raise ValueError("preserved failure")
    assert module.qualified_stationarity is original
    assert calls[0][0] is optimizer and calls[0][1] is covariance
    row = result["stationarity"][0]
    assert row["accepted"] is False and row["iterations"] == 300 and row["panel"] == "A"
    assert row["covariance_condition"] == 20
    assert_allclose(row["max_newton_step"], 0.1)
    assert_allclose(row["squared_newton_decrement"], 0.0012)
