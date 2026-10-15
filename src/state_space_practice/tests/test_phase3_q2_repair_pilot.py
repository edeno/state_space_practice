"""Opt-in repair pilots preserve archived training and exact observer sampling."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

NOTEBOOKS = Path(__file__).resolve().parents[3] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
SPEC = importlib.util.spec_from_file_location(
    "q2_repair_pilot", NOTEBOOKS / "multi_map_phase3_q2_repair_pilot.py"
)
assert SPEC is not None and SPEC.loader is not None
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def test_robust_observer_preserves_samples_weights_and_labels_all_three_components(
    tmp_path,
):
    module = pilot.uncertainty

    def likelihood(x, center):
        return -0.5 * (x[0] - center) ** 2

    kwargs = dict(
        arguments=(np.array(0.7),), draws=256, seed=71, proposal_strategy="robust"
    )
    baseline = module.gaussian_importance_integral(likelihood, 1, **kwargs)
    original_minimize = module.minimize
    result = {}
    with pilot.RepairObserver(result, tmp_path / "observer.json").installed():
        observed = module.gaussian_importance_integral(likelihood, 1, **kwargs)
    assert module.minimize is original_minimize
    assert baseline.log_normalizer == observed.log_normalizer
    assert_array_equal(baseline.samples, observed.samples)
    assert_array_equal(baseline.normalized_weights, observed.normalized_weights)
    assert "observer_errors" not in result
    row = result["normalizers"][0]
    components = row["tail_concentration"]["components"]
    assert [r["kind"] for r in components] == [
        "gaussian_mode",
        "student_t_mode",
        "defensive_prior",
    ]
    assert sum(r["draws"] for r in components) == 256
    assert row["proposal_metadata"]["strategy"] == "robust"
    assert row["optimizers"][0]["method"] == "L-BFGS-B"
    with np.load(row["arrays_path"], allow_pickle=False) as arrays:
        assert_array_equal(arrays["samples"], baseline.samples)
        assert set(np.unique(arrays["choices"])) == {0, 1, 2}


def archive_fixture(monkeypatch):
    paths = [
        "src/state_space_practice/multi_map_field_uncertainty.py",
        "notebooks/multi_map_phase3_q2.py",
        "notebooks/multi_map_mechanism_validation.py",
        "src/measurement.py",
    ]
    blobs = {path: f"original {path}".encode() for path in paths}
    old_sources = {
        path: pilot.hashlib.sha256(blob).hexdigest() for path, blob in blobs.items()
    }
    runtime = old_sources | {paths[0]: "new robust source hash"}
    old_freeze = dict(
        source_hashes=old_sources,
        source_inventory_sha256=pilot.digest(old_sources),
        protocol_sha256=pilot.digest(pilot.PROTOCOL),
    )
    old_freeze_bytes = json.dumps(old_freeze).encode()
    original = dict(
        schema=pilot.SCHEMA,
        status="completed",
        role="confirmation",
        seed=4300,
        scenario="return",
        protocol=pilot.PROTOCOL,
        protocol_sha256=pilot.digest(pilot.PROTOCOL),
        source_hashes=old_sources,
        ending_source_hashes=old_sources,
        source_inventory_sha256=pilot.digest(old_sources),
        source_unchanged_during_run=True,
        freeze_sha256=pilot.hashlib.sha256(old_freeze_bytes).hexdigest(),
        identity_sha256=pilot.digest(
            dict(
                scenario="return",
                seed=4300,
                role="confirmation",
                protocol=pilot.PROTOCOL,
                sources=old_sources,
            )
        ),
    )
    raw = json.dumps(original).encode()
    blobs[f"{pilot.ARCHIVE_DIRECTORY}/confirmation-4300-return.json"] = raw
    blobs[f"{pilot.ARCHIVE_DIRECTORY}/confirmation-frozen.json"] = old_freeze_bytes
    helper = "notebooks/multi_map_phase3_q2_failure_diagnose.py"
    blobs[helper] = (pilot.ROOT / helper).read_bytes()
    monkeypatch.setattr(pilot, "archived_bytes", lambda commit, path: blobs[path])
    monkeypatch.setattr(pilot, "source_hashes", lambda: runtime)
    freeze = dict(
        runtime_source_hashes=runtime,
        runtime_source_inventory_sha256=pilot.digest(runtime),
        pilot_source_sha256=pilot.file_sha(Path(pilot.__file__)),
        proposal_strategy="robust",
        original_archive_commit="bab4af0",
    )
    return raw, freeze, runtime, blobs


def test_old_archive_and_new_runtime_bindings_are_separate_and_tamper_checked(
    monkeypatch,
):
    raw, freeze, runtime, blobs = archive_fixture(monkeypatch)
    original, current, archive = pilot.validate_bindings(raw, freeze)
    assert current == runtime and original["source_hashes"] != runtime
    assert archive["original_source_inventory_sha256"] != pilot.digest(runtime)
    with pytest.raises(ValueError, match="archived recording"):
        pilot.validate_bindings(raw + b" ", freeze)
    with pytest.raises(ValueError, match="New candidate"):
        pilot.validate_bindings(raw, freeze | {"pilot_source_sha256": "tampered"})
    runtime["src/measurement.py"] = "unexpected generator change"
    freeze["runtime_source_inventory_sha256"] = pilot.digest(runtime)
    with pytest.raises(ValueError, match="Unapproved runtime"):
        pilot.validate_bindings(raw, freeze)
    runtime["src/measurement.py"] = original["source_hashes"]["src/measurement.py"]
    blobs["src/state_space_practice/multi_map_field_uncertainty.py"] = (
        b"tampered archived implementation"
    )
    with pytest.raises(ValueError, match="Archived original numerical"):
        pilot.validate_bindings(raw, freeze)


@pytest.mark.parametrize("mutate", [False, True])
def test_pilot_uses_opt_in_without_refitting_and_rejects_reference_mutation(
    monkeypatch, tmp_path, mutate
):
    runtime, calls = {"source.py": "fixed"}, []
    original = dict(
        scenario="drift",
        families={"drift_k2": dict(warm_boundary=dict(prior_only_field_count=0))},
    )
    reference = SimpleNamespace(parameters=dict(frozen=1))

    def predict(query, a, b, **kwargs):
        calls.append(kwargs)
        if mutate:
            reference.parameters["frozen"] = 2
        return SimpleNamespace(
            log_likelihood=-2.0,
            log_normalizer_conditioning=-10.0,
            log_normalizer_joint=-12.0,
            ess_conditioning=100.0,
            ess_joint=100.0,
            monte_carlo_se=0.001,
            observed_target_entries=16,
            nats_per_entry=-0.125,
            resolved=True,
            proposal_modes_conditioning=2,
            proposal_modes_joint=2,
            conditioning_probabilities=(),
            label_ambiguous_mass=0.0,
        )

    reference.predict = predict
    masks = (np.ones((4, 4), bool), np.ones((4, 4), bool))
    monkeypatch.setattr(pilot, "validate_bindings", lambda *a: (original, runtime, {}))
    monkeypatch.setattr(
        pilot,
        "reconstruct",
        lambda *a: (reference, SimpleNamespace(n_neurons=4), masks),
    )
    monkeypatch.setattr(pilot, "reference_parameters", lambda ref: ref.parameters)
    monkeypatch.setattr(pilot, "source_hashes", lambda: runtime)
    monkeypatch.setattr(
        pilot.MultiMapPlaceFieldModel,
        "fit",
        lambda *a, **k: pytest.fail("no EM refits"),
    )
    monkeypatch.setattr(
        pilot.uncertainty.FieldDriftReference,
        "fit",
        lambda *a, **k: pytest.fail("no field refits"),
    )
    journal, freeze, output = (
        tmp_path / name for name in ("journal.json", "freeze.json", "pilot.json")
    )
    journal.write_text("{}")
    freeze.write_text("{}")
    if mutate:
        with pytest.raises(ValueError, match="Frozen reference"):
            pilot.run(journal, "drift_k2", 0, [71, 1071], output, freeze)
        assert len(calls) == 1
    else:
        result = pilot.run(journal, "drift_k2", 0, [71, 1071], output, freeze)
        assert result["evidence_role"] == "development_reuse_of_failed_confirmation"
        assert result["training_refits"] == 0 and result["repeat_agreement"]["resolved"]
        assert [r["collect_state_probabilities"] for r in calls] == [True, False]
        assert all(
            r["proposal_strategy"] == "robust" and r["draws"] == 512 for r in calls
        )
