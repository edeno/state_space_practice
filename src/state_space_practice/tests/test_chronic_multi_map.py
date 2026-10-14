"""Coordinate-stable generation, dropout, recurrence and training-only support."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.recording_support import recording_support
from state_space_practice.recordings import NpyRecording
from state_space_practice.simulate.chronic_multi_map import ChronicMultiMapRecording


@pytest.fixture(scope="module")
def recovery_runner():
    # Load the actual analysis entry point; notebooks are not installed modules.
    path = (
        Path(__file__).resolve().parents[3]
        / "notebooks/multi_map_chronic_validation.py"
    )
    spec = importlib.util.spec_from_file_location("chronic_recovery_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generator_draws_do_not_depend_on_block_sizes(tmp_path):
    reader = ChronicMultiMapRecording(
        n_neurons=7, n_basis=4, n_grid=12, lengths=(100, 100, 100)
    )
    whole = reader.read_counts(1, 0, 100, slice(0, 7))
    pieces = np.concatenate(
        [
            np.concatenate(
                [
                    reader.read_counts(
                        1, start, min(start + 13, 100), slice(n, min(n + 3, 7))
                    ).counts
                    for n in range(0, 7, 3)
                ],
                axis=1,
            )
            for start in range(0, 100, 13)
        ]
    )
    assert_array_equal(pieces, whole.counts)
    manifest = reader.export(tmp_path / "input", chunk_size=17, neuron_batch_size=2)
    disk = NpyRecording(manifest)
    assert_array_equal(
        disk.read_counts(1, 0, 100, slice(0, 7)).counts,
        np.where(whole.mask, whole.counts, 0),
    )
    assert_array_equal(disk.read_counts(1, 0, 100, slice(0, 7)).mask, whole.mask)
    assert_allclose(disk.read_design(1, 3, 20), reader.read_design(1, 3, 20))


def test_appending_short_heldout_visit_cannot_change_training_data():
    kwargs = dict(n_neurons=7, n_basis=4, n_grid=12, dwell_bins=800, seed=615)
    training = ChronicMultiMapRecording(lengths=(3200, 3200, 3200), **kwargs)
    extended = ChronicMultiMapRecording(lengths=(3200, 3200, 3200, 320), **kwargs)
    for visit in range(3):
        assert_array_equal(
            training.true_states(visit, 0, 3200), extended.true_states(visit, 0, 3200)
        )
        assert_array_equal(
            training.read_design(visit, 0, 3200), extended.read_design(visit, 0, 3200)
        )
        a, b = [
            r.read_counts(visit, 0, 3200, slice(0, 7)) for r in (training, extended)
        ]
        assert_array_equal(a.counts, b.counts)
        assert_array_equal(a.mask, b.mask)


def test_poisson_generator_mean_and_variance():
    reader = ChronicMultiMapRecording(
        n_neurons=4, n_basis=4, n_grid=12, lengths=(30000,), dt=0.2, dropout=False
    )
    block = reader.read_counts(0, 0, 30000, slice(0, 4))
    eta = np.einsum(
        "tb,nbk->tnk", reader.read_design(0, 0, 30000), reader.truth_weights
    )
    states = reader.true_states(0, 0, 30000)
    mu = reader.dt * np.exp(
        np.take_along_axis(eta, states[:, None, None], axis=-1)[:, :, 0]
    )
    residual = block.counts - mu
    assert abs(residual.sum()) < 5 * np.sqrt(mu.sum())
    # The squared centered residual has conditional mean mu, even across fields/maps.
    uncertainty = np.sqrt(np.sum(mu + 2 * mu**2))
    assert abs(np.sum(residual**2 - mu)) < 5 * uncertainty


def test_support_distinguishes_unvisited_and_observed_silence(tmp_path):
    reader = ChronicMultiMapRecording(
        n_neurons=2, n_basis=3, n_grid=8, lengths=(4, 4, 4), dropout=False
    )
    reader.read_indices = lambda visit, start, stop: np.arange(start, stop) % 8
    paths = []
    for visit in range(3):
        path = tmp_path / f"gamma-{visit}.npy"
        np.save(path, np.tile([1.0, 0.0], (4, 1)))
        paths.append(path)
    support = recording_support(
        reader, paths, (0,), dt=0.1, chunk_size=2, minimum_visit_seconds=0.1
    )
    assert support.exposure_seconds[7, 0, 0] == 0
    assert support.independent_visits[0, 0, 0] == 3
    assert not support.supported(minimum_seconds=0.1, minimum_visits=2)[7, 0, 0]
    assert support.supported(minimum_seconds=0.1, minimum_visits=2)[0, 0, 0]
    saved = support.exposure_seconds.copy()
    # Evaluating a later observation cannot revise saved training exposure.
    reader.read_counts(0, 4, 8, slice(0, 1))
    assert_array_equal(support.exposure_seconds, saved)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [921, 922, 923])
def test_shared_maps_recover_across_dropout_visits(tmp_path, seed):
    reader = ChronicMultiMapRecording(
        n_neurons=16,
        n_basis=8,
        n_grid=64,
        lengths=(3200, 3200, 3200),
        dt=0.1,
        seed=seed,
        dropout=True,
    )
    model = MultiMapPlaceFieldModel(
        2, 0.1, penalty=0.2, seed=seed, init_window_bins=400, neuron_batch_size=8
    )
    model.fit_recording(
        reader,
        work_dir=tmp_path / "fit",
        chunk_size=400,
        max_iter=15,
        retain_posterior=True,
        support_neurons=(0, 1),
    )
    # Freeze one training-derived permutation, applied unchanged to all visits.
    inferred = model.streaming_result_.read("smoothed", sequence=0).argmax(1)
    truth = reader.true_states(0, 0, 3200)
    direct = (inferred == truth).mean()
    permutation = np.array([0, 1]) if direct >= 0.5 else np.array([1, 0])
    for visit in range(3):
        inferred = model.streaming_result_.read("smoothed", sequence=visit).argmax(1)
        truth = reader.true_states(visit, 0, 3200)
        assert (permutation[inferred] == truth).mean() > 0.95
    actual = np.exp(
        np.einsum("gb,nbk->gnk", reader.design_grid(), np.asarray(model.weights_))
    )
    expected = np.exp(
        np.einsum(
            "gb,nbk->gnk", reader.design_grid(), reader.truth_weights[:, :, permutation]
        )
    )
    correlations = np.array(
        [
            [np.corrcoef(actual[:, n, k], expected[:, n, k])[0, 1] for k in range(2)]
            for n in range(16)
        ]
    )
    assert np.min(correlations[np.asarray(model.glm_supported_)]) > 0.9
    assert np.min(model.identity_overlap_) > 0
    assert model.recording_support_.neuron_indices == (0, 1)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [921, 922, 923])
def test_report_fixture_is_pure_aba_and_retains_unsupported_fields(
    tmp_path, seed, recovery_runner
):
    recording = recovery_runner.PureVisitRecording(seed)
    for visit in range(5):
        assert_array_equal(recording.generator.true_states(visit, 0, 3200), visit % 2)
    metrics = recovery_runner.run_seed(seed, tmp_path)
    assert metrics["converged"]
    assert metrics["status"] == "converged"
    assert np.min(metrics["training_accuracy"]) > 0.95
    assert np.min(metrics["heldout_conditional_state_accuracy"]) > 0.95
    assert metrics["qualified_field_count"] == 30
    assert min(metrics["qualified_field_counts_by_map"]) >= 14
    assert metrics["unsupported_neuron_map_count"] == 2
    assert sorted(metrics["maximum_independent_visits_by_map"]) == [1, 2]
    assert np.isfinite(metrics["heldout_forward_score"])
    assert metrics["qualified_rate_nrmse"] < metrics["unconditional_rate_nrmse"]
    # Regress the actual report without changing its recovery acceptance gate.
    # Its seed-923 near miss and every unsupported field remain in the evidence.
    reference = {
        921: 0.9625563588933637,
        922: 0.9489887297034574,
        923: 0.8984642529599761,
    }
    assert_allclose(
        metrics["minimum_qualified_field_correlation"], reference[seed], rtol=1e-10
    )
    assert metrics["minimum_unconditional_field_correlation"] < 0


def test_recovery_runner_records_failed_seed_and_denominator(
    tmp_path, monkeypatch, recovery_runner
):
    import json
    import sys

    runner = recovery_runner

    def failure(seed, out):
        raise RuntimeError("injected fitting failure")

    monkeypatch.setattr(runner, "run_seed", failure)
    monkeypatch.setattr(
        sys, "argv", ["recovery", "--out", str(tmp_path), "--seeds", "4", "5"]
    )
    runner.main()
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["attempted"] == 2
    assert report["outcomes"]["failed"] == 2
    assert report["outcomes"]["converged"] == 0
    assert len(report["results"]) == 2
    assert all(row["error_type"] == "RuntimeError" for row in report["results"])
