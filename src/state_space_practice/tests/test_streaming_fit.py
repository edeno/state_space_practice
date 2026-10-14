"""Streamed field/transition updates, deterministic restart and reader integrity."""

import json

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.fitted_state import is_set
from state_space_practice.multi_map_place_field import update_map_weights
from state_space_practice.recordings import ArrayRecording, NpyRecording, VisitSubset
from state_space_practice.streaming_fit import (
    glm_block_statistics,
    update_recording_weights,
)
from state_space_practice.transition_covariates import TransitionCovariateScaling


@pytest.fixture
def recording():
    rng = np.random.default_rng(663)
    grid = np.c_[np.ones(5), np.linspace(-1, 1, 5)]
    z = [grid[np.arange(length) % 5] for length in [45, 35, 40]]
    y = [rng.poisson(0.6, (len(design), 4)).astype(float) for design in z]
    mask = [np.ones(counts.shape, bool) for counts in y]
    mask[0][8:12] = False
    mask[1][:, 3] = False
    gamma = [rng.dirichlet([2, 2], len(design)) for design in z]
    reader = ArrayRecording(z, y, masks=mask)
    return reader, z, y, mask, gamma, grid


def test_stream_statistics_are_observed_only(recording):
    _, z, y, mask, gamma, _ = recording
    w = np.random.default_rng(2).normal(size=(4, 2, 2))
    values = glm_block_statistics(
        jnp.asarray(z[0]),
        jnp.asarray(y[0]),
        jnp.asarray(mask[0]),
        jnp.asarray(gamma[0]),
        jnp.asarray(w),
        0.2,
    )
    assert_allclose(values.exposure, mask[0].T @ gamma[0], rtol=1e-12)
    altered = y[0].copy()
    altered[~mask[0]] = np.nan
    other = glm_block_statistics(
        jnp.asarray(z[0]),
        jnp.asarray(altered),
        jnp.asarray(mask[0]),
        jnp.asarray(gamma[0]),
        jnp.asarray(w),
        0.2,
    )
    assert_array_equal(other.gradient, values.gradient)
    assert_array_equal(other.curvature, values.curvature)


@pytest.mark.parametrize("indexed", [False, True])
def test_streamed_glm_matches_dense_frozen_q(recording, tmp_path, indexed):
    reader, z, y, mask, gamma, grid = recording
    if indexed:
        reader.design_grid = lambda: grid
        reader.read_indices = lambda visit, start, stop: np.arange(start, stop) % 5
    w = np.random.default_rng(6).normal(scale=0.1, size=(4, 2, 2))
    model = MultiMapPlaceFieldModel.from_parameters(
        w, [[0.8, 0.2], [0.2, 0.8]], [0.5, 0.5], 0.2, penalty=0.6, neuron_batch_size=2
    )
    paths = []
    for visit, g in enumerate(gamma):
        path = tmp_path / f"gamma-{visit}.npy"
        np.save(path, g)
        paths.append(path)
    dense = update_map_weights(
        jnp.asarray(np.concatenate(z)),
        jnp.asarray(np.concatenate(y)),
        jnp.asarray(np.concatenate(gamma)),
        0.6 * jnp.eye(2),
        model.weights_,
        0.2,
        obs_mask=np.concatenate(mask),
        neuron_batch_size=2,
    )
    update_recording_weights(model, reader, paths, chunk_size=7)
    assert_allclose(model.weights_, dense.weights, rtol=2e-8, atol=2e-8)
    assert_array_equal(model.glm_supported_, True)


@pytest.mark.slow
@pytest.mark.parametrize("covariates", [False, True])
def test_checkpoint_restart_matches_uninterrupted_fit(recording, tmp_path, covariates):
    reader, z, y, mask, gamma, _ = recording
    if covariates:
        reader = ArrayRecording(
            z,
            y,
            masks=mask,
            covariates=[np.linspace(-1, 1, len(v))[:, None] for v in z],
        )
    kwargs = dict(chunk_size=7, max_newton_iter=20, tol=1e-12)

    def initial(visit, start, stop):
        return gamma[visit][start:stop]

    a = MultiMapPlaceFieldModel(
        2, 0.2, penalty=0.6, neuron_batch_size=2, transition_pseudocount=0.2
    )
    a.fit_recording(
        reader, work_dir=tmp_path / "full", max_iter=3, initial=initial, **kwargs
    )
    b = MultiMapPlaceFieldModel(
        2, 0.2, penalty=0.6, neuron_batch_size=2, transition_pseudocount=0.2
    )
    b.fit_recording(
        reader, work_dir=tmp_path / "resume", max_iter=2, initial=initial, **kwargs
    )
    c = MultiMapPlaceFieldModel(
        2, 0.2, penalty=0.6, neuron_batch_size=2, transition_pseudocount=0.2
    )
    c.fit_recording(
        reader, work_dir=tmp_path / "resume", max_iter=3, resume=True, **kwargs
    )
    assert_allclose(c.log_likelihood_history_, a.log_likelihood_history_, rtol=1e-12)
    assert_allclose(c.weights_, a.weights_, rtol=1e-12, atol=1e-12)
    assert_allclose(c.transition_matrix_, a.transition_matrix_, rtol=1e-12, atol=1e-12)
    if covariates:
        assert_allclose(
            c.transition_weights_, a.transition_weights_, rtol=1e-12, atol=1e-12
        )
    assert not is_set(c, "smoothed_map_prob_")
    assert c.streaming_result_.path is None
    with pytest.raises(ValueError, match="configuration/source"):
        c.fit_recording(
            reader, work_dir=tmp_path / "resume", max_iter=4, resume=True, chunk_size=8
        )


def test_npy_reader_uses_exact_design_rows_and_masks(recording, tmp_path):
    _, z, y, mask, _, grid = recording
    np.save(tmp_path / "grid.npy", grid)
    visits = []
    for visit in range(3):
        length = len(z[visit])
        for name, array in [
            ("counts", y[visit]),
            ("mask", mask[visit]),
            ("indices", np.arange(length) % 5),
        ]:
            np.save(tmp_path / f"{visit}-{name}.npy", array)
        visits.append(
            dict(
                length=length,
                counts=f"{visit}-counts.npy",
                mask=f"{visit}-mask.npy",
                indices=f"{visit}-indices.npy",
            )
        )
    manifest = dict(
        fingerprint="fixture",
        n_basis=2,
        design_grid="grid.npy",
        metadata=dict(
            neuron_ids=list(range(4)),
            basis_version="fixture-1",
            geometry_version="fixture-1",
        ),
        visits=visits,
    )
    path = tmp_path / "recording.json"
    path.write_text(json.dumps(manifest))
    reader = NpyRecording(path)
    assert_allclose(reader.read_design(0, 3, 9), z[0][3:9])
    block = reader.read_counts(0, 7, 13, slice(1, 3))
    assert_array_equal(block.mask, mask[0][7:13, 1:3])
    assert_array_equal(block.counts[~block.mask], 0)
    before = reader.fingerprint
    changed = y[0].copy()
    changed[0, 0] += 1
    np.save(tmp_path / "0-counts.npy", changed)
    assert reader.fingerprint != before


def test_transition_scaling_pools_only_real_training_edges(recording):
    _, z, y, mask, _, _ = recording
    u = [np.c_[np.arange(len(v)), np.ones(len(v))] for v in z]
    padded = np.full((3, 45, 2), np.nan)
    for visit, values in enumerate(u):
        padded[visit, : len(values)] = values
        padded[visit, 0] = [99999, 99999]
    a = TransitionCovariateScaling.fit_sequences(padded, [45, 35, 40])
    reader = ArrayRecording(z, y, masks=mask, covariates=u)
    b = TransitionCovariateScaling.fit_recording(reader, chunk_size=7)
    expected = np.concatenate([values[1:] for values in u])
    assert_allclose(a.mean, expected.mean(0), rtol=1e-12)
    assert_allclose(b.mean, a.mean, rtol=1e-12)
    assert_allclose(b.scale, a.scale, rtol=1e-12)
    assert a.scale[1] == 1
    frozen = a.mean.copy()
    a.transform(np.full((2, 4, 2), 1e6))
    assert_array_equal(a.mean, frozen)


@pytest.mark.slow
def test_mid_iteration_failure_restarts_from_last_accepted_checkpoint(
    recording, tmp_path, monkeypatch
):
    import state_space_practice.streaming_fit as implementation

    reader, _, _, _, gamma, _ = recording
    original = implementation.update_recording_weights
    calls = 0

    def fail_after_initialization(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)

    def initial(visit, start, stop):
        return gamma[visit][start:stop]

    kwargs = dict(chunk_size=7, max_iter=3, tol=1e-12, initial=initial)
    full = MultiMapPlaceFieldModel(
        2, 0.2, penalty=0.6, neuron_batch_size=2
    ).fit_recording(reader, work_dir=tmp_path / "full", **kwargs)
    monkeypatch.setattr(
        implementation, "update_recording_weights", fail_after_initialization
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        MultiMapPlaceFieldModel(2, 0.2, penalty=0.6, neuron_batch_size=2).fit_recording(
            reader, work_dir=tmp_path / "restart", **kwargs
        )
    assert (tmp_path / "restart" / "checkpoint.npz").exists()
    monkeypatch.setattr(implementation, "update_recording_weights", original)
    recovered = MultiMapPlaceFieldModel(
        2, 0.2, penalty=0.6, neuron_batch_size=2
    ).fit_recording(reader, work_dir=tmp_path / "restart", resume=True, **kwargs)
    assert_allclose(
        recovered.log_likelihood_history_, full.log_likelihood_history_, rtol=1e-12
    )
    assert_allclose(recovered.weights_, full.weights_, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_disjoint_panels_flag_insufficient_map_identity_and_schema_mismatch(tmp_path):
    rng = np.random.default_rng(8)
    z = [np.ones((20, 1)) for _ in range(3)]
    y = [rng.poisson(0.5, (20, 3)) for _ in range(3)]
    mask = [np.broadcast_to(np.arange(3) == visit, (20, 3)) for visit in range(3)]
    metadata = dict(neuron_ids=["a", "b", "c"], basis_version="1", geometry_version="1")
    reader = ArrayRecording(z, y, masks=mask, metadata=metadata)
    model = MultiMapPlaceFieldModel(1, 0.1).fit_recording(
        reader, work_dir=tmp_path / "fit", chunk_size=7, max_iter=3
    )
    assert not model.identity_overlap_connected_
    assert_array_equal(np.asarray(model.identity_overlap_) - np.eye(3), 0)
    mismatched = ArrayRecording(
        z, y, masks=mask, metadata={**metadata, "neuron_ids": ["b", "a", "c"]}
    )
    with pytest.raises(ValueError, match="schema differs"):
        model.predict_recording(mismatched)


@pytest.mark.slow
@pytest.mark.parametrize("covariates", [False, True])
def test_checkpoint_replaces_optional_state_on_reused_model(
    recording, tmp_path, covariates
):
    _, z, y, mask, gamma, _ = recording
    kwargs = dict(penalty=0.6, neuron_batch_size=2, transition_pseudocount=0.2)
    reader = ArrayRecording(
        z,
        y,
        masks=mask,
        covariates=[np.linspace(-1, 1, len(v))[:, None] for v in z]
        if covariates
        else None,
    )
    fit_kwargs = dict(chunk_size=7, tol=1e-12)
    saved = MultiMapPlaceFieldModel(2, 0.2, **kwargs).fit_recording(
        reader,
        work_dir=tmp_path / "fit",
        max_iter=1,
        initial=lambda v, s, e: gamma[v][s:e],
        **fit_kwargs,
    )
    # Begin in the opposite transition mode, exercising replacement, not merely
    # a fresh-model restore. A retained dense fit also leaves private covariates.
    reused = MultiMapPlaceFieldModel.from_parameters(
        saved.weights_,
        saved.transition_matrix_,
        saved.init_map_prob_,
        0.2,
        transition_weights=None if covariates else np.zeros((1, 2, 1)),
        **kwargs,
    )
    if not covariates:
        reused._transition_covariates = jnp.full((17, 1), 123.0)
    reused.fit_recording(
        reader, work_dir=tmp_path / "fit", resume=True, max_iter=2, **fit_kwargs
    )
    fresh = MultiMapPlaceFieldModel(2, 0.2, **kwargs).fit_recording(
        reader, work_dir=tmp_path / "fit", resume=True, max_iter=2, **fit_kwargs
    )
    assert_allclose(reused.weights_, fresh.weights_, rtol=1e-12, atol=1e-12)
    assert_allclose(
        reused.log_likelihood_history_, fresh.log_likelihood_history_, rtol=1e-12
    )
    assert is_set(reused, "transition_weights_") == covariates
    assert is_set(reused, "transition_logits_") == covariates
    if covariates:
        assert_allclose(
            reused.transition_weights_, fresh.transition_weights_, rtol=1e-12
        )
    else:
        assert reused._transition_covariates is None


def test_visit_subset_aligns_retained_metadata_and_nested_provenance(tmp_path):
    reader = ArrayRecording(
        [np.ones((4, 1)) for _ in range(3)],
        [np.zeros((4, 1)) for _ in range(3)],
        metadata={
            "neuron_ids": ["cell"],
            "visit_ids": ["a", "b", "c"],
            "timestamps": [10, 20, 30],
            "session_ids": ["s1", "s1", "s2"],
            "per_visit": {"geometry": ["g1", "g2", "g3"]},
        },
    )
    subset = VisitSubset(reader, (2, 0))
    nested = VisitSubset(subset, (1,))
    assert nested.metadata["source_visit_indices"] == [0]
    assert nested.metadata["visit_ids"] == ["a"]
    assert reader.metadata["visit_ids"] == ["a", "b", "c"]
    model = MultiMapPlaceFieldModel.from_parameters(
        np.zeros((1, 1, 1)), [[1]], [1], 0.1
    )
    result = model.predict_recording(
        subset, retention="disk", output=tmp_path / "result", chunk_size=2
    )
    metadata = json.loads((result.path / "result.json").read_text())["metadata"]
    assert metadata["visit_ids"] == ["c", "a"]
    assert metadata["timestamps"] == [30, 10]
    assert metadata["session_ids"] == ["s2", "s1"]
    assert metadata["per_visit"]["geometry"] == ["g3", "g1"]


@pytest.mark.parametrize("fortran", [False, True])
def test_npy_covariate_reads_are_owned_bounded_copies(tmp_path, fortran):
    covariates = np.arange(120).reshape(30, 4).astype(float)
    if fortran:
        covariates = np.asfortranarray(covariates)
    for name, values in [
        ("covariates", covariates),
        ("counts", np.zeros((30, 1))),
        ("design", np.ones((30, 1))),
    ]:
        np.save(tmp_path / f"{name}.npy", values)
    manifest = dict(
        fingerprint="owned-block",
        n_basis=1,
        n_covariates=4,
        metadata=dict(neuron_ids=["cell"]),
        visits=[
            dict(
                length=30,
                counts="counts.npy",
                design="design.npy",
                covariates="covariates.npy",
            )
        ],
    )
    (tmp_path / "recording.json").write_text(json.dumps(manifest))
    reader = NpyRecording(tmp_path / "recording.json")
    block = reader.read_covariates(0, 7, 12)
    assert block.flags.owndata
    assert not isinstance(block, np.memmap)
    assert not np.shares_memory(block, reader._visits[0]["covariates"])
    assert_array_equal(block, covariates[7:12])
    block[:] = -999
    assert_array_equal(reader.read_covariates(0, 7, 12), covariates[7:12])


@pytest.mark.slow
def test_array_source_edit_rejects_restart(recording, tmp_path):
    reader, _, _, _, gamma, _ = recording
    kwargs = dict(chunk_size=7, max_iter=1, tol=1e-12)
    model = MultiMapPlaceFieldModel(2, 0.2, neuron_batch_size=2).fit_recording(
        reader,
        work_dir=tmp_path / "fit",
        initial=lambda v, s, e: gamma[v][s:e],
        **kwargs,
    )
    before = reader.fingerprint
    reader._counts[0][0, 0] += 1
    assert reader.fingerprint != before
    old_weights = np.array(model.weights_)
    with pytest.raises(ValueError, match="configuration/source"):
        model.fit_recording(reader, work_dir=tmp_path / "fit", resume=True, **kwargs)
    assert_array_equal(model.weights_, old_weights)
