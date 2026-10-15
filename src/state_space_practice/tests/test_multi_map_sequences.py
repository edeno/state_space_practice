"""Masked visits against independent likelihood/statistic references."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_place_field import per_map_log_likelihoods
from state_space_practice.recordings import ArrayRecording, NpyRecording
from state_space_practice.streaming_hmm import infer_recording, parallel_forward_chunk
from state_space_practice.tests.oracles import enumerate_hmm_posterior
from state_space_practice.utils import hmm_viterbi


@pytest.fixture
def masked_visits():
    rng = np.random.default_rng(412)
    z = np.stack(
        [
            np.c_[np.ones(9), np.linspace(-1, 1, 9)],
            np.c_[np.ones(9), np.linspace(1, -1, 9)],
        ]
    )
    y = rng.poisson(0.7, (2, 9, 3)).astype(float)
    mask = np.ones(y.shape, bool)
    mask[0, 3:5] = False
    mask[0, :, 2] = False
    mask[1, 7:] = False
    y[~mask] = np.nan
    weights = rng.normal(scale=0.3, size=(3, 2, 2))
    a = np.array([[0.85, 0.15], [0.2, 0.8]])
    model = MultiMapPlaceFieldModel.from_parameters(
        weights,
        a,
        [0.6, 0.4],
        0.2,
        penalty=0.3,
        transition_pseudocount=0.4,
        neuron_batch_size=2,
    )
    return model, z, y, mask


def test_masked_emission_enumeration_and_missing_prediction(masked_visits):
    model, z, y, mask = masked_visits
    expected = []
    for visit, length in enumerate([9, 7]):
        rates = (
            np.exp(
                np.einsum("tb,nbk->tnk", z[visit, :length], np.asarray(model.weights_))
            )
            * model.dt
        )
        ll = np.where(
            mask[visit, :length, :, None],
            poisson.logpmf(
                np.where(mask[visit, :length], y[visit, :length], 0)[:, :, None], rates
            ),
            0,
        ).sum(1)
        actual = per_map_log_likelihoods(
            z[visit, :length],
            y[visit, :length],
            model.weights_,
            model.dt,
            obs_mask=mask[visit, :length],
        )
        assert_allclose(actual, ll, rtol=1e-12, atol=1e-12)
        reference = enumerate_hmm_posterior(
            np.asarray(model.init_map_prob_), np.asarray(model.transition_matrix_), ll
        )
        result = model.predict_map_posterior(
            z[visit, :length], y[visit, :length], obs_mask=mask[visit, :length]
        )
        assert_allclose(
            result.smoothed_prob, reference["smoothed_prob"], rtol=1e-10, atol=1e-12
        )
        expected.append(float(result.log_likelihood))
        if visit == 0:
            assert_allclose(
                result.filtered_prob[3],
                result.filtered_prob[2] @ model.transition_matrix_,
                rtol=1e-12,
            )
            assert (
                np.max(
                    np.abs(
                        np.asarray(result.smoothed_prob[3] - result.filtered_prob[3])
                    )
                )
                > 0.001
            )
    result = model.predict_map_posterior(z, y, obs_mask=mask)
    assert_allclose(result.log_likelihood, sum(expected), rtol=1e-12)
    concatenated = model.score(
        np.concatenate([z[0], z[1, :7]]),
        np.concatenate([y[0], y[1, :7]]),
        obs_mask=np.concatenate([mask[0], mask[1, :7]]),
    )
    assert abs(concatenated - sum(expected)) > 1e-3
    assert_allclose(model.score(z, y, obs_mask=mask), sum(expected), rtol=1e-12)
    altered = y.copy()
    altered[~mask] = -999
    assert_array_equal(
        model.predict_map_posterior(z, altered, obs_mask=mask).smoothed_prob,
        result.smoothed_prob,
    )


@pytest.mark.parametrize("algorithm", ["sequential", "parallel"])
@pytest.mark.parametrize("chunk_size", [1, 2, 4, 50])
@pytest.mark.parametrize("covariates", [False, True])
def test_streamed_dense_boundary_parity(
    masked_visits, tmp_path, chunk_size, covariates, algorithm
):
    model, z, y, mask = masked_visits
    u = None
    if covariates:
        u = np.random.default_rng(3).normal(size=(2, 9, 2))
        model = MultiMapPlaceFieldModel.from_parameters(
            model.weights_,
            model.transition_matrix_,
            model.init_map_prob_,
            model.dt,
            transition_weights=np.array([[[0.8], [-0.2]], [[0.1], [0.5]]]),
            neuron_batch_size=2,
        )
    reader = ArrayRecording(
        list(z), list(y), masks=list(mask), covariates=None if u is None else list(u)
    )
    result = infer_recording(
        model,
        reader,
        chunk_size=chunk_size,
        output=tmp_path / "result",
        retention="disk",
        retain_pairwise=True,
        retain_filtered=True,
        viterbi=True,
        algorithm=algorithm,
    )
    dense = model.predict_map_posterior(z, y, obs_mask=mask, transition_covariates=u)
    assert_allclose(result.log_likelihood, dense.log_likelihood, rtol=1e-12)
    for visit, length in enumerate(reader.lengths):
        assert_allclose(
            result.read("smoothed", sequence=visit),
            dense.smoothed_prob[visit, :length],
            rtol=1e-12,
            atol=1e-12,
        )
        edges = model._transitions(None if u is None else u[visit, :length])
        if edges.ndim == 3:
            edges = jnp.concatenate([model.transition_matrix_[None], edges])
        path = hmm_viterbi(
            model.init_map_prob_, edges, result.read("emissions", sequence=visit)
        )
        assert_array_equal(result.read("viterbi", sequence=visit), path)
        assert_allclose(
            result.read("pairwise", sequence=visit),
            dense.pairwise_prob[visit, : length - 1],
            rtol=1e-12,
            atol=1e-12,
        )
        assert_allclose(
            result.read("filtered", sequence=visit),
            dense.filtered_prob[visit, :length],
            rtol=1e-12,
            atol=1e-12,
        )
    assert_allclose(
        result.transition_counts,
        sum(
            np.asarray(dense.pairwise_prob[s, : length - 1]).sum(0)
            for s, length in enumerate(reader.lengths)
        ),
        rtol=1e-12,
    )
    expected_exposure = sum(
        mask[s, :length].T @ np.asarray(dense.smoothed_prob[s, :length]) * model.dt
        for s, length in enumerate(reader.lengths)
    )
    assert_allclose(result.observed_exposure, expected_exposure, rtol=1e-12)
    assert_allclose(
        model.score_recording(reader, chunk_size=chunk_size, algorithm=algorithm),
        dense.log_likelihood,
        rtol=1e-12,
    )


def test_parallel_chunk_preserves_a_rare_structurally_isolated_state():
    pi = jnp.log(jnp.array([1e-20, 1.0]))
    _, filtered, increments = parallel_forward_chunk(
        pi,
        jnp.broadcast_to(jnp.eye(2), (2, 2, 2)),
        jnp.array([[0.0, 0.0], [50.0, 0.0]]),
        jnp.asarray(True),
    )
    exact = 1e-20 * np.exp(50) / (1 + 1e-20 * np.exp(50))
    assert_allclose(np.exp(filtered[-1, 0]), exact, rtol=1e-12)
    assert_allclose(increments.sum(), np.log1p(1e-20 * np.exp(50)), rtol=1e-12)


def test_all_true_mask_preserves_cached_reference_bits(masked_visits):
    model, _, _, _ = masked_visits
    grid = np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]])
    z = grid[np.arange(24) % 3]
    y = np.random.default_rng(8).poisson(0.6, (24, 3))
    old = model.predict_map_posterior(z, y)
    new = model.predict_map_posterior(z, y, obs_mask=np.ones(y.shape, bool))
    for a, b in zip(old, new, strict=True):
        assert_array_equal(a, b)


@pytest.mark.slow
def test_masked_single_and_singleton_batch_trim_the_same_tail(masked_visits):
    _, z, y, mask = masked_visits
    gamma = np.full((9, 2), 0.5)
    a = MultiMapPlaceFieldModel(2, 0.2, penalty=0.3).fit(
        z[1], y[1], obs_mask=mask[1], initial_responsibilities=gamma, max_iter=2
    )
    b = MultiMapPlaceFieldModel(2, 0.2, penalty=0.3).fit(
        z[1:2],
        y[1:2],
        obs_mask=mask[1:2],
        initial_responsibilities=gamma[None],
        max_iter=2,
    )
    assert_allclose(a.weights_, b.weights_, rtol=1e-12, atol=1e-12)
    assert_allclose(a.transition_matrix_, b.transition_matrix_, rtol=1e-12)
    assert a.n_time_ == b.n_time_ == 7
    assert a.map_time_series().shape[0] == 7
    assert a.switch_time_series().shape[0] == 6
    assert_array_equal(a.switch_probability_[6:], 0)


@pytest.mark.slow
def test_failed_masked_sgd_setup_restores_training_state(masked_visits):
    _, z, y, mask = masked_visits
    model = MultiMapPlaceFieldModel(1, 0.2).fit(z, y, obs_mask=mask, max_iter=3)
    old = model._sequence_data
    weights = np.asarray(model.weights_).copy()
    with pytest.raises(ValueError, match="initial_responsibilities"):
        model.fit_sgd(
            z[0],
            y[0],
            obs_mask=mask[0],
            initial_responsibilities=np.ones((3, 2)),
            num_steps=1,
        )
    assert model._sequence_data is old
    assert_array_equal(model.weights_, weights)
    assert model.viterbi_path(sequence=1).shape == (7,)


@pytest.mark.slow
def test_batched_fit_padding_and_sgd_objective(masked_visits):
    _, z, y, mask = masked_visits
    kwargs = dict(penalty=0.3, transition_pseudocount=0.4, neuron_batch_size=2)
    gamma = np.full((2, 9, 2), 0.5)
    a = MultiMapPlaceFieldModel(2, 0.2, **kwargs).fit(
        z, y, obs_mask=mask, initial_responsibilities=gamma, max_iter=3
    )
    b = MultiMapPlaceFieldModel(2, 0.2, **kwargs).fit(
        np.pad(z, ((0, 0), (0, 4), (0, 0))),
        np.pad(y, ((0, 0), (0, 4), (0, 0)), constant_values=np.nan),
        obs_mask=np.pad(mask, ((0, 0), (0, 4), (0, 0))),
        initial_responsibilities=np.pad(gamma, ((0, 0), (0, 4), (0, 0))),
        max_iter=3,
    )
    assert_allclose(a.weights_, b.weights_, rtol=1e-12, atol=1e-12)
    assert_allclose(a.transition_matrix_, b.transition_matrix_, rtol=1e-12)
    assert_allclose(a.log_likelihood_history_, b.log_likelihood_history_, rtol=1e-12)
    assert_array_equal(a.sequence_lengths_, [9, 7])
    assert a.viterbi_path(sequence=1).shape == (7,)
    with pytest.raises(ValueError, match="sequence="):
        a.viterbi_path()
    params, _ = a._build_param_spec()
    assert_allclose(
        -a._sgd_loss_fn(params, a._sequence_data),
        a.log_likelihood_history_[-1],
        rtol=1e-12,
    )
    history = a.fit_sgd(z, y, obs_mask=mask, num_steps=2)
    assert np.isfinite(history).all()
    assert a._n_timesteps == 14


@pytest.mark.slow
def test_single_sequence_compatibility_and_absent_cell_freezing():
    rng = np.random.default_rng(55)
    z = np.c_[np.ones(40), np.linspace(-1, 1, 40)]
    y = rng.poisson(0.4, (40, 3)).astype(float)
    gamma = np.ones((40, 1))
    a = MultiMapPlaceFieldModel(1, 0.1).fit(
        z, y, initial_responsibilities=gamma, max_iter=3
    )
    b = MultiMapPlaceFieldModel(1, 0.1).fit(
        z[None], y[None], initial_responsibilities=gamma[None], max_iter=3
    )
    assert_allclose(a.weights_, b.weights_, rtol=1e-12, atol=1e-12)
    assert_allclose(a.smoothed_map_prob_, b.smoothed_map_prob_[0], rtol=1e-12)
    mask = np.ones(y.shape, bool)
    mask[:, 2] = False
    y[~mask] = np.nan
    missing = MultiMapPlaceFieldModel(1, 0.1).fit(z, y, obs_mask=mask, max_iter=3)
    assert not missing.glm_supported_[2, 0]
    assert missing.observed_exposure_[2, 0] == 0
    observed = y.copy()
    observed[:, 2] = 0
    silence = MultiMapPlaceFieldModel(1, 0.1).fit(z, observed, max_iter=3)
    assert np.max(np.abs(np.asarray(missing.weights_[2] - silence.weights_[2]))) > 1


def test_numpy_metadata_fingerprints_and_publishes(masked_visits, tmp_path):
    model, z, y, mask = masked_visits
    ids = np.arange(3)
    reader = ArrayRecording(
        list(z), list(y), masks=list(mask), metadata={"neuron_ids": ids}
    )
    listed = ArrayRecording(
        list(z), list(y), masks=list(mask), metadata={"neuron_ids": ids.tolist()}
    )
    assert reader.fingerprint == listed.fingerprint
    result = infer_recording(
        model, reader, output=tmp_path / "result", retention="disk"
    )
    summary = json.loads((tmp_path / "result" / "result.json").read_text())
    assert summary["metadata"]["neuron_ids"] == [0, 1, 2]
    assert_allclose(
        result.log_likelihood,
        model.predict_map_posterior(z, y, obs_mask=mask).log_likelihood,
        rtol=1e-12,
    )


def test_npy_untracked_design_rows_get_finite_placeholders(masked_visits, tmp_path):
    model, z, y, mask = masked_visits
    visits = []
    for v in range(len(z)):
        tracking = mask[v].any(-1)
        design = np.where(tracking[:, None], z[v], np.nan)  # unknown position
        for name, value in (
            ("counts", np.nan_to_num(y[v])),
            ("mask", mask[v]),
            ("tracking", tracking),
            ("design", design),
        ):
            np.save(tmp_path / f"{name}{v}.npy", value)
        names = ("counts", "mask", "tracking", "design")
        visits.append({"length": len(z[v]), **{n: f"{n}{v}.npy" for n in names}})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                metadata={"neuron_ids": [0, 1, 2]},
                fingerprint="test",
                n_basis=z.shape[-1],
                visits=visits,
            )
        )
    )
    disk = NpyRecording(manifest)
    assert np.isnan(np.load(tmp_path / "design0.npy")[3]).all()
    assert_array_equal(disk.read_design(0, 0, 9)[3:5], 0.0)
    resident = ArrayRecording(list(z), list(y), masks=list(mask))
    assert_allclose(
        model.score_recording(disk, chunk_size=4),
        model.score_recording(resident, chunk_size=4),
        rtol=1e-12,
    )


def test_undefined_first_covariate_row_is_ignored(masked_visits):
    model, z, y, mask = masked_visits
    model = MultiMapPlaceFieldModel.from_parameters(
        model.weights_,
        model.transition_matrix_,
        model.init_map_prob_,
        model.dt,
        transition_weights=np.array([[[0.8], [-0.2]], [[0.1], [0.5]]]),
    )
    u = np.random.default_rng(3).normal(size=(2, 9, 2))
    u[:, 0] = 0.0
    undefined = u.copy()
    undefined[:, 0] = np.nan  # e.g. the first past-only speed
    for covariates in (u, undefined):
        assert np.isfinite(covariates[:, 1:]).all()
    dense = [
        model.score(z[0], np.nan_to_num(y[0]), transition_covariates=c[0])
        for c in (u, undefined)
    ]
    assert np.isfinite(dense[0])
    assert dense[0] == dense[1]
    masked = [
        model.predict_map_posterior(
            z, y, obs_mask=mask, transition_covariates=c
        ).log_likelihood
        for c in (u, undefined)
    ]
    assert masked[0] == masked[1]
    streamed = [
        model.score_recording(
            ArrayRecording(list(z), list(y), masks=list(mask), covariates=list(c)),
            chunk_size=4,
        )
        for c in (u, undefined)
    ]
    assert streamed[0] == streamed[1]
    assert_allclose(streamed[0], masked[0], rtol=1e-12)
    fits = [
        MultiMapPlaceFieldModel(2, model.dt, init_window_bins=3).fit(
            z[0], np.nan_to_num(y[0]), transition_covariates=c[0], max_iter=2
        )
        for c in (u, undefined)
    ]
    assert_array_equal(fits[0].transition_weights_, fits[1].transition_weights_)
    assert fits[0].log_likelihood_ == fits[1].log_likelihood_


def test_summary_inference_writes_no_per_bin_files(
    masked_visits, tmp_path, monkeypatch
):
    from state_space_practice import streaming_hmm

    model, z, y, mask = masked_visits
    reader = ArrayRecording(list(z), list(y), masks=list(mask))
    with pytest.raises(ValueError, match="require retention='disk'"):
        infer_recording(model, reader, retain_filtered=True)
    opened = []
    original = np.lib.format.open_memmap

    def record(path, *args, **kwargs):
        opened.append(Path(path).name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np.lib.format, "open_memmap", record)
    result = infer_recording(model, reader, output=tmp_path / "unused", chunk_size=4)
    assert result.path is None
    assert sorted(set(opened)) == ["boundaries.npy", "checksums.npy"]

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(streaming_hmm, "emission_block", interrupt)
    with pytest.raises(KeyboardInterrupt):
        infer_recording(model, reader, output=tmp_path / "interrupted")
    assert list(tmp_path.iterdir()) == []
