"""Exact scalable adapter versus independent dense conjugate reference."""

import numpy as np
from numpy.testing import assert_allclose

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_gamma_fields import GammaFieldReference
from state_space_practice.multi_map_indexed_gamma import IndexedGammaFieldReference
from state_space_practice.recordings import ArrayRecording


def test_streamed_gamma_matches_dense_both_clocks_chunks_and_missing_entries():
    rng = np.random.default_rng(2090)
    grid = np.eye(3)
    idx = (np.arange(11) % 3, np.arange(13) % 3)
    y = tuple(rng.poisson(0.3, size=(len(i), 4)) for i in idx)
    m = tuple(rng.random(c.shape) > 0.15 for c in y)
    data = ComparisonVisits(
        tuple(grid[i] for i in idx), y, m, 0.2, np.array([0.0, 3.0])
    )
    recording = ArrayRecording(
        data.design,
        data.counts,
        masks=data.masks,
        metadata={"dt": 0.2},
    )
    recording.design_grid = lambda: grid
    recording.read_indices = lambda visit, start, stop: idx[visit][start:stop]
    contexts = tuple(i[:, None] for i in idx)
    query = ComparisonVisits((grid[idx[0]],), (y[0],), (m[0],), 0.2, np.array([7.0]))
    future = ArrayRecording(
        query.design,
        query.counts,
        masks=query.masks,
        metadata={"dt": 0.2},
    )
    future.design_grid = lambda: grid
    future.read_indices = lambda visit, start, stop: idx[0][start:stop]
    for q in (0.0, 0.1):
        dense = GammaFieldReference.fit(data, contexts, discount_rate=q)
        ref = IndexedGammaFieldReference.fit_recording(
            recording,
            discount_rate=q,
            chunk_size=4,
            neuron_batch_size=2,
            clocks=data.clocks,
        )
        for context in range(3):
            a, b = dense.at((context,))
            assert_allclose(ref.shape[context], a)
            assert_allclose(ref.rate[context], b)
        expected = dense.predict(query, (0, 1), (2, 3), contexts=(idx[0][:, None],))
        score = ref.predict_recording(
            future, cells=(2, 3), clocks=query.clocks, chunk_size=5
        )
        assert_allclose(score["log_likelihood"], expected.log_likelihood, atol=1e-12)
        assert score["observed_target_entries"] == expected.observed_target_entries


def test_discount_keeps_never_visited_contexts_at_the_same_fresh_prior():
    grid = np.eye(2)
    data = ComparisonVisits(
        (grid[[0]], grid[[0]]),
        (np.array([[1]]), np.array([[0]])),
        (np.ones((1, 1), bool),) * 2,
        0.2,
        np.array([0.0, 1.0]),
    )
    recording = ArrayRecording(
        data.design, data.counts, masks=data.masks, metadata={"dt": 0.2}
    )
    recording.design_grid = lambda: grid
    recording.read_indices = lambda visit, start, stop: np.zeros(stop - start, int)
    dense = GammaFieldReference.fit(
        data, (np.zeros((1, 1), int),) * 2, discount_rate=0.5
    )
    ref = IndexedGammaFieldReference.fit_recording(
        recording, discount_rate=0.5, clocks=data.clocks
    )
    query = ComparisonVisits(
        (grid[[1]],), (np.array([[1]]),), (np.ones((1, 1), bool),), 0.2, np.array([2.0])
    )
    future = ArrayRecording(
        query.design, query.counts, masks=query.masks, metadata={"dt": 0.2}
    )
    future.design_grid = lambda: grid
    future.read_indices = lambda visit, start, stop: np.ones(stop - start, int)
    assert_allclose(
        ref.predict_recording(future, cells=(0,), clocks=query.clocks)[
            "log_likelihood"
        ],
        dense.predict(query, (), (0,), contexts=(np.ones((1, 1), int),)).log_likelihood,
        atol=1e-12,
    )
