# ruff: noqa: E402
"""Independent HMM/EM checks and small probes for the review findings.

Follow-up checks assert corrected behavior. Original failing probes remain in Git history.
"""

import shutil

import jax

jax.config.update("jax_enable_x64", True)
import json
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.recordings import ArrayRecording, VisitSubset
from state_space_practice.sequences import n_observed_bins
from state_space_practice.streaming_hmm import (
    backward_chunk,
    forward_chunk,
    parallel_backward_chunk,
    parallel_forward_chunk,
)
from state_space_practice.utils import hmm_forward_backward, zero_preserving_log

rng = np.random.default_rng(20261013)
maxerr = 0.0
for trial in range(12):
    k, t = 3, 7
    a = rng.uniform(size=(t, k, k))
    a[rng.random(a.shape) < 0.5] = 0
    for edge in range(t):
        for row in range(k):
            if not a[edge, row].any():
                a[edge, row, row] = 1
    a /= a.sum(-1, keepdims=True)
    pi = rng.uniform(size=k)
    pi[trial % k] = 0
    pi /= pi.sum()
    ll = rng.normal(size=(t, k)) * 5
    ref = hmm_forward_backward(jnp.array(pi), jnp.array(a[1:]), jnp.array(ll))
    for size in (1, 2, 3, 10):
        for fw, bw in (
            (forward_chunk, backward_chunk),
            (parallel_forward_chunk, parallel_backward_chunk),
        ):
            prev = zero_preserving_log(jnp.array(pi))
            filters = []
            evidence = 0
            for start in range(0, t, size):
                stop = min(start + size, t)
                prev, f, incr = fw(
                    prev,
                    jnp.array(a[start:stop]),
                    jnp.array(ll[start:stop]),
                    jnp.array(start == 0),
                )
                filters.append(f)
                evidence += float(incr.sum())
            filters = jnp.concatenate(filters)
            beta = jnp.zeros(k)
            gs = []
            xs = []
            for start in reversed(list(range(0, t, size))):
                stop = min(start + size, t)
                edges = np.concatenate(
                    [
                        a[start + 1 : stop],
                        a[stop : stop + 1] if stop < t else np.eye(k)[None],
                    ]
                )
                em = np.concatenate(
                    [
                        ll[start + 1 : stop],
                        ll[stop : stop + 1] if stop < t else np.zeros((1, k)),
                    ]
                )
                beta, g, x = bw(
                    filters[start:stop],
                    jnp.array(edges),
                    jnp.array(em),
                    beta,
                    jnp.arange(start, stop) + 1 < t,
                )
                gs.insert(0, g)
                xs.insert(0, x)
            g = jnp.concatenate(gs)
            x = jnp.concatenate(xs)[:-1]
            assert_allclose(g, ref.smoothed_prob, rtol=1e-10, atol=1e-12)
            assert_allclose(x, ref.pairwise_prob, rtol=1e-10, atol=1e-12)
            assert_allclose(evidence, ref.log_likelihood, rtol=1e-11, atol=1e-11)
            maxerr = max(maxerr, float(jnp.max(jnp.abs(g - ref.smoothed_prob))))
print("HMM: 96 structural-zero/chunk/algorithm cases passed; max gamma error", maxerr)

root = Path(tempfile.mkdtemp(prefix="ssp-review-"))
z = np.stack([np.c_[np.ones(60), np.linspace(-1, 1, 60)] for _ in range(2)])
y = rng.poisson(0.7, size=(2, 60, 3)).astype(float)
m = np.ones(y.shape, bool)
m[0, 10:15] = False
m[1, :, 2] = False
u = rng.normal(size=(2, 60, 2))
init = rng.dirichlet([2, 2], size=(2, 60))
kw = dict(
    penalty=0.6,
    transition_pseudocount=0.2,
    transition_regularization=0.02,
    neuron_batch_size=2,
)
dense = MultiMapPlaceFieldModel(2, 0.2, **kw).fit(
    z,
    y,
    obs_mask=m,
    transition_covariates=u,
    initial_responsibilities=init,
    max_iter=3,
    tol=1e-12,
)
stream = MultiMapPlaceFieldModel(2, 0.2, **kw).fit_recording(
    ArrayRecording(list(z), list(y), masks=list(m), covariates=list(u)),
    work_dir=root / "fit",
    chunk_size=7,
    max_iter=4,
    tol=1e-12,
    initial=lambda v, s, e: init[v, s:e],
)
print("EM dense objectives", dense.log_likelihood_history_)
print("EM stream objectives", stream.log_likelihood_history_)
print("EM weight max error", float(jnp.max(jnp.abs(stream.weights_ - dense.weights_))))
print(
    "EM transition max error",
    float(jnp.max(jnp.abs(stream.transition_matrix_ - dense.transition_matrix_))),
)
print(
    "EM cov weight max error",
    float(jnp.max(jnp.abs(stream.transition_weights_ - dense.transition_weights_))),
)
assert_allclose(stream.weights_, dense.weights_, rtol=1e-7, atol=1e-7)
assert_allclose(
    stream.transition_matrix_, dense.transition_matrix_, rtol=1e-7, atol=1e-7
)
assert_allclose(
    stream.transition_weights_, dense.transition_weights_, rtol=1e-7, atol=1e-7
)
assert_allclose(
    stream.log_likelihood_history_, dense.log_likelihood_history_, rtol=1e-8, atol=1e-6
)
params, _ = dense._build_param_spec()
print(
    "EM vs resident SGD objective",
    float(-dense._sgd_loss_fn(params, dense._sequence_data)),
    dense.log_likelihood_history_[-1],
)
assert_allclose(
    -dense._sgd_loss_fn(params, dense._sequence_data),
    dense.log_likelihood_history_[-1],
    rtol=1e-12,
)

# Constant checkpoint loaded into an otherwise compatible covariate model.
c = MultiMapPlaceFieldModel(2, 0.2, **kw)
reader = ArrayRecording(list(z), list(y), masks=list(m))
c.fit_recording(
    reader,
    work_dir=root / "constant",
    chunk_size=7,
    max_iter=1,
    initial=lambda v, s, e: init[v, s:e],
    tol=1e-12,
)
reused = MultiMapPlaceFieldModel.from_parameters(
    c.weights_,
    c.transition_matrix_,
    c.init_map_prob_,
    0.2,
    transition_weights=np.zeros((2, 2, 1)),
    **kw,
)
reused.fit_recording(
    reader,
    work_dir=root / "constant",
    chunk_size=7,
    max_iter=2,
    resume=True,
    tol=1e-12,
)
assert "transition_weights_" not in vars(reused)
assert reused._transition_covariates is None
print("Reused covariate model/constant checkpoint: restored constant state")

# Observe cached ArrayRecording identity after source edits.
original = reader.fingerprint
reader._counts[0][0, 0] += 1
assert reader.fingerprint != original
print("ArrayRecording mutated counts identity changed:", reader.fingerprint != original)
print("review directory", root)


whole = np.array([[True, False, True], [True, True, False]])
entries = np.repeat(whole[:, :, None], 2, axis=2)
print(
    "Whole-bin mask observed count:",
    n_observed_bins(whole, 6, batched=True),
    "expected:",
    np.count_nonzero(whole),
)
assert n_observed_bins(whole, 6, batched=True) == n_observed_bins(entries, 6) == 4
print("Equivalent per-entry mask count:", n_observed_bins(entries, 6))
metadata_reader = ArrayRecording(
    [np.ones((4, 1)) for _ in range(3)],
    [np.zeros((4, 1)) for _ in range(3)],
    metadata={
        "neuron_ids": ["cell-a"],
        "visit_ids": ["day-1", "day-2", "day-3"],
        "timestamps": ["2026-01-01", "2026-01-02", "2026-01-03"],
    },
)
subset = VisitSubset(metadata_reader, (2, 0))
fixed = MultiMapPlaceFieldModel.from_parameters(np.zeros((1, 1, 1)), [[1]], [1], 0.1)
result = fixed.predict_recording(
    subset, retention="disk", output=root / "metadata-result", chunk_size=2
)
metadata = json.loads((result.path / "result.json").read_text())["metadata"]
print(
    "Subset IDs expected:",
    [metadata_reader.metadata["visit_ids"][i] for i in subset.visits],
)
print(
    "Subset IDs stored:", metadata["visit_ids"], "stored times:", metadata["timestamps"]
)
assert metadata["visit_ids"] == ["day-3", "day-1"]
assert metadata["timestamps"] == ["2026-01-03", "2026-01-01"]
shutil.rmtree(root)
