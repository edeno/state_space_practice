"""Distinguish known-context Gamma resource replay from tracking-dropout input."""

# ruff: noqa: E402 -- Configure JAX before package imports.
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_gamma_fields import GammaFieldReference
from state_space_practice.multi_map_indexed_gamma import IndexedGammaFieldReference
from state_space_practice.recordings import CountBlock

ROOT = Path(__file__).resolve().parents[4]
FILES = (
    "src/state_space_practice/multi_map_indexed_gamma.py",
    "src/state_space_practice/simulate/physical_chronic.py",
    "notebooks/multi_map_phase3_scale.py",
)


def hashes():
    return {
        file: hashlib.sha256((ROOT / file).read_bytes()).hexdigest() for file in FILES
    }


class IndexedFixture:
    n_neurons = 1
    n_basis = 2
    n_covariates = 0
    metadata = dict(dt=1.0)

    def __init__(self, indices, observed):
        self.indices = tuple(np.asarray([index]) for index in indices)
        self.observed = observed
        self.lengths = (1,) * len(indices)

    def design_grid(self):
        return np.eye(2)

    def read_indices(self, visit, start, stop):
        return self.indices[visit][start:stop]

    def read_counts(self, visit, start, stop, neurons):
        return CountBlock(
            np.zeros((1, 1), int), np.full((1, 1), self.observed[visit], bool)
        )


def dense(indices, observed, clocks):
    return ComparisonVisits(
        tuple(np.ones((1, 1)) for _ in indices),
        tuple(np.zeros((1, 1), int) for _ in indices),
        tuple(np.full((1, 1), mask, bool) for mask in observed),
        1.0,
        np.asarray(clocks, float),
    )


def main():
    before = hashes()
    indices, observed, clocks = (0, 1, 0), (True, False, True), (0, 1, 2)
    training = IndexedFixture(indices, observed)
    model = IndexedGammaFieldReference.fit_recording(training, discount_rate=0.4)
    query = IndexedFixture((1,), (True,))
    actual = model.predict_recording(query, cells=(0,), clocks=np.asarray([3.0]))
    train_dense = dense(indices, observed, clocks)
    query_dense = dense((1,), (True,), (3,))
    known = GammaFieldReference.fit(
        train_dense,
        tuple(np.asarray([[i]]) for i in indices),
        discount_rate=0.4,
    ).predict(query_dense, (), (0,), contexts=(np.asarray([[1]]),))
    unknown = GammaFieldReference.fit(
        train_dense,
        (np.asarray([[0]]), np.asarray([[-1]]), np.asarray([[0]])),
        discount_rate=0.4,
    ).predict(query_dense, (), (0,), contexts=(np.asarray([[1]]),))
    assert bool(model.seen_contexts[1])
    assert model.exposure[1, 0] == 0
    assert abs(actual["log_likelihood"] - known.log_likelihood) < 1e-14
    assert abs(actual["log_likelihood"] - unknown.log_likelihood) > 0.1
    result = dict(
        reviewer="/root/phase2_independent_review",
        scope="One-context information-boundary control; not a fitted recovery or resource benchmark",
        source_hashes=before,
        tracking_gap_context_exposure=float(model.exposure[1, 0]),
        tracking_gap_context_seen=bool(model.seen_contexts[1]),
        indexed_known_context_log_probability=actual["log_likelihood"],
        dense_known_context_log_probability=known.log_likelihood,
        dense_unknown_context_log_probability=unknown.log_likelihood,
        distinction="Complete indexed rows create a context prior birth even with zero neural exposure; unknown contexts cannot. Frozen complete-context resource runs need explicit known-context scope, not missing-position scientific qualification.",
        source_changed_during_checks=hashes() != before,
    )
    assert result["source_changed_during_checks"] is False
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
