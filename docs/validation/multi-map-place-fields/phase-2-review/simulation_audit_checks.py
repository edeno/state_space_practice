# ruff: noqa: E402
"""Small simulator/metric probes from the independent simulation audit.

Use --require-prefix-stability to enforce the intended append-visit invariant.
Default execution reports the behavior without treating the known defect as an
unexpected script failure.
"""

import argparse
import hashlib
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

from state_space_practice.simulate.chronic_multi_map import ChronicMultiMapRecording
from state_space_practice.simulate.multi_map_evaluation import rate_nrmse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--require-prefix-stability", action="store_true")
args = parser.parse_args()

configuration = dict(n_neurons=16, n_basis=8, n_grid=64, dt=0.1, seed=921)
original = ChronicMultiMapRecording(lengths=(3200, 3200, 3200), **configuration)
extended = ChronicMultiMapRecording(lengths=(3200, 3200, 3200, 320), **configuration)
states = original.true_states(0, 0, 3200)
extended_states = extended.true_states(0, 0, 3200)
observed = original.read_counts(0, 0, 3200, slice(0, 16))
extended_observed = extended.read_counts(0, 0, 3200, slice(0, 16))
field_rates = np.exp(original.design_grid() @ original.truth_weights[:, :, 0].T)

stable = (
    np.array_equal(states, extended_states)
    and np.array_equal(observed.mask, extended_observed.mask)
    and np.array_equal(observed.counts, extended_observed.counts)
    and np.array_equal(
        original.read_design(0, 0, 3200), extended.read_design(0, 0, 3200)
    )
)
source = (
    Path(__file__).resolve().parents[4]
    / "src/state_space_practice/simulate/chronic_multi_map.py"
)
report = dict(
    configuration=configuration,
    generator_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    equal_training_fields=bool(
        np.array_equal(original.truth_weights, extended.truth_weights)
    ),
    state_disagreement_fraction=float(np.mean(states != extended_states)),
    changed_observed_count_entries=int(
        np.count_nonzero((observed.counts != extended_observed.counts) & observed.mask)
    ),
    training_prefix_stable=stable,
    existing_test_fixture_states=[
        np.unique(original.true_states(visit, 0, 3200)).tolist() for visit in range(3)
    ],
    doubled_rate_correlation=float(
        np.corrcoef(field_rates[:, 0], 2 * field_rates[:, 0])[0, 1]
    ),
    doubled_rate_nrmse=rate_nrmse(2 * field_rates, field_rates),
)
assert np.isclose(report["doubled_rate_correlation"], 1.0)
assert np.isclose(report["doubled_rate_nrmse"], 1.0)
print(json.dumps(report, indent=2))
if args.require_prefix_stability and not stable:
    raise SystemExit("Appending held-out visits changed training data")
