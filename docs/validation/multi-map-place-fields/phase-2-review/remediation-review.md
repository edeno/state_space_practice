# Independent review of Phase 2 remediation

Reviewed on 2026-10-13 by Codex independent agent
`/root/phase2_independent_review`; review ID
`phase2-remediation-review-20261013`. This reviews the working-tree remediation
following `be267b7` and the original findings at `ea118d9`. It supplements the
original review and simulation audit without rewriting either historical record.

**Disposition: approved for the Phase 2 independent review and merge gate.**
The four original findings are resolved, the simulator's demonstrated training-prefix
dependency is resolved, and the actual recovery-report fixture now has direct tests.
No additional blocking defect was found in the inspected changes. This approves
the reviewed implementation/remediation; it does not close the outstanding resource,
large-recording SGD, or Phase 3 scientific qualification gates.

## Resolution of the original findings

| Finding | Inspected change | Independent evidence |
| --- | --- | --- |
| Covariate/support mapped RSS grows with T | `recordings.py:22` uses owned block copies from temporary mappings that close reliably; `recording_support.py:79` processes one visit with exception-safe mapping cleanup. Bounded mapping reads/writes also cover GLM replay, HMM outputs and simulator export. | The 128 MB covariate reproduction adds 327,680 bytes RSS; three gamma files totaling 96,000,384 bytes add 1,261,568 bytes during support. Both pass the 16 MiB gate. |
| Visit metadata disagrees with selected sequence axis | `recordings.py:484` selects/reorders standard visit metadata and explicitly declared `per_visit` values, preserving root source indices through nested subsets. | Reordered retained output stores IDs `['day-3', 'day-1']` and their matching times. Nested subsets and custom visit metadata pass tests. |
| Optional checkpoint state survives restore | `streaming_fit.py:748` clears transition mode/private covariates and replaces checkpoint-owned optional GLM attributes before restoration. | Both constant→covariate and covariate→constant reused-model restores agree with fresh-model restores; the original constant-checkpoint probe now succeeds. |
| Ambiguous `(S,T)` observed-bin mask is miscounted | `sequences.py:55` and the shared contract explicitly require `batched=True` for a whole-bin 2-D mask while preserving canonical `(S,T,N)` and single-sequence conventions. | Whole-bin and equivalent per-entry masks both count four observed bins; the same 2-D values correctly count two bins when interpreted as single `(T,N)` entries. Invalid axes are rejected. |

The original immutable-source limitation is also addressed: `ArrayRecording` now
recomputes fingerprints from arrays/masks/metadata. Changing resident source counts
changes its identity and rejects checkpoint restart while preserving the prior model
state. This strengthens the original contract without weakening replay checks.

Temporary mapping helpers preserve dtype/order and return owned copies. Additional
independent C- and Fortran-order **three-dimensional** mapped block reads/writes
matched ordinary NumPy references, including strided selection and untouched entries.
No changes were found in HMM edge ownership, independent-visit boundaries, destination
covariates, fixed E-step responsibilities, or parameter-prior pooling.

## Simulation/report follow-up

The generator now has explicit `dwell_bins` and a versioned identity. Appending a
short evaluation visit leaves training fields, states, counts, design and masks
unchanged. The audit's `--require-prefix-stability` probe passes. The report fixture
sets its intended dwell schedule explicitly, retaining pure A-B-A training and B-A
evaluation visits.

The callable report experiment is now exercised directly for all three original
seeds. Tests retain the two unsupported neuron/map fields, one-versus-two independent
training-visit support, unconditional failures and seed 923's **0.898464** supported
field near miss. The improved report records per-field qualification/correlation,
amplitude-sensitive NRMSE, explicit unresolved/nonconverged/failed outcomes and
attempted-seed denominators, with source/version/split/precision/support manifests.
An injected fitting failure is preserved as a failed outcome rather than aborting
the entire ensemble.

Legacy resource manifests deliberately fail the new generator fingerprint check
with regeneration/archived-source guidance. The benchmark now specifies dwell time
independently of evaluation duration. This is a defensible explicit version boundary;
historical reports must retain their original input/source identities.

The favorable ring/basis-matched Poisson fixture remains a computational and limited
recovery case. This review does not reinterpret same-visit spike reconstruction as
held-out-neuron prediction, or infer drift/local-change/identity-error discrimination
from it. The separate simulation audit's Phase 3 acceptance coverage still applies.

## Independently executed checks

- **61 focused tests passed in 69.40 seconds on CPU**, including slow cases, from
  `test_sequences.py`, `test_multi_map_sequences.py`, `test_streaming_fit.py`,
  `test_chronic_multi_map.py`, and `test_movement_condition.py`.
- Corrected `independent_checks.py` passed all original finding probes and
  **96** randomized structural-zero/chunk/algorithm combinations. Maximum smoothing
  error remained **5.55 × 10⁻¹⁶**. Dense/streamed covariate EM and resident SGD
  objective checks retain their original numerical agreement.
- `reader_memory.py` passed its current-RSS assertions for 8,192-row covariate
  blocks and three long support visits. Its run was independent of the parent's
  retained `memory-followup.json`; no historical report was overwritten.
- `simulation_audit_checks.py --require-prefix-stability` passed.
- Additional C/F-order 3-D mapped read/write checks passed.
- `git diff --check` passed.

All Python checks used `UV_CACHE_DIR=/private/tmp/ssp-uv-cache`,
`MPLCONFIGDIR=/private/tmp/ssp-mpl`, `LOKY_MAX_CPU_COUNT=8`, `uv run --no-sync`,
and JAX float64 before package imports. The measured test duration is not a fitting
throughput comparison; other validation processes ran concurrently.

The reviewed source snapshot has these SHA256 identifiers:

```json
{
  "src/state_space_practice/recordings.py": "11ce1bfe90df65ad8ecd899c4eb3a889055409a6d82dae5001752f7575e22ac7",
  "src/state_space_practice/recording_support.py": "7caa5c987b00a9c77a9824cb841c567ac1b564b3e64c5803e1fb5c9d7bd7a0c4",
  "src/state_space_practice/sequences.py": "dbf63a766902393404e37258b5f27547659ab47e8d0858a7cc4f2b64bbc4b6d8",
  "src/state_space_practice/streaming_fit.py": "072b44673beb6fe039d3195e0a03699575be14cf1397fdf9cb8617c1af5a8edb",
  "src/state_space_practice/streaming_hmm.py": "01a16b1f41bb1f0561732619ba992b3c93a243915e721f274387881375a62ca6",
  "src/state_space_practice/simulate/chronic_multi_map.py": "a7eb68e7b9994c263a43727761db2bb91bbcfc96e373d777e6f8d4e3e574eebb",
  "notebooks/multi_map_chronic_validation.py": "1b7f05f4af175aa3baad63a557a83f5494f4c33c8d30845bb644109dd9404f77",
  "scripts/benchmarks/multi_map_recording_benchmark.py": "6494edc233cc0351640c6bf1deaf2681aaeb86874da28980caf5848bf385439d"
}
```

## Qualification retained

The temporary mapping/flush changes materially alter host I/O behavior. Earlier
A100 timings and memory figures remain measured evidence for their archived source
versions; this review did not rerun GPU throughput or establish those timings for
the revised implementation. Preserve that distinction in the current status report.

Physical 24 GB qualification, the full chronic/rank/K/resolution/stress ladder,
large-recording SGD, and Phase 3's scientific comparators/calibration remain open.
Synthetic and J16 smoke work can proceed within its declared scope; no chronic
biological conclusion follows. Implementation and existing reports were not edited
by this independent reviewer. The parent owns final status integration, required
repository checks, commits and merge.
