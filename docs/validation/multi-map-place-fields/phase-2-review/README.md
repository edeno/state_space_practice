# Independent Phase 2 completion review

**Follow-up:** all four findings below are resolved in `d475965` and `6209661`.
The [independent remediation review](remediation-review.md) approves the review/merge
gate. The original `ea118d9` review and failure evidence are preserved below.

Reviewed on 2026-10-13, independently of the implementation rationale. The reviewed
head is `ea118d9` on `feature/multi-map-long-recordings`, compared with
`feature/multi-map-event-transitions` (`f0ff33a`). The review includes the complete
branch diff, commits `b1f0f7a`, `6133ca7`, `92d11cc`, and `ea118d9`, the Phase 2
plan, shared contracts, streaming contracts, chronic input recipe, and the
long-recording validation report.

Reviewer: Codex independent agent `/root/phase2_independent_review`;
review ID: `phase2-independent-review-20261013`.

**The independent review has been performed; its approval gate is pending fixes.**
The masking/HMM and frozen-responsibility fitting checks passed, but the reader,
support, visit metadata, and restart findings below need resolution. No
implementation code was edited, and no GPU runs or sibling-repository mutations
were performed for this review.

## Findings, ordered by severity

### 1. P2 — Covariate and support replay retain mapped pages with recording length

References: `src/state_space_practice/recordings.py:380`,
`src/state_space_practice/recording_support.py:70`, and
`src/state_space_practice/recording_support.py:85`.

`NpyRecording.read_covariates` returns an `np.asarray` view of the memory mapping,
without copying the bounded block or releasing mapped pages. Support opens all
visit gamma files and reads views without releasing their pages. Thus a bounded
read size does not bound their mapped resident memory; support accumulates pages
across visits while retaining all mappings. This is relevant to the claimed
bounded host-memory path, including training-only support requested by the
benchmarks. All retained large resource cases use constant transitions, so they
do not qualify the covariate reader at scale.

`reader_memory.py` reproduces this on the review Mac using current resident memory
from Mach `task_info`, avoiding the misleading historical maximum from `getrusage`.
Reading a 2,000,000 × 8 float64 covariate file in 8,192-row blocks raised RSS by
128,008,192 bytes for a 128,000,000-byte array. Support over three 2,000,000 × 2
gamma files raised in-pass RSS by 100,139,008 bytes, although its returned exposure,
confidence, and visit-count arrays total only 40 bytes. These measurements concern
mapped resident pages, not a hidden dense GPU tensor or heap allocation.

Copy bounded blocks and manage mapping/page lifetimes consistently in these paths;
verify current and peak host RSS as recording length and visit count increase.
The existing `MADV_DONTNEED` helper also did not reduce mapped RSS in this Darwin
reproduction, so its platform qualification needs care. The A100/Linux figures
remain valid evidence for their declared cases; they do not establish this host
bound on every reader/support path or platform.

### 2. P2 — Visit subsets publish unsliced calendar identities

Reference: `src/state_space_practice/recordings.py:421`; publication at
`src/state_space_practice/streaming_hmm.py:601` and support metadata at
`src/state_space_practice/recording_support.py:103`.

`VisitSubset` remaps reads and lengths but copies `visit_ids` and `timestamps`
unchanged. The retained result and training support then carry metadata whose
visit axis disagrees with their actual sequence axis. Selecting visits `(2, 0)`
from IDs `['day-1', 'day-2', 'day-3']` produces two sequences in the order
`['day-3', 'day-1']`, but `result.json` stores all three original IDs and timestamps.
This can misidentify held-out visits and calendar recurrence summaries. The
`selected_visits` tuple provides a possible workaround, but the ordinary per-visit
metadata no longer satisfies the recording's axis contract.

Subset/reorder declared per-visit metadata together with lengths, and preserve
original source indices as separate provenance. Add a retained-output and support
check with nonconsecutive, reordered visits.

### 3. P2 — Checkpoint restore retains an earlier model's optional transition state

Reference: `src/state_space_practice/streaming_fit.py:745`.

`load_checkpoint` assigns only keys present in the archive. A constant-transition
checkpoint omits `transition_weights_`; restoring it into an existing model with
covariate transitions leaves the earlier weights set. The subsequent E-step treats
the restored model as covariate-dependent and fails with
`ValueError: Reader covariates must match fitted transition features`, despite the
recording and saved configuration matching. The current tests restore into fresh
models and miss this state-replacement case.

The reproduction creates a constant recording checkpoint, constructs a same-shaped
model with zero covariate weights and the same fit configuration, and resumes that
checkpoint. Expected behavior is replacement by the saved constant-transition state,
equivalent to fresh-model restore. Clear optional checkpoint-owned attributes that
are absent from the archive, or explicitly reject an incompatible restore target
before altering it. Test switching both directions between constant and covariate
model states.

### 4. P2 — The shared observed-bin helper does not handle a batched whole-bin mask

Reference: `src/state_space_practice/sequences.py:62`; required behavior is in
`docs/plans/masks-and-multi-sequence/shared-contracts.md:264`.

For the legal whole-bin mask `[[True, False, True], [True, True, False]]` with shape
`(S,T) = (2,3)`, `n_observed_bins(mask, 6)` returns 2; the observed-bin count is 4.
The equivalent `(S,T,N)` mask returns 4. The function reduces the last axis of
every multidimensional input, treating this mask as a single `(T,N)` mask. Its
signature cannot generally distinguish those two meanings without a declared input
convention or another argument.

Resolve and document the helper's shape convention, preferably using canonical
per-entry batched masks or an explicit sequence/batched argument, and test both
whole-bin and per-entry representations. This finding is confined to the shared
helper/contract. Current multi-map SGD computes observed-bin counts from canonical
`(S,T,N)` data separately; no incorrect multi-map SGD scaling or BIC result was
reproduced here.

## Independent checks and evidence

Commands use `UV_CACHE_DIR=/private/tmp/ssp-uv-cache`,
`MPLCONFIGDIR=/private/tmp/ssp-mpl`, `LOKY_MAX_CPU_COUNT=8`, and `uv run --no-sync`.
JAX float64 was enabled before package imports.

- The declared focused suite independently passed **49 tests in 26.89 seconds**:
  `test_sequences.py`, `test_multi_map_sequences.py`, `test_streaming_fit.py`,
  `test_chronic_multi_map.py`, and `test_movement_condition.py`, including their
  marked-slow cases.
- An additional randomized check passed **96** combinations of structural-zero
  transitions/initial probabilities, chunk sizes 1/2/3/10, and sequential/parallel
  scans. It compared smoothed probabilities, pairwise probabilities, and likelihoods
  with the dense HMM. Maximum smoothing error was **5.55 × 10⁻¹⁶**.
- A masked two-visit covariate fit compared three dense and streamed M-steps with
  identical initialization and priors. Maximum differences were **5.53 × 10⁻⁸**
  in field weights, **8.22 × 10⁻⁹** in baseline transitions, and
  **3.02 × 10⁻⁸** in covariate weights. Final objectives differed by
  **2.84 × 10⁻⁷ nats**, consistent with their different numerical transition
  solvers. The resident SGD objective exactly reproduced the dense EM objective
  at the same parameters. Streamed `max_iter=4` corresponds to dense `max_iter=3`
  here because streamed iteration budgets explicitly count accepted objectives.
- The small probes independently reproduced findings 2–4. The memory probe
  reproduced finding 1 with bounded time blocks and a tiny requested support grid.
- Inspection found no additional fault in independent-visit resets, retained
  interior missing bins, destination-bin covariates at chunk boundaries, structural
  zeros, pooled priors, frozen gamma during GLM replay, global relabeling, or explicit
  summary/disk posterior access.

Runnable checks are preserved beside this report:

```bash
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
  LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
  docs/validation/multi-map-place-fields/phase-2-review/independent_checks.py

# Darwin current-RSS reproduction; writes approximately 250 MB of temporary files.
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
  LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
  docs/validation/multi-map-place-fields/phase-2-review/reader_memory.py
```

The parent reviewer separately verified numerical source AST/hash correspondence
for the recorded GPU runs and reran all three recovery-report seeds. Ignoring
elapsed times, those recovery metrics, objectives, held-out scores, correlations,
and input fingerprints reproduce exactly. Those are parent checks, not additional
GPU measurements by this independent reviewer. The broad 2,731-test run and A100
49-test run are retained branch evidence; they were not rerun in this review.

## Scope and remaining gates

The report correctly distinguishes the user-approved A100 **24 GiB allocation
budget** from physical 24 GB hardware qualification, and the 30 × 12-minute pilot
from the provisional 30 × 6-hour chronic ladder. Keep physical-device qualification,
the full chronic/rank/K/resolution/stress ladder, and large-recording SGD open.
There is no supported biological recurrence, misspecification/calibration, or
large-data SGD completion claim.

`ArrayRecording.fingerprint` is computed once (`recordings.py:186`), so source array
edits after construction do not update it. Its documented immutable-array
precondition is therefore essential: deterministic objective replay is not a general
source-content guard. Reconstruct the adapter when inputs change, or enforce/recheck
immutability if stronger guarantees are desired. This is recorded as a limitation,
not a separate blocking finding for callers honoring the precondition.

The independent review itself is complete. Approval of the implementation remains
pending the findings above; completing the review does not close the outstanding
resource or large-recording SGD gates.
