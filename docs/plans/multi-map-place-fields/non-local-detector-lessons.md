# Lessons from the non_local_detector inspection

Reviewed the local `non_local_detector` checkout at `987c849` on 2026-10-12.
The relevant implementation paths are recorded below so future work can verify
actual code rather than reuse stale snippets. These are architectural references;
`state_space_practice` does not gain a dependency on that repository.

## Delivered in the reference follow-up

**Truncated spatial bases.** `likelihoods/diffusion.py` uses deterministic sparse
component eigensolvers and preserves each disconnected component's null mode.
The previous graph basis here decomposed every component fully before truncating.
`build_graph_basis(..., eigensolver="auto")` now uses truncated sparse solves for
larger low-rank requests; `dense` remains an explicit numerical reference and the
small/full-system default. `sparse` enables direct small-problem validation.
Bandwidth-based rank selection probes low modes until it brackets the cutoff.
Cache entries use the geometry/operator fingerprint and preserve read-only arrays.
Sparse failure is explicit, without an implicit large dense allocation.

Component modes are merged before global truncation; candidate modes are not all
padded to the complete domain. Retained mode storage scales with G times B;
sparse factorization and eigensolver workspaces have additional graph-dependent cost.
A requested almost-full basis still costs almost-full storage. Cached requests
at several ranks add their own storage. Eigenvectors within degenerate subspaces
can rotate when rank changes; test physical operators and fields, retain a fixed
basis for inference, and never transfer raw coefficients between unrelated bases.

**Repeated spatial rows in likelihoods.** `likelihoods/common.py` computes Poisson
emissions using precomputed rate tables and bounded count blocks. Here,
`indexed_per_map_log_likelihoods` computes a G by neuron-batch by K log-count
table, gathers measured design rows in time batches, and reduces to T by K.
`MultiMapPlaceFieldModel` uses it when complete design rows repeat substantially;
`cache_spatial_design=False` retains the generic path for comparisons. The
M-step already aggregated exact repeated rows and continues to freeze E-step
responsibilities. No coordinates or covariates are discretized by this change.

The rate table is scoped to one emission call, so updated weights and refits
cannot reuse stale fields. Unreferenced grid rows contribute neither counts nor
exposure, including in derivative calculations. Invalid row IDs fail loudly.
Factorial constants, direct log counts, overflow behavior, and the unclipped
Poisson objective are preserved. Likelihood contractions request highest dot
precision. Dense inputs remain resident: this optimization is not out-of-core EM.

The current summed population-rate table assumes all neurons are observed.
Phase-2 dropout must mask the exposure term as well as event counts; a changing
observed population needs row-specific masked rate sums, not the unmasked total.

**Evaluator checks.** `tests/likelihoods/test_ground_truth_likelihoods.py` checks
known physical fields and deliberately reassigns neuron identities. The follow-up
report similarly measures degraded grid recovery and held-out predictive scores
after neuron reassignment. A binary-state control inverts probabilities while
retaining the training-derived label permutation. It cannot realign labels using
test truth to hide the degradation. Controls are post-fit diagnostics and never
choose initialization, K, penalty, or fitted coefficients. Drift/local scenarios
retain undefined discrete truth.

**Measurement protocol.** Follow `benchmarks/README.md`: separate compilation,
synchronize execution, report five repeats, record actual input/output dtypes,
and check output parity during timing. Include graph setup, which was absent from
the original neuron-operation profiles. The new report freezes the original
penalty and uses fresh evaluation seeds 200–205; seeds 100–105 remain the v1
historical report. New source hashes include the graph builder and evaluator.
No source equivalence or hardware qualification is inferred from older artifacts.

## Phase-2 architecture to adapt

`checkpointed_inference.py`, `result_store.py`, and their core/model tests supply
a useful host/disk pattern:

1. Define a replayable input that yields a requested global row slice, observed
   counts, measured design rows/IDs, masks, and visit metadata. Prepare immutable
   geometry and spike ordering once; repeated chunks must not reprocess the whole
   recording. Chunks retain global time-bin ownership, including closing edges.
2. Filter forward with boundary messages and per-bin normalizers; save small
   boundary checkpoints. Replay deterministic emissions and forward rows during
   reverse smoothing. Freeze parameters and input version for the entire E-step.
3. Accumulate transition counts directly, including cross-chunk edges exactly
   once. Store per-time pairwise probabilities only when explicitly requested.
4. Check replay digests and refuse inconsistent recomputation. Cache forward rows
   or emissions within an explicit host budget; recomputation trades time for
   memory. Budget likelihood/GLM workspaces separately from HMM buffers.
5. Make output retention explicit: summary, selected rows, or disk-backed arrays.
   Requested selected rows remain conditioned on the complete visit. Publish
   completed stores atomically, reject overlapping/incomplete chunks, and enforce
   bounded reads before converting large results to NumPy.
6. Keep durable fit restart checkpoints separate from temporary E-step boundary
   files. The inspected replay driver removes temporary files and is not itself
   a crash-resume protocol. Persist iteration, parameters, frozen responsibilities,
   priors, basis identity, configuration and input identity for chronic fitting.
   Persist the actual retained eigenvectors or their content hash as well as
   the Laplacian fingerprint; identical geometry does not fix coordinates within
   a degenerate eigenspace.

Our latent chain has K map states conditional on observed position. It does not
need the detector's expanded latent position-by-state transition operators.
Adapt orchestration around this repository's log-space HMM. Preserve structural
zeros and NaN posteriors on impossible observations: the inspected detector core
instead preserves predicted probabilities with -infinity evidence in that case.
A chunk is not an independent visit; selected output intervals and tracking gaps
also do not reset state priors. Independent visits must be declared separately.

## Exposure, physical resolution and precision

`encoding_time.py` separates dimensionless event responsibilities from physical
exposure seconds. For binned counts, weighted event mass is gamma times count,
while weighted exposure is gamma times dt times the observation mask. A solver
receiving already weighted event counts must not multiply those counts by gamma
again. Irregular tracking requires explicit continuous interpolation support;
acquisition bounds alone do not establish continuity. Preserve real observed
zero-spike exposure and avoid bridging tracking gaps with interpolation or row
compression. Tie learned per-bin transitions to a declared bin width; changing
width does not automatically rescale dynamics or persistence priors.

`likelihoods/diffusion.py` uses inverse-square distance weights for its regular-grid
finite-difference operator. Our existing distance/inverse-distance conventions
remain explicit. Add an independently validated inverse-square/resolution study
before interpreting bandwidths or importing smoothing parameters across these
operators; do not silently change the model's prior. Representation accuracy
on the physical domain and retained rank remain separate measurements.
For current conventions, the heat-kernel `sigma` is an operator-dependent scale;
it is not automatically the standard deviation of a Gaussian in physical cm.

`hardware_settings.md` and precision-reference artifacts distinguish native
float32 computations from float64 inference over promoted, fixed float32
likelihood values. Keep float64 as this reference. Any GPU float32 path needs
separate likelihood/GLM/HMM precision qualification, highest multiplication
precision where appropriate, and field/state/score checks against the reference.
Record active device peaks separately from allocator reservations and host RSS.
The inspected repository's A100 workloads do not qualify this model at 3,000
units, and allocator-limited A100 runs do not measure throughput on a 24 GB card.

## Statistical boundaries and adaptations

- The inspected Poisson kernels omit log factorial constants. They cancel in
  normalized state posteriors, but our absolute predictive log scores retain
  them. Cross-model comparisons require identical count, exposure and score
  conventions.
- The inspected MRF estimator sets zero-exposure components to a rate floor.
  Keep unsupported fields prior-dominated and flagged here; no exposure is not
  evidence for silence, and MAP fields provide no calibrated field posterior.
- Its MRF solver clips expected rates while using ordinary Poisson Newton
  expressions. A scalar slice above the ceiling confirms derivative disagreement;
  use our coherent unclipped objective and overflow-rejecting line search instead
  of copying that solver's extreme-rate behavior.
- The detector EM code documents a Local-state-only encoding refit for a field
  shared across states that need not maximize its full expected complete-data
  objective. Our per-map GLMs use each map's own frozen responsibilities and
  retain a consistent penalized objective and rollback checks.
- Its data-adaptive transition pseudo-counts require a declared objective and
  sensitivity study before adoption. Keep the reference's fixed-prior EM
  semantics; count-dependent prior updates cannot simply be labeled the same
  fixed MAP objective.
- `model_checking/sorted_spikes.py` supplies useful residual/time-rescaling ideas.
  Add held-out predictive checks for shared gain, overdispersion and temporal
  dependence. Under an HMM, a mixture over uncertain map states is not a single
  Poisson distribution with its averaged rate; predictive variance/calibration
  must include map uncertainty and avoid same-bin target-driven assignments.

Matched drift/local-change scientific competitors and a broader ensemble remain
the next statistical step. Sparse setup and faster exact likelihood evaluation
do not resolve mechanism discrimination or complete phase 2.
