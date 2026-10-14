# Phase 3 analysis protocol

The v2 fitting/scoring settings below are frozen before its final evaluation.
The earlier v1 pilot is retained as superseded evidence: review corrected both
shared-map support and the defensive importance proposal. Work follows the reviewed Phase 2
merge at `74b55af` on `feature/multi-map-place-fields-reference`. The user selected
synthetic validation and read-only J16 smoke; chronic biological validation remains
open. Physical 24 GB and full chronic/comparator scale qualification remain open.

## Information and prediction

Use registered cells, known geometry and causal measured movement features. Retain
known stationary coding. Tracking/identity dropout is missing data; zero counts are
observed silence. Independent visits reset discrete initial probabilities, while
continuous field uncertainty advances over declared elapsed-time/experience clocks.

Fit on chronological training visits; choose all hyperparameters and starts using
validation visits. Final visits never choose features, seeds, penalties, K, clocks,
support thresholds or decision tolerances. Rotate two complementary tracked-cell
panels. Infer state with panel A and score trained panel B using the exact sequence
ratio `log p(A,B) - log p(A)` at fixed parameters and identical boundaries. Report
retrospective conditional prediction separately from forward forecasts.

For uncertain fields/trajectories, integrate a whole sequence under each draw, then
take the ratio of integrated probabilities. Tiny quadrature checks validate the
Laplace/importance-sampling reference. Adaptive proposal optimization is numerical
integration under a frozen training posterior/prior, not a target-fitted predictor;
the A-only calculation must be invariant to B. Report approximation error, effective
sample size, Monte Carlo error and missing modes. Unsupported or numerically unstable
comparisons remain unresolved.

## References and controls

Compare static nondirectional/stationary and heading/stationary fields, reusable
bin-wise maps, one-map-per-visit templates, evolving directional contrasts, continuous
spatial/directional drift, shared gain, independent/small-group local switching,
and a small joint switching/drift reference. Direction/behavior features and count
likelihood match across arms. Use proper spatial/innovation priors and an anchored
first drift deviation; test K=1 and Q=0 nesting. These are explicitly defined analysis
references, not claims of reproducing a published imaging model.

Validate local heading on a branching/looping geometry, registered physical predictions
under basis rotation, and geometry-aware priors on a common node grid. Field uncertainty
and first-visit predictions require separate validation; a ridge field estimate or
conditional HMM posterior is not field uncertainty.

The scientific simulator generates physical Gaussian/geodesic fields independently
of fitted rank. Independent streams control fields, behavior, mechanisms, spike draws,
tracking and registration. Existing visits must be stable when later visits are added.
Use irregular revisit intervals, uneven direction/location coverage, pauses, partial
remapping, longer gaps and cell dropout. Include static/coverage/late-direction nulls,
true returns, smooth drift, developing directionality, gain, asynchronous/grouped local
change, mixed switching/drift, incorrect registration, extra count variance/shared
fluctuations, local barrier responses and zero shared support.

## Evaluation and qualification

Development includes seeds 1000–1205 from the superseded v1 work. Corrected validation
seeds are 1300–1305. Corrected final seeds 1400–1405 are disjoint from both. Use six independent recording seeds per scenario
for the small mechanism ensemble, two complementary neuron panels, and recording-level
uncertainty. This pilot cannot tightly bound rare false calls. Never bootstrap bins
or count neuron folds as independent recording replicates.

Candidate static K is 1/2/3, with two initialization seeds. Candidate penalties are
0.5/2.0; drift Q and elapsed/experience clocks are selected on validation observations.
The stable directional K=1 validation fit selects one common penalty for all primary
arms; both penalties remain in the saved static sensitivity grid. This compares a
shared prior, not independently optimized regularization for every model class.
Use shared one-amplitude and per-neuron-amplitude spatial/directional deformations.
The default joint reference couples each neuron's deformation across its map
templates; independent per-map drift remains an additional qualification gate.
Q is 0.02/0.2 per calendar day or visit of experience. Also compare a shared gain OU
process in two-second blocks, with time constants 3/10 seconds and standard deviations
0.3/0.6. Fixed cell-ID pairs are the declared small-group reference; groups are not
learned from final activity. Freeze numerical budgets before final evaluation.
The primary metric is paired conditional nats
per observed target entry on declared shared support. The practical parsimony margin
is 0.002 nats/entry. Retain predictively near-tied K and all convergence/numerical
failures. Require at least 16 effective importance samples and report Monte Carlo
uncertainty; compare against tiny independent integrals before interpreting scores.

Report amplitude error alongside field correlation, state calibration and its
misspecification degradation, coverage/exclusions, map separation/occupancy, seed
sensitivity, recording-level intervals, false calls, power and unresolved regions.
No shared position/condition/identity support yields a non-identifiable contrast.
An extra K, apparent return, or confident same-spike reconstruction cannot by itself
establish biological recurrence. A positive interpretation needs target-neuron gains
beyond the declared competitors and controls; missing necessary evidence stays open.

Save exact configs, source/input hashes, software/precision, split/seed roles,
per-recording results and standalone figures. Measure fitting/scoring/compilation,
host/GPU memory and disk use separately. J16 remains a single-session smoke test
without cell-type labels or a cross-day recurrence claim.

## Frozen bounded pilot

Each primary record has eight neurons, seven irregularly spaced visits, 600 bins per
visit at 0.1 seconds, and fitted spatial rank four. The physical generator does not
use that fitted rank. Final seeds 1400–1405 cross all eighteen declared scenarios
(108 records). Validation uses six disjoint seeds 1300–1305, spanning stable
directional, return, drift, developing directionality, local change and shared noise.
Each recording also has its own chronological validation visit for candidate choice.
A separate clean-observation Markov-return control uses six final seeds and 1,000
bins per visit; it measures power with adequate coverage. It cannot replace the
corrupted primary records. Six strict-registration refits use threshold 0.98.

Integration uses 256 draws, a normalized mixture of 90% optimized Gaussian modes
(covariance inflation 1.05) and 10% of the original proper field/innovation prior,
transformed into affine proposal coordinates. K=2 uses
two label-swapped starts. Exact training-density correction replaces the training
Gaussian approximation; the approximation is only a proposal. ESS must be at least
16 for both integrals and Monte Carlo error per entry at most 0.001. The return
margin subtracts twice the sum of compared standard errors, conservatively allowing
their shared-draw covariance. Missing modes and dimensional accuracy remain limits
even with passing ESS. Exact Hessians are capped at 768 training coordinates.

Shared support requires one second in at least two independent training visits for
each position × heading/stationary condition × neuron. Return interpretation further
requires A-only map probability at least 0.8, map-specific support for 80% of final
target entries and at least 100 entries, physical log-rate separation at least 0.2,
and at most 5% ambiguous field-label mass. The query path uses integrated A-only
state probabilities. A new observed return must follow a different state since the
most recent known expression; it cannot reuse an old A–B–A followed only by B–B.
Excluded gaps do not receive switch timestamps.

Field calibration uses six independent records each under a matched proper prior
and physical-field prior mismatch. It evaluates log field-rate intervals, not future
count intervals. State calibration uses six seeds at 4/16/32 neurons, with matched
and omitted shared/count noise. Calibration failures retain their denominator.

Freeze source hashes before evaluation. CPU ensemble workers have disjoint bounded
affinity on breeze. A100 replicas use allocation fraction 0.28 and measured peak
memory against 24 GiB; a physical 24 GB device remains untested. Per-fit and score
times include compilation; a separate compile/I/O decomposition and full chronic
comparator scaling remain open. No chronic biological claim follows from this pilot.

## Shared-map support contract correction

The frozen v1 diagnostic checked exposure only for the map assigned at a query
location. Review found that this can qualify a state that merely partitions
locations: each state has adequate exposure at its own location, yet there is no
map contrast at the same position/condition/cell. The
[sampling contract](sampling-and-barriers.md#learning-and-intervention-benchmark)
requires exposure under both compared maps. A separated-location counterexample
and a balanced same-location control now test this distinction.

Preserve every frozen fit, prediction, model choice and legacy call. A separate
`shared-map-support-contract-correction-v1` replays only the already selected static
training fit and verifies its frozen conditional score to 1e-7. It requires both
maps at each counted position × condition × target cell, using the original one
second/two training visits, 80% fraction and 100-entry thresholds in both folds.
The sidecar correction can only retain a legacy call or mark it unresolved. It never tunes
K, priors, clocks, starts or fields using final counts. Failed replay remains
unresolved and retains its denominator. Reproduction uses
`notebooks/multi_map_shared_support_qualification.py` before the report script.
The corrected v2 runner applies both-map support directly and retains assigned-map
coverage as a diagnostic. Gains still score the original pooled-support entries;
the 80% both-map gate does not turn them into strictly cross-map-restricted scores.
Such restricted scores/separation are an additional gate for stronger mechanism
claims. The bounded report describes procedure flags and retains that limit.

## Proper-prior defensive proposal correction

Review showed that a Gaussian training-mode proposal plus a standard-normal affine
reference can have infinite importance-weight variance for supported zero-count
fields. The exact integral remains finite, but finite-sample ESS/SE cannot justify
the previous error qualification there. Preserve the old source, completed results
and cancellations; they are development evidence, not accepted v2 evaluation.

For training coordinates `theta = mean + L xi` with proper `theta ~ N(0,I)`, the
defensive component is `xi ~ N(-L^-1 mean, L^-1 L^-T)`; future innovation coordinates
remain standard normal. Use its normalized density in the mixture denominator,
keeping the exact target-density/Jacobian correction. Since normalized Poisson/HMM
count likelihoods are at most one, the 10% proper-prior mixture bounds unnormalized
importance weights by ten and restores a finite second moment. Finite budgets,
mode coverage and empirical SE calibration still require qualification. Test this
against the old tail counterexample, independent integrals and dimensional controls.
Retest field calibration and J16 with the corrected proposal. Selected-model
budget/seed audits change only numerical integration, never model selection.
