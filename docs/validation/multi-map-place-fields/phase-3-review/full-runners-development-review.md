# Independent development review of the full Phase 3 runners

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Review date: 2026-10-14. Base commit: `7db987d3dc712be74dc8a2102060efe47347a5fb`.
Reviewed the uncommitted extended, prediction, resolution and scale runners and
the resource monitor. Also inspected the subsequently added Gaussian prequential
runner, because it supplies the previously missing correlated-space forecast.
No implementation was edited, no final models were retuned, and no GPU rerun was
performed. Source hashes for bounded fault/reproduction checks are retained in
[development-runner-checks.json](development-runner-checks.json).

**Disposition: development review, not full-plan completion approval.** Several
important defects were fixed during review, as recorded below. The study still
requires frozen execution, genuine acceptance/positive controls, complete task
outputs and a final artifact review. An unresolved scientific result is a valid
executed outcome; a missing analysis or an unattempted capable comparator is not
an unsuccessful scientific test. The [full-plan gap audit](full-plan-gap-audit.md)
remains the task-by-task completion checklist.

The subsequent [native gain and reference follow-up](native-gain-and-reference-followup-review.md)
records independently checked trial-block marginalization, physical gain
directions, balanced/latent simulation prefixes, exact parallel field density,
corrected selection/decision gates, and the separately frozen scale queue. It
preserves the later numerical/resource defects and their remediation separately
from the original findings below.

## Findings, ordered by original severity

References identify the current remediation or the implicated function. The
original failures are deliberately preserved here even when the current probe
passes. Independent checks are distinct from source-inspected changes.

1. **P1: scale setup fabricated independent visits.** The initial `--visits 1`
   setup split one hour into four independently generated fifteen-minute visits
   on days 0–3. This changed HMM resets, chronology and the two-visit support gate.
   `multi_map_phase3_scale.py:132` now keeps the requested one real training visit.
   Such a stage must retain an unresolved two-independent-visit support result;
   four visits may be a separate declared workload. The follow-up also separates
   available cells from the larger registered union and computes raw rectangular
   count bytes from the actual union (`:157`). The original receipt understated
   those bytes by 25% for 1,000 available versus 1,250 registered cells.

2. **P1: experience/elapsed labels used the same prior with drift blocks.** The
   original experience variant changed visit clocks but reused elapsed
   `metadata.drift_clocks`, which `field_clocks` takes in preference to visit
   clocks. A visit-gap change from five days to one experience unit left the
   actual drift covariance clock unchanged. The current conversion at
   `multi_map_phase3_extended.py:690` uses fractions of observed-visit experience.
   An independent probe executes that actual AST branch: elapsed clocks
   `[0,.2/86400,5,5+.2/86400]` become experience clocks `[0,.5,1,1.5]`, and the
   original metadata remains separate. These are declared different clock units,
   not an empirical estimate that equal experience erases a calendar gap.

3. **P1: forecast scoring fabricated posterior tail mass.** The new Gaussian
   forecast initially took `log(max(normalized_weights,tiny))`. A training
   posterior weight that underflowed to zero was therefore promoted to positive
   mass. An actual importance-helper control with 13 underflowed weights scores
   **-1000** in log space, but the old floor scores **-705.83147**, an artificial
   294.17-nat improvement. `multi_map_phase3_gaussian_forecast.py:161` now retains
   normalized log weights and normalizes the joint score in log space. The
   independent control passes and verifies that the scorer no longer contains
   the floor. This is a numerical likelihood correction, not a change in data or
   an opportunity to discard the old failure.

4. **P1: resource enforcement differed from the authorized limits and could
   accept missing measurements.** The original monitor defaulted to 80 GiB GPU
   allocation instead of the authorized 24 GiB, measured only the immediate
   `Popen` PID, ignored failed GPU queries, and could crash after spawning a child
   on a non-Linux/non-GPU machine. Current `phase3_resource_monitor.py:18` defaults
   to 24 GiB, samples owned process-group members, rejects unsupported platforms
   before launch and emits `resource_sampling_failed` for failed/malformed GPU
   queries (`:67`). Independent mocked-OS fault tests exercise the actual monitor:
   a descendant allocating 300 MiB is stopped under a 102.4 MiB test limit, and a
   failed query produces a sampling-failure receipt. A real Darwin prelaunch test
   starts no child. These prove failure handling; they do not qualify Linux/GPU
   hardware peaks. Group RSS can count shared pages twice and the peaks are
   sampled, both of which must remain clear in the final receipt.

5. **P1: the gain alternative lost its within-visit time scale.** Initially only
   Brownian q=.02/.2 on day clocks was supplied. With no blocks the gain was
   constant for a whole visit; with two-second blocks, qΔ was only about
   4.6e-6, versus a planted shared-gain variance around .36. The current explicit
   `ou_shared_gain` arms in `multi_map_phase3_extended.py:770` use second clocks,
   two/eight-second blocks and declared stationary variance/time-scale choices.
   This source-inspected correction restores a substantive competitor. It still
   needs native convergence, dimensional stability and positive/mismatch-control
   outputs at the actual selected configuration before a mechanism call.

6. **P2: masking biased the daily within-map residual.** Observed activity was
   averaged equally per context while predictions were averaged per observed
   context-cell pair. In a perfect K=1 model, one observed target at 1 Hz in one
   context and two targets at 10 Hz in another reported **-1.5 Hz residual**.
   `daily_decomposition` at `multi_map_phase3_extended.py:239` now uses the same
   equal-context weighting on both sides. The independent fixture reports
   **5.5 Hz** for both mixtures and residual **-8.9e-16**. The separately recorded
   pooled daily rate is 7 Hz; these are different declared weightings.

7. **P2: A-only state inference used all-neuron visibility for chronology.** With
   six one-second rows, A masked for the middle two and B still observed, the old
   calls reported six seconds of observed dwell instead of two censored
   two-second segments. The current chronology callers explicitly pass A-only
   visibility (`multi_map_phase3_extended.py:882`), and state/event/coassignment
   evaluation uses the same conditioning visibility. The independent probe
   verifies the caller arguments and the 6-versus-4-second counterexample.

8. **P2: the direction calibration stratum and its truth row were wrong.** The
   initial "new direction" used a position never previously visited. After the
   position registry was corrected, a temporary follow-up still looked up the
   truth rate using the physical position rather than the generator row, comparing
   row-3 rates against row 0. `prequential` in `multi_map_phase3_prediction.py:37`
   now uses old position 0/new condition 1 and recovers its true generator row
   from the selected labels. The independent probe verifies that position 0 was
   trained and that the future context is `(0,1)`. The Gaussian runner's explicit
   context registry similarly distinguishes connected interpolation, a second
   condition at a trained position, and an isolated component.

9. **P2: ordinary false registration was represented by duplicate spike trains.**
   The initial extended control copied unit 1 into unit 0 while retaining unit 1,
   and the physical generator selected an already recorded neighboring identity.
   This creates artificial within-visit panel dependence. The extended control
   now swaps the two identities bijectively, including observed masks/rates. The
   physical generator uses separately generated, coordinate-keyed unobserved
   identities. Independent all-mechanism replay/prefix checks still pass after
   the physical change. A clone/fusion corruption can be a separately named case,
   but it must not stand in for ordinary one-to-one matching error.

10. **P2: a restricted trial-pattern basis changed under a harmless sign flip.**
    The initial cyclic difference of arbitrary coefficient indices changed the
    held-out score by **1.31061 nats** after flipping one basis column while
    preserving every physical baseline prediction and observation. Both fits
    converged. The adapter now learns free contrasts with a proper transformed
    coefficient precision. The independent sign-flip control subsequently
    matches exactly. The full runner also restores a geometry-aligned spatial
    operator instead of cyclic eigenvector-index differences. This addresses
    coordinate semantics; it does not establish published-method equivalence or
    full recovery of all planted pattern mechanisms.

11. **P2: symmetric low-rate initialization falsely looked converged.** The first
    free-contrast implementation initialized a zero contrast whenever baseline
    log weights were zero. The symmetric .5 mixture then had zero contrast
    gradient and stayed at a stationary point. A realistic Poisson control,
    seed 145 with four thirty-bin visits at rates .2/1.8 Hz, gave totals
    `[8,57,3,37]`: the fit reported convergence and **-159.98330** log likelihood,
    while a feasible planted pattern scored **-126.18694**. The latest adapter
    chooses a training-only residual direction and normalizes its physical
    predictions, rather than the zero baseline. The retained runnable probe
    verifies nonzero learned contrast and a likelihood close to the feasible
    control. This control supplements, rather than replaces, multi-cell recovery.

12. **P2: resource/support/cap receipts could misstate available evidence.** The
    original external support array was not bound to its input/target/split;
    current `multi_map_phase3_scale.py:283` checks an exact receipt. The old cap
    loop called every reference infeasible even below its cap; the current loop
    actually checks above-cap factories and labels below-cap references
    `not_attempted_full_reference`. This is honest capability accounting, not
    successful execution of those reference fits. The static scale score also
    needs actual target entries/spikes, a no-support status and normalization
    matching Gamma; an empty target's zero log likelihood must not become a
    resolved score. Check the final scale artifact for this denominator and for
    source/protocol/fit receipts, not only file existence.

13. **P2: standalone numerical precision differed from the review tests.** The
    original prediction/resolution runners imported the package with JAX x64
    disabled. In-process tests pre-enabled x64 and hid that difference. Both
    scripts now enable x64 and highest matrix precision before package imports.
    Independent fresh subprocess imports confirm x64 even without an inherited
    `JAX_ENABLE_X64` environment variable. Final artifacts must record the actual
    flags and software/source receipts.

14. **P2: greedy switch matching could lose valid one-to-one detections.** With
    inferred bins `[0,19]`, truth `[10,28]` and tolerance 10, the old nearest-pair
    greedy loop reported one match, while `(0,10),(19,28)` yields two. The latest
    assignment cost prioritizes maximum valid cardinality before timing distance.
    Retain a direct close-switch fixture and confirm visibility excludes missing
    conditioning rows. This is event evaluation, not a new state-fitting rule.

## Remaining scientific distinctions before freeze

The original trial-pattern call used the selected K=2 base, retaining the full
shared recurring-map HMM. That is an augmented recurrence model, not a no-recurrence
local-pattern alternative. Supply a K=1 base for the latter hypothesis and label
K=2+patterns separately as an augmentation/nuisance test. A tie with a model that
already contains recurrence does not establish absence of the mechanism.

The future-learning behavioral baseline initially used only log encounters,
aggregate reward/error rates and a barrier flag. The generator's choices depend
on a nonlinear encounter function, and neural changes use that same function.
Neural features can therefore improve a restricted logistic baseline by providing
a transformation of already known behavior. Execute a flexible behavioral-history
baseline and an evaluator-only behavioral oracle negative control. Include
relevant route/heading/speed/recent-choice/calendar history using values available
before the choice. The reversed-neural control is explicitly unavailable future
information and cannot be interpreted as precedence. Frozen A-only filtered
point-field states are past-available here; whole-query integrated field weights
would need a separate causal filtering construction before substitution.

The current K=2 reference defines one common scored domain across arms, which is
preferable to allowing each competitor to choose its own target rows. A scientific
call about a selected K=3 repertoire still requires support/separation for every
compared map, not only the K=2 domain reference. Save denominators for the common
domain, total observation domain and any selected-model scientific support gate.
Do not infer a biological true K for continuous/local/boundary generators.

## Execution still required for complete Phase 3

These are additions to the existing authoritative audit, not a narrower substitute.

- **Manifest and freeze:** enforce fresh development/validation/final/held-out
  regime roles; bind each runtime config/split/input/source/precision to the frozen
  receipt. A `seed_roles` dictionary alone is not enforcement. Preserve all expected
  recording/arm denominators, partial records and timeouts. Validate provenance
  before computing aggregate effects.
- **Core comparisons:** execute the K=1/2/3 and map-specific/coupled drift grid with
  training/validation-only selection, matched nuisance and declared targets.
  Include genuine multi-field independent/group/history and multi-pattern positive
  controls. Record convergence and missing-cap arms. Separate a selected model's
  final failure from candidate selection and forbid replacing it with a final winner.
- **Returns and uncertainty:** execute A/B mutation and separated-support controls,
  scientifically qualified return calls and aligned field/state/event metrics.
  `interpretation="unresolved"` hardcoded for every record is an honest provisional
  placeholder, but it is not execution of an acceptance rule or positive control.
  A completed method may still produce zero scientific positives.
- **First visits and calibration:** execute the Gamma and correlated Gaussian
  score-before-update runners at the frozen budgets, including proper-prior,
  physical-mismatch, count/shared-noise, sparse/ambiguous and dormant/new-condition
  strata. Save field/count distributions, PIT/sharpness/coverage and actual mutation
  receipts. Fitted-state calibration needs integrated versus plug-in scope,
  credible-set size/coverage or equivalent uncertainty diagnostics, and unresolved
  denominators. Tiny quadrature and a 256-draw probe are not dimensional qualification.
- **Learning and manipulations:** execute early/late timing and independent route
  controls, sham/unchanged controls, first/repeated encounters, insertion/removal/
  delayed reinstatement contrasts, and future-choice prediction against the stronger
  behavioral controls. Chronology alone does not implement event-aligned adaptation
  or recovery/reinstatement effect estimates.
- **Surfaces and summaries:** report paired recording-level effects and intervals
  across the planned separation/drift/dwell/support/N/T/days/B/K/bin-width axes,
  supported-stratum field amplitude/shape and assignment/coassignment errors,
  daily mixtures/residuals and censored return/dwell quantities. Visits, neurons and
  bins are within-recording diagnostics, not independent recording replicates.
- **Geometry and scale:** execute the physical topology/resolution/rank ladder and
  the requested workloads under four hours per fit/64 GiB RSS/24 GiB allocation.
  Compare a chosen approximation against the correct small reference if one is
  claimed; exact Gamma is a distinct count process, not an approximation to the
  Gaussian field model. Separate fit/score/compile/simulation/checkpoint read/write
  measurements. File size is not read/write I/O or throughput. Keep analytical
  capability caps distinct from measured hardware/resource failure.
- **Final artifact review:** regenerate the full report after every expected task
  has an output or explicit executed failure, validate source/protocol/role/receipt
  compatibility, retain unresolved denominators and scientific limits, and obtain
  independent completion review. Chronic biological data and physical 24 GB hardware
  remain the two externally unavailable gates by user choice.

## Independent evidence

[development_runner_checks.py](development_runner_checks.py) exercises numerical
counterexamples, genuine Gamma forecast mutation, actual experience-clock caller
code, log-weight underflow, standalone precision and mocked resource faults.
It preserves source hashes and reports any source mutation during its checks.
The [primitive review](new-primitives-review.md) separately records 45 targeted
tests and the all-mechanism physical/barrier replay controls.

An independent Gaussian prequential probe on development seed 2002 used 256 draws:
22 records per original/mutated run, every first-future forecast hash unchanged,
and every later adapted forecast hash changed. All 22 records were unresolved at
that small budget; this is a successful information-timing check and unsuccessful
numerical qualification, not a calibration pass. Representative selected-model
seed/draw stability must be rerun at the frozen extended-study dimensions.
