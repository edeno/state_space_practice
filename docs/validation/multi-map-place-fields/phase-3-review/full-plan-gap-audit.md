# Independent audit of the entire Phase 3 plan

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Audit date: 2026-10-14. Audited repository snapshot: `7db987d3dc712be74dc8a2102060efe47347a5fb`.
Retained bounded numerical study: `f32b71a`.

**Disposition: the bounded study's earlier review approval remains valid, but the
entire Phase 3 plan is not executed.** The eight numbered tasks and linked
sampling/geometry/drift/simulation contracts require additional implementations
and analyses. This audit does not substitute a smaller study for those tasks.
Implementation changes require a later independent completion review.

The audit read the full Phase 3 plan, `sampling-and-barriers.md`,
`complex-environments-and-scale.md`, `drift-and-discrete-states.md`,
`novelty-and-evidence.md`, `simulation-and-validation.md`, the scientific/shared
contracts, and relevant cross-session/covariate-drift integration sections. It
inspected the actual adapters, generator, runners, tests and retained reports.
No implementation was edited and no model selection was repeated.

## Completion means execution, with scientific results kept separate

The main plan at `phase-3-recurrence-versus-drift.md:281` permits an ambiguous
scientific result. A complete implemented analysis can run and fail its scientific
gate; it must retain that failure. An unimplemented first-visit, manipulation,
comparator or resource analysis is a different gap and cannot be declared executed
because the existing comparison abstains.

Chronic registered-cell biological data and a physical 24 GB GPU are unavailable
by the user's explicit choice. Keep them as external/unmet evidence gates. Do not
invent biological data, reinterpret J16 as cross-day evidence, or equate A100's
sampled 24 GiB allocation with a physical 24 GB test. Synthetic execution on
available hardware is still authorized, including unsuccessful/infeasible attempts
with clear denominators and resource limits.

Unknown K/HDP discovery is Phase 4. Production drift of every coefficient is
explicitly unscheduled in `designs.md:1071` and `overview.md:292`. Phase 3 does
require a genuine small map-specific joint prototype and validated larger
comparisons/approximation measurements; it does not automatically require a new
production full hybrid or every historical sibling-plan class.

## The eight numbered tasks

| Task / main-plan location | What already exists | What still needs execution |
| --- | --- | --- |
| 1. Manifest and chronological split, `:166` | Measured/truth separation; registered IDs/confidence; visits/timestamps, masks, speed/local heading/stationary coding; declared physical grid; chronological 4/1/2 split and saved input/source hashes. | Full manipulation/accessibility/edge/event history; insertion versus encounter versus successful detour, reward/error/route history; sham/order metadata; declared shared-support and prequential first-visit/adaptation targets. |
| 2. Fit/diagnose core arms, `:178` | Static K=1/2/3 and two starts; visit maps with shared or regressed initial probabilities; independent/fixed-pair local HMMs; K=1 drift/gain/directional and coupled K=2 joint references; saved convergence and comparable static K. | Training-learned field/group local and close representation adapters; map-specific joint K grid and drift/persistence/rank/block sensitivity; physical-domain/support-conditioned seed agreement and occupancy diagnostics across candidates, rather than scores for discarded starts alone. |
| 3. Frozen later-neuron return test, `:184` | Two complementary known-cell panels; A-only integrated states; no final target fitting; exact conditional sequence score and support/ambiguity abstention. | Restrict the actual B score and physical separation to a common training-supported map domain with declared comparison weights; separate first-visit predictions/adaptation; disconnected-cell-overlap and unsupported-direction attribution controls. The 80% qualification gate leaves pooled score contributions outside common map support. |
| 4. Common normalized prediction, `:195` | Exact HMM ratio/path/derivative tests; whole-sequence field/innovation draws; exact training-density correction/proper-prior defensive proposal; weak/OU controls; two native dimensional stability audits. | Predictive count distributions/intervals and learned-field state calibration; forward/prequential forecasts separately from retrospective A-conditional prediction; equivalent score/mask/boundary checks for each new adapter; dimensional/seed/budget checks for the new joint/geometry/local families. |
| 5. Alternative explanations, `:208` | Heading/stationary/speed nuisance terms; developing contrast and shared gain references; registration query exclusions and six strict refits; local and count/shared-noise controls. | Measured task/route/reward history where generated; behavior-driven gradual mean change with constant Q; local field/group/history alternatives and a justified close representation baseline; matched support/reference distributions; disconnected identity groups; distinguish quality/identity exclusion from a biological null. |
| 6. What long recordings add, `:221` | Selected static A-only visit occupancy, a binwise observed return flag and target amplitude error. Earlier single-session scripts contain useful censored-dwell helpers. | Calendar recurrence intervals, within-visit switches/dwells with boundary/gap censoring and uncertainty; position-conditioned map mixtures versus daily averages; residual within-map change; directional trajectories and sampling/occupancy decomposition; filtered neural prediction of later behavior; barrier removal and delayed reinstatement. |
| 7. Reviewable report, `:233` | Reproducible scripts, source/raw-result archives, supplemental J16/receipt, tables/figures, recording denominators, candidate failures, intervals, RSS/GPU peaks and historical failed evidence. | Extend the report to every remaining analysis, parameter/support stratum and comparator; preserve pairing and independent recording replication; save event/first-visit prediction receipts and missing/infeasible comparator flags; separate compile/I/O/disk/simulation costs. Existing 126-row output is a good foundation, not a substitute for the omitted analysis records. |
| 8. Complex geometry/population scale, `:238` | Ring and one ten-node branching/loop graph; local travel heading; fixed-coordinate/prior rotation tests; eight-neuron mechanism study; Phase 2 static population fits and two eight-neuron A100 budget runs. | Required topology fixtures and resolution/rank study, known-geometry epoch priors, staged matched comparator scaling with validated approximation error/calibration, independent geometry/N/T/days/B/K axes and bin-width sensitivity, separately measured resources. Physical 24 GB and chronic biological tests remain external. Static throughput does not execute a large drift/local mechanism comparison. |

## Concrete remaining-work checklist

Priorities reflect dependencies and scientific importance, not a recommendation to
skip later tasks. Use a newly versioned development/validation/final protocol for
new methods/settings after seeing v2 results. Preserve the original v2 study.

### First dependencies: support, histories and valid comparison adapters

- [ ] **F1 — Actual common-domain scores/separation.** Build target masks from
  training per-neuron/map/location/condition support for all compared maps; freeze
  the comparison domain/weights without final B. Score exactly
  `log p(A, B_common) - log p(A)` for every arm with identical evaluated B entries
  and documented A information. Restrict separation to the same physical domain;
  report excluded fractions and natural pooled scores separately. Reuse the
  separated-location counterexample, a balanced positive control, zero support,
  target mutation and future-trajectory invariance. Requirement:
  `sampling-and-barriers.md:167`; current runner `:137`, `:184`, `:847`, `:930`.
- [ ] **F2 — Versioned geometry/event/behavior manifest.** Add common node/edge IDs,
  known edge/accessibility masks and geometry epochs; record insertion, encounter,
  successful detour, removal/reintroduction, choices, reward/errors and feature
  availability times separately. Include sham/counterbalanced schedules and
  learning-induced sampling changes. The current generator only blocks edge 1–2
  from visit 2 onward (`simulate/recurrence_mechanisms.py:403`), with geometry/visit
  features at `:617`; it has no removal/reintroduction or learning observations.
- [ ] **F3 — Proper geometry-epoch reference.** Use the small common-node design
  with proper Laplacian priors for each known connectivity epoch and compare
  physical predictions on shared support. A fixed-coordinate basis is an explicit
  control. Verify no direct blocked-edge prior coupling and independent disconnected
  component uncertainty. Test node/basis sign/order/orthogonal-coordinate covariance
  invariance. The current `geometry_local` adds two interaction columns to the
  original fixed precision (`multi_map_mechanism_validation.py:624`); it does not
  implement changing-geometry priors. Requirements: sampling `:111`, `:123`.
- [ ] **F4 — Field-level local/group/history competitor.** Detect supports and
  choose groups using training data only; compare independently evolving field
  amplitude/on-off and a small correlated/group alternative with normalized
  predictive count likelihoods and the same nuisances. Include neurons with more
  than one field, asynchronous changes and history-dependent retention/re-expression.
  Do not change observation masks when expression turns off. Fixed ID pairs and
  whole-neuron two-template HMMs are useful retained controls (`LocalMapReference`,
  `multi_map_comparison.py:535`; runner `:511`), but are not training-learned field
  supports/groups. Requirement: novelty `:100` and main plan `:90`.
- [ ] **F5 — Closest representation adapter and capability evidence.** Audit and
  explicitly label a justified count-observation adaptation of the close
  state-space/trial-pattern baseline; do not compare a Gamma fluorescence score
  directly with Poisson spikes. Reproduce a published or trusted baseline fixture,
  declare its observation/temporal assumptions, and give comparable validation
  effort. Save a referenced capability matrix with unknowns rather than assumed
  absences. Requirements: novelty `:79`, `:116`, `:122`. Current custom visit/local
  references do not establish reproduction of those published methods. Literature
  novelty success is conditional; no novelty claim is required to report the benchmark.

### First visits, joint drift and learning/interventions

- [ ] **F6 — Score-before-update experiment.** Save untouched predictive distributions
  and count log scores at new places/new directions; then update on declared
  adaptation blocks and score later revisits. Apply the same schedule and masks
  across arms. Stratify direct support, interpolation, prior-dominated disconnected
  space and historical dormant support. Verify saved predictions/support/event
  features cannot change when later spikes or trajectories change. Requirements:
  sampling `:62`, `:168`, `:200`. Current two-location calibration only computes
  latent log-rate intervals (`multi_map_field_calibration.py:109`), with no adaptation
  or held-out count interval experiment.
- [ ] **F7 — Count/learned-state calibration.** Add independent recording-level
  reliability/Brier and coverage/width for fitted-field A-only state and count
  predictions, including sparse/ambiguous maps, unsupported regions and shared/count
  noise; preserve failed/unresolved denominators. Separate matched-prior recovery
  from physical prior mismatch, use label-invariant quantities where needed, and
  include deliberately degraded predictions. Existing oracle-state decoding uses
  true fields/transitions (`multi_map_state_calibration.py:43`), and the retained
  physical first-location field coverage is zero. Requirement: simulation `:132`.
  Running and honestly reporting failed calibration completes an analysis, but
  does not pass a calibrated-generalization claim.
- [ ] **F8 — Map-specific joint prototype and declared K grid.** Supply independent
  per-map deformation modes with anchored initial deviations and proper innovations;
  propagate dormant-map uncertainty. Compare K=1/static Q=0/joint Q>0 on identical
  support, including map A drifting while B stays stable and separate direction/shape
  drift. The current default mode has one neuron amplitude shared over its maps
  (`multi_map_field_uncertainty.py:186`); the runner uses only K=2 for joint and only
  the spatial kind (`multi_map_mechanism_validation.py:696`, `:715`). Explicitly compare
  the new map-specific joint K grid, retaining the existing K=1 drift-only nesting
  arm, with directional/gain/shape alternatives. K=1/2 is a declared
  small grid if its limitations and omitted static K=3 alternative remain explicit;
  general K integration must be separately validated before claiming it.
- [ ] **F9 — Drift/clock/block/persistence sensitivity.** Cross ordinary field shape,
  directional learning, switch separation, revisit/dormant gaps, firing rate and
  coverage; vary drift rank and coarse block resolution, and include non-geometric
  planted dwell times. Report comparable choices and uncertainty, not a forced true
  count for continuous/local generators. Include gain-only versus spatially varying
  directional contrasts and experience-dependent field shape/asymmetry. Current
  fixed Q/clock grid is a start, not a performance surface. Requirements: main plan
  `:131`, `:140`; drift design `:91`, `:120`; simulation `:91`.
- [ ] **F10 — Behavior-only learning and future-choice test.** Fit learning from
  behavior alone with uncertainty; use explicitly past-available reward/error/
  encounter/experience features for a constant-Q gradual mean-change comparator.
  Test whether filtered past neural evidence improves prediction of subsequent
  choices over behavior history, with held-out visits and sham/history controls.
  Never use smoothed future neural activity for precedence. The current deterministic
  `experience/(experience+3)` firing interaction is a declared simpler control,
  not behavior-driven drift or a learning estimate. Requirements: sampling `:153`;
  covariate-drift integration `:39`–`:52`. Full context-dependent-Q EM and a joint
  learning/neural production model are separately deferred.
- [ ] **F11 — Full barrier sequence and recovery/reinstatement analysis.** Run
  baseline → insertion → repeated detours → removal → delayed reintroduction,
  paired with unchanged/sham blocks and coverage-matched stationary/local controls.
  Plant local response, sampling-only change, true map return and gradual learning
  as distinct cases. Score first versus repeat encounters, shared-support remapping
  and first-visit adaptation separately; geometry must not force a neural switch.
  Requirements: sampling `:144`, `:213`; main plan `:230`.

### Long-recording summaries, surfaces and resources

- [ ] **F12 — Calendar/dwell/switch summaries.** Report recurrence intervals in calendar
  time, observed within-visit switch probability and dwell uncertainty; mark endpoint
  runs and every unobserved gap as censored. Never assign a switch inside a masked
  or overnight interval. Explain geometric HMM dwell assumptions. Keep filtered,
  retrospective and Viterbi summaries distinct. Existing single-session censored-run
  code can be reused after independent-visit/gap tests. Requirement: main plan `:221`.
- [ ] **F13 — Daily-mixture and residual decomposition.** Compare daily averages with
  position/direction-conditioned mixtures of fixed map fields using a common
  reference distribution. Separate direction/route/speed sampling, occupancy changes,
  evolving contrast trajectories and residual within-map field change; give uncertainty
  and supported-stratum amplitude/shape errors for all applicable arms. Current
  selected static occupancy and one-fold target amplitude error (`runner:853`, `:859`)
  do not perform that decomposition.
- [ ] **F14 — Required complex fixtures/resolution tests.** Include wall-separated
  nearby paths, unevenly used loops, branching multi-room/bottleneck geometry,
  rarely sampled arms, disconnected unobserved components and barrier sampling-only
  changes. Cross physical grid resolution, field widths/shapes and basis rank;
  compare a local/multiresolution representation if the spectral rank is inadequate.
  Keep geometry-defined domain and frozen training feature construction. Existing
  heading/coordinate invariance tests remain useful; one ten-node graph with identity
  spatial rows is not a resolution/rank ladder. Requirements: scale `:20`, `:52`.
- [ ] **F15 — Staged held-out performance/failure surfaces.** Freeze new seeds plus
  held-out parameter ranges/variants, not only repeated seeds at the same N=8/rank=4/
  width=14cm configuration. At minimum sample separation×coverage,
  drift×revisitation, overlap×return accuracy and rank×cost; add geometry and temporal
  noise/dwell interactions near boundaries. Give switch precision/recall/timing with
  declared tolerance, trained-label recovery, sampled-pair co-assignment, field/count
  errors and false procedure calls/power/abstention with recording intervals.
  Distinguish erroneous decisive calls from unresolved cases. Requirements:
  simulation `:100`, `:120`, `:230`; main plan `:253`.
  Declare null/alternative labels by the planted mechanism: existing
  `registration_error` also contains genuine visit-level returns, so it is a
  registration stress sensitivity, not a registration-only false-recurrence null.
  Add a stationary registration-error control if estimating that false-call rate.
- [ ] **F16 — Matched larger-comparator/resource milestone.** Validate any approximation
  against the small exact/integrated reference before increasing N/T/visits/G/B/K
  independently. Carry physical resolution and calibration/accuracy into staged
  comparisons; record parameter caps, failures/timeouts and missing baselines rather
  than substituting a smaller case. The current dense full covariance and 768-coordinate
  cap (`multi_map_field_uncertainty.py:510`; runner protocol `:64`) cannot silently
  become a thousand-unit comparator. Execute feasible A100/allocation-budget stages
  with declared host/turnaround/disk limits, and measure generation, setup, initialization,
  compile, fit/score, I/O/checkpoint/disk and host/device peaks separately. Include
  20 ms and a smaller-bin sensitivity where feasible. Requirements: scale `:135`,
  `:162`, `:183`; main task 8. A justified infeasible stage is a retained execution
  result with an unmet scale evidence gate, not a successful comparison.
  Extend a replayable physical generator rather than materializing its full
  count/rate/map-rate tensors: the current bounded mechanism generator has a
  two-million-entry cap and retains dense evaluator rates. Verify complete
  generator time/neuron chunk and restart parity before inference parity; retain
  compact latent histories and on-demand truth, and measure simulation cost separately.
  The provisional ladder specifically lists N=1,000/3,000, 1/6 recorded hours,
  G=1,000–10,000, B=64–256 and K=2/4/8; 30×6-hour synthetic visits with a changing
  registered union; and 5,000-unit stress axes. An intermediate approximation pilot
  cannot be relabeled as those population/chronic stages. Preserve which cells of
  the ladder actually ran and which failed or were infeasible. These synthetic
  dimensions are distinct from the unavailable chronic biological dataset.
- [ ] **F17 — Full completion report and independent review.** Preserve v1/v2 artifacts,
  link every new task to scripts/tests/frozen configs/actual results, distinguish
  missing/infeasible from resolved negatives, and report exactly what remains open.
  Keep biological/physical-device gates external, and keep Phase 4 unknown-count/
  causal claims unapproved. A later independent review must inspect the new code,
  actual runner dispatch, empirical positive/degraded controls and archived results.

## Scope decisions that avoid unnecessary implementation

- The direct count-level elapsed-time reference already advances field uncertainty
  across irregular gaps. Documenting and validating this equivalent can satisfy
  the cross-day comparator architecture; it need not implement the historical
  two-stage session-summary class. If summaries are used instead, their covariance
  must include cross-time covariance, per the cross-session integration gate `:49`.
- A common-node geometry-epoch reference does not require online SR or posterior
  transfer between unrelated eigenbases. If such transfer is introduced, full
  mean/covariance invariance becomes mandatory.
- Local/gain/representation adapters can remain small analysis references. Production
  factorial HMM, every published method verbatim, context-modulated-Q fitting and
  unknown-count Bayesian library expansion are not blanket prerequisites here.
  Necessary missing comparator capabilities must still be explicit, and novelty
  claims require the referenced capability/reproduction audit.
- Calibration/discrimination success cannot be guaranteed. The existing one-positive/
  107-unresolved primary outcome is valid retained evidence. It cannot replace the
  missing first-visit, learning/barrier, map-specific, geometry/resolution, temporal
  summary, surface or scalable-comparator analyses required by the full plan.
