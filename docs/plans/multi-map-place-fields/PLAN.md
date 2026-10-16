# Multi-Map Place Fields Implementation Plan

**Phase 3 (2026-10-15): one scientific question at a time, using a seed-replicated
held-out-prediction harness.** Questions 2 (switching versus drift) and 1
(returns) are answered on simulations: see the
[switching-versus-drift](../../validation/multi-map-place-fields/switching-vs-drift/README.md) and
[map-return](../../validation/multi-map-place-fields/map-returns/README.md) results. Question 3 (shared versus local) is partly addressed by cell-by-cell and shared-rate alternatives in both comparisons; prediction at untrained positions is [partly answered](../../validation/multi-map-place-fields/unvisited-positions/README.md). See the
[execution page](phase-3-execution.md). The earlier bounded campaign is preserved
at `e6706a4`. Phase 3 is not complete.


**Status updated 2026-10-14:** Phases 1 and 1a are complete and independently reviewed
on `feature/multi-map-place-fields-reference`; Phase 1b is complete and independently reviewed on
`feature/multi-map-event-transitions`; Phase 2 implementation from `feature/multi-map-long-recordings`
has merged into the original multi-map branch at `74b55af`, with resource qualification
open. Phase 3's bounded implementation is in `ba6396b`; corrected frozen validation
uses `f32b71a`, including shared-map support and proper-prior proposal repairs.
The earlier bounded Phase 3 campaign is preserved at `e6706a4`; the
[execution page](phase-3-execution.md) describes the method that replaces it.
Phase 4 is not started.
Phase 1b's shared primitive is in `cb91278` and its fitting/covariate implementation
is in `20353d2`; the [transition report](../../validation/multi-map-place-fields/event-transitions/README.md)
records frozen controls, retained failures and completion review (`10d7643`).
The final validation/evaluator changes are in `25f1bd5`; acceptance updates and
review evidence are in `876b47c`. These are feature-branch completion checkpoints.
Phase 1a's adapter, simulator and regression tests are in `cbb8eba`; its
[report](../../validation/multi-map-place-fields/directional-fields/README.md)
records the frozen comparison and final review.

| Phase | Current status | Delivered scope or next gate |
| --- | --- | --- |
| [1 — Static maps](phase-1-static-maps-hmm.md) | Complete; independently reviewed | Exact conditional HMM inference, penalized EM/SGD, spline/graph fields, fixed-K selection, simulation/evaluation and read-only J16 smoke. |
| [1a — Directional fields](phase-1a-directional-fields.md) | Complete; independently reviewed | Bidirectional and explicit stationary spatial contrasts, causal movement validity, condition-specific support/predictions, frozen simulation comparisons and restricted read-only J16 route pilot. |
| [1b — Event-dependent transitions](phase-1b-speed-gated-transitions.md) | Complete; independently reviewed | Shared prerequisite extracted with user approval; optional EM/SGD event/history transitions, causal timing, frozen controls and J16 API smoke. |
| [2 — Long recordings](phase-2-long-recording-support.md) | Implementation delivered and independently approved; resource qualification open | Masked independent visits, replayable readers, exact sequential/parallel chunk HMM, streamed EM, support and durable restart. All review findings are fixed; 61 CPU/A100 checks and 2,737 broad checks pass. Physical 24 GB and full chronic ladder remain open. |
| [3 — Mechanism comparison](phase-3-recurrence-versus-drift.md) | Questions 2 and 1 answered on simulations; Question 3 partly addressed | Frozen-field held-out prediction over 20 evaluation and 20 calibration seeds per scenario, at 4 and 50 neurons. Switching is detected in every switching recording and drift in 90–100%, against single-map, drifting and shared-rate alternatives ([results](../../validation/multi-map-place-fields/switching-vs-drift/README.md)). At 50 neurons every map return is called, with no false calls ([results](../../validation/multi-map-place-fields/map-returns/README.md)). Prediction at untrained positions is calibrated near training and too narrow far from it ([results](../../validation/multi-map-place-fields/unvisited-positions/README.md)). Questions 3 and 4 remain open. |
| [4 — Unknown repertoire](phase-4-unknown-map-repertoire.md) | Not started | Capped-library count uncertainty and sequential discovery/reactivation after the mechanism-comparison gates. |

The [Phase 2 report](../../validation/multi-map-place-fields/long-recordings/README.md)
records `b1f0f7a`, `6133ca7` and `92d11cc`, exact mask/chunk/restart checks, three
A-B-A/dropout replicates and retained unsupported/near-miss fields. Final A100 full
fits converge in 59.65 s (1,000 × 1 hour, strict allocation budget) and 761.60 s
(3,000 × 6 hours); a 30-visit pilot covers six hours total with changing availability.
The user explicitly kept physical 24 GB hardware validation open. The full chronic
ladder remains open too. The [independent remediation review](../../validation/multi-map-place-fields/phase-2-review/remediation-review.md)
approves `d475965` and `6209661`: all four review findings and the generator's
future-visit timing dependency are fixed. The actual recovery-report fixture,
amplitude errors and failed-seed denominators now have direct checks. A fresh
repaired-source A100 fit of 1,000 units × 1 hour converges in 94.27 s under the
24 GiB allocation budget; earlier timings retain their archived source identities.
The review/merge gate is satisfied; resource qualification is still open.

The [switching-versus-drift results](../../validation/multi-map-place-fields/switching-vs-drift/README.md) separate switching, drift and
their combination across seeds on synthetic recordings. Pure drift gives a small
spurious two-map gain that a null-calibrated margin mostly rejects. The
[map-return results](../../validation/multi-map-place-fields/map-returns/README.md) separate returns to an earlier map from
continuations and new maps at 50 neurons. The earlier
bounded campaign (9,132 retained attempts, inconclusive and low-power) is preserved
at `e6706a4`. Phase 4 remains unstarted: a descriptive extra static K does not clear
its biological interpretation gate.

The [independent completion review](../../validation/multi-map-place-fields/phase-1-review/README.md)
adds the missing calibration/recovery assertions and records the user-approved
support-aware acceptance criterion, including the original unsupported-field failure.
Its final affected suite passes **94 tests in 24.19 s**; the broad fast suite passes
**2,650 tests**, with one skip, in **181.70 s**. Mypy, lint and formatting pass.
The exact original fixture achieves 97.573% state accuracy and qualifies 13/16
fields by map-specific exposure, with minimum qualified correlation 0.942524.
The original unconditional minimum of 0.640478 remains recorded. The user approved
tracking repository-wide fast-suite speed separately from Phase 1 acceptance.
Each phase or subphase receives an independent subagent review before advancing;
resolve its findings and record the evidence.

The [Phase 1a report](../../validation/multi-map-place-fields/directional-fields/README.md)
adds stable directional tuning and balanced A–B–A, sampling-only and late-first-visit
controls across 48 independent recordings and two field-width regimes. All 12 stable
directional recordings select K=1; all 12 directional A–B–A recordings select K=2
and recover A/B and the return under frozen training labels. The report retains a
sampling-control excess-map call and frequent excess-map calls under incomplete
direction coverage. Support/extrapolation and practical direction-confounding flags
are saved alongside fitted rates, contrasts and parameters. These are small static
MAP reference results, with no calibrated field uncertainty or biological count claim.

The [stationary follow-up](../../validation/multi-map-place-fields/stationary-real-data/README.md)
retains stationary position coding and adds a separately pooled stationary spatial
field (`5f3baff`, implementation and numerical tests). A contiguous route on J16 supports a restricted real-data comparison while
keeping pauses in the sequence; it does not require joining disjoint visits. All
comparison arms choose K=3 within the tested grid, and separate stationary tuning
does not improve the selected model's untouched test score. Those limitations and
condition-specific support remain recorded. The original bidirectional adapter and
static-map solver are unchanged.
The [completion report](../../validation/multi-map-place-fields/phase-1-completion/README.md)
records SGD, fixed-K selection, behavior helpers, simulator compatibility,
regression checks and the real-data smoke run. The
[user guide](../../multi-map-place-fields.md) documents the supported API.
The original highest-rate real-data cap was biased toward interneurons; the
[corrected smoke](../../validation/multi-map-place-fields/rate-screened-smoke/README.md)
uses a provisional 0.1–10 Hz training-rate screen and uniform seeded sampling.
Cell types remain unclassified without annotations; this is not place-cell
identification or biological remapping evidence.
The [original executable report](../../validation/multi-map-place-fields/README.md)
retains numerical evidence, four simulation scenarios and CPU profiles.
Scope updated 2026-10-12 for complex environments,
Neuropixels-scale chronic recordings, directional fields, recurrence versus drift,
and an unknown/changing observed map repertoire.

The [non_local_detector inspection follow-up](non-local-detector-lessons.md)
adds sparse graph setup, exact repeated-row likelihood caching and evaluator
negative controls. It also records implementation references and adaptation rules
for checkpointed phase-2 EM, exposure, physical resolution and GPU precision.

The implemented `MultiMapPlaceFieldModel` is a population-level switching model in which a shared hidden
map state picks, at every time bin, which of K spatial maps generates the recorded spikes at
the animal's actual position. Users hand it a spatial design matrix (2D spline or graph
basis) and binned spikes, and get back per-map rate maps, the smoothed/filtered map
posterior, the Viterbi map sequence, a per-transition map-switch probability, helpers to
align switching with behaviour (e.g. running speed), BIC / held-out likelihood for choosing
K, and both EM and SGD fitting. K = 1 is an ordinary penalised place-field GLM fit.

**Current implementation:** Phase 2 delivers masks, independent visits, missing neurons,
and exact streamed/chunked EM fitting on `feature/multi-map-long-recordings`. The
[long-recording report](../../validation/multi-map-place-fields/long-recordings/README.md)
records numerical checks, dropout recovery, retained unsupported fields and full A100
fits. Its remaining qualification gates are explicitly open. It integrates the delivered Phase 1a adapter
across invalid-direction gaps without joining observations across excluded time.
The existing spatial model accepts 2D coordinates; Phase 3 adds local circular
heading interactions with explicit stationary coding and unknown-heading masks. Per-direction
coverage is required before interpreting additional latent states as additional maps.

**Still open:** physical 24 GB and full chronic-ladder qualification, checkpointed large-data SGD,
full-scale evolving directional/drifting competitors, calibrated physical new-space uncertainty, Bayesian count
uncertainty and sequential discovery. The simulation report already shows that
static extra maps can approximate drift/local changes. The real-data smoke and
fixed-K selection do not identify biological map count or validate those mechanisms.

**Primary operating target:** branching/looping multi-room environments and long
chronic recordings with thousands of simultaneous units, on 24 GB GPUs and A100s.
The [complex-environment and scale design](complex-environments-and-scale.md) makes
geometry resolution, out-of-core fitting, exact chunk boundaries and measured resource
budgets explicit deliverables. A graph input and a small single-session demo do not
alone meet this target. Recording durations in its benchmark ladder are provisional.

**Simulation is a primary development workstream.** Start the
[simulation and validation harness](simulation-and-validation.md) alongside the first
inference primitives. Use known mechanisms, sampling/recording failures and generators
outside the fitted model family to measure recovery, false discoveries, uncertainty
and compute cost. Each phase extends this shared benchmark; a favorable recovery
example or a fast large-data run alone does not establish model performance.

The scientific target is whether changing place fields reflect continuous drift,
returns to previously expressed population maps, or both. Long recordings supply
repeated visits for estimating shared maps and testing their return on later data.
Learning and barrier insertion/removal provide controlled tests of those changes.
Unequal coverage requires separate analyses of remapping on shared position/direction
support and prediction in newly visited conditions; first observation is not field
formation. Observed travel direction can change firing within one map, and that
directional tuning may itself develop with experience.

The delivery path is **phase 1 → phase 1a → phase 2 → phase 3 → phase 4**:
fixed-K HMM, stable directional fields, scalable masked multi-session fitting, comparisons
including evolving directionality, then an unknown-count/sequential-discovery prototype.
Phase 3 also includes a small joint drift/switching comparison before phase 4's
biological repertoire interpretation: persistent states can still discretise drift.
Phase 2's mask work can proceed alongside 1a; both gate the scientific comparison.
Choose among fixed K with blocked prediction first. Only after the confound/uncertainty
benchmarks are validated, test a capped Bayesian library and later recruitment of
unused capacity. Changing usage, first supported expression and biological map birth
are separate claims. Phase 1b adds learning/event transitions on a separate branch.
Production-scale switching-plus-drift inference and indefinite online map creation
remain deferred pending the small joint prototype and resource/approximation evidence.

Novelty is a separate evidence gate. The [contribution audit](novelty-and-evidence.md)
identifies close existing methods and a candidate target: calibrated discrimination
of reusable maps, drift and local field turnover in complex environments under
incomplete chronic sampling at thousands-of-units scale, with measured accuracy/cost.
Run the small comparison before expanding model complexity or claiming a new method.

## Reading order

For agent invocation, **load only the slice you need**:

1. **Working a specific phase?** Open the matching phase file. Each phase file is self-contained: it lists upstream files to read, contracts/designs it depends on, tasks, validation slice, and fixtures.
2. **Need shared semantics?** [shared-contracts.md](shared-contracts.md).
3. **Need a per-component design?** [designs.md](designs.md).
4. **Need broader scope / risks / dependency policy?** [overview.md](overview.md).

## Files

- [overview.md](overview.md) — goals, non-goals, integration points into the existing code, sibling-plan dependencies, metrics, risks, open questions, the deferred drift follow-on
- [shared-contracts.md](shared-contracts.md) — HMM interface, directional/map semantics, repertoire counts, chronic-recording boundaries/masks and scientific comparison rules
- [complex-environments-and-scale.md](complex-environments-and-scale.md) — geometry and direction requirements, out-of-core architecture, 24 GB/A100 workload ladder and separate statistical/computational acceptance gates
- [simulation-and-validation.md](simulation-and-validation.md) — shared generator/evaluation workstream, truth separation, recovery and misspecification scenarios, calibration, frozen evaluation ensembles and performance/failure surfaces
- [non-local-detector-lessons.md](non-local-detector-lessons.md) — inspected implementation patterns, delivered reference improvements, and phase-2 adaptation constraints
- [sampling-and-barriers.md](sampling-and-barriers.md) — unvisited versus silent fields, coverage and first-visit prediction, changing geometry, learning/intervention benchmark and uncertainty gates
- [drift-and-discrete-states.md](drift-and-discrete-states.md) — neuroscience HDP-HMM/hybrid precedents, low-dimensional joint drift/switching prototype and evidence needed to distinguish drift from additional maps
- [novelty-and-evidence.md](novelty-and-evidence.md) — closest prior work, provisional contribution, local field-change competitors and go/no-go criteria for scientific novelty
- [designs.md](designs.md) — complete code for the log-space forward–backward, per-map likelihoods, weighted penalised GLM M-step, k-means initialisation, model wiring, simulator, exact test oracle, behaviour helpers, spline penalty; drift sketch
- Phases (each ships as a separable PR):
  - [phase-1-static-maps-hmm.md](phase-1-static-maps-hmm.md) — the complete static-maps model: `utils` HMM helpers, `MultiMapPlaceFieldModel` (EM + SGD), simulator, model selection, behaviour helpers, tests, docs, real-data smoke script
  - [phase-1a-directional-fields.md](phase-1a-directional-fields.md) — shared spatial fields plus position-dependent directional contrasts, partial pooling, direction-conditioned predictions and confounding checks
  - [phase-1b-speed-gated-transitions.md](phase-1b-speed-gated-transitions.md) — completed learning- and event-dependent transitions (speed, encounter, reward/error history, experience); shared prerequisite extracted under the approved dependency decision
  - [phase-2-long-recording-support.md](phase-2-long-recording-support.md) — shared static maps across visits/sessions, masks, exact chunked inference, disk-backed inputs/outputs and measured fixed-K population scale; consumes the masks plan's shared helpers
  - [phase-3-recurrence-versus-drift.md](phase-3-recurrence-versus-drift.md) — stable/evolving directional, drifting, switching and small joint comparisons; held-out-neuron recurrence and learning/barrier tests, shared-support versus first-visit evaluation
  - [phase-4-unknown-map-repertoire.md](phase-4-unknown-map-repertoire.md) — prototype posterior uncertainty over map count, capacity/prior sensitivity, then sequential discovery versus reactivation; no automatic biological birth/death interpretation
