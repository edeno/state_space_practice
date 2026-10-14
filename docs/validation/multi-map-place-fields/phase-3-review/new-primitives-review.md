# Independent review of the extended Phase 3 primitives

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Review date: 2026-10-14. Base commit: `7db987d3dc712be74dc8a2102060efe47347a5fb`.
Reviewed the uncommitted development primitives; the exact source SHA-256 values
for the final independent probes are in [new-primitives-checks.json](new-primitives-checks.json).
No implementation was edited and no final model selection was repeated.

**Disposition: the confirmed primitive correctness findings below are fixed and
independently verified.** This approves the reviewed primitives for continued
development. It does not approve the new full runners, a frozen extended study,
or completion of the entire Phase 3 plan. The [full-plan gap audit](full-plan-gap-audit.md)
remains authoritative until those tasks are executed and independently reviewed.

The review covered count likelihoods, entry masks, training-only support and
groups, conditional panel probabilities, expression and drift clocks, physical
geometry, replay invariance, K=3 and independent map-specific drift integration.
It also inspected the new geometry-epoch prior and barrier generator. Several
defects escaped the first passing 35-test suite; those failures remain recorded
below rather than being relabeled as successful evidence.

## Confirmed findings and verified remediation

The priorities describe the original defect. References point to the current
remediation because these files were uncommitted while being reviewed.

1. **P1: physical export changed which neural entries were observed.**
   `PhysicalChronicRecording(n_neurons=3,n_grid=100,n_basis=16,lengths=(240,),dt=.02,dropout=False)`
   masked two seconds in replay but inherited an export with a three-bin tracking
   gap. Exporting with time chunks 23 and neuron batches 2, then reading the
   manifest through `NpyRecording`, preserved counts but changed observed entries
   from 420 to 711: 291 masked entries became observations. The explicit export
   override at `simulate/physical_chronic.py:399` now writes the replay tracking
   mask. The same independent call sequence reports **420 observed entries and
   zero mask differences**.

2. **P1: context binning falsely supplied cross-map spatial support.**
   The initial `measured_contexts` treated only ten-node graphs as registered
   graphs, collapsing other locations with integer division by four. In a
   registered twelve-node fixture, map 0 only occupied node 0 and map 1 only node
   1 across two visits. All four query rows incorrectly qualified for both-map
   support. `multi_map_diagnostics.py:25` now uses a declared position-bin width,
   defaulting to one registered node. The independent fixture now preserves node
   identity and qualifies **zero** target entries.

3. **P1: nominal smooth physical drift teleported fields across components.**
   The original drift incremented concatenated node indices. With 1,000 neurons,
   1,000 nodes, seed 2000 and five days at 1 cm/day, ten fields crossed a disconnected
   component; the largest Euclidean displacement was 156.396 cm and its geodesic
   displacement was infinite. `_realized_centers` at
   `simulate/physical_chronic.py:297` now advances physical fractions on the same
   edge. The independent reproduction finds **no edge/component changes**, finite
   geodesic distances, and a maximum displacement **4.97317 cm**. The declared
   remaining restriction is drift along the current edge with endpoint clipping,
   not a general deforming field process through junctions.

4. **P1: barrier null evaluator truth changed despite a stationary neural map.**
   At default seed with `sampling_only` and 40 bins/trial, every latent state was
   zero and the realized rate matched map 0, but `grid_rates` selected
   `visit % 2`. Consecutive visits differed by **13.90789 Hz** on the grid. The
   original grid truth also omitted the local-response and map-specific-drift
   transformations. `simulate/barrier_cycle.py:297` now applies those transformations
   and records an occupancy-weighted physical grid prediction. The stationary
   null reproduction now reports **zero grid change**. For recurrent mechanisms,
   this grid summary is an occupancy mixture; it must not be interpreted as a
   single map template or used to conflate mixture changes with field drift.

5. **P2: dense and indexed Gamma prediction disagreed for unseen contexts.**
   Train on context 0 for clocks 0/1 with prior shape .5/rate .1, discount .5,
   then score one count in context 1 at clock 2. Dense Gamma kept the fresh prior
   and scored **-1.6479184330**; indexed Gamma prematurely discounted the unseen
   row and scored **-2.2044896080**. `seen_contexts` at
   `multi_map_indexed_gamma.py:54` and `:106` now follows the dense reference's
   context-entry convention. Independent multi-visit query checks match exactly,
   including a context whose first query row is target-masked but whose other
   registered cell is observed. A truly all-masked production recording visit is
   rejected by the recording contract; the local expression adapter separately
   supports declared all-masked latent slots.

6. **P2: map separation could cancel physically opposite field contrasts.**
   Averaging the design before squaring reported separation zero when equally
   visited physical rows had log-rate differences +2/-2. The true RMS is 2.
   `multi_map_diagnostics.py:141` now saves second design moments and
   `separation` at `:196` evaluates the quadratic form. The independent fixture
   reports **RMS=2** and preserves it under an arbitrary orthogonal coefficient
   rotation. Common contexts and qualified target cells are weighted equally,
   as documented; this is not an exposure-weighted global RMS.

7. **P2: local expression prediction ignored skipped visit slots.**
   The original adapter always advanced one expression transition at a scored
   boundary. It now declares increasing integer `expression_clocks`, stores the
   training terminal clock and advances transition matrix powers, including
   skipped validation visits (`multi_map_local_fields.py:107`, `:297`). With
   training terminal clock 2 and query clocks 5/8, independent state-path
   enumeration agrees to **4.44e-16**. Inserting masked slots at clocks 3/4/6/7
   leaves the score exactly unchanged. `ComparisonVisits.take_visits` also
   preserves the expression-clock metadata.

8. **P2: barrier behavior and chronology were not replay-stable or physical.**
   Before correction, the counterbalanced flag reversed a path after the path
   had already been simulated; population growth changed existing field/count
   draws; `past_encounters` counted baseline trials despite no barrier encounter;
   nondefault 80-bin trials teleported **27.44886 cm** across a trial boundary
   instead of respecting the **4.4 cm/bin** limit; and an accepted thirteenth
   visit lacked its timestamp/calendar entry. The coordinate-keyed fields/choices
   (`simulate/barrier_cycle.py:69`, `:160`), route reversal before simulation
   (`:184`), carried physical position (`:186`, `:260`), actual encounter counter
   (`:215`) and extended days (`:104`) correct those defects. Independent checks
   across **20 mechanism × sham × timing-counterbalance combinations** preserve
   the first four neurons/first twelve visits when expanding to six neurons and
   thirteen visits, preserve realized/map rates and positions, respect the
   motion limit, and give each choice exactly its strictly past encounter count.

9. **P2: the second physical barrier removal lacked an intervention event.**
   Geometry changed at visits **2/6/8/10**, but intervention metadata recorded only
   **2/6/8**. `simulate/barrier_cycle.py:131` now records removal at visit 10. The
   independent manifest check confirms exact agreement between physical geometry
   changes and intervention-event visits. The later timing-counterbalanced
   schedule also emits its final removal when a thirteenth visit is requested.

## Independent numerical and semantic controls

[new_primitives_checks.py](new_primitives_checks.py) is a runnable review probe;
[new-primitives-checks.json](new-primitives-checks.json) retains source hashes and
all eight current check groups. Physical count/mask replay includes **576 array
equalities** across stationary, return, drift, local, mixed and registration-null
mechanisms, with noise enabled/disabled, multiple time chunks and neuron batches,
fresh restarts, and enlarged neuron/rank/visit dimensions. This verifies the
simulation's invariance, not the inferential validity of every mechanism claim.

[new_primitives_integrals.py](new_primitives_integrals.py) enumerates independent
training/query HMM paths and integrates the proper field prior without using the
implementation's marginalizer. The K=3 static fixture includes an excluded target
row; the second fixture adds a future innovation only to map 0. The retained
[integral results](new-primitives-integrals.json) are:

| Control, 4,096 draws | Independent exact score | Integrated score | Difference | Reported MC SE |
| --- | ---: | ---: | ---: | ---: |
| K=3, restricted conditional target | -1.6562620 | -1.6719217 | -0.0156597 | 0.0127966 |
| K=3, map-0-only future drift | -2.9040737 | -2.8982088 | 0.0058649 | 0.0142802 |

Both agree within 1.3 reported standard errors and support the new label/drift
bookkeeping. They **do not** establish the study's .002-nat/entry practical
integration criterion: these one-entry controls exceed that tolerance, despite
the adapter's ESS-based `resolved=True`. A study must apply its declared MC-error
gate in addition to the adapter's ESS/label diagnostics and retain failures.
These controls also do not replace selected-model seed/draw stability at the
actual dimensions of a future frozen extended ensemble.

The available-edge geometry prior passed physical-coordinate covariance,
node-reordering, orthogonal coefficient rotation and disconnected-component
tests. The exact local adapter's conditional probability is a ratio of whole
sequence likelihoods and marginalizes local field patterns; expression states
are distinct from observation masks. Actual small LocalFieldReference.fit and
TrialPatternReference.fit calls also converged in an independent API probe.
That probe is not a positive recovery/power control for either family.

The final targeted suite covered extended references, indexed Gamma, physical
chronic, barrier cycle, geometry epochs, comparison and field uncertainty:
**45 passed in 31.27 seconds**, with JAX x64 enabled before package imports.
The standalone review scripts pass Ruff formatting/checks. The independent
probes use the prescribed temporary cache/config directories and no GPU.

## Remaining scope and acceptance requirements

The original counterbalanced flag only reversed travel direction and did not
execute manipulation timing/order counterbalance. The follow-up implementation
at `simulate/barrier_cycle.py:109` separates `reverse_routes` from the intervention
schedule: early insertion/removal/reintroduction at visits 2/6/8 and late timing
at 4/8/10. Independent checks verify these distinct schedules, exact geometry-event
agreement, and the same fourteen calendar days from removal to reintroduction.
This resolves the primitive schedule limitation. A full runner must still execute
and report both schedule controls without treating them as additional independent
recording replicates.

The references remain explicit analysis prototypes: local expression groups have
at most four binary fields, trial-pattern integration supports at most six cells,
and uncertainty now supports K<=3 with declared coupled versus map-specific modes.
The simulator's local-change schedule and barrier learning rule are simplified
controls; independent field/group change, estimator-mismatch and positive recovery
controls still require the full-runner evidence specified by the gap audit.

A later independent review must check the full runners' split/selection semantics,
source/protocol receipts, support-only versus pooled targets, information timing,
failure denominators and practical numerical/resource qualifications. The
authorized limit is four hours per fit and 64 GiB host RSS; no evidence from this
primitive review qualifies a chronic scale ladder, biological recording analysis,
or physical 24 GB GPU gate.

The subsequent [full-runner development review](full-runners-development-review.md)
found two additional primitive defects: the trial-pattern contrast depended on
arbitrary coefficient order/sign, and its first free-contrast version could stay
at a symmetric zero initialization for a constant 1 Hz baseline. Free physical
contrasts with proper precision and training-residual initialization address both;
the independent reproductions and original failures are retained in that report.
The physical false-registration control was also revised to use distinct,
prefix-stable unobserved cells instead of cloning an already recorded cell. The
all-mechanism replay checks were rerun after that change. These follow-ups extend
the primitive review and do not close the full-plan completion gate.
