# Phase 3 execution ledger

Restarted 2026-10-14 at the user's request to execute the full plan. The previous
bounded study remains historical evidence; it did not complete Phase 3.
The authoritative requirements are [Phase 3](phase-3-recurrence-versus-drift.md)
and its linked sampling, geometry, simulation and joint-drift contracts.

| Plan task | Remaining execution | Evidence required | Status |
| --- | --- | --- | --- |
| 1. Manifest/splits | Intervention event chronology, accessibility, behavioral learning targets; new frozen seed roles and held-out regimes | Input/feature/protocol hashes and no-future-information controls | In progress |
| 2. Core arms | K grid with map-specific joint drift, training-learned field supports/groups, published-method observation adaptations | Matched information/likelihood/targets, nesting and independent numerical controls; retained convergence/seed sensitivity | In progress |
| 3. Returns | Restrict every scored target and separation to common map × position × direction × geometry × cell support | Counterfactual target-count invariance and zero-overlap abstention; both neuron folds | In progress |
| 4. Prediction | First visits scored before adaptation; field and count uncertainty by support stratum | Proper-prior and physical mismatch controls; saved predictive distributions and adaptation schedule | Implemented; final ensemble pending |
| 5. Alternatives | Covariate drift, local field/history/group competitors and geometry/sampling/identity controls | Common observations/tuning budget; faithful or explicitly labelled adaptations and trusted fixtures | Implemented; final ensemble pending |
| 6. Long-recording analysis | Calendar returns, censored dwell/switch summaries, daily mixtures/residuals, full barrier cycle and future-learning prediction | Filtered past-neural features, behavior-only baseline, sham/counterbalanced controls and independent-recording intervals | Implemented; final ensemble pending |
| 7. Report | Full execution trace, matched comparisons, failures, effect/coverage/resolution surfaces and reproducible artifacts | New frozen evaluation; every required analysis has an output or measured failure, rather than being silently omitted | Implemented; final ensemble pending |
| 8. Geometry/scale | Rooms/walls/branches/loops/rare arms, resolution/rank alternatives, validated scalable competitors and workload stages | Fit/score/compile/I/O/disk/RSS/GPU measurements; reference-vs-approximation error; explicit infeasibility outcomes | Implemented; final ensemble pending |

Scientific success and execution are separate. Failed calibration, unresolved
mechanisms or a measured infeasible comparator remain results. They do not justify
skipping the analysis. No positive recurrence, calibrated extrapolation, novelty or
biological repertoire claim follows unless its evidence gate passes.

The user selected synthetic validation and the existing read-only J16 smoke instead
of a chronic biological recording. The user authorized breeze with a 24 GiB
allocation budget and explicitly left physical 24 GB hardware qualification open.
Those two external gates remain open by instruction. Other tasks are not deferred.
The statespacecheck-paper and non_local_detector repositories must remain unchanged.

Do not reuse the seen final seeds 1400–1405 to tune the new method. Development,
validation and final seeds/configurations will be frozen separately before new
final evaluation. Preserve the previous study and all failures. Independent review
is required before declaring execution complete.

## Execution progress, 2026-10-14

The full-plan implementation is now being validated, separately from the historical
v2 study. Shared-target/integrated primitives are committed in `099e97a`; count
alternatives/diagnostics in `30fe373`; physical/chronic/intervention simulations in
`905135f`. The exact cached field objective passed independent gradient/Hessian and fitted-posterior parity checks.
The original multi-map feature branch remains the working branch.

Independent development reviews and their runnable numerical/fault receipts are in
[phase-3-review](../../validation/multi-map-place-fields/phase-3-review/).
The latest broad suite passed **2,802 tests**, with one skipped and 1,112 slow tests
excluded (806.55 seconds while local validation jobs ran). The latest focused
field tests passed 18 tests; local/simulation controls passed 27. Mypy passed 76
package source files. Later source changes will receive the appropriate targeted
checks before the final freeze.

The scale ladder is frozen on breeze under the user's four-hour per-fit,
64 GiB host-RSS limits. [Scale manifests](../../validation/multi-map-place-fields/full-phase3/)
keep each comparator in its own monitored process. Sourcefreeze1's high-rank
initialization-window failures are retained; sourcefreeze2 fixes the deterministic
window/basis mismatch and uses a fresh paired seed for affected workloads.
The corrected 3,000-unit K=8 fit exceeded the 24 GiB allocation budget; its A100
counterpart remains running. Large Gaussian/trial-reference API capability caps
remain unmet scientific gates, separately from hardware/resource failures.

The supported-return validation fixture qualifies approximately 82% of its final
observations. The original unsupported return fixture is retained. First-forecast
count/trajectory counterfactuals pass at 4,096 draws. Correlated Gaussian validation
saved 66 forecasts with no numerical failures; that is numerical qualification,
not an ensemble calibration pass. The immutable read-only J16 smoke completed in 141 seconds
with the provisional 0.1–10 Hz panel; it remains single-session evidence.

The final source snapshot is frozen on breeze (archive `7c7faec8…885ef7`): 208 reference records and 20 qualification jobs. Broad mechanism, barrier,
parameter and crossed-interaction cells have two recording seeds; the powered
control and held-out regimes have six. These are modest replication budgets and
cannot certify rare false-positive rates. The ensembles are incomplete; new dispatch is now paused as recorded below. The largest pre-freeze K=3 joint validation audit failed convergence (gradient 0.0447 at its iteration limit); this is retained as an unmet numerical qualification gate without final retuning. The first 9 references and 3 qualification jobs keep their original monitored executions; the disjoint remaining 199/17 jobs use bounded BLAS/OpenMP threading to reduce CPU oversubscription. All 228 jobs and numerical source remain unchanged. JAX still creates large OS thread pools. The complete collected report and independent completion review remain required. Phase 3 is not yet complete.

The preserved large indexed-Gamma runs receive complete context indices even in tracking gaps. They are known-context count-resource diagnostics; their prior-birth law does not qualify a missing-position scientific comparison. Dense measured-context controls exclude unknown contexts. This distinction and the large Gaussian-reference capability caps remain explicit scale evidence limitations.

## CPU restriction and remaining work, 2026-10-14

The user reported excessive breeze CPU use. All eight identified Phase 3 queue
dispatchers are stopped, including development queues. Active monitored fits remain
running and preserve their progress. At 16:15 UTC their existing threads were
restricted to the same eight CPUs, 88–95; a subsequent check of 19,338 live threads
found none outside that set. Other users' processes were not changed. The
[CPU restriction receipt](../../validation/multi-map-place-fields/full-phase3/cpu-restriction-status.json)
records the preserved remote receipts and this status snapshot.

| Workload | Declared | Complete or terminal | Active at pause | Queued at pause |
| --- | ---: | ---: | ---: | ---: |
| Reference recordings | 208 | 0 complete | 27 | 181 |
| Numerical/calibration/resolution qualification | 20 | 15 complete | 3 | 2 |
| Scale family jobs, including corrected-source reruns | 30 | 20 terminal: 17 completed, 3 failed/capped | 6 | 4 |

Counts were collected around 16:13 UTC and describe whole recording/job receipts,
not individual candidate fits. Active reference recordings have substantial
partial candidate progress, but no complete recording result yet. The declared
reference matrix contains about 20,000 candidate evaluations. The scale count
includes preserved failed-source jobs and their fresh corrected counterparts;
terminal failures do not imply a scientific qualification pass. Stopped dispatcher
parents may need terminal child receipts reconciled before final collection.

The implementation, targeted tests and development reviews are largely finished.
The main remaining cost is the reference ensemble, followed by unfinished
qualification/scale jobs, final aggregation/figures and independent completion
review. The largest joint numerical gate remains failed. A fit-free independent
[oracle support audit](../../validation/multi-map-place-fields/phase-3-review/barrier-oracle-support-review.md) also found inadequate final support in late barrier seed 2200
(75.8%) and held-out rank-10 seeds 2300/2301 (73.8%/75.5%) under the 80% support
criterion. These truth-state exposure diagnostics do not establish fitted recovery;
the frozen failures must remain. A separate adequately covered positive control
would be needed to distinguish a coverage limitation from insufficient model power.
No supplemental benchmark has been dispatched.

Existing wall budgets continue while fits share the CPU restriction. Any subsequent
timeouts or timing measurements must record these constrained conditions; they
cannot be treated as unrestricted-device feasibility measurements. No ETA is
established under the new restriction. Keep broad dispatch paused while addressing
numerical/coverage qualification and selecting a sustainable concurrency limit.
No evaluation scope has been silently removed or declared complete.
