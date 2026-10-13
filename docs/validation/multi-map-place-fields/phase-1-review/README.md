# Independent static-map completion review

The independent reviewer identified missing acceptance assertions and a real
failure in the specified population-spline recovery fixture. The implementation
is now checked against the revised criteria the user approved on 2026-10-13:

- **“Use support-aware recovery and retain the original failure.”** Preserve the
  exact simulation, seed and fit settings, record every field, and assess recovery
  on an explicitly declared exposure stratum with a nonempty guard.
- **“Use Phase 1 checks and track broad-suite speed separately.”** Run all affected
  checks, including slow fits, and verify the broad suite has no regression.
  Repository-wide execution in under a minute remains a separate performance issue.

These decisions replace the unconditional field-recovery and broad timing rows
in the [phase plan](../../../plans/multi-map-place-fields/phase-1-static-maps-hmm.md).
They do not change observations, fitting settings or historical results. The
[API guide](../../../multi-map-place-fields.md),
[original completion snapshot](../phase-1-completion/README.md),
[corrected real-data smoke](../rate-screened-smoke/README.md), and
[four-scenario inspection benchmark](../inspection-followup/README.md) remain
the implementation, real-data and mechanism-comparison evidence.

## Recovery and its original failure

Run the new descriptive audit with:

```bash
uv run --no-sync python notebooks/multi_map_recovery_audit.py \
  --output output/multi-map-place-fields/recovery-audit.json
```

The checked-in [recovery.json](recovery.json) retains the original eight-neuron,
300-second, 20 ms, dwell-20-second, separation-1, seed-0 fixture. Fitting uses
the default identity penalty and at most 50 EM iterations. Only design rows and
spike counts enter the ordinary fit; no planted states, field centers or held-out
observations select its initialization or settings.

Viterbi accuracy is **97.573%** after one global training-label alignment.
The fit converges and its transition diagonals are within 0.02 of truth.
The original unconditional requirement nevertheless **fails**, with minimum
whole-grid rate correlation **0.640478**. All 16 neuron/map correlations are
retained, including the three failures:

| Neuron | True map | Correlation | Exposure within 10 cm of planted center | Separated visits |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0 | 0.875616 | 0 s | 0 |
| 5 | 0 | 0.640478 | 0 s | 0 |
| 7 | 0 | 0.798475 | 0.36 s | 1 |

True map 0 occupies only **60.02 seconds** and never samples y∈[55,75) cm.
The other map's occupancy cannot supply observations of these map-0 fields.
An explicitly separate diagnostic GLM supplied with the **planted state
responsibilities** still fails at **0.639818**, despite every Newton solve
converging. This diagnostic neither initializes nor selects the ordinary fit.
The legacy spline design also has 39 zero rows on the 400-point physical grid,
forcing a rate of 1 Hz on its lower coordinate boundaries. Removing all boundary
rows still leaves the unsupported-field failure. The legacy basis is unchanged.

The adopted evaluator-only screen requires **at least one observed second and
two visits separated by more than one second within one planted field width
(10 cm)**. It qualifies **13/16 fields**, with five in map 0 and eight in map 1;
all exceed 0.9 correlation, with minimum **0.942524**. The regression requires
at least five qualified fields per map and verifies the unvisited fields are
excluded by exposure, preventing a vacuous empty-stratum pass.

This screen was adopted after reviewing the failure. It is a descriptive
validation stratum, not a universal identifiability threshold, untouched final
benchmark, or guarantee of calibrated field uncertainty. Whole-field correlation
summarizes reconstruction under this fixture's prior; it does not establish
calibrated extrapolation into every unvisited grid cell. Field uncertainty and
biological mechanism comparisons remain later-phase deliverables.

The audit's ordinary fit takes **1.80 s**, including compilation. Whole-process
peak host RSS, including the separate diagnostic calculation, is **673.1 MiB**.
Device is CPU and weights are float64; no chronic or GPU claim follows.

## Acceptance coverage

| Requirement | Authoritative evidence |
| --- | --- |
| Exact filtering/smoothing, transition indexing, structural zeros, impossible evidence, Viterbi | Independent path-enumeration and gradient checks in `test_multi_map_place_field.py`; constant and time-varying transitions included. |
| Normalized Poisson emissions, coherent unclipped objective and derivatives, batching and repeated rows | SciPy likelihood/optimizer references, analytic/autodiff extreme-rate checks, zero-responsibility controls, dense/indexed parity and cache-refit checks. |
| K=1 stationary GLM | New spline fixture agrees with both the legacy stationary solver in its unclipped operating regime and an independent L-BFGS-B optimum using identical exposure and penalty. |
| Graph basis and physical prediction | New contiguous all-valid branching/looping graph fit agrees with an independent penalized GLM; known-parameter rates/evidence are checked in physical coordinates. Shared graph simulations retain wall and coverage controls. |
| Matched-model state calibration | Twenty independent 60-second, six-neuron known-parameter sessions exercise every reliability decile with ≥200 samples and error <0.05. A normalized cubed posterior fails the same check, with error >0.1. No field-calibration claim follows. |
| EM progress, history, rollback, low occupancy and label ordering | Identical supplied initialization improves after more EM iterations; bounded monotonic history; failed refit restores state. Real solver candidates change, but underoccupied weights remain unchanged while occupied weights update. Reversing initialization yields the same occupancy-ordered fit. |
| Map/neuron/basis invariance | Evidence and all filtered, smoothed and pairwise posterior arrays obey the required transformations; a weights-only map permutation fails the invariance control. |
| SGD and fitted-state lifecycle | Default cold SGD reaches the EM objective within 0.1%; warm starts preserve exact support. Equal prior semantics, finite-difference gradients, final inference, invalid refits and unusable outputs are tested. |
| Fixed-K selection and information criteria | Identified K=2 population selected by BIC and held-out score; near-tie parsimony, nominal counts and held-out/initialization leakage controls. |
| Simulator compatibility, Markov rates, covariate hazards | Fixture and default legacy outputs remain byte-identical. Seeded guards, independent Gaussian rates, identical maps, K=1 and empirical hazard tests. |
| Behavioral helpers, validation, lazy exports and documentation | Edge/lag conventions, null shifts, weighted moments, invalid/unfitted cases and package registry tests; README, changelog and API guide already delivered. |
| Four simulation mechanisms and route to scale | Preserved independent-replicate benchmark and CPU batching/sparse-graph profiles; drift/local-change ambiguity, pending competitors and unmeasured GPUs remain explicit. |
| Read-only J16 execution | Corrected 0.1–10 Hz unclassified panel; unchanged inference/script hashes and input hash, with paper-repository changes untouched. No biological map-count claim. |
| Independent review before advancing | Read-only subagent reviewed the source/contracts, exposed the original failure, and independently reproduced the revised audit. Follow-up reviews checked remediation; no later phase was started. |

The complete affected suite passes **94 tests in 24.19 seconds**, including the
new slow calibration and spatial fitting cases. Mypy covers 52 source modules;
ruff and formatting pass. The final broad fast run passes **2,650 tests**, with
one skip and 1,055 slow tests deselected, in **181.70 seconds**. A subsequent
focused rerun verifies the final strengthened test/oracle assertions.

Exact commands, final test counts, source hashes and reviewer disposition are in
[checks.json](checks.json). The broad suite's original cache-populating run passes
in 353.79 seconds, and a warmed-cache run passes in 183.67 seconds. Neither meets
the historical repository-wide one-minute target. No tests were reclassified,
removed, or skipped to improve timing. The full unaffected slow suite is outside
this change's scope; the affected slow tests are included in the focused checks.
