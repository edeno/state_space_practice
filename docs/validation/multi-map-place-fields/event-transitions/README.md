# Covariate-dependent population-map transitions

**2026-10-13:** delivered on `feature/multi-map-event-transitions`. The user approved
extracting the shared transition primitive and Viterbi support first, leaving
Gaussian, point-process and choice-family integrations for separate phases.
No prerequisite merge or full recurrent phase completion is claimed.

The [API guide](../../../multi-map-place-fields.md#covariate-dependent-map-transitions)
explains `fit`/`fit_sgd`, required prediction covariates and `switch_hazard`.
The [runner](../../../../notebooks/multi_map_transition_validation.py) and
[results](results.json) reproduce the controlled comparison. All large observation
and fitted-parameter NPZs remain in ignored `output/`; results record their hashes.

## Numerical contract

The shared `discrete_transitions` module uses centered softmax with feature-first
weights `(F,K,K-1)`. Covariate row t drives the transition into bin t, and row zero
is ignored. HMM filtering/smoothing consume `stack[1:]` edges; Viterbi consumes
public `(T,K,K)` stacks with an ignored first matrix. Fixed paths remain unchanged.
Zero weights match constant inference to 1e-12; single-state/single-bin cases work.
Structural zeros are preserved on fixed paths and rejected on the covariate path.
Existing contingency-belief helper imports delegate to the shared implementation.

The M-step maximizes the same transition objective as EM diagnostics and SGD:
`sum(xi*log A) + pseudocount*sum_i mean_t(log A[t,i,i])`
minus `(T-1)*transition_regularization*sum(weights**2)`. Mean-log smoothing and
edge-scaled L2 adopt the authoritative recurrent contract instead of the original
multi-map baseline-only sketch. Sorting displayed states rebases logits and keeps
the original penalty reference. Independent SciPy fitting, direct objective
calculations, timing enumeration, warm-start/cache and relabeling checks validate
these choices. Intercept-only shared updates use exact counts, including zeros.

## Frozen comparison

Five scenarios, each with three independent recordings (seeds 1001–1003): speed,
delayed encounter, behavior-history proxy, no-effect null and changed coverage
without shared switching. Each recording has 8,000 bins, 12 units, dt=0.1 s and
nine emission columns. Training/validation/test are chronological 4,000/2,000/2,000
bins. Every arm includes the same spatial, directional and stationary design;
43.8%–50.0% of observations are genuine synthetic pauses and their spikes are retained.
All fits use K=2, two starts chosen solely by training objective, fixed penalties
and a 50-iteration cap. No test score tunes an initialization, penalty or feature
set. Predictive boundary priors explicitly include the transition into the first
target bin. Map labels for state recovery are frozen using training truth only
and never supplied to fitting. There is no map-count truth or state-recovery score
for the coverage-only control, whose forced K=2 fit is deliberately overcomplete.

| Scenario | Test comparison | Gain by independent seed, nats | Mean |
| --- | --- | --- | --- |
| speed | speed vs constant | +72.990, +126.838, +114.070 | +104.633 |
| encounter | event vs speed | +7.591, +3.092, -3.266 | +2.472 |
| history | history vs speed | +33.994, +61.523, +37.158 | +44.225 |
| null | event vs constant | -15.627, -12.419, -5.430 | -11.159 |
| coverage | event vs constant | -7.191, -17.494, +5.846 | -6.280 |

![Independent-recording predictive gains and event coefficients](transition-controls.svg)

All switching scenarios have 100% test MAP-state accuracy in these strongly
separated fixtures. Encounter slopes for displayed source map 0 are 1.562,
1.466 and 1.600 against a planted raw effect of 1.5. The insertion indicator
occurs 5–19 bins earlier and has no planted effect; fitted insertion slopes are
0.079, 0.561 and 0.926. Despite recovering the encounter effect, the full event
model loses 3.266 test nats relative to speed alone on seed 1003. Sparse insertion
coefficients in the null can be large while test prediction worsens: coefficients
alone cannot establish an event effect. Coverage seed 1003 has a +5.846-nat event
model gain over constant transitions despite no true switching. That failure is
retained and requires the later coverage/mechanism calibration, not retuning here.

## History timing and uncertainty

Saved candidate columns include speed, insertion/encounter, lagged reward/error,
barrier presence, cumulative encounter onsets, elapsed time and a success index.
Only predeclared subsets enter each comparison. Metadata records units, encoding,
destination timestamp and availability. Rewards arrive at bin end and are lagged;
changing future rewards leaves earlier history and filtered neural state identical.
Scaling excludes ignored row zero and uses training edges only. A discounted
Beta success index selects its discount using behavior-only training predictive
scores; no neural observation or test reward selects it. This is a statistical
proxy, not ground-truth animal learning.

The history comparison also fits 10th/90th marginal Beta-quantile curves, with
training scaling recalculated for each curve. These are an uncertainty sensitivity
analysis, not coherent joint posterior draws. History test gains beyond speed
remain positive across all three recordings and both sensitivity curves. Fitted
raw index effects range from 3.093 to 4.073 across those curves against a planted
proxy effect of 4.0; mismatched fitted versus generator discounts remain explicit.

A separate behavioral prediction check fits training logistic regressions of the
next reward on available behavior/history, then adds the *filtered* neural state
at the source bin. Untouched test scores are saved in `behavior_prediction`.
No neural contribution is planted. Added test gains range from -3.639 to +0.026
nats across these checks; this is a negative control, with correlated
bins kept within recording-level comparisons. It supplies no positive learning
claim. Fully joint learning/neural inference remains deferred.

## Failures, scope and resources

No attempted fit raised. Two coverage/event starts reach the cap, including
the selected start for coverage seed 1002: [('coverage', 1001, 'event', 0), ('coverage', 1002, 'event', 1)]. Every attempt and
minimum objective increment is saved, including unsuccessful convergence.

Synthetic insertion flags do not change geometry, and the speed-like sensor is
independent of route displacement. This isolates transition timing/effects while
retaining observed directional/stationary emissions; it is not a realistic
barrier/learning experiment. Event-correlated coverage, gain, drifting fields,
held-out-neuron recurrence and controlled real intervention replication remain
phase-3 scientific gates. No p-values, causal effects, biological map counts or
calibrated field uncertainty are claimed.

The frozen run uses CPU float64, 12.60 s wall time and
937.6 MiB process peak RSS (includes JAX compilation and all
arms). GPU/chronic-scale execution is unmeasured.

## J16 API smoke

The [read-only smoke record](real-data-smoke/real_data_smoke.json) extends the
existing 2D spatial script with `--speed-gated`. It reads the numeric export
without importing or altering the paper repository. A 120-second interval uses
6,000 bins, 16 units screened provisionally at 0.1–10 Hz on training, and a
25-column spatial basis. Cell types remain unclassified. The constant-transition
smoke selects K=3 on its evaluation segment; the speed fit retains that K and
start, so this is an API check, not an untouched model-selection test.

The speed fit scores -4925.940 versus -4870.039 nats for constant K=3, a -55.901-nat
difference, and does not converge within 30 iterations. Training speed quantiles
0.532/4.173/54.240 yield finite per-map hazard tables in the saved record. Exported
speed is smoothed and the emission model here is spatial only; it supplies no
prospective speed-effect or directional-control evidence. The paper input hash,
index hash and existing worktree status were checked unchanged before/after.

## Reproduce and review

The [check record](checks.json) saves validation counts, independent replay
results, provenance and the read-only paper-repository checks.

```bash
UV_CACHE_DIR=/private/tmp/ssp-uv-cache LOKY_MAX_CPU_COUNT=8 uv run --no-sync python notebooks/multi_map_transition_validation.py
UV_CACHE_DIR=/private/tmp/ssp-uv-cache LOKY_MAX_CPU_COUNT=8 uv run --no-sync pytest -q src/state_space_practice/tests/test_discrete_transitions.py src/state_space_practice/tests/test_multi_map_transitions.py
```

Phase checks: **41 passed in 13.23 s**. The affected compatibility run passes
**195 tests in 65.71 s** under simultaneous broad testing; the subsequent explicit
None-fit check also passes. Broad fast checks: **2,699 passed, one skipped,
1,070 slow tests deselected, 390.43 s**. Two additional fast cases added after
broad collection (fixture provenance and label sorting) pass in the phase checks.
Repository-wide speed is tracked separately under the prior acceptance decision.
Mypy checks all 57 source files; lint and formatting pass.

Completion review is approved. An independent reviewer reran all 41 phase
checks (11.94 s), verified six source hashes and 15 recording artifacts, and
replayed all 48 models: maximum test-posterior, likelihood and penalized-training
objective errors were exactly zero. The first independent pass caught the extra
first-edge slice in the EM prior and the shared intercept-only structural-zero
failure; both are fixed and covered by direct independent regression checks.
