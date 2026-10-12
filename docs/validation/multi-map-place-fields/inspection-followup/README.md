# Reference follow-up from the non_local_detector inspection

This is the historical inspection snapshot through commit `11647f9`. Its
recorded source hashes identify that implementation; later static-model API
work is recorded separately in [the completion report](../phase-1-completion/README.md).

This update applies the [inspection lessons](../../../plans/multi-map-place-fields/non-local-detector-lessons.md)
to graph setup, exact repeated-row likelihood evaluation, and evaluator checks.
It preserves the [v1 report](../README.md) as a historical snapshot. The current
runner writes protocol v2 here, with regularization frozen from v1 and fresh
independent evaluation seeds 200–205.

```bash
uv run --no-sync python notebooks/multi_map_place_field_validation.py --stage all
```

The individual stages are `reference`, `development`, `evaluation`, and `profile`.
Raw observations and separate truth files remain under gitignored
`output/multi-map-place-fields/inspection-followup/`. Every model uses the same
saved observations; source hashes include graph setup, numerical helpers and the
new evaluator. Default float64 is enabled before package import. Original v1
artifacts retain their original hashes and values.

## What changed

`build_graph_basis` adds `eigensolver="auto"|"dense"|"sparse"`. Larger low-rank
requests use deterministic sparse component-local solves, preserving every
connected component's analytic constant mode. Small/full requests retain the
dense reference. Adaptive bandwidth selection probes modes until it brackets the
heat-kernel cutoff. Sparse failures raise explicitly; the fallback is never an
unannounced full large eigendecomposition. Operator fingerprints invalidate
geometry caches, and returned arrays stay read-only. Degenerate mode coordinates
can rotate with rank; validate physical fields/operators and retain a fixed basis.
Heat-kernel sigma is an operator-dependent scale, not automatically a Gaussian
width in cm. Existing Laplacian weighting conventions remain explicit.

`indexed_per_map_log_likelihoods(grid, row_indices, spikes, weights, dt)` creates
bounded G×neuron-batch×K log-count tables and gathers measured rows in time
blocks. The model indexes **exactly identical complete design rows**, with no
rounding or new spatial discretization. Every E-step rebuilds its table with the
current weights; refits cannot reuse stale rates. Unreferenced grid rows contribute
no exposure, including to gradients when their rates would overflow. Invalid IDs
produce NaN instead of clamped spatial observations. The normalized, unclipped
Poisson objective and factorial constants remain unchanged.

Use `MultiMapPlaceFieldModel(..., cache_spatial_design=False)` for the generic
likelihood reference. Arbitrary continuous designs retain that path automatically.
EM weight aggregation continues using the same frozen responsibilities. Cached
and generic EM agree on parameters, objective histories and posteriors in the
small reference tests; refit/score checks verify that changed weights are used.

`simulate/multi_map_evaluation.py` provides physical rate NRMSE and fixed-label
state checks. The analysis deliberately reassigns neuron identities, then checks
field recovery and normalized held-out scores. Binary probability inversion on
A–B–A data retains the label permutation selected from training truth; final test
labels cannot be realigned to hide the degradation. These controls are evaluator
only and never select fit seeds, K, penalty or weights.

## Numerical and regression checks

Sparse-mode tests compare eigenvalues, residuals, orthogonality and physical prior
operators against independent dense calculations. They exercise disconnected
components, no leakage, exact null-mode retention, reproducible fresh solves,
cache slicing, bandwidth selection and explicit solver failure. A large-graph
fixture fails if truncated setup calls the full eigensystem builder.

Indexed emissions agree with SciPy Poisson log probabilities and the generic
kernel across time/neuron batch remainders. Independent gradient and Hessian
comparisons include an unvisited row with an overflowing hypothetical rate.
Severe underflow preserves finite log-count terms. Existing HMM enumeration and
GLM derivative/optimizer tests continue to pass.

The focused numerical/simulation/export suite passes **65 tests in 11.68 s**;
**167 affected fast regression tests** pass in 11.26 s. Mypy (52 modules), ruff,
formatting and whitespace checks are clean. The broad fast suite passes **2,633 tests with one skip** (1,043 slow tests
deselected) in **364.95 s**. It exceeds the historical one-minute target on this
CPU; the focused fixtures remain small. Commands and scope are in `checks.json`. The numerical artifact retains the
independent HMM and exact-objective checks from the original protocol.

## Fresh simulation findings

The scientific settings remain 32 neurons, 12,000 bins at 20 ms, 30 physical
nodes, rank 24, chronological 55/15/30% splits, and three K=2 initializations.
The penalty `0.10*I + 0.5*diag(eigenvalues)` is frozen from v1. Development seeds
0/1 check implementation; they do not retune that penalty. Final seeds 200–205
supply six new recordings per scenario. Uncertainty uses paired Student t summaries across recordings,
with exact binomial intervals for selection and
perfect return counts; correlated bins are not independent replicates.

| Scenario | Validation chooses K=2 | Test gain K=2−K=1, nats/entry (95% t interval) | Supported rate NRMSE, K=2 |
| --- | ---: | --- | ---: |
| Stable changed coverage | 0/6 | −0.000885 [−0.001330, −0.000440] | 0.195 |
| Coordinated A–B–A | 6/6 | +0.020978 [0.017498, 0.024458] | 0.165 |
| Continuous drift | 6/6 | +0.011339 [0.009440, 0.013238] | 0.599 |
| Asynchronous local changes | 6/6 | +0.011568 [0.007578, 0.015558] | 0.658 |

![Fresh independent recording comparison](comparison.svg)

All six A–B–A returns are recovered, including with assignments from the
conditioning-neuron group. Inverted probabilities give return accuracy **0**
and Brier error close to **1** in all six cases, demonstrating that the fixed-label
evaluator detects deliberately incorrect assignments. Six perfect returns still
have a recording-level exact 95% success interval [0.541,1], so this pilot cannot
establish rare-error reliability.

Neuron reassignment worsens both grid rate error and held-out predictive score
in **all 48 selected model/recording pairs**. A–B–A K=2 rate NRMSE rises from 0.165
to 1.166 on average; predictive score falls by 0.165 nats/entry on average.
Controls under drift/local changes report prediction degradation without inventing
discrete truth or a true map count.

All **96 evaluation fits** return finite results. **12/96** exhaust the EM iteration
budget (three drift, nine local-change starts), and remain in the report. K=2's
predictive gains on drift and local changes continue to show static states
approximating omitted mechanisms. Matched scientific competitors, field uncertainty,
first-visit calibration, and definitive recurrence-versus-drift discrimination
remain pending. Differences from v1 involve independent recordings; per-seed
performance need not vary monotonically.

## Matched CPU operations and graph setup

The worker uses the same saved synthetic inputs for generic and indexed kernels:
T=2,048, N=1,000/3,000, G=64 exact design rows, B=32, K=2, float64. Weights vary
by neuron and map. Likelihood blocks are 128 time rows and 32 neurons. Each
configuration runs in an isolated process, with compilation separated from five
synchronized execution repeats and actual argument/output dtypes recorded.

| Units | Generic likelihood median | Indexed likelihood median | Within-workload speed ratio | Maximum absolute likelihood difference |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.0361 s | 0.0132 s | 2.74× | 8.53e−14 |
| 3,000 | 0.1052 s | 0.0398 s | 2.64× | 3.41e−13 |

The five-step generic GLM operation takes approximately 1.91/5.89 s, with all
solves converged and peak host RSS 513/573 MiB. These synthetic operation timings
are not full-fit convergence or chronic-recording throughput. Other validation
activity can affect these CPU wall times; isolated worker processes separate
memory accounting, without guaranteeing an otherwise idle machine. V1 used a different
synthetic design/weight workload, so comparisons use the matched kernels within
v2 rather than subtracting timings across report versions.

Sparse setup retains **64 modes on a 10,000-node face-adjacent grid**, checked
against its analytic spectrum. The recorded first basis construction takes
approximately **0.121 s**, and warm cached retrieval 0.00143 s. The retained
basis/eigenvalue arrays occupy **5,120,512 bytes (5.1 MB)**. A full eigenvector
matrix alone would require 800 MB by arithmetic; that dense solve was not run.
Whole-process peak RSS is approximately 418 MiB, including library imports and
sparse solver workspace. Spectrum error is 5.56e−16, eigenvector residual 3.45e−16,
and orthogonality error 9.39e−14. Geometry construction is recorded separately.
This grid tests setup cost; it is not a complex-environment field-resolution test.

Dense inputs, padded buffers and T×K output still grow with recording length.
Rate tables scale with G×neuron-batch×K; sparse factorization and cached ranks
have their own memory costs. **24 GB GPU and A100 measurements remain unmeasured.**

## Deferred work from the inspection

The plan now specifies deterministic global-row emission callbacks, forward
boundary checkpoints, backward replay checks, transition-count reduction,
optional bounded disk outputs and separate durable fit restart checkpoints.
It also specifies event-weight/exposure separation, irregular tracking support,
physical operator-resolution studies, and actual-dtype GPU precision checks.

The expanded latent-position HMM, zero-exposure rate floors and clipped MRF
Newton expressions from the inspected repository are not the reference's
statistical model. Full out-of-core EM, masks/sessions, restartable chronic
fitting, continuous/local-change comparators and field uncertainty remain later
work. These improvements keep the small exact reference useful as that work grows.
