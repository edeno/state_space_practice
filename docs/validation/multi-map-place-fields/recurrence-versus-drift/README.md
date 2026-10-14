# Phase 3 bounded mechanism comparison

Implementation: `ba6396b`; corrected frozen workflow: `f32b71a`, following the reviewed Phase 2
merge `74b55af` on `feature/multi-map-place-fields-reference`. The user authorized
synthetic validation and J16 smoke rather than chronic biological data. The
[frozen protocol](../../../plans/multi-map-place-fields/phase-3-analysis-protocol.md)
defines this delivery; results include failures and unresolved contrasts.

The references compare stable directional fields, fixed-per-visit maps, bin-wise
maps, independent and fixed-pair local change, evolving directional contrasts,
spatial drift, shared gain and coupled switching/drift. Known stationary coding is
retained. An OU shared-gain control evolves in two-second blocks without resetting
the real visit's HMM. Continuous uncertainty advances over declared calendar or
experience clocks, including dormant periods. The joint reference couples each
neuron's deformation across map templates; independent per-map drift is still open.

Prediction uses known cells: train all eligible cells on early visits, then condition
on one cell panel and score another on later visits. Neither panel's later target
counts select K, a start or a drift hyperparameter. Whole-sequence integrated
probabilities include exact training-density correction; the Laplace Gaussian is
only a sampling proposal. These are bounded analysis references with empirically
fitted transition parameters, not a posterior over every model parameter or a
reimplementation of the cited published models.

The corrected proposal mixes 90% Laplace modes with 10% of the original proper
field/innovation prior, transformed into the integration coordinates. For these
Poisson/HMM likelihoods the unnormalized importance weights are bounded by 10.
This repairs the original proposal's infinite-second-moment risk; finite budgets
and missed posterior modes can still leave predictions unresolved. The superseded
evaluation is preserved in [its archive](superseded-v1/README.md) and excluded from
the accepted summaries. The corrected final seeds are 1400–1405, disjoint from
development and validation seeds.

The return procedure requires both compared maps to have at least one second of
training exposure in two independent visits at the same position, movement condition
and target cell. Both neuron folds need this support for at least 80% of scored
entries and 100 entries, plus confident A-only returns and separated physical
predictions. The primary score still includes the remaining pooled-supported
entries, and separation uses the full physical grid. A positive procedure flag is
therefore a bounded pilot result; strict cross-map-restricted rescoring and
separation remain necessary for a stronger mechanism claim. Unresolved records
remain in every attempted-recording denominator.

The physical generator uses Gaussian/geodesic fields independently of fitted rank,
local travel heading on rings and branching loops, 8–35 cm/s movement, pauses,
irregular days, partial remapping, tracking gaps, neuron dropout and false identity
matches. Sampling-only barrier controls preserve neural fields, while a separate
local response changes two cells near the barrier. Shared fluctuations and
Gamma-Poisson overdispersion test the independent-Poisson assumption. The
[physical audit](simulation-characteristics.json) saves measured ranges; the tests
check physical speed, prefix stability, mask semantics, local heading, genuine
sampling nulls and independent neuron/time chunking.

## Corrected frozen results

All **126 CPU records** completed on immutable source `f32b71a`: 108 primary records (18 mechanisms × six seeds), six development-validation records, six strict-registration records and six clean-observation Markov controls. All source fingerprints, declared configurations, precision settings and process receipts qualify. Numerical candidate failures remain in the raw evidence and attempted-recording denominators.

| Cohort | Positive procedure flags | Resolved negative | Unresolved |
| --- | ---: | ---: | ---: |
| static_directional | 0/6 | 0/6 | 6/6 |
| return | 0/6 | 0/6 | 6/6 |
| drift | 0/6 | 0/6 | 6/6 |
| directional_learning | 0/6 | 0/6 | 6/6 |
| gain | 0/6 | 0/6 | 6/6 |
| local_independent | 0/6 | 0/6 | 6/6 |
| local_grouped | 0/6 | 0/6 | 6/6 |
| mixed | 0/6 | 0/6 | 6/6 |
| coverage_only | 0/6 | 0/6 | 6/6 |
| late_reverse | 0/6 | 0/6 | 6/6 |
| registration_error | 0/6 | 0/6 | 6/6 |
| shared_noise | 0/6 | 0/6 | 6/6 |
| barrier_local | 0/6 | 0/6 | 6/6 |
| barrier_sampling | 0/6 | 0/6 | 6/6 |
| no_shared_support | 0/6 | 0/6 | 6/6 |
| stationary_expanding | 0/6 | 0/6 | 6/6 |
| markov_oracle | 1/6 | 0/6 | 5/6 |
| markov_shared_noise | 0/6 | 0/6 | 6/6 |
| strict sensitivity | 0/6 | 0/6 | 6/6 |
| clean sensitivity | 2/6 | 0/6 | 4/6 |

The primary corrupted Markov control has one flag in six; the clean sensitivity has two in six. Their exact 95% positive-procedure-rate intervals are 0.42–64.12% and 4.33–77.72%. These are small, low-power controls. Every other primary cohort remains unresolved, including true visit-level returns and mixed change. Zero flags in six has an exact upper limit of **45.93%**, and unresolved controls are not validated negatives. The pilot therefore does not establish reliable mechanism discrimination or calibrated rare false-call rates.

Static selection can still choose extra K under alternative explanations: all six shared-noise and noisy-Markov records select K=3. The uncertainty prototype cannot qualify K=3, and additional static states do not establish recurrent biological maps. Positive scores from the available subset are descriptive; [cohort-summary.csv](cohort-summary.csv) exposes each available-gain denominator, and [model-comparison.csv](model-comparison.csv) retains selected families, numerical status and score. Each record includes physical separation, occupancy, target-amplitude errors and A-only return/support diagnostics in [results.json](results.json); complete masks/exposure arrays and candidate failures are in the archive.

![Primary procedure flags](return-calls.svg)

## Resources and retained evidence

CPU processes use two assigned cores each, with 24 concurrent workers. Mean cold-process full comparison time is **972.30 s**, range **38.66–1,373.52 s**, and maximum process RSS is **5.29 GiB**. Times include compilation and scoring; they measure this concurrent queue, not an isolated throughput experiment. Separate compilation/I/O profiling remains open.

The two A100 80 GB runs finish in **2,496.53 s** (visit-level return, unresolved) and **3,059.00 s** (clean Markov control, positive procedure flag). Two-second GPU sampling observes peaks of **23,239 / 23,241 MiB**, below the **24,576 MiB** allocation budget. This qualifies the authorized allocation-budget run, not a physical 24 GB device or full chronic comparator scale. Cold compiled small-reference comparisons are expensive; the production-scale comparison gate remains open.

The source archive SHA256 is `7cfdb3b33a41aa4c0b7f59746cbc8548cf3cef630c2a6c3b2a19ff3bdc9b2d58`; the native-result archive SHA256 is `280241e40867c1cec853973c8cce31a47df6b792ede1d0de8aa69364235967e4`. [phase3-source-v2.tar.gz](phase3-source-v2.tar.gz) and [phase3-corrected-v2-results.tar.gz](phase3-corrected-v2-results.tar.gz) preserve the frozen scripts, exact operational queue, native records/logs, source/configuration manifests and completion receipts. The result archive contains an early duplicate clean-1400 input solely for the independent selected-model audit; it is not an additional recording replicate.

The local [J16 smoke](j16-smoke.json) and augmented [hardware/source receipt](hardware-qualification.json) are supplements to the native archive. The receipt includes their exact hashes and the frozen full protocol/source inventory; place them in the extracted `results/` directory before running the report generator. J16 input SHA256 is `c4551f9e5db4f8539df7caf92d509ea86260d31939a36ddc650511f2bfe48c46`. Raw biological recordings are not committed.

## Calibration and J16

Six independent recording seeds per calibration mechanism are the replication
unit. The matched-prior two-location control has mean 95% field-rate interval
coverage 95.83% on supported locations and 91.67% on previously unvisited locations.
The physical-field prior-mismatch control has 100% supported coverage and **0%
new-location coverage**, despite qualified ESS. The matched supported recording
bootstrap interval is 91.67–100%; six-record intervals are descriptive, and a
degenerate all-zero bootstrap does not imply universal failure. These small samples
do not establish general calibration. Field-rate intervals are not future-count intervals; biological
new-space generalization remains unqualified.

![Recording-level field calibration](field-calibration.svg)

The oracle-state calibration gives the decoder true physical fields and the true
transition law. Omitted shared/count noise increases overconfidence: mean
confidence minus accuracy is 0.04724 at four cells versus 0.00107 under the matched
Poisson model. At sixteen cells these values are 0.01162 and 0.00069. This diagnostic
does not calibrate state probabilities after fitting fields to data.
At four cells, the matched and noisy 95% credible sets average 1.20 and 1.23 states;
sets containing both states are conservative. In this oracle fixture the confidence
gap decreases with population size; it does not show progressively worse
overconfidence with more neurons, or establish that fitted fields behave likewise.

![Oracle-state calibration](state-calibration.svg)

J16 uses the previously exported recording from the read-only paper repository.
The NPZ hash is checked before and after; the source repository is never written.
Use a chronological 60%/20%/20% split, four uniformly selected units after the
provisional 0.1–10 Hz training-rate screen, and preserve one continuous HMM across
split boundaries. Cell types remain unclassified. The fresh smoke takes 138.42 s
on CPU, with 9.15 GiB process peak RSS. Static models, spatial drift and gain score successfully, but uncertain
static/K=2, directional and joint comparisons remain unresolved under the frozen
ESS/error gates. The units are IDs 0, 48, 103 and 194, with training rates
1.479, 1.159, 0.155 and 2.251 Hz. This is a single-session smoke and supplies no cross-day claim.

## Reproduction and scope

The corrected focused suite passes **55 CPU tests** and the same **55 tests on
A100**. The broad fast suite passes **2,779 tests**, with one skip and 1,102 slow
tests deselected, in 427.36 s. Mypy checks 68 source files; lint and formatting pass.
Checks include independent path enumeration and quadrature, masked derivative
failures, actual runner dispatch, target-to-A invariance, chronological masks and
an adversarial counterexample where each map visits a different region. That
counterexample passes assigned-map support and fails shared-map support. Numerical
oracle tests validate the calculation; physical mismatch and recording-level
controls separately test mechanism discrimination. Passing the former does not
imply passing the latter.

Independent native audits replay two already selected models without repeating
candidate selection: a 315-dimensional field/shared-gain integral and a
272-dimensional K=2 field integral. Six estimates each (256/1,024 draws and three
integration seeds) all resolve, with score ranges 0.0000660 and 0.0000278 nats per
entry, below the 0.002 practical margin. These are numerical repetitions of two
recordings, not extra recording replicates or a general mode-coverage guarantee.

From the repository root, with x64 enabled:

The commands below are the generation workflow. To reproduce the accepted frozen
analysis, run the numerical scripts in the extracted source archive, write its
recorded commit `f32b71acfeaa439469d1af400166f03e3f75e2db` into that directory's
`SOURCE_COMMIT`, and use the recorded dependencies. To regenerate the existing
report without fitting, extract the native-result archive, add the standalone J16
and augmented receipt supplements to `results/`, and run the current report script
with that input. Fresh generation needs a new receipt with its own auxiliary file
hashes; reusing a receipt for changed results is intentionally rejected.

```sh
JAX_ENABLE_X64=true PYTHONPATH=src python notebooks/multi_map_phase3_batch.py --role final --output output/phase3
JAX_ENABLE_X64=true PYTHONPATH=src python notebooks/multi_map_phase3_batch.py --role validation --output output/phase3
JAX_ENABLE_X64=true PYTHONPATH=src python notebooks/multi_map_phase3_batch.py --role clean --output output/phase3
JAX_ENABLE_X64=true PYTHONPATH=src python notebooks/multi_map_phase3_batch.py --role strict --output output/phase3
JAX_ENABLE_X64=true PYTHONPATH=src python notebooks/multi_map_state_calibration.py --output output/phase3/state-calibration.json
JAX_ENABLE_X64=true PYTHONPATH=src python notebooks/multi_map_field_calibration.py --output output/phase3/field-calibration.json
JAX_ENABLE_X64=true PYTHONPATH=src python notebooks/multi_map_phase3_j16_smoke.py --output output/phase3/j16-smoke.json
JAX_ENABLE_X64=true PYTHONPATH=src python notebooks/multi_map_phase3_report.py --input output/phase3 --output output/phase3-report
```

The [independent review](../phase-3-review/README.md) retains the original numerical
bias, mask, support, assembly and covariance findings and their corrections.
Remaining gates include chronic registered-cell data, physical 24 GB hardware,
full chronic comparator scale, separate compile/I/O profiling, learned local
groupings, independent per-map joint drift, broader drift/geometry resolution and
calibrated physical new-space prediction. An extra static K is descriptive and
cannot by itself establish a biological map repertoire or justify Phase 4 growth
claims.
