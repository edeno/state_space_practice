# Phase 2: masked visits and replayable recordings

Implemented on `feature/multi-map-long-recordings`, 2026-10-13. Shared mask helpers
are in `b1f0f7a`; masked visits, recording readers, exact chunk HMM and streamed EM
are in `6133ca7`; simulation and rerunnable benchmarks are in `92d11cc`.
This is fixed-K, static-map MAP fitting. Physical 24 GB GPU qualification and the
provisional 30 × 6-hour chronic workload remain open. No biological recurrence,
drift discrimination, calibrated field uncertainty or unknown-repertoire claim follows.

## Delivered behavior

- Missing entries, including NaNs, have neither Poisson terms nor observed exposure.
  Observed zero spikes retain exposure. Interior missing bins retain latent states
  and real transitions; trailing padding is excluded from sufficient statistics.
- Independent visits share fields, transition parameters and initial probabilities.
  Their likelihoods sum, initial draws average by visit, and priors enter once.
  Labels sort once by global real-bin occupancy. Time-series accessors trim padding.
- Replayable readers bound time/neuron reads. Complete repeated design rows aggregate
  exactly; continuous designs replay objective/gradient/curvature and line search.
  E-step responsibilities remain fixed throughout each M-step.
- Disk boundary checkpoints and likelihood replay preserve smoothing and pair counts
  across arbitrary compute chunks. Sequential and associative parallel chunk scans
  support destination-bin covariates and exact structural zeros. Viterbi uses bounded
  blocks and disk backpointers. A forward-only score requires no posterior files.
- Atomic parameter checkpoints restart accepted iterations, including after a failed
  M-step. Source/configuration changes reject restart. Explicit summary/disk result
  objects keep absent dense attributes distinguishable from stored time series.
- Exposure, support and disconnected-neuron-panel flags distinguish unsupported
  fields from observed silence. Requested-neuron support retains geometry/condition
  labels and independent-visit counts. Available ID/basis/transition schema guards
  reject incompatible held-out axes. Matching remains upstream.

The [user guide](../../../multi-map-place-fields.md) and
[input recipe](../../../plans/multi-map-place-fields/chronic-input-recipe.md)
describe the supported APIs and metadata. Large-recording SGD is not implemented;
the resident masked/batched SGD objective is checked against EM. Other Gaussian,
oscillator and point-process mask integrations remain their own plan work.

## Numerical and regression evidence

The final focused suite passes **49 tests in 26.97 s on CPU**, and the same
**49 tests in 193.17 s on an A100 80 GB** (one device, float64, JAX 0.10.2).
Checks include independent masked enumeration, independent-visit likelihood sums,
an intentional concatenation disagreement, NaN/value invariance, padding inertness,
single/singleton parity, cached all-True-mask bit equality, frozen-Q GLM parity,
constant/event transition restart, interrupted M-step replay, structural rare states,
Viterbi parity, schema mismatches and masked directional/stationary support.

The affected legacy API/evaluator, graph, directional and EM golden checks pass
**53 tests in 29.30 s**. The broad fast suite passes **2,731 tests**, with one skip
and 1,083 slow tests deselected, in **373.58 s**. Mypy checks 64 source modules;
lint and formatting pass. Repository-wide fast-suite speed remains a separate
tracked issue under the prior user-approved acceptance decision.

## A-B-A with registered-unit dropout

Run `uv run --no-sync python notebooks/multi_map_chronic_validation.py`.
Three independent seeds generate static matched Poisson fields, three independent
training visits A-B-A and untouched B-A visits. Each visit has 3,200 bins at 100 ms,
16 registered neurons, 8 basis coefficients and 64 physical rows. Availability
changes by visit. Initialization uses training observations only; the evaluator
freezes one truth/display permutation on training visit 0.

All three fits converge. Conditional smoothed state accuracy is 100% in every
training and held-out visit. Held-out state accuracy uses each visit's own spikes;
it is conditional reconstruction, not prediction from an independent neuron panel.
The separately reported forward scores use frozen fields and real independent-visit
priors. These small matched cases do not validate misspecification or field intervals.

| Seed | Minimum GLM-qualified field correlation | Minimum unconditional correlation | Unsupported neuron × map fields | Fit seconds |
| --- | --- | --- | --- | --- |
| 921 | 0.962556 | −0.869823 | 2 | 2.543 |
| 922 | 0.948989 | −0.696519 | 2 | 0.918 |
| 923 | 0.898464 | −0.900952 | 2 | 0.909 |

Qualification here uses the effective-bin GLM flag plus at least one confident
exposure second, not a calibrated uncertainty threshold. The two unsupported fields
belong to units absent during the only training B visit; their poor recovery remains
in [recovery.json](recovery.json). The qualified 0.898464 near-miss is retained too.
Requested support additionally reports independent-visit counts; one training B
visit cannot establish repeated B support. Disjoint observed panels have an explicit
insufficient-identity flag even when a fitted trace looks confident.

![Qualified and unsupported field recovery](support-aware-recovery.svg)

## Resource qualification

Full fixed-K fits and untouched scores run on `breeze`, NVIDIA A100 80 GB PCIe,
float64/highest precision, with a single GPU per process. Population dimensions are
G=1,000, B=64, K=2, 20 ms bins and 8,192 × 64 time/neuron work blocks. These are
matched indexed-ring computational cases, not branching-environment statistical
validation. Kernel compilation, generation, fitting passes, host RSS, active JAX
memory, allocator/process GPU memory and disk bytes are recorded separately.

The initial sequential prototype completes 1,000 units × 1 hour in **109.96 s**
and 3,000 units × 6 hours in **1,262.98 s**, both converging in three accepted
E-step objectives. The prototype 0.30 preallocation run reaches 24,824 MiB total
process memory, exceeding a strict 24 GiB cap despite much smaller active buffers.
That overhead failure is retained. The corrected 0.28 budget reserves CUDA overhead.

The final 1,000-unit parallel budget fit converges in **59.65 s**, with two M-steps,
**23,206 MiB** peak total process memory, below 24 GiB. Its held-out score agrees
with the sequential prototype within 5 × 10⁻¹⁰ nats. The allocator reservation is
distinct from active memory. A100 allocation-budget success does not measure the
capacity or throughput of a physical 24 GB card; the user explicitly kept that gate
open. The final 3,000-unit × 6-hour fit converges in **761.60 s**, with two M-steps,
**3.30 GiB** peak host RSS, **324 MiB** peak active JAX memory and **1,508 MiB**
total GPU process memory. Its untouched score is −40,329,611.830103 nats.
The one-hour budget case records 312 MiB peak active JAX memory and 3.31 GiB host RSS.
See [the one-hour report](a100-budget24-1000-1h.json) and
[the six-hour report](a100-3000-6h.json). Inputs are reused from separately measured
generation runs (16.04 s and 287.41 s). Kernel compilation is 11.48 s and 11.06 s;
remaining shape-specific compilation is included in fitting stages. Prototype stage
reporting combined initialization and its first GLM solve; its zero initialization
entry is not a zero-cost claim. The corrected final stages report them separately.
At the original `ea118d9` snapshot, only documentation/formatting differed from
those runs, with matching numerical ASTs recorded in
[the source audit](documentation-only-source-changes.json). Later remediation
changes mapping/I/O and generator timing; those measurements remain historical
evidence for their recorded sources rather than current throughput claims.

The chronic pilot declares 30 independent 12-minute visits (six hours total), 3,000
registered units, 20% changing availability and the same physical resolution. It is
an initial calendar/registration benchmark, not the provisional 30 × 6-hour ladder.
The pilot converges in **887.23 s**, with four accepted objectives (three M-steps),
**4.03 GiB** peak host RSS and **23,214 MiB** peak GPU process memory under the
24 GiB cap. Generation takes 270.25 s and representative compilation 10.34 s.
Its untouched forward score is −1,077,937.711319 nats. See the
[chronic-pilot report](a100-budget24-chronic-30visits.json).
Those longer recording-duration/turnaround targets remain provisional pending an owner
budget. K=4/8, B=256, G=10,000, smaller-bin and 5,000-unit stress runs remain unmeasured.

Rerun a declared resource case with:

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.28 \
XLA_PYTHON_CLIENT_PREALLOCATE=true uv run --no-sync python \
  scripts/benchmarks/multi_map_recording_benchmark.py \
  --n-neurons 1000 --n-basis 64 --n-grid 1000 --n-maps 2 --hours 1 \
  --chunk-size 8192 --neuron-batch-size 64 --hmm-algorithm parallel \
  --max-iter 30 --out output/phase-2-resource.json
```

Use `--input-manifest` to reuse immutable generated inputs. Reports include source
hashes, software/hardware versions, converged/capped status and objective histories.
One case per process isolates device allocator peaks; concurrent host activity and
shared network storage affect timings. The [original independent review](../phase-2-review/README.md)
found four P2 issues. The [remediation review](../phase-2-review/remediation-review.md)
now approves all fixes in `d475965`/`6209661`, including portable bounded mappings,
visit metadata, checkpoint replacement, explicit mask axes and stable simulation
prefixes. The parent passes 61 CPU checks, 61 A100 checks and 2,737 broad fast checks.
The [memory follow-up](../phase-2-review/memory-followup.json) passes a 16 MiB RSS
growth bound while reading 128 MB of covariates and 96 MB of support gamma files.

The [current-source A100 report](../phase-2-review/a100-budget24-remediated-1000-1h.json)
records a fresh 1,000-unit/hour fit with generator v2 and explicitly declared 30 s
dwell time: converged in 94.27 s with 23,206 MiB peak GPU process memory. This is
a revised workload/source measurement, not an isolated speed comparison with the
old implicit schedule. The [recovery follow-up](../phase-2-review/recovery-followup.json)
reproduces the original recovery metrics, adds amplitude errors (qualified NRMSE
0.095–0.106), and records every outcome/field with source, support and split metadata.
Legacy input manifests intentionally fail generator-v2 fingerprint checks: regenerate
them with explicit `--dwell-seconds`, or rerun the archived source. All original
resource reports and unsupported/near-miss failures are retained.
