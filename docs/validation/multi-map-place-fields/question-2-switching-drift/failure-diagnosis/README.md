# Bounded diagnosis of the Question 2 numerical failures

The user approved this diagnostic stage after the four-family scientific
comparison remained unresolved. This stage reuses saved training fits. Its
purpose is to locate numerical failures and propose a costed repair, without
adding scientific recordings or changing the production calculation.

The [stage protocol](stage-protocol.json) fixes two cases before replay:

1. Pure switching, confirmation 4300, joint K=2, fold 0, MC seed 71: identify
   the failed A/AB proposal start, optimizer residual and Hessian spectrum.
2. Pure drift, confirmation 4300, joint K=2, fold 0, original MC seeds 71 and
   1071: identify which proposal components and samples dominate the integral,
   and compare the existing independent repeats.

Original journals, source hashes, measured data, target masks and fitted
parameters must match before any calculation. Observer wrappers preserve the
original objective, RNG, draw count, proposal starts and qualification gates.
Raw sampling arrays and incremental optimizer traces are retained; unreachable
normalizers remain explicitly unexecuted. Post-hoc diagnostics cannot become
fresh scientific confirmation after a repair.

The stage allows at most **300 seconds of local active-process wall time**, with
one cold process at a time and a **60-second cap per case**. Process-group
termination preserves capped traces. Stop after the two declared cases, an
integrity failure or a cap. No automatic retries or Breeze jobs are authorized.
The earlier campaign spent 534.47 of 900 seconds, leaving 365.53 seconds before
this stage. Design, tests, review and reporting are outside active-run spending.

## Findings

**The diagnosis is complete. It identifies unfinished proposal optimization and
poor importance-proposal coverage as separate numerical problems. It does not
resolve Question 2 or establish that the physical maps are weakly identified.**
Both replays reproduce the original outcomes exactly: the same exception text
for the curvature case, and zero difference in every recorded score, normalizer,
ESS and error scalar for both low-ESS repeats. Production source, fitted parameters
and numerical gates remain unchanged. The original scientific record and review
are preserved at commit `cf93412`; this follow-up has its own source freeze and
review.

### Curvature failure: an unfinished second A start

The [curvature trace](curvature.json) reaches the A-only integral and fails on its
second proposal start. AB and sampling are never executed.

| A proposal start | Optimizer stop | Maximum gradient | Hessian minimum / maximum eigenvalue | Outcome |
| --- | --- | --- | --- | --- |
| 0 | Function-tolerance success, 139 iterations | 0.0363 | 0.5985 / 4593.5 | Accepted by the existing rule |
| 1 | Iteration limit, 300 iterations | **20.919** | **−0.0008423 / 6458.2** | Curvature rejection |

The failed start is not stationary: its gradient projection along the negative
eigenvector is −0.01151. The minimum-to-maximum eigenvalue ratio is approximately
−1.3×10⁻⁷ in affine training-reference coordinates. These observations identify
an unqualified optimizer endpoint, not negative curvature at a verified mode or
intrinsic physical nonidentifiability. The current Newton refinement is reached
only after covariance construction succeeds, so it cannot help this indefinite
endpoint. Dropping the failed start would change the fail-closed qualification
policy without solving it.

SciPy's successful function-tolerance stop is also not a strict residual check:
start 0 has a maximum Newton step of 0.00263. The main AB mode in the drift case
has maximum gradient 0.0547 and maximum Newton step 0.00676 despite SciPy success.
These accepted endpoints should be refined and checked in a repair experiment;
the replay preserves their original treatment. Their residuals alone do not
explain the observed sampling collapse.

### Low ESS: concentration inside the sampled main proposal

The [low-ESS trace](low-ess.json) reaches both normalizers for both original
prediction seeds. Each uses 512 draws. AB internally uses prediction seed + 1.

| Prediction seed | A ESS | AB ESS | Largest AB draw's weight | AB draws needed for 95% of represented mass |
| --- | --- | --- | --- | --- |
| 71 | 10.349 | **1.063** | **97.00%** | 1 |
| 1071 | 21.789 | **1.260** | **89.06%** | 7 |

Essentially all represented AB weight belongs to the first fitted Gaussian mode.
The 51 and 68 defensive-prior draws have zero normalized weight at floating-point
precision; this describes those sampled draws, not absent true tail mass. The
second fitted AB mode's Laplace **proposal-mass estimate** is 136.57 log units
below the first, and it receives no draws. That estimate is not a verified true
posterior mass ratio.

The largest-weight draws have squared Mahalanobis distances 175.0 and 172.8 under
the 156-dimensional first Gaussian proposal, compared with observed mode-0 median
distances 155.9 and 158.3. They are not obvious remote outliers. The evidence
supports poor local Gaussian proposal coverage in the sampled region; heavier
tails, posterior curvature and undiscovered modes remain possible explanations,
not established causes. Allocating more draws to the other fitted mode or merely
increasing the draw count is not a demonstrated repair.

The conditional score difference between repeats is only 0.000194 nats per target
entry, within the existing repeat tolerance. Both nevertheless fail the joint ESS
gate. Similar estimates from degenerate samples do not establish accurate
integration. An independent reviewer reconstructed the full mixture log density,
weight decomposition, normalizers and ESS directly from all captured arrays.

## Costed repair proposal at the diagnostic checkpoint

This proposal was unexecuted when the diagnostic stage closed. The user later
approved the [bounded repair pilot](../repair-pilot/README.md): it repairs the
observed optimizer failures but the fixed sampling candidate remains below the
ESS gate. The proposal and original stage budget below remain historical; no
complete four-family development or fresh confirmation followed the failed pilot.

The next useful stage is one small solver/proposal pilot, with no scientific
grid. The following are candidate changes to test, not established fixes:

1. **Finish proposal optimization before constructing covariance.** Retain the
   exact objective, gradient, Hessian and original failure metadata. Refine
   accepted but unfinished endpoints; for an indefinite failed endpoint, test a
   bounded trust-region Newton fallback (for example, at most 50 iterations).
   Require verified final curvature and stationarity. Do not discard the failed
   start, add a curvature ridge or weaken qualification.
2. **Test one fixed proposal alternative.** A concrete candidate is 70% of the
   current mode Gaussian mixture, 20% multivariate Student-t components with
   eight degrees of freedom at the same modes, and the existing 10% defensive
   prior. Declare the Student-t scale convention before running. Use the exact
   normalized full-mixture density, the same target and 512 draws. This tests a
   shape/tail hypothesis; it may fail and does not justify a scale sweep.
3. **Validate before expansion.** Check analytic Gaussian integrals, independent
   Poisson quadrature and a curved target with known normalizer. Then test the
   two retained failures as development cases. Any adapted proposal must be
   frozen before its evaluation samples are drawn. Stop after the declared
   candidate or a cap; do not tune using new scientific confirmation.

| Proposed stage | Experimental wall allowance / forecast | Admission rule |
| --- | --- | --- |
| One solver/proposal repair pilot | **180-second ceiling**; changed-algorithm time is not yet measured | One declared candidate, bounded replays, stop on integrity/numerical failure or cap; no automatic retuning |
| One complete four-family development recording | **120-second cap**; old baseline 63–66 seconds, roughly 95–100 seconds with 50% buffer | Admit only after successful small controls and measured repaired costs give an affordable buffered forecast |
| Fresh four-case confirmation block | Old baseline gives **about 6–7 minutes with 50% buffer**, before repair/development costs | Requires a new measured admission decision and additional allowance; not affordable within the remaining original budget |

The first two ceilings total 300 seconds, within the 337.97 seconds now remaining,
but they are not promised completion times or dispatched jobs. New scientific
confirmation needs fresh seeds: 4300 has become diagnostic/development data for
any repaired method. Question 3's design can proceed independently; its fitted
mechanism comparisons should wait for reliable two-map integrals.

## Execution and verification

The reviewed [source freeze](diagnostic-source-freeze.json) was written before
either replay. [The watchdog](run_stage.py) executed the two fixed cases once:

- Curvature replay: **10.42 seconds**, original exception reproduced.
- Two-repeat low-ESS replay: **17.15 seconds**, all original scalars reproduced
  bit for bit.
- Total: **27.57 seconds** of the 300-second diagnostic allowance; **zero cap
  hits, zero training refits and zero Breeze dispatches**.

The [resource receipt](resource-summary.json) gives **562.03 seconds (9m22s)** for
the combined original campaign and diagnosis, leaving **337.97 seconds (5m38s)**
of the original 900 seconds. Diagnostic CPU time is 55.17 seconds and observed
child RSS high-water is 1.49 GiB. The original larger campaign's 4.49 GiB
high-water remains the combined maximum. The stage has stopped; no repair,
development recording or additional scientific case was launched.

[Ten focused checks](checks-receipt.json) pass in 1.70 seconds. They verify
bit-identical instrumented samples/weights on both legacy and cached dynamic
paths, unchanged saddle rejection, raw concentration arithmetic, reconstruction
guards, replay agreement, actual dummy-process caps, failure stopping and
preservation of existing attempts. Ruff passes for all four new Python files.
The [independent review](review/) verifies source, parameter and array bindings,
reconstructs the sampled mixture arithmetic, and checks the interpretation and
budget. No reviewer fits or experimental replays were performed.
