# Independent post-freeze numerical and support review

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Review ID: `phase3-post-freeze-review-20261014`.
Frozen workflow: `9905b49`; support correction: `1dff8b4`.
Implementation and frozen numerical settings were not edited by this reviewer.

Historical v1 review: the demonstrated tail issue was subsequently corrected,
the remaining v1 run stopped with outputs retained, and a fresh pilot planned.
See the [proper-prior remediation review](proper-prior-remediation-review.md) for
the independently qualified correction. The results below remain historical.

**Disposition: assigned-map support did not satisfy the shared-map contract and
must not support a published recurrence claim. The corrected helper passes the
independent counterexample and positive control. The 256-draw integration budget
has a practical, data-dependent dimensional limit; small quadrature checks do not
qualify every pilot-sized K=2/OU integral.** Original predictions, failures, and
legacy calls must remain available. Final ensemble interpretation and fixed-selected
model stability are reviewed separately when those records are complete.

## Shared-support finding and correction

**P1 — A physical-location partition could pass assigned-map support without an
identified same-position contrast.** Frozen
`notebooks/multi_map_mechanism_validation.py:223` selected
`qualified[query_assigned_map, location, condition]`. Map 0 could be observed only
at location 0, map 1 only at location 32, and both could receive two independent
training visits and ample exposure. Repeated visits to those locations then had
100% assigned-map support even though neither location supplied observations
under both maps. Independent-visit replication does not repair this absence.

This contradicts the authoritative
[sampling contract](../../../plans/multi-map-place-fields/sampling-and-barriers.md),
line 167: contrasts require sufficient observations in **both conditions/maps**
at the same position/direction/cell combination. The
[shared contract](../../../plans/multi-map-place-fields/shared-contracts.md),
lines 224–231, requires adequate shared support and treats an absent local contrast
as unidentified. This supersedes the earlier development review's narrower
disposition that map-specific support had addressed the support problem.

The independent [reproduction](shared_support_probe.py) executes the helper from
frozen `9905b49` and the corrected current helper on the same measured fixture.
It supplies known assignments to isolate support semantics, rather than claiming
that an HMM recovered those states from spikes. Four training visits have 100 bins
at `dt=0.1`, two neurons, and masks that observe every entry. Each map is observed
in two visits at its own location, providing 20 seconds per target cell.

| Fixture | Frozen assigned-map entries | Corrected cross-map entries | Denominator |
| --- | ---: | ---: | ---: |
| Each map confined to a different location | 200 | 0 | 200 |
| Both maps observed at the same location | 200 | 200 | 200 |

The [full output](shared-support-probe.json) includes both source hashes. The
corrected helper uses `qualified.all(axis=0)` before indexing query context;
the 1-second, two-visit, 80%, 100-entry thresholds and original primary denominator
are preserved. This is a contract correction rather than threshold tuning.
Cross-map qualification is invariant to swapping map labels.

The new `test_location_partition_is_not_a_shared_map_contrast` also covers both
the separated-location counterexample and the same-position positive control.
All six original `test_mechanism_analysis.py` tests passed independently in
**4.90 seconds**. After the replay fingerprint/source regression was added, all
seven passed again in **4.39 seconds**.

The separately versioned replay adapter reconstructs the selected static training
initializer, prior, masks, and fit consistently with the frozen runner, checks the
frozen conditional point score to `1e-7`, and can only retain a legacy call or make
it unresolved. It does not rerun model selection. Before trusting a sidecar replay,
also verify regenerated measured-input/metadata fingerprints and a successful
frozen source-change guard: matching a scalar conditional score alone does not
verify location/support metadata. The follow-up adapter now adds those guards;
the new regression deliberately changes matching metadata with unchanged count
and design rows and verifies rejection before fitting. Final reports bind sidecar records to the
frozen record SHA and retain every failed replay in the denominator.

The correction preserves the predeclared 80% gate. Consequently up to 20% of
original score entries may still lack both-map support, while frozen predictive
gains use the whole pooled-support set and separation averages the full physical
grid. This is a pilot qualification, not a re-estimation of gain strictly on the
cross-map common domain. A stronger same-position mechanism claim would need
cross-map-restricted score and separation sensitivity using the already selected
models, with its own version and preserved original scores.

## Practical dimensional integration probe

The independent [probe](dimensional_probe.py) integrates factorized proper-prior
Poisson fields with **136 or 272 field coordinates**, rather than only one or two
coordinates. Four training visits provide four seconds per coordinate and neuron;
a later query supplies ten `dt=0.1` bins per coordinate. The first half of neurons
is A and the other half is B. Independent scalar SciPy quadrature supplies the
complete conditional log probability. Counts are zero or one, so all factorial
constants are retained exactly.

The coordinates match the actual training-Hessian affine transform:
`theta = training_mode + x / sqrt(training_curvature)`. Both integrands include
the exact training likelihood, proper field prior, Gaussian-reference correction,
and Jacobian. Thus the 10% defensive component is the normal distribution in
**proposal-reference x**, not the original proper field prior. This probe directly
tests the concern that zero-count posterior tails can be broader than that
reference normal. It does not substitute a raw prior-only importance integral.

The six controls are:

- Moderate: precision 2 and twenty training counts per coordinate.
- Weak silence: precision 0.5 and zero training/query counts.
- Mixed precision: four silent spatial coordinates at precision 0.5, thirteen
  coordinates at precision 2 with four training counts and one query count.
- Pilot spectrum: proper rank-four ring/heading precision eigenvalue scales
  `[0.5,1.5,1.5,2.5]`, three blocks `[2,6,6,10]`, and speed precision 6, with the
  same sparse counts as the mixed control.

Moderate and mixed controls run at both 136 and 272 coordinates. Weak silence and
the pilot-spectrum control run at 136. These one-hot/eigenbasis designs are
deliberate numerical controls, not realistic position/heading trajectories; the
physical generator and its mechanism ensemble serve a separate purpose.

Eight independent numerical seeds `27100–27107` were retained at each draw budget.
The A and AB integrals use adjacent, distinct seeds, as the actual predictor does.
Qualification applies the frozen ESS >=16 for both integrals and reported
MC error <=0.001 per target entry. The larger budgets belong to this sidecar audit
and do not alter the frozen 256-draw workflow or model selection.

| Control | Dimension | Qualified / 8, 256 draws | 1024 draws | 4096 draws | Largest absolute oracle error / entry at 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moderate, N=8 | 136 | 8 | 8 | 8 | 0.000422 |
| Moderate, N=16 | 272 | 5 | 8 | 8 | 0.000568 |
| Weak silence, N=8 | 136 | 0 | 0 | 1 | 0.004281 |
| Mixed precision, N=8 | 136 | 1 | 5 | 8 | 0.001922 |
| Mixed precision, N=16 | 272 | 0 | 0 | 0 | 0.001602 |
| Pilot spectrum, N=8 | 136 | 8 | 8 | 8 | 0.000869 |

All **144 sufficient-statistic estimates** completed; unqualified estimates are
retained in [dimensional-probe.json](dimensional-probe.json). No qualified estimate
exceeded the practical `0.002` nats/entry oracle-error margin. Two pilot-spectrum
256-draw estimates nevertheless exceeded twice their reported MC standard error;
finite-sample ESS/SE is not a guarantee of normal-error coverage. The weak-silence
control remained unqualified in seven of eight 4096-draw attempts. All eight
272-dimensional mixed-precision attempts remained unqualified even at 4096 draws.
Increasing the draw count is not a general remedy for a poorly matched tail.

There is also a formal limitation to the reported Monte Carlo standard error.
For one zero-count training coordinate, prior precision `p=0.5` and exposure `E=4`,
the training mode is `m=-1.6058` and curvature `h=p*(1-m)`. In the actual affine
reference `theta=m+x/sqrt(h)`, the exact posterior's far negative tail has
variance `h/p=2.6058`. The local proposal has variance `1.05` in x, mixed with
reference variance `1`. In that tail, the second-moment integrand has log density

`2*log(target)-log(proposal) = [1/(2*1.05)-p/h]*x^2 + O(|x|)`.

The quadratic coefficient is positive, so the importance-weight second moment
diverges. Normalizing the exact posterior changes only a constant and cannot
repair divergence. The independent [tail proof/probe](tail_moment_probe.py) records
the coefficient and negative-tail values in [tail-moment-probe.json](tail-moment-probe.json).
This applies directly to a silent B coordinate of the conditioning integral;
its query likelihood is one and its reference-coordinate mode/curvature are zero
and one. The integral itself is valid and finite. Its finite-sample ESS and SE
are empirical diagnostics, rather than guaranteed finite-variance/CLT error bounds.
Independent seed/budget stability can qualify practical cases, but it cannot
establish a finite second moment. A future non-frozen proposal could mix in the
transformed original proper prior to bound likelihood importance weights; that
would need its own numerical qualification and was not applied to this freeze.

Three additional estimates use the actual full `FieldDriftReference.fit/predict`
path, with 170 design/count rows per visit and the same seed/budget. Their scores
and both ESS values agree with the independent sufficient-statistic construction
to <`1e-5`:

| Actual reference | Oracle log probability | Actual estimate | A / AB ESS | Frozen numeric qualification |
| --- | ---: | ---: | ---: | --- |
| Moderate N=8, 136 coordinates | -586.7318330395 | -586.9485760847 | 50.655 / 66.560 | Qualified |
| Weak silence N=8, 136 coordinates | -14.3761698960 | -15.0136442604 | 5.924 / 7.025 | Unresolved |
| Mixed N=16, 272 coordinates | -358.1582865276 | -356.8528666654 | 6.913 / 2.096 | Unresolved |

The full **147-record probe took 29.06 seconds**. No source changed during it.
At that v1 snapshot, numerical ASTs of field uncertainty, comparison, place-field
fitting, and the physical generator independently matched frozen `9905b49` after
removing docstrings.
The probe saves full current source hashes; the field-uncertainty docstring has
since clarified coupled map-template drift.

These results justify keeping unresolved outcomes and describing a bounded pilot.
They do not qualify hidden-state multi-mode integrals or continuous-innovation
tails merely because a K=1 factorized field integral passes. The default joint
reference couples a neuron's drift across map templates; independent per-map
drift remains open. A practical follow-up uses the already selected clean-Markov
K=2 and shared-noise within-visit OU references, holds every fitted parameter and
hyperparameter fixed, and checks offsets 0/10000/20000 at 256/1024 draws. Never
choose a seed or budget because it gives a favorable gain. Preserve the frozen
classification and report numerical instability separately. Seed agreement still
cannot prove that every posterior mode was found.

## Completed calibration and J16 artifacts

The reviewer independently read `/private/tmp/ssp-phase3-freeze-v1/results/`
`field-calibration.json`, `state-calibration.json`, and `j16-smoke.json`.
These are bounded controls and a smoke test, not evidence of biological recurrence.

All twelve field-calibration records qualified with ESS approximately 3630–3916.
The six matched-prior recording coverages at supported locations are
`0.875,0.75,1,0.75,0.875,1`, averaging **0.875**; new-location coverage averages
**0.95833**. The physical-prior mismatch has supported coverage **0.95833** and
**zero new-location coverage in all six records**, despite high ESS. The report
must retain that failure. High ESS measures this estimate's sampling concentration,
not the correctness of the physical prior. Forty-eight neuron intervals are not
forty-eight independent recording replicates. Six-record bootstrap intervals are
descriptive; an all-zero bootstrap is not a population guarantee. These are latent
field-rate intervals, not future-count intervals, and general calibration is open.

State calibration comprises 36 records: six seeds, 4/16/32 neurons, and matched
versus omitted shared/count noise. Giving the evaluator true physical fields and
true transitions is a valid oracle observation-model control. It does not measure
calibration after estimating fields. At four cells, a substantial fraction of 95%
credible sets contains both states; coverage must be read alongside mean set size.
The confidence gap decreases rather than grows with population size in these
controls. The report should not infer population-size pathology or fitted-state
calibration from them.

Fresh J16 took **138.22 seconds**, retained its input fingerprint and source guard,
and correctly preserves the continuous discrete chain across chronological split
boundaries. Static point models, spatial drift, and gain resolved; integrated
static/K=2, directional, and joint comparisons remain unresolved. The required
uncertain K=2-versus-joint comparison therefore does not support a mechanism
conclusion. The four units are provisionally training-rate-screened and unclassified;
one session provides no cross-day recurrence evidence.

## Reproduction

```sh
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/shared_support_probe.py

PYTHONPATH=/private/tmp/ssp-phase3-freeze-v1/src \
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/dimensional_probe.py \
--output /private/tmp/ssp-phase3-dimensional-repeat.json

UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python -c 'import jax; jax.config.update("jax_enable_x64", True); import pytest; raise SystemExit(pytest.main(["-q", "src/state_space_practice/tests/test_mechanism_analysis.py"]))'
```

The probe scripts pass Ruff check and format. The fixed-selected-model follow-up
script is [selected_model_stability.py](selected_model_stability.py); its results
will be reported separately. No implementation edits, GPU rerun, sibling-repository
mutation, or replacement of frozen settings/results was performed by this reviewer.
