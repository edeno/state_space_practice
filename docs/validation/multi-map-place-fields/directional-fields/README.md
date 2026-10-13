# Phase 1a: directional fields within a shared map

**2026-10-13:** implements the
[Phase 1a plan](../../../plans/multi-map-place-fields/phase-1a-directional-fields.md)
on `feature/multi-map-place-fields-reference`, with implementation/tests in `cbb8eba`. The
[user guide](../../../multi-map-place-fields.md#directional-fields-within-a-map)
documents the adapter and executable smoke example. Independent read-only review
verified the numerical contracts, causal validity, support and saved fitted-artifact
replay; final check evidence is in [checks.json](checks.json).

`BidirectionalDesign` supplies `[Z,d*Z]`, separate shared/contrast penalties,
coefficient slices and predictions for both directions. All map inference and EM/SGD
methods retain the existing spatial-only implementation. Position-derived direction
uses current/past samples, declared speed/quality thresholds and invalid-bin exclusion
as separate contiguous intervals. Support requires confident exposure and independent
observed traversals for each position × direction × neuron × map in one geometry.
Predictions in unsupported combinations remain prior-dependent point estimates.

## Frozen comparison

The [runner](../../../../notebooks/multi_map_directional_validation.py) and
[protocol](protocol.json) use independent Gaussian fields, rather than rates drawn
from the fitted spline model. Separate observation and truth records accompany each
session. Both fitting arms use identical measured inputs and chronological splits.
Truth enters only descriptive evaluation and labelled figure panels.

- Development: seeds 700–701, stable directional tuning and A–B–A, field width 12 cm.
  Relative contrast penalties 1 and 4 are compared on validation scores; the frozen
  multiplier is **4**, with smallest-K tolerance **1 nat**.
- Evaluation: six new recordings per scenario at width 12 cm (seeds 710–715), plus
  a predeclared narrower width 8 cm regime (seeds 720–725). These 48 recordings are
  a small pilot, with broad binomial intervals. The narrower regime uses the frozen
  fit settings; results did not trigger retuning.
- Each recording: 8 neurons, 24 directed traversals of an oriented 80 cm route,
  50 ms bins, 21 physical grid points, and 8 constant-spanning cubic spline columns.
  The directional model uses 16 columns. Travel direction is measured instantaneous
  signed velocity, available in the current bin; minimum speed is 2 cm/s. All tracking
  is valid and turnarounds are idealized. This is a bidirectional route reference.
- Train/validation/test boundaries follow traversals 13 and 17. A–B–A changes occur
  after traversals 8 and 16. Each planted map includes both directions over the full
  recording; support is nevertheless computed solely within the training split.
- K=1/2 are compared with one deterministic K=1 fit and three K=2 initialization
  seeds (11,22,33), 480-bin paired-traversal initialization windows, and at most 40
  EM iterations. Starts use training MAP objective; K uses validation evidence.
  Continuous split boundaries carry the previous filtered posterior through the
  learned transition matrix. Test data never update weights or choose K.
- Shared penalty is `0.1*I + 0.5*D2.T@D2`; contrast penalty is four times this block.
  Both blocks have proper ridges. Direction weights for pooled displays are explicit.
- Support: ≥1 confident second, ≥2 unique observed traversal IDs, map probability
  ≥0.8, training only. Exact exclusivity and practical confounding (≥95% of confident
  map exposure in one direction) are reported separately. The latter catches nearly
  directional states despite transient opposite-direction assignments.

Development results are in [development.json](development.json); every evaluation
recording/start, failure, selection, support summary, source hash and paired test score
is in [evaluation.json](evaluation.json). Raw observations, separate planted truth,
and fitted rates/contrasts/weights/transitions/posteriors/full support arrays are saved
under gitignored `output/multi-map-place-fields/directional-fields/`. Every saved
file has a path, byte count and SHA256 in the compact reports. Fitted quantities use
raw fitted labels; descriptive recovery applies one training-derived permutation.

## Results and retained failures

Counts below are K=2 selections out of six recordings. Each single-map row counts
false extra-map calls; A–B–A is the planted two-map alternative. Exact 95% binomial
intervals are attached to each six-recording group, without treating time bins or
neurons as independent replicates.

| Scenario | Width12 nondirectional | Width12 directional | Width8 nondirectional | Width8 directional |
| --- | --- | --- | --- | --- |
| Stable directional K=1 | 6/6 | 0/6 | 6/6 | 0/6 |
| Direction-balanced A–B–A | 6/6 | 6/6 | 6/6 | 6/6 |
| Sampling-only change, K=1 | 6/6 | 0/6 | 6/6 | **1/6** |
| Late first reverse visit, K=1 | 6/6 | **3/6** | 6/6 | **5/6** |

For 0/6 calls the interval is **0–45.9%**, and for 6/6 it is **54.1–100%**.
The narrower sampling-control 1/6 interval is 0.4–64.1%; late-visit intervals are
11.8–88.2% (3/6) and 35.9–99.6% (5/6). These budgets cannot establish rare-error
rates. Stable nondirectional K=2 selections are all practically direction-confounded;
the exact-exclusive flag alone would miss them.

All 12 directional A–B–A fits select K=2 and reconstruct test states with 100%
accuracy using a single training-derived label permutation. To exclude an always-A
control (all test visits are A), the same permutation recovers both training states:
per-state accuracy is 99.7–100% at width12 and 97.1–100% at width8. Validation contains
held-out B followed by the first A return: B accuracy is 99.6–100% and 100%, while
returning A accuracy is 95.4–100% and 94.2–99.2%, respectively. These per-state metrics
use the frozen training labels and are saved in the report. Supported physical-grid
rate NRMSE ranges from 0.056–0.072 at width12 and 0.081–0.105 at width8. Test state
accuracy uses smoothed probabilities conditioned on all test neurons and future test
bins: it is descriptive held-out reconstruction, not prospective recurrence or a
held-out-neuron test. Sequential test count scores carry the fitted boundary prior.

On stable recordings, K=1 directional fields outperform K=2 nondirectional fields
in mean test score by 0.00250 nats/count-array entry at width12 (paired 95% t interval
0.00215–0.00284), and 0.00240 at width8 (0.00195–0.00284). Sampling-control differences
are 0.00201 (0.00165–0.00238) and 0.00167 (0.00120–0.00213). These intervals describe
six independent paired recordings within each declared regime.

The sampling-only control shares planted fields exactly with the stable case at the
same seed; after traversal12 positive-direction dwell doubles. Pooled fields change
because direction weights change from (1/2,1/2) to (1/3,2/3), while conditional fields
remain fixed. The width8 excess-map selection is retained as a finite-sample/model-fit
failure; K selection is not guaranteed to return the true count.

In the late-visit case the upper half is visited only in the positive direction during
training. Its first negative-direction visit begins validation. Every fit in both
regimes flags that bin as extrapolation with zero training exposure, including fits
whose selected K is incorrect. Extra-map calls here remain unsupported as remapping
claims. Prior pooling is useful for prediction but cannot replace opposite-direction
observations. No field posterior or calibrated extrapolation uncertainty is supplied.

The evaluation retains all 384 initialization attempts: none fail; 11 hit the iteration
limit without convergence. Two selected nondirectional fits remain nonconverged;
all selected directional fits converge. Failed-start/nonconvergence counts accompany
each scenario/arm, and failed selections would remain in the attempted denominator.
CPU elapsed time and process peak RSS are recorded in the final evaluation artifact;
the process includes development compilation in its memory peak. This small reference
does not establish chronic population/GPU scale.

![Direction-conditioned fields, frozen-label return, pooled sampling control and unsupported first visit](directional-comparison.png)

The [standalone SVG](directional-comparison.svg) uses reference seeds 710 and 712.
It labels evaluator truth explicitly; the pooled sampling panel states its weights.

## Checks and reproduction

Focused tests cover explicit algebra/penalty blocks, fixed-zero contrast HMM parity,
direction relabelling, an independent SciPy penalized GLM reference, causal quality/gap
validity, exact-duration support, genuine K selection and frozen-label A returns.
The structural-zero gap control scores visits separately and shows concatenation gives
a different likelihood: excluded bins never create an edge between those visits.
Generator controls verify basis-independent truth, identical conditional fields in
the sampling-only control, direction-balanced A–B–A and unsupported opposite direction.

The affected suite passes **108 tests in 31.94 s**; the final directional rerun after
strengthening A/B assertions passes **14 tests in 7.40 s**. The repository-wide fast
suite passes **2,660 tests**, with one skip and 1,059 slow tests deselected, in
194.23 s. Mypy (53 source modules), lint and formatting (183 files) pass. The
repository-wide one-minute target remains tracked separately under the prior
user-approved acceptance criterion; the affected suite is under one minute.

```bash
UV_CACHE_DIR=/private/tmp/ssp-uv-cache LOKY_MAX_CPU_COUNT=8 \
MPLCONFIGDIR=/private/tmp/ssp-mpl \
uv run --no-sync python notebooks/multi_map_directional_validation.py --stage all

uv run --no-sync pytest src/state_space_practice/tests/test_directional_place_field.py \
  src/state_space_practice/tests/test_simulate_directional_multi_map.py
```

The runner enables JAX float64 before imports. Evaluation alone requires matching
frozen protocol and development source hashes; source/protocol changes require a new
development freeze. Review changes after the first evaluation added diagnostics and
saved artifacts without changing numerical methods or retuning on evaluation results.

Phase 1a is complete for stable bidirectional fields. Phase 1b remains gated on its
upstream transition prerequisite. Masks/multiple visits and chronic execution belong
to Phase 2; general heading, evolving directionality, drift/local-change competitors
and field uncertainty remain in Phase 3. The historical J16 smoke is preserved and
has not been reinterpreted using a binary direction code for its complex trajectory.
