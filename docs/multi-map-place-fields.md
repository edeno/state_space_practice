# Static population place-field maps

`MultiMapPlaceFieldModel` fits a supplied number of spatial maps to masked recordings
and independent visits sharing a neuron axis and spatial basis. A shared hidden state chooses a map for the population
at each bin. Position is observed: counts follow
`Poisson(dt * exp(design_matrix[t] @ weights[n, :, state[t]]))`.

Enable JAX float64 before importing the package:

```python
import jax
jax.config.update("jax_enable_x64", True)

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.simulate_data import simulate_multi_map_session

session = simulate_multi_map_session(total_time=60, rng=None)
Z, y = session["design_matrix"], session["spikes"]
model = MultiMapPlaceFieldModel(2, session["dt"], penalty=0.1, init_window_bins=100)
model.fit(Z, y, max_iter=50)
posterior = model.predict_map_posterior(Z, y)
rates = model.predict_rate_map(Z[:10])             # (10, neurons, maps), Hz
one_cell = model.predict_rate_map(Z[:10], map_index=0, neuron_index=0)
path = model.viterbi_path()                       # training path
history = model.fit_sgd(Z, y, num_steps=300)       # warm start from fitted parameters
```

This is an in-sample API example. The simulator also returns `states`, `centers`
and `true_rate` for evaluation; fitting uses only the design matrix and spikes.
The branching/looping scenarios in `simulate.multi_map` provide the larger
benchmark with explicitly separate observations and truth.

## Missing neurons and independent visits

`obs_mask=True` means observed, including zero spikes. Missing entries may contain
NaN; they contribute neither counts nor exposure. Invalid position or movement
condition masks all neurons at that bin. Known stationarity keeps its own spatial
contrast and observed spikes. Retain the original time grid through interior gaps.

Single inputs use `Z:(T,B), y:(T,N)`; independent visits use `(S,T,B)` and `(S,T,N)`.
Right-padding is all-False. Trailing fully missing bins are excluded from fitting
statistics; interior missing bins remain latent states connected to their neighbors.
Every visit needs an observed entry. Initial probabilities are pooled once per visit,
transition counts only within visits, and parameter priors enter the total objective
once. The existing single unmasked path and all-True single masks preserve the
reference arithmetic.

```python
from state_space_practice.sequences import pad_sequences

Y, observed = pad_sequences(visit_counts, visit_masks)
Z, _ = pad_sequences(visit_designs)
model.fit(Z, Y, obs_mask=observed, max_iter=50)
model.fit_sgd(Z, Y, obs_mask=observed, num_steps=100)  # resident-data objective
probabilities = model.map_time_series(sequence=1)
switches = model.switch_time_series(sequence=1)
path = model.viterbi_path(sequence=1)
```

Stored dense posteriors keep the sequence axis. Accessors trim `sequence_lengths_`.
Labels have one global training-occupancy order. `observed_exposure_` reports seconds
per neuron/map; `glm_supported_` flags insufficient effective observed bins. Unsupported
GLMs keep their previous weights. `identity_overlap_connected_` flags disconnected
registered populations: a confident state trace cannot establish shared identity
between disjoint panels. Connected overlap is necessary evidence, not sufficient
biological recurrence evidence. Use `obs_mask=` with directional/stationary support
helpers too; missing neurons must not inherit another neuron's exposure.

Transition covariates use `(S,T,F)`. Each visit's row zero is ignored. Fit
`TransitionCovariateScaling.fit_sequences(training_values, real_lengths)` or
`.fit_recording(training_reader)` on training edges, then reuse the frozen transform.
Covariates on real interior missing bins still need finite, available values.

## Replayable recordings and durable restart

The dense APIs are references for manageable arrays. `RecordingReader` provides
bounded design/covariate and neuron count/mask reads for declared visits. `NpyRecording`
reads a manifest with memory-mapped counts and either design rows or exact common-grid
row IDs; its reads release clean mapped pages where supported. Complete grid rows
include direction/stationary interactions. Repeated rows aggregate exactly during
frozen-responsibility GLM updates. Continuous designs replay Newton and line-search
passes with bounded curvature batches.

```python
from state_space_practice.recordings import NpyRecording

recording = NpyRecording("recording/recording.json")
model = MultiMapPlaceFieldModel(2, dt, neuron_batch_size=64)
model.fit_recording(
    recording, work_dir="output/map-fit", chunk_size=8192,
    hmm_algorithm="parallel", max_iter=50, support_neurons=(0, 1),
)
# A fresh model with the same configuration resumes the last accepted iteration.
model.fit_recording(
    recording, work_dir="output/map-fit", chunk_size=8192,
    hmm_algorithm="parallel", max_iter=60, support_neurons=(0, 1), resume=True,
)
score = model.score_recording(heldout_recording, algorithm="parallel")
```

`max_iter` counts accepted E-step objectives, including the initialization objective
and resumed iterations. The checkpoint atomically saves accepted parameters, history,
configuration, source identity and original transition-penalty reference. An interrupted
M-step replays from that checkpoint; it does not apply its update or prior twice.
Input/configuration mismatches reject restart. A compute chunk never restarts a visit.
Both sequential and parallel chunk scans support event-dependent transitions and exact
structural zeros. Large-recording SGD remains unimplemented pending checkpointed
likelihood-gradient validation; resetting arbitrary time chunks is not valid SGD.

Streamed fits expose `streaming_result_` with summaries. Dense posterior attributes
remain unset. Use `retain_posterior=True` for an immutable disk result directory, or
request an independent retained inference:

```python
result = model.predict_recording(
    recording, algorithm="parallel", retention="disk", output="output/posterior",
    retain_filtered=True, retain_pairwise=True, viterbi=True,
)
probabilities = result.read("smoothed", sequence=1, start=1000, stop=2000)
path = result.read("viterbi", sequence=1, start=1000, stop=2000)
```

Existing output directories are rejected. Summary results do not pretend to contain
time series. Requested-neuron `recording_support_` stores complete-row exposure and
independent-visit counts from training only, including zero exposure at unvisited rows.
Preserve geometry/accessibility, first-visit, movement and matching metadata upstream.
Default ridge penalties are proper; zero/singular penalties do not supply field
uncertainty or identify unobserved components. Shared neuron IDs, basis/geometry versions
and declared transition schema are checked when available. See the
[chronic input recipe](plans/multi-map-place-fields/chronic-input-recipe.md).

The [Phase 2 report](validation/multi-map-place-fields/long-recordings/README.md)
records numerical checks, dropout recovery, retained unsupported fields and actual
A100 full fits. An A100 allocation budget does not measure physical 24 GB throughput.

## Spatial basis and objective

Inputs are `design_matrix: (time, basis)` and `spikes: (time, neurons)`. Weights
have shape `(neurons, basis, maps)`; state probabilities are `(time, maps)`.
Use `build_2d_spline_basis` and `evaluate_basis` from `place_field_model`, or
`build_graph_basis` and `graph_design_matrix` from `graph_place_field`. Build
knots on training data, keep the physical coordinate frame and basis fixed, and
use the same neuron ordering on every segment. Graph rows must all be valid.
Retain interior tracking gaps on the original grid and mask every neural emission
there. Use finite placeholder design rows. Each declared visit restarts the HMM;
compute chunks carry its messages and preserve real transitions.

`penalty` accepts a nonnegative ridge scalar or a symmetric PSD matrix in the
fitted coefficient coordinates. For square tensor-product cubic splines:

```python
import numpy as np
from state_space_practice.multi_map_place_field import tensor_spline_difference_penalty

n_per_dim = n_interior_knots + 3
P = 0.1 * np.eye(n_per_dim**2) + 0.5 * tensor_spline_difference_penalty(n_per_dim)
model = MultiMapPlaceFieldModel(2, dt, penalty=P)
```

The second-difference penalty preserves affine coefficient fields and penalizes
curvature. Its null space is unpenalized; a ridge makes the field prior proper.

EM and SGD optimize the same marginal HMM likelihood minus the spatial quadratic
penalty, plus `transition_pseudocount * sum(log(diag(transition_matrix)))`.
The likelihood includes Poisson factorial constants. Rates are unclipped;
overflowing Newton trials are rejected by line search. The numerical reference
checks the actual objective, gradient and Hessian, including extreme rates.

`log_likelihood_history_` records penalized objectives;
`log_likelihood_` is the unpenalized training marginal evidence. EM accepts
nondecreasing steps and exposes `glm_converged_`/`glm_stalled_`. SGD uses the
shared fitting mixin, returns objective history, and rebuilds the final
posteriors; Newton flags are unset after SGD. Existing fitted parameters provide
a warm start. Cold starts share EM's training-only window clustering and first
weighted GLM solve. Supplied `initial_responsibilities` reset initialization using
training data. Warm starts retain exact structural zeros in the simplex support.
An unusable SGD result clears fitted outputs rather than serving stale results.

Labels are ordered by descending training occupancy, with stable tie handling.
Conditional HMM state uncertainty does not include uncertainty in fitted fields.
Unvisited locations have no direct evidence and no calibrated field posterior.

## Choosing a fixed K

Fit each K with several independent initializations. Starts are chosen by
training objective; K is chosen using a separate contiguous validation segment:

```python
from state_space_practice.multi_map_place_field import fit_over_n_maps, select_n_maps

rows = fit_over_n_maps(
    Z_train, y_train, dt, [1, 2, 3],
    held_out=(Z_validation, y_validation),
    initialization_seeds=[0, 1, 2], penalty=P,
    fit_kwargs={"max_iter": 50},
)
chosen_k = select_n_maps(rows, criterion="held_out", tolerance_nats=1.0)
chosen = next(row["model"] for row in rows if row["n_maps"] == chosen_k)
test_score = chosen.score(Z_test, y_test) / y_test.size
```

The table includes fitted models, training likelihood, BIC, AIC, held-out
likelihood, and every initialization's objective. Failures raise instead of
vanishing from the table. `select_n_maps` chooses the smallest K within the
tolerance of the best criterion; missing or nonfinite scores are rejected.
The tolerance is in total nats for prediction and raw criterion units for
BIC/AIC. Use another untouched segment for final evaluation.

`score` is the fully normalized forward sequence log likelihood. Each segment
starts from the fitted initial prior by default. To continue a chain from a
previous segment, pass `initial_probs=previous_filtered[-1] @ transition_matrix_`;
that vector is the prior **before** the first new observation. State smoothing
uses future neural observations; forward predictive scoring does not.

`n_free_params = K*N*B + K*(K-1) + (K-1)`. BIC is
`-2*log_likelihood_ + n_free_params*log(T)`; AIC is
`-2*log_likelihood_ + 2*n_free_params`. These nominal counts ignore shrinkage
and fixed support, and the usual regular-model justification is imperfect for
HMM mixtures. BIC is supplementary to blocked prediction and seed sensitivity.
An extra map can approximate drift, local field changes or directionality;
a larger K alone supplies no biological evidence for discrete remapping.

## Covariate-dependent map transitions

Pass a finite `(T,F)` matrix to `fit` or `fit_sgd` to fit speed, event or history
effects on transitions. No intercept column is needed. Scale using training data
only and reuse that scaling on new segments:

```python
from state_space_practice.transition_covariates import TransitionCovariateScaling

scaling = TransitionCovariateScaling.fit(raw_covariates, training_stop)
H = scaling.transform(raw_covariates)
model.fit(Z_train, y_train, transition_covariates=H[:training_stop])
posterior = model.predict_map_posterior(Z_test, y_test, transition_covariates=H_test)
test_score = model.score(Z_test, y_test, transition_covariates=H_test)
hazard = model.switch_hazard(scaling.transform(raw_supported_grid))  # (values,K)
```

`transition_logits_` has shape `(K,K-1)` and `transition_weights_` has the shared
feature-first shape `(F,K,K-1)`. The last destination map is the reference:
`A_t = centered_softmax(transition_logits_ + einsum('f,fij->ij', H[t], weights))`.
`transition_matrix_` is the zero-covariate baseline. Covariate row `t` drives the
step into bin `t`; `pairwise_map_prob_[t]` pairs with row `t+1`. Row zero is
ignored because the first bin starts from an initial prior. Covariate-model
prediction requires explicit covariates; it never reuses training rows silently.

For continuation scoring, first form the predictive prior using the transition
at the first target bin, then pass it as `initial_probs`. The shared stack builder
can evaluate that matrix by prepending an ignored row to the target covariate.
`fit_over_n_maps` accepts training `transition_covariates` and separate
`held_out_transition_covariates`; it still selects starts from training only.
Nominal parameter counts add `F*K*(K-1)`.

With `N=T-1` real edges, both fitters use exactly the same transition terms:
`transition_pseudocount * sum_i mean_t log(A_t[i,i])`
minus `N * transition_regularization * sum(transition_weights**2)`.
The pseudo-count term is a regularizer over covariate-conditioned transitions,
with Dirichlet MAP meaning only on the constant path. The non-intercept penalty
retains its original reference category when displayed maps are sorted by
occupancy. These conventions follow the shared transition contract, correcting
the earlier multi-map sketch's baseline-only prior and unscaled L2.

No covariates preserves the original fitting path and structural zeros. The
covariate path requires a strictly positive baseline. K=1 and T=1 are supported.
Warm SGD preserves learned coefficients and requires matching feature columns.
An EM refit initializes a new model; supplying initial responsibilities to SGD
also explicitly resets it.

An outcome known at bin end must be lagged before predictive use. The
`lagged_reward_history` helper supplies the previous reward and a discounted
Beta success index from past outcomes. `fit_reward_history_discount` selects
its discount using behavioral training scores alone. Marginal quantile curves
support sensitivity analysis; they do not identify the animal's learning state.
Record units, encodings, availability times and chosen columns alongside a fit.
Events between independent visits have no within-sequence edge; visit/session
handling is still separate work.

These transition features supplement directional and stationary emission fields.
Direct behavioral effects on firing, unsupported position/condition combinations
and drift can still produce misleading extra states or coefficients. Use supported
covariate grids, constant/speed controls and blocked prediction. The
[transition report](validation/multi-map-place-fields/event-transitions/README.md)
records those comparisons, uncertainty sensitivity and retained failures.

Run the synthetic comparison with
`uv run --no-sync python notebooks/multi_map_transition_validation.py`.
The existing J16 smoke accepts `--speed-gated` and prints a hazard table. Its
exported speed is smoothed tracking, so it is a retrospective association check.

## Directional fields within a map

See [covariate-dependent transitions](#covariate-dependent-map-transitions) for
optional event/history effects on switching alongside these emission fields.

`BidirectionalDesign` adds observed travel direction to the spatial design:
`[Z, d*Z]`, with `d` exactly -1 or +1 in a declared route orientation. Each map
has shared coefficients `a` and contrast coefficients `u`, so
`log(rate) = Z @ a + d * Z @ u`. Direction affects the field within a map;
K still counts population maps. This handles a bidirectional route, including a
route embedded in 2D. General circular heading and local edge-direction interactions
remain in Phase 3. Travel direction, head direction and eventual destination are
different measurements.

This executable smoke example uses an instantaneous signed velocity measurement
available at the current bin, with all speeds above 2 cm/s and idealized turnarounds:

```python
from state_space_practice.multi_map_place_field import (
    BidirectionalDesign, directional_support,
)
from state_space_practice.simulate.directional_multi_map import (
    DirectionalScenarioConfig, simulate_directional_multi_map_session,
)

session = simulate_directional_multi_map_session(DirectionalScenarioConfig(seed=700))
observed = session.observations
adapter = BidirectionalDesign(
    observed.design_matrix.shape[1], observed.orientation, ("west", "east"),
)
Z_directional = adapter.transform(observed.design_matrix, observed.direction)
P = adapter.penalty(shared=0.1, directional=0.4)
end = session.train_end
model = MultiMapPlaceFieldModel(1, observed.dt, penalty=P)
model.fit(Z_directional[:end], observed.spikes[:end], max_iter=40)
shared, contrast = adapter.split_weights(model.weights_)  # each (neurons, B, K)
prediction = adapter.predict_rate_maps(model, session.grid_design)
# prediction.rates: (grid, neurons, 2, K), directions (-1,+1), Hz
# prediction.log_rate_contrast: (grid, neurons, K), log(rate_plus/rate_minus)
support = directional_support(
    observed.position_bins[:end], observed.direction[:end],
    model.smoothed_map_prob_, observed.traversal_ids[:end], observed.dt,
    n_position_bins=len(session.spatial_grid), n_neurons=observed.spikes.shape[1],
    geometry_id=observed.geometry_id,
)
```

`n_basis_` is the full 2B augmented width; fitted weights are `(neurons,2B,K)`.
The adapter preserves B, the shared/contrast slices, direction values and physical
labels. `penalty(shared, directional)` builds two separate scalar-ridge or B×B
PSD blocks. A spatial difference penalty belongs inside each block, with a proper
ridge for component intercepts. Tune directional shrinkage on training/validation
recordings. Stronger contrast shrinkage pools directions toward one field; fixed
`u=0` exactly recovers spatial-only predictions. The shared component is a midpoint
of log rates. Any pooled rate display must declare direction weights; even a 50/50
rate mean generally differs from `exp(Z @ a)`.

For position-derived travel direction, use current/previous samples and declare
speed, tracking-quality and timestamp-gap thresholds:

```python
from state_space_practice.multi_map_place_field import (
    travel_direction_from_position, contiguous_valid_intervals,
)

travel = travel_direction_from_position(
    route_position, time, min_speed=2.0, max_gap=1.5 * dt, quality=tracking_good,
)
intervals = contiguous_valid_intervals(travel.valid, time, max_gap=1.5 * dt)
for interval in intervals:
    design = adapter.transform(Z[interval], travel.direction[interval])
    interval_model = MultiMapPlaceFieldModel(1, dt, penalty=P)
    interval_model.fit(design, spikes[interval], max_iter=40)
```

The first sample, low-speed samples and invalid tracking pairs have NaN direction
and false validity. Retain original indices and fit/score each contiguous interval
independently; never concatenate across gaps. These interval models do not pool
fields across visits. That integration requires Phase 2. Unknown direction cannot
be supplied as zero and called an average; stationarity or uncertain direction needs
an explicit observation model. All fitted bins must have finite designs and fully
observed counts. The example assumes regular dt within each interval.

`DirectionalSupport` returns weighted seconds, confident seconds, unique traversal
counts and qualified support, each `(position,direction,neuron,map)` in one declared
geometry. Defaults require at least one confident second and two distinct observed
traversals with map probability ≥0.8. Give each independent directed traversal a
unique ID; it must describe observed movement, not fitted map switches. With all
neurons observed, exposure is identical across neurons. Freeze support at training
time for first-visit predictions; visits in one direction or map never qualify
another. Spline smoothing and contrast priors can produce finite predictions in
unsupported combinations; these plug-in predictions have no calibrated field
uncertainty.

Compare K=1 directional fields with K>1 nondirectional fields on the same observed
rows, with multiple training-selected starts and chronological validation/test
segments. Carry filtered boundary priors when a segment continues the same chain.
Inspect confident direction fractions for every map, alongside position/direction
support. The reference report flags maps with ≥95% confident exposure in one
direction as confounded, even if a few opposite-direction transition bins prevent
exact exclusivity. Absence of that flag does not establish identifiable maps.

The [directional validation runner](../notebooks/multi_map_directional_validation.py)
freezes shrinkage and K-selection tolerance on development recordings, then evaluates
48 independent recordings across four scenarios and two field-width regimes. It
saves direction-conditioned fitted rates, contrasts, support and fitted parameters
in gitignored NPZ files, with paths/hashes in the
[report](validation/multi-map-place-fields/directional-fields/README.md). The report
retains excess-map calls under incomplete coverage and the narrower sampling-only
control; it supplies no biological map-count claim.

### Retaining stationary position coding

Valid stationary spikes and positions remain observations. The spatial-only model
already predicts position-dependent rates while the animal is stopped. When moving
and stationary tuning differ, `MovementConditionDesign` adds a stationary spatial
contrast alongside the two-direction contrast:

```text
moving negative: log rate = Z @ (a - u)
moving positive: log rate = Z @ (a + u)
stationary:      log rate = Z @ (a + v)
```

The augmented design is `[Z, d*Z, I_stationary*Z]`, with explicit observed condition
codes `(-1,+1,0)`. Zero here means measured stationarity; unknown tracking remains
invalid. Weights are `(neurons,3B,K)` and shared, directional and stationary penalties
occupy three separate blocks. Shrinking `v` toward zero pools stationary tuning
toward the midpoint of moving log rates. It does not remove stationary observations.

```python
from state_space_practice.movement_condition import (
    MovementConditionDesign, movement_condition_from_position,
    movement_condition_support,
)

movement = movement_condition_from_position(
    route_position, time, stationary_speed=2.0, max_gap=1.5 * dt,
    quality=tracking_good,
)
adapter = MovementConditionDesign(Z.shape[1], "positive follows the declared route")
P = adapter.penalty(shared=0.1, directional=0.4, stationary=0.4)
for interval in contiguous_valid_intervals(movement.valid, time, max_gap=1.5 * dt):
    model = MultiMapPlaceFieldModel(1, dt, penalty=P)
    model.fit(adapter.transform(Z[interval], movement.condition[interval]),
              spikes[interval], max_iter=40)
    fields = adapter.predict_rate_maps(model, Z_grid)
    # rates: (grid, neurons, 3, K), in (-1,+1,stationary) order
```

The classifier uses current/previous route positions. Finite pauses are valid;
bad quality, missing positions, excessive timestamp gaps and the first sample are
invalid. The threshold defines observed route progress rather than head orientation
or a latent behavioral state. `movement_condition_support` returns exposure,
confident exposure, observed visits and qualification for each position × condition ×
neuron × map. Stationary exposure must qualify separately from moving exposure.
Supply behavioral visit IDs with a declared separation rule; brief sign jitter or
many adjacent pause fragments do not establish independent revisits.

The [stationary J16 pilot](validation/multi-map-place-fields/stationary-real-data/README.md)
retains every valid pause in one contiguous 354-second route through nodes 4→8→5,
using a provisional 0.1–10 Hz training-rate screen. It compares spatial-only,
directional/shared-stationary and separate-stationary models on the same observations,
with chronological training, validation and untouched test data. A stationary
contrast improves some conditional stationary scores but does not improve the
selected model's overall test score or remove its extra states in this pilot.
Tracking was smoothed upstream; the report makes no raw-data prospective claim.
Phase 2 supports disjoint visits with explicit boundaries. The Phase 3 analysis
adapter below supplies local circular heading for more general geometries.

## Behavior alignment

`switch_probability_` has `T-1` entries: entry t describes the edge t→t+1.
Use `speed[:-1]` for the source bin or `speed[1:]` for the destination bin:

```python
from state_space_practice.multi_map_place_field import (
    lagged_correlation, circular_shift_null, covariate_by_map,
)

lags, correlations = lagged_correlation(model.switch_probability_, speed[1:], 50)
null = circular_shift_null(model.switch_probability_, speed[1:], 200,
                           np.random.default_rng(0), min_shift=500)
mean_speed, std_speed = covariate_by_map(model.smoothed_map_prob_, speed)
```

Positive lag correlates `switch[t]` with `speed[t+lag]`. Constant series and
unoccupied maps return NaN. Circular shifts preserve circular autocorrelation;
they assume a stationary contiguous interval and establish no causality.
These are descriptive helpers; behavior-dependent transition fitting remains
a separate phase.

## Real-data smoke check and validation

The [CA1 script](../notebooks/multi_map_ca1_smoke.py) reads the numeric J16
Figure-4 export from `statespacecheck-paper` without importing or writing that
repository. Supply its input file explicitly:

```bash
uv run --no-sync python notebooks/multi_map_ca1_smoke.py \
  --input /path/to/j1620210710_02_r1_figure04_inputs.npz
```

The script chooses a contiguous valid tracking interval, bins at 20 ms, selects
units using a provisional **0.1–10 Hz training-rate screen**, and samples any
capped panel uniformly without replacement using a separate fixed seed.
It records unit IDs, training rates and exclusions. The numeric export contains
no waveform or cell-type labels; a firing-rate screen does not identify pyramidal
cells or place cells. The historical highest-rate cap was inappropriate for
place-field validation and is preserved only as an API smoke snapshot.
It fits K=1/2/3 on a chronological 70/30 split, prints BIC/predictive scores,
computes destination-aligned behavior summaries, and saves rate/switch plots.
Knots use training only; bounds use recorded track geometry plus a stated tracking
margin, expanded only by training positions. Scores reset the held-out boundary
to the fitted prior. No visit is manufactured by concatenating valid rows.
The exported tracking timestamps constrain support; the script cannot recover
missing-data flags already removed by upstream processing.

Numeric results, source/input hashes, learned transition matrices, posterior
switch counts and Viterbi dwell summaries go under
`docs/validation/multi-map-place-fields/rate-screened-smoke/`; plots go under
gitignored `output/multi-map-place-fields/rate-screened-smoke/`. The rate-map
panels show six source unit IDs from the sampled panel. This split is a
smoke check, not an unbiased final selection/evaluation study.

The [simulation reports](validation/multi-map-place-fields/README.md) provide
independent numerical checks, four mechanism scenarios, and CPU measurements.
The [independent completion review](validation/multi-map-place-fields/phase-1-review/README.md)
adds state-calibration controls and physical-grid recovery stratified by map-specific
exposure. It preserves the original unsupported-field failure: coverage in one map
does not establish another map's field, and this diagnostic does not calibrate
extrapolation into unvisited regions.
The [implementation plan](plans/multi-map-place-fields/PLAN.md) separates
directionality, chronic masked fitting, mechanism comparisons, and unknown-count
inference from this static single-session API.

## Bounded mechanism comparison references

These analysis modules compare mechanisms on chronological visits and
known held-out cells. `place_field_heading.HeadingDesign` builds position × circular
heading interactions, stationary spatial contrasts and a speed term normalized
on training observations. Unknown movement rows are masked rather than coded as
stationary. `multi_map_comparison.ComparisonVisits` keeps per-neuron masks, clocks
and real boundaries; `score_static_panels` computes the exact joint sequence ratio
`log p(A,B) - log p(A)` with A-only map probabilities. `VisitMapReference` restricts
each visit to one map, and `LocalMapReference` supplies independent or declared
small-group map processes.

`multi_map_field_uncertainty.FieldDriftReference` integrates a shared field draw and
Brownian/OU drift trajectory across the complete sequences. Proper priors and exact
training-density correction accompany the Laplace sampling proposal. Low ESS,
nonconverged proposals, ambiguous labels and excessive estimated integration error
remain unresolved. The default joint deformation couples a neuron's map templates;
it does not establish independent per-map drift. This reference is deliberately
limited to small problems and empirically fitted transition parameters.

For comparisons on positions and directions already supported in training, use
`FieldDriftReference.predict_frozen_fields` instead. Fields, past drift and
transitions stay at the training mode; the map path is marginalized exactly and
the few future drift innovations per query visit are integrated by Laplace's
method (with q=0 the score is an exact HMM likelihood ratio). It needs no
importance sampling, so fit the reference with `curvature=False` to skip the
dense Hessian: 50-neuron recordings fit and score in under a minute. Field
uncertainty is ignored, so this score does not cover prediction at unvisited
positions. [The switching-versus-drift notebook](../notebooks/multi_map_switching_vs_drift.py)
applies it across simulated seeds, the replication unit.

For prediction at positions not visited in training, use
`multi_map_pointwise_prediction`. `field_posterior` gives each neuron/map field
a Laplace posterior at the fitted map posterior, with its evidence, and
`pointwise_predictive` integrates it per bin or per pass (`window_rows`).
`mean_level_precision` leaves each neuron's mean log rate unpenalized, and
`population_prior_scale` picks one field-shape spread for the population by
summed evidence. On simulated sparse fields, 90% intervals cover 0.89–0.90 of
passes within 10 cm of the trained region, but only 0.82–0.86 beyond 25 cm.
The misses there are mostly upper-tail, because the Gaussian prior is
light-tailed ([results](validation/multi-map-place-fields/unvisited-positions/README.md)).

Use the [switching-versus-drift](../notebooks/multi_map_switching_vs_drift.py)
and [map-return](../notebooks/multi_map_map_returns.py) notebooks, with their
results ([switching versus drift](validation/multi-map-place-fields/switching-vs-drift/README.md),
[map returns](validation/multi-map-place-fields/map-returns/README.md)), for the seed-replicated comparison protocol and simulation
controls. These
references are retrospective conditional prediction, not forecasts that use no
later conditioning activity. They do not establish biological recurrence,
calibrated extrapolation to new physical space or chronic comparator throughput.