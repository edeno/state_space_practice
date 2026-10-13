# Static population place-field maps

`MultiMapPlaceFieldModel` fits a supplied number of spatial maps to one contiguous,
fully observed recording. A shared hidden state chooses a map for the population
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

## Spatial basis and objective

Inputs are `design_matrix: (time, basis)` and `spikes: (time, neurons)`. Weights
have shape `(neurons, basis, maps)`; state probabilities are `(time, maps)`.
Use `build_2d_spline_basis` and `evaluate_basis` from `place_field_model`, or
`build_graph_basis` and `graph_design_matrix` from `graph_place_field`. Build
knots on training data, keep the physical coordinate frame and basis fixed, and
use the same neuron ordering on every segment. Graph rows must all be valid.
Choose a contiguous valid interval; dropping interior tracking gaps would
invent transitions across those gaps. Masks and multiple visits belong to the
next implementation phase.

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
