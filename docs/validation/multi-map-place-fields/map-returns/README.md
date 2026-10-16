# Map returns: seed-replicated held-out prediction

**Question:** after an intervening different pattern, does a later visit
re-express a population map learned on earlier visits?

**Answer on these simulations: yes, at 50 neurons.** Across 20 independent seeds
per scenario, every true return is called a return, with no calls on
continuations, new maps, pure drift or static directional fields. At 4 neurons,
returns are still called in most recordings, but 15% of new-map visits are also
called returns.

## Design

[`notebooks/multi_map_map_returns.py`](../../../../notebooks/multi_map_map_returns.py)
simulates each scenario with `simulate_mechanism` (8 four-minute visits). It
trains on visits 0–3 and scores visits 6 and 7 separately. Three families are
fit on the training visits:

- one static map (`static_k1`);
- two static maps (`static_k2`);
- one continuously drifting map (`drift_k1`, `q = 0.2`).

Static maps take the best penalized training objective over two EM starts and
three k-means initialization windows (8, 30 and 120 s). Each query visit is
scored by `FieldDriftReference.predict_frozen_fields`, as in the
[switching-versus-drift comparison](../switching-vs-drift/README.md). One neuron
panel is predicted given the other, on positions and directions supported in
training, summed over both even/odd folds.

A query visit is called a **return** when both conditions hold:

1. **Template gain:** `static_k2 − max(static_k1, drift_k1)`, in nats per target
   entry, exceeds a null-calibrated margin.
2. **Template identity:** the two-map model's conditioning-panel posterior puts
   at least 0.8 of the query's mass on one template. That template dominated an
   earlier training visit but not the most recent one (visit 3).

Templates and both conditions use only the data. Truth enters only the summary:
from the simulated population states, each query is labeled a return,
continuation (the visit-3 map), new map, or no population state.

Seeds are the replication unit:

- **Evaluation seeds 0–19** cover all five scenarios.
- **Calibration seeds 100–119** cover the three null scenarios: a later distinct
  map, pure drift and static directional fields. The margin is the 95th
  percentile of the template gain pooled over both query visits of these seeds.

All 320 recordings fit and score every family; none failed.

## Results

Fraction of 20 evaluation seeds called a return, with the mean template gain in
nats per entry. Full confidence intervals and template-identity fractions are in
`summary-n4.json` and `summary-n50.json`.

| Scenario | Query visit (truth) | Gain, 4 neurons | Called, 4 neurons | Gain, 50 neurons | Called, 50 neurons |
| --- | --- | --- | --- | --- | --- |
| Return | 6 (return) | +0.277 | 1.00 | +0.248 | 1.00 |
| | 7 (continuation) | +0.265 | 0.00 | +0.248 | 0.00 |
| Return + drift | 6 (return) | +0.174 | 0.70 | +0.156 | 1.00 |
| | 7 (continuation) | +0.184 | 0.00 | +0.163 | 0.00 |
| Later distinct map | 6 (new map) | −0.200 | 0.15 | −0.270 | 0.00 |
| | 7 (new map) | −0.195 | 0.15 | −0.270 | 0.00 |
| Pure drift | 6, 7 (no population state) | −0.071, −0.101 | 0.00 | −0.074, −0.105 | 0.00 |
| Static directional | 6, 7 (continuation) | +0.008, +0.008 | 0.00 | +0.009, +0.010 | 0.00 |

Margins: 0.111 (4 neurons) and 0.0163 (50 neurons) nats per entry.

## Reading

- **Gain and identity do different jobs.** A continuation of the most recent map
  has as large a template gain as a return, so gain alone cannot separate them.
  Template identity rejects every continuation at both sizes.
- **At 50 neurons both conditions are decisive.** True return gains (0.16–0.25)
  are 10–15× the margin, and no null query is called.
- **At 4 neurons the new-map null sets the margin.** Its 95th-percentile gain
  (0.21) is far above that of the other nulls (about 0.02). Six new-map queries
  pass both conditions, each with template mass ≥ 0.8 and gains of 0.16–0.42.
  The likely cause is that, with four neurons, a new random map can resemble one
  learned earlier; this has not been checked against the true fields.
- **At 4 neurons drifting returns are harder to place.** Of the six missed
  drifting returns, four split the query's mass almost evenly between the two
  templates (0.41–0.59), and two fall below the margin.
- **Initialization matters at 50 neurons.** An earlier run that searched only
  8 s windows called 85% of returns at 50 neurons. In all six missed cases,
  the learned templates did not follow the true alternation over training
  visits. In the four checked, EM started from the true partition reached a
  higher training objective. The wider search called every return. It changed
  no 4-neuron call and completed one fit that had failed.

## Scope

- Synthetic recordings from one generator family; a return re-expresses the
  identical earlier map.
- Templates are learned from four training visits. Returns to maps not seen in
  training, and partial or noisy returns, are not assessed.
- Fields are frozen at the training mode, so field uncertainty and prediction at
  unvisited positions are not assessed.
- 20 seeds per cell: rates have binomial standard errors of about 0.05–0.1.
- No biological claim.

## Reproduce

Median 18 s per recording at 4 neurons and 45 s at 50 neurons on a laptop CPU,
with four sweeps running at once.

```
python notebooks/multi_map_map_returns.py run --seeds 0-19 --n-neurons 50
python notebooks/multi_map_map_returns.py run --seeds 100-119 --n-neurons 50 --scenarios later_distinct_map,drift,static_directional
python notebooks/multi_map_map_returns.py summarize --n-neurons 50 --calibration-seeds 100-119
```

All recordings were produced at commit `9619dfc` with a clean tree.
