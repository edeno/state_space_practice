# Map returns: seed-replicated held-out prediction

**Question:** after an intervening different pattern, does a later visit
re-express a population map learned on earlier visits?

**Answer on these simulations: yes, at 50 neurons.** Across 20 independent
seeds per scenario, every true return is called a return. Almost nothing else
is: no continuation, new map, pure drift or static directional visit is called,
and only 1 of 160 visits from scenarios with no population map state.

At 4 neurons, returns are still called in most recordings. But 15% of new-map
visits are also called returns, and fewer drifting returns are found.

## Design

[`notebooks/multi_map_map_returns.py`](../../../../notebooks/multi_map_map_returns.py)
simulates each scenario with `simulate_mechanism` (8 four-minute visits). It
trains on visits 0–3 and scores visits 6 and 7 separately. Five families are fit
on the training visits:

- one or two static maps (`static_k1`, `static_k2`);
- one continuously drifting map (`drift_k1`, `q = 0.2`);
- one or two static maps with a shared population log-rate (`rate_k1`,
  `rate_k2`, `GainGridReference`). The log-rate is an Ornstein–Uhlenbeck process
  with time scale 3 s and SD 0.6, the library defaults set before these runs.

Static maps take the best penalized training objective over two EM starts and
three k-means initialization windows (8, 30 and 120 s). Each query visit is
scored by frozen-field cross-panel prediction, as in the
[switching-versus-drift comparison](../switching-vs-drift/README.md). One neuron
panel is predicted given the other, on positions and directions supported in
training, summed over both even/odd folds.

A query visit is called a **return** when both conditions hold:

1. **Template gain:** the best two-map family minus the best one-map family
   (static, drifting, or with a shared rate), in nats per target entry, exceeds
   a null-calibrated margin.
2. **Template identity:** the static two-map model's conditioning-panel
   posterior puts at least 0.8 of the query's mass on one template. That
   template dominated an earlier training visit but not the most recent one
   (visit 3).

Templates and both conditions use only the data. Truth enters only the summary:
from the simulated population states, each query is labeled a return,
continuation (the visit-3 map), new map, or no population state.

Seeds are the replication unit:

- **Evaluation seeds 0–19** cover all nine scenarios.
- **Calibration seeds 100–119** cover the three null scenarios: a later distinct
  map, pure drift and static directional fields. The margin is the 95th
  percentile of the template gain pooled over both query visits of these seeds.

Four scenarios with no population map state are never used for the margin:
cell-by-cell field changes (`local_independent`, `local_grouped`), and
population rate changes per visit (`gain`) or within visits (`shared_noise`).

All 480 recordings fit and score every family to convergence.

## Results

Fraction of 20 evaluation seeds called a return, with the mean template gain in
nats per entry. Full confidence intervals and template-identity fractions are in
`summary-n4.json` and `summary-n50.json`.

| Scenario | Query visit (truth) | Gain, 4 neurons | Called, 4 neurons | Gain, 50 neurons | Called, 50 neurons |
| --- | --- | --- | --- | --- | --- |
| Return | 6 (return) | +0.256 | 1.00 | +0.247 | 1.00 |
| | 7 (continuation) | +0.253 | 0.00 | +0.247 | 0.00 |
| Return + drift | 6 (return) | +0.164 | 0.60 | +0.157 | 1.00 |
| | 7 (continuation) | +0.182 | 0.00 | +0.163 | 0.00 |
| Later distinct map | 6 (new map) | −0.017 | 0.15 | −0.267 | 0.00 |
| | 7 (new map) | −0.017 | 0.15 | −0.266 | 0.00 |
| Pure drift | 6, 7 (no population state) | −0.064, −0.087 | 0.00 | −0.074, −0.105 | 0.00 |
| Static directional | 6, 7 (continuation) | +0.008, +0.008 | 0.00 | +0.009, +0.010 | 0.00 |
| Local, independent | 6, 7 (no population state) | +0.016, +0.039 | 0.00, 0.05 | −0.018, −0.016 | 0.00 |
| Local, grouped | 6, 7 (no population state) | +0.021, +0.025 | 0.00, 0.05 | −0.013, −0.011 | 0.00 |
| Rate per visit | 6, 7 (no population state) | +0.004, +0.002 | 0.00 | +0.008, +0.008 | 0.00, 0.05 |
| Rate within visits | 6, 7 (no population state) | +0.009, +0.010 | 0.00 | +0.010, +0.012 | 0.00 |

Margins: 0.109 (4 neurons) and 0.0163 (50 neurons) nats per entry.

## Reading

- **Gain and identity do different jobs.** A continuation of the most recent map
  has as large a template gain as a return, so gain alone cannot separate them.
  Template identity rejects every continuation at both sizes.
- **At 50 neurons both conditions are decisive.**
  - True return gains (0.16–0.25) are 10–15× the margin.
  - Neither cell-by-cell field changes nor population rate changes produce a
    return. Their template gains are at most 0.012, below the margin.
- **At 4 neurons the new-map null sets the margin.**
  - Its 95th-percentile gain (0.41) is far above that of the other nulls
    (−0.03 and 0.02).
  - Six new-map queries pass both conditions, each with template mass ≥ 0.8 and
    gains of 0.17–0.95.
  - The likely cause is that, with four neurons, a new random map can resemble
    one learned earlier. This has not been checked against the true fields.
  - The mean new-map gain is −0.017 at 4 neurons, against −0.20 without rate
    families. On new-map visits the two-map rate family beats two static maps by
    0.22 nats per entry on average, so the best two-map score rises. Calls are
    unchanged.
- **At 4 neurons drifting returns are harder to place.** Eight of 20 are missed:
  - four split the query's mass almost evenly between the two templates
    (0.41–0.59);
  - four have the right template but gains of 0.011–0.086, below the margin.

  Before the rate families were added, six were missed, two of them below the
  margin.
- **The fixed local scenarios give few false returns.** An earlier version of
  the simulator switched local fields on a periodic schedule. That schedule made
  most neurons repeat an earlier training visit's pattern at visit 6, and it
  produced returns in 55–60% of local recordings at 50 neurons. With each group
  on its own persistent random schedule, 0–5% are called.
- **Initialization matters at 50 neurons.** An earlier run that searched only
  8 s windows called 85% of returns at 50 neurons. In all six missed cases, the
  learned templates did not follow the true alternation over training visits.
  In the four checked, EM started from the true partition reached a higher
  training objective. The wider search called every return. It changed no
  4-neuron call and completed one fit that had failed.

## Scope

- Synthetic recordings from one generator family; a return re-expresses the
  identical earlier map.
- Templates are learned from four training visits. Returns to maps not seen in
  training, and partial or noisy returns, are not assessed.
- Template identity comes from the static two-map posterior, even when a rate
  family has the best two-map score.
- Fields are frozen at the training mode; prediction at untrained positions is
  in the [unvisited-position results](../unvisited-positions/README.md).
- 20 seeds per cell: rates have binomial standard errors of about 0.05–0.1.
- No biological claim.

## Reproduce

Median 28 s per recording at 4 neurons and 101 s at 50 neurons on a laptop CPU,
with up to eight sweeps running at once.

```
python notebooks/multi_map_map_returns.py run --seeds 0-19 --n-neurons 50
python notebooks/multi_map_map_returns.py run --seeds 100-119 --n-neurons 50 --scenarios later_distinct_map,drift,static_directional
python notebooks/multi_map_map_returns.py summarize --n-neurons 50 --calibration-seeds 100-119
```

Recordings were produced with a clean tree at three commits:

- `74e0439`: evaluation seeds of the first seven scenarios, and calibration at
  50 neurons;
- `b7721e0`: calibration at 4 neurons;
- `4ca917c`: the two rate scenarios, at both sizes.

The code between `74e0439` and `b7721e0` adds simulator scenarios and a
prediction module only, and earlier simulator scenarios are bit-identical.
`4ca917c` raises the rate-family EM cap from 150 to 500 iterations. At 150, the
two-map rate fit stopped short on most rate-scenario recordings at 50 neurons.
Fits that converge stop before the cap.
