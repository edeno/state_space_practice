# Prediction at untrained positions: seed-replicated calibration

**Question:** when the animal enters part of the track it never visited in
training, are the model's predictive intervals for spike counts calibrated?
Does their width grow with distance from the trained region? With two maps, is
the active map still identified there?

**Answer on these simulations: partly.**

- **Close to training, yes.** Within 10 cm of the trained region, 90% intervals
  cover 0.89–0.90 of passes.
- **Farther away, the intervals are too narrow.** Coverage falls to 0.82–0.86 at
  more than 25 cm. The misses are mostly upper-tail: fields appear where the
  Gaussian field prior gives too little probability to a high rate.
- **Uncertainty grows with distance, as it should.** Predictions that integrate
  over field uncertainty beat fixed best-estimate fields by 0.4–0.97 nats per
  pass far away.
- **Map identification carries into new territory at 50 neurons.** At 4 neurons,
  some query visits are assigned to the wrong map with near-certainty.

## Design

[`notebooks/multi_map_unvisited_positions.py`](../../../../notebooks/multi_map_unvisited_positions.py)
simulates two scenarios with `simulate_mechanism` (8 four-minute visits on a
120 cm ring):

- `sparse_coverage`: one map.
- `sparse_coverage_return`: two maps that alternate by visit. Three quarters of
  neurons remap.

Fields follow measured hippocampal statistics:

- Each neuron has a lasting field propensity, Gamma(1, 1) fields per map, shared
  across maps.
- Field counts are Poisson, centers are uniform, and fields are 14 cm wide.
- Peak rates are lognormal, with median 8 Hz and log-scale 0.6, over a 0.15 Hz
  baseline.
- Many neurons have no field in a given stretch of track; a few have several.

Training visits 0–3 cover only the first half of the ring, sectors 0–7
(0–60 cm). Visits 4–7 cover the whole ring and are scored.

One map (or two) is fit on the training visits:

- design: a 16-bump ring basis with heading interactions (65 columns);
- hand-set penalty 0.5 × (identity + ring Laplacian);
- the best of two EM starts and three initialization windows.

Each scored visit predicts one neuron panel's counts given the other panel's map
posterior, summed over both even/odd folds.

Fields are integrated over a Laplace posterior with
[`field_posterior`](../../../../src/state_space_practice/multi_map_pointwise_prediction.py)
and `pointwise_predictive` (Gauss–Hermite). The comparison is the plug-in
prediction at the field mode. Two priors are compared:

- **hand-set:** the fitting penalty, used as a prior;
- **learned:** each neuron's mean log rate left unpenalized
  (`mean_level_precision`). One field-shape spread for the whole population is
  chosen by summed Laplace evidence over 16 scales from 0.25 to 8
  (`population_prior_scale`).

The scoring rules:

- **Unit.** A pass is a run of consecutive bins in one 7.5 cm sector and one
  travel condition (four heading quadrants or stationary). Counts are summed over
  the run. Single-bin scores, at about one count per bin, have less power and are
  in the JSON.
- **Calibration** is the share of randomized PIT values inside the central 90%.
  `below_5` and `above_95` split the misses by tail; each is 0.05 when
  calibrated.
- **Distance bands**, from the nearest trained sector: trained, near (0–10 cm),
  middle (10–25 cm), far (more than 25 cm).
- **Map identification** compares the conditioning panel's smoothed map
  posterior with the true map, after aligning labels on the training visits.

Seeds 0–19 per scenario, at 4 and 50 neurons. Means and 95% t-intervals across
seeds are in `summary-n4.json` and `summary-n50.json`. All 80 recordings
completed.

## Results

Per-pass 90% interval coverage (target 0.90). Upper-tail misses (`above_95`,
target 0.05) are in parentheses.

| Neurons | Scenario | Prior | Trained | Near | Middle | Far |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | one map | hand-set | 0.90 (0.05) | 0.90 (0.05) | 0.84 (0.11) | 0.81 (0.13) |
| | | learned | 0.90 (0.05) | 0.90 (0.06) | 0.87 (0.08) | 0.86 (0.09) |
| | two maps | hand-set | 0.90 (0.05) | 0.89 (0.06) | 0.84 (0.11) | 0.81 (0.13) |
| | | learned | 0.89 (0.06) | 0.89 (0.07) | 0.86 (0.09) | 0.85 (0.10) |
| 50 | one map | hand-set | 0.90 (0.05) | 0.89 (0.06) | 0.83 (0.12) | 0.80 (0.15) |
| | | learned | 0.90 (0.05) | 0.89 (0.06) | 0.85 (0.10) | 0.83 (0.11) |
| | two maps | hand-set | 0.90 (0.05) | 0.89 (0.06) | 0.83 (0.12) | 0.80 (0.15) |
| | | learned | 0.90 (0.05) | 0.89 (0.06) | 0.85 (0.10) | 0.82 (0.11) |

At 50 neurons, across-seed 95% half-widths are 0.001 at trained positions and
0.01–0.02 far away. Lower-tail misses stay at 0.05–0.06 in every cell.

- **Plug-in fields are worse.** Coverage with fields fixed at the mode is
  0.77–0.81 far away.
- **Integrating helps more with distance.** The mean log-score gain over the
  plug-in is 0.00 at trained positions, 0.02–0.08 near, 0.25–0.76 middle and
  0.41–0.97 far (nats per pass).
- **The predictive log-rate SD rises with distance:** about 0.2–0.3 trained,
  0.5 near, and 0.7–0.8 middle and far.
- **The learned spread is close to the hand-set prior.** Its scale is 1.11 (4
  neurons) and 1.22–1.26 (50 neurons), against 1.41 for the hand-set prior. All
  20 two-map seeds at 50 neurons chose the same grid point (1.26); grid points
  are a factor of 1.26 apart.

Map identification (two maps), as accuracy / mean confidence:

| Neurons | Trained | Near | Middle | Far |
| --- | --- | --- | --- | --- |
| 4 | 0.91 / 0.98 | 0.91 / 0.98 | 0.91 / 0.98 | 0.91 / 0.98 |
| 50 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

## Reading

- **Calibration holds where training data reach and degrades with distance.**
  Near the trained region, the field posterior is still informed by
  neighboring basis bumps. Far away, it reverts to the prior.
- **The far-band miss is a prior-shape problem, not a width problem.** The
  lower tail stays calibrated; the upper tail is missed two to three times too
  often. Real fields, and these simulated ones, are sparse and heavy-tailed: a
  neuron usually has no field at a new spot, but sometimes has a strong one. A
  Gaussian on the log rate, matched to the typical spread, puts too little mass
  on the strong ones. A wider Gaussian would cover them only by being far too
  wide everywhere else. The evidence-chosen spread is close to the hand-set one.
- **The learned prior helps mainly through the mean level.** Each neuron's
  average rate carries over to new territory instead of being pulled toward a
  fixed default. That brings far-band coverage from 0.80–0.81 up to 0.82–0.86.
  The gain is larger at 4 neurons.
- **Map identity is set at the visit level.** The conditioning posterior is
  smoothed over the whole visit with sticky transitions. A visit's map is
  therefore decided mostly at trained positions and carried into new territory,
  so accuracy does not depend on distance.
- **At 4 neurons this is overconfident.** In 5 of 20 two-map recordings, one of
  the four query visits is assigned to the wrong map with confidence near 1
  (accuracy 0.75, confidence 1.0). One more recording has accuracy 0.63 at
  confidence 0.84.

## Scope

- Synthetic recordings from one generator family. Fields in new territory are
  drawn from the same distribution as in trained territory, so a population
  prior can in principle be learned from training fields.
- A return re-expresses the identical earlier map. New fields that form during
  the scored visits are not modeled; the first passes are scored with the
  training prior.
- The Gaussian (Laplace) field posterior is the only approximation tested.
  Heavy-tailed or spike-and-slab priors are not tried.
- 20 seeds per cell. No biological claim.

## Reproduce

Median 12–15 s per recording at 4 neurons and 104–155 s at 50 neurons on a
laptop CPU, with up to six sweeps running at once.

```
python notebooks/multi_map_unvisited_positions.py run --seeds 0-19 --n-neurons 50
python notebooks/multi_map_unvisited_positions.py summarize --seeds 0-19 --n-neurons 50
```

All 4-neuron recordings, and 28 of the 40 at 50 neurons, were produced at
`b7721e0` with a Newton cap of 1000. One field fit at the weakest candidate
prior hit that cap. The remaining 12 at 50 neurons were run at `e8f2747` with a
cap of 5000. Fits that converge stop before the cap, so the cap does not change
completed recordings.
