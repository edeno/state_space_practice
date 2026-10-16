# Switching versus continuous change: seed-replicated held-out prediction

**Question:** can held-out prediction distinguish switching between reusable
population maps from continuous field change, and recognize when both occur?

**Answer on these simulations: yes, as long as a shared population-rate
alternative is included.**

- Across 20 independent seeds per scenario, switching is detected in every
  switching recording, and drift in 90–100% of drift recordings.
- Without a population-rate family, shared rate changes were mistaken for
  switching in 60–100% of recordings. With it, they are mistaken in 5–10%.
- At 50 neurons, cell-by-cell field changes produce no false switching calls.
  At 4 neurons they still do, in 45–60% of recordings.
- The drift and rate calls are less specific than the switching call. Drift
  is also called in 15–45% of recordings with cell-by-cell field changes, and
  rate in 10–70% of them.

## Design

[`notebooks/multi_map_switching_vs_drift.py`](../../../../notebooks/multi_map_switching_vs_drift.py)
simulates each scenario with `simulate_mechanism` (8 four-minute visits; train
on visits 0–3, score visits 6–7). It fits six families on the training visits,
each with one or two maps:

- **static** fields;
- **drift**: fields drifting along shared spatial and directional deformation
  directions (`FieldDriftReference`, `q = 0.2`);
- **rate**: static fields plus a shared population log-rate
  (`GainGridReference`). The log-rate is an Ornstein–Uhlenbeck process with time
  scale 3 s and SD 0.6, the library defaults set before these runs. It is
  summed exactly on a 64-point grid jointly with the map chain, and fields are
  refit with it by EM.

Static maps take the best penalized training objective over two EM starts and
three k-means initialization windows (8, 30 and 120 s). Each query visit scores
one neuron panel given the other:

- fields frozen at the training mode;
- the map path (and the rate path) marginalized exactly;
- future drift integrated by Laplace.

Targets are positions and directions supported in training. Scores are nats
per target entry, summed over both even/odd panel folds. Every recording
writes one JSON with its config, seed and commit.

Each mechanism is detected when the best family **with** it beats the best
family **without** it by more than a margin:

| Mechanism | With | Without | Margin set on |
| --- | --- | --- | --- |
| Switching | any two-map family | any one-map family | drift, directional learning |
| Drift | drift, one or two maps | static or rate | return |
| Rate | rate, one or two maps | static or drift | return, drift, directional learning |

Seeds are the replication unit:

- **Evaluation seeds 0–19** cover all eight scenarios.
- **Calibration seeds 100–119** cover the three null scenarios. Each margin is
  the 95th percentile of its contrast over the calibration recordings where
  that mechanism is absent, floored at zero, so a family is never detected
  without predicting better.

The four scenarios with no population map state are never used for margins:

- `local_independent`: each neuron's field turns on and off by visit on its own
  persistent random schedule;
- `local_grouped`: the same, with neurons in small groups;
- `gain`: the population rate changes from visit to visit;
- `shared_noise`: the population rate fluctuates within visits.

All 440 recordings fit and score every family to convergence.

## Results

Mean contrast per target entry over 20 evaluation seeds, followed by the fraction
of seeds above the calibrated margin. TP marks a true positive and FP a false
positive. Full confidence intervals and the best family per seed are in
`summary-n4.json` and `summary-n50.json`.

| Scenario | Neurons | Switching | Switching detected | Drift | Drift detected | Rate | Rate detected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Return (switching only) | 4 | +0.262 | 1.00 TP | −0.000 | 0.30 FP | −0.016 | 0.00 FP |
| | 50 | +0.248 | 1.00 TP | −0.000 | 0.00 FP | −0.005 | 0.00 FP |
| Drift only | 4 | +0.010 | 0.25 FP | +0.086 | 1.00 TP | −0.101 | 0.00 FP |
| | 50 | +0.010 | 0.05 FP | +0.100 | 1.00 TP | −0.104 | 0.00 FP |
| Directional learning | 4 | +0.003 | 0.10 FP | +0.007 | 0.90 TP | −0.019 | 0.00 FP |
| | 50 | +0.002 | 0.10 FP | +0.004 | 0.95 TP | −0.008 | 0.00 FP |
| Switching + drift | 4 | +0.273 | 1.00 TP | +0.090 | 1.00 TP | −0.102 | 0.00 FP |
| | 50 | +0.255 | 1.00 TP | +0.096 | 1.00 TP | −0.101 | 0.00 FP |
| Local, independent | 4 | +0.033 | 0.60 FP | −0.040 | 0.30 FP | +0.030 | 0.70 FP |
| | 50 | −0.014 | 0.00 FP | +0.001 | 0.45 FP | −0.007 | 0.10 FP |
| Local, grouped | 4 | +0.024 | 0.45 FP | −0.059 | 0.15 FP | +0.054 | 0.70 FP |
| | 50 | −0.010 | 0.00 FP | −0.001 | 0.30 FP | −0.002 | 0.40 FP |
| Rate per visit | 4 | +0.003 | 0.05 FP | −0.042 | 0.25 FP | +0.036 | 0.60 TP |
| | 50 | +0.008 | 0.10 FP | −0.057 | 0.00 FP | +0.056 | 1.00 TP |
| Rate within visits | 4 | +0.009 | 0.10 FP | −0.097 | 0.00 FP | +0.095 | 1.00 TP |
| | 50 | +0.011 | 0.10 FP | −0.127 | 0.00 FP | +0.127 | 1.00 TP |

Margins in nats per entry, at 4 / 50 neurons:

- switching: 0.0163 / 0.0150;
- drift: 0.0002 / 0.0006;
- rate: 0 / 0 (unfloored 95th percentiles −0.0099 / −0.0052).

## Reading

- **Switching is the most specific call.**
  - At 50 neurons, true switching gains (0.25) are about 23× the largest
    spurious gain, 0.011 under within-visit rate fluctuation.
  - Pure drift leaves the known spurious gain of about 0.010, from a second
    static map absorbing drift. It sets the margin. Its false-positive rate at
    4 neurons (25%) exceeds the nominal 5%, because the margin pools drift with
    directional learning, which has a smaller null gain.
- **A rate family is required.** Before it was added, the switching contrast was
  `drift_k2 − drift_k1`, and the local scenarios used a periodic schedule that
  repeated patterns across visits. Switching was then called in rate scenarios
  in 60% (per visit) and 100% (within visits) of recordings at both sizes. A
  two-map model explains a population rate change as a map change. With the
  rate families, the best family on those scenarios is a rate model in 60–100%
  of seeds, and false switching calls fall to 5–10%.
- **Local field changes mimic switching only at small N.** At 4 neurons, a
  two-map model can fit a few cells turning on and off (switching gain
  0.024–0.033). At 50 neurons the independent on/off patterns cannot be
  captured by two population maps, and the switching gain turns negative.
- **The drift and rate calls are not specific to their mechanisms.**
  - The drift margin (0.0002–0.0006) is set on return recordings, where drift
    gains are almost exactly zero. Local field changes give the drift family a
    small advantage that crosses it in 15–45% of seeds.
  - The rate family's null contrasts are negative: on recordings without a
    rate change it predicts slightly worse than the best alternative. Its
    unfloored 95th percentile is therefore below zero, and would call rate in
    40% of pure returns at 50 neurons. The zero floor removes those calls.
  - Rate is still called in 10–70% of local scenarios. Cell-by-cell changes
    partly look like a population rate change, and the rate family can beat
    the alternatives there by a small amount in some seeds.
  - The floor costs sensitivity at 4 neurons: per-visit rate changes are
    detected in 60% of recordings, against 85% without it.
- **The core scenarios are unaffected.** Detection rates on the four original
  scenarios match the earlier four-family run within one seed (0.05).

## Scope

- Synthetic recordings from one generator family only.
- Fields are frozen, so field uncertainty and prediction at unvisited positions
  are not assessed here; see the
  [unvisited-position results](../unvisited-positions/README.md).
- Transitions, drift directions and rate hyperparameters are learned or set on
  training visits and then fixed. The rate time scale and SD are hand-set.
  Rate and drift are never combined in one family.
- The drift family moves the whole population along shared deformation
  directions; independent per-cell drift is not an alternative here.
- 20 seeds per cell: rates have binomial standard errors of about 0.05–0.1.
- No biological claim.

## Reproduce

Median 28–55 s per recording at 4 neurons and 94–232 s at 50 neurons on a laptop
CPU, with up to eight sweeps running at once. The shared-rate scenarios are
slowest.

```
python notebooks/multi_map_switching_vs_drift.py run --seeds 0-19 --n-neurons 50
python notebooks/multi_map_switching_vs_drift.py run --seeds 100-119 --n-neurons 50 --scenarios drift,directional_learning,return
python notebooks/multi_map_switching_vs_drift.py summarize --n-neurons 50 --calibration-seeds 100-119
```

Recordings were produced with a clean tree at three commits:

- `74e0439`: evaluation seeds of the first six scenarios, and calibration at 50
  neurons;
- `b7721e0`: calibration at 4 neurons;
- `4ca917c`: the two rate scenarios, at both sizes.

The code between `74e0439` and `b7721e0` adds simulator scenarios and a
prediction module only. All 22 earlier simulator scenarios were verified
bit-identical, so the existing scenarios are unaffected. `4ca917c` raises the
rate-family EM cap from 150 to 500 iterations. At 150, the two-map rate fit
stopped short on 25 of the 40 rate-scenario recordings at 50 neurons. A traced
fit rose monotonically and converged at 180 iterations, with held-out scores
within 5e-5 nats per entry of the 150-iteration fit. Fits that converge stop
before the cap.

An earlier run searched only 8 s initialization windows. At 50 neurons those
windows sometimes left two-map EM in a worse local optimum than the true
partition. The wider search changed no conclusion: every detection rate moved by
at most one seed (0.05), and none of the effect sizes changed materially.
