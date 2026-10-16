# Switching versus continuous change: seed-replicated held-out prediction

**Question:** can held-out prediction distinguish switching between reusable
population maps from continuous field change, and recognize when both occur?

**Answer on these simulations: yes.** Across 20 independent seeds per scenario,
a two-map gain identifies switching in every switching recording. Drift is
identified in 85–100% of drift recordings. Pure drift produces a small
spurious switching gain, which the null-calibrated margin mostly rejects.

## Design

[`notebooks/multi_map_switching_vs_drift.py`](../../../../notebooks/multi_map_switching_vs_drift.py)
simulates each scenario with `simulate_mechanism` (8 four-minute visits; train
on visits 0–3, score visits 6–7). It fits four families on the training visits:
static or drifting fields, with one or two maps (`q = 0` or `0.2`). Static
maps take the best penalized training objective over two EM starts and three
k-means initialization windows (8, 30 and 120 s). It then
scores one neuron panel given the other with
`FieldDriftReference.predict_frozen_fields`:

- fields frozen at the training mode;
- the map path marginalized exactly;
- future drift integrated by Laplace.

Targets are positions and directions supported in training. Scores are nats
per target entry, summed over both even/odd panel folds. Every recording
writes one JSON with its config, seed and commit.

Seeds are the replication unit:

- **Evaluation seeds 0–19** cover all four scenarios.
- **Calibration seeds 100–119** cover only the null scenarios. They set each
  detection margin at the 95th percentile of its contrast where that mechanism
  is absent:
  - switching margin: `drift_k2 − drift_k1`, from drift and directional learning;
  - drift margin: `drift_k2 − static_k2`, from return.

All 280 recordings fit and score every family; none failed.

## Results

Mean contrast per target entry over 20 evaluation seeds, followed by the fraction
of seeds above the calibrated margin. TP marks a true positive and FP a false
positive. Full confidence intervals are in `summary-n4.json` and `summary-n50.json`.

| Scenario | Neurons | Switching beyond drift | Switching detected | Drift beyond switching | Drift detected |
| --- | --- | --- | --- | --- | --- |
| Return (switching only) | 4 | +0.308 | 1.00 TP | −0.0002 | 0.30 FP |
| | 50 | +0.250 | 1.00 TP | −0.0002 | 0.00 FP |
| Drift only | 4 | +0.010 | 0.25 FP | +0.096 | 1.00 TP |
| | 50 | +0.010 | 0.05 FP | +0.100 | 1.00 TP |
| Directional learning | 4 | +0.002 | 0.10 FP | +0.006 | 0.85 TP |
| | 50 | +0.002 | 0.10 FP | +0.002 | 0.95 TP |
| Switching + drift | 4 | +0.299 | 1.00 TP | +0.096 | 1.00 TP |
| | 50 | +0.255 | 1.00 TP | +0.096 | 1.00 TP |

Margins: switching 0.0163 (N=4) and 0.0150 (N=50); drift 0.0002 and 0.0006
nats per entry.

## Reading

- True switching gains (0.25–0.31) are 25–30× the spurious gain under pure
  drift (about 0.010). That spurious gain is the known case of a second static
  map absorbing drift. The pooled null margin sits between them; the pure-drift
  scenario has the largest null gain, so its false-positive rate at 4 neurons
  (25%) exceeds the nominal 5%.
- Effect sizes barely change from 4 to 50 neurons. False-positive rates fall
  and directional-drift detection rises, so more neurons mainly buy specificity.
- Directional learning is the weakest signal. Its drift gain is about 0.002–0.006
  nats per entry.

## Scope

- Synthetic recordings from one generator family only.
- Fields are frozen, so field uncertainty and prediction at unvisited positions
  are not assessed. Transitions and drift directions are learned on training
  visits and then fixed.
- 20 seeds per cell: rates have binomial standard errors of about 0.05–0.1.
- No biological claim.

## Reproduce

Median 17–21 s per recording at 4 neurons and 45–71 s at 50 neurons on a laptop
CPU, with four sweeps running at once.

```
python notebooks/multi_map_switching_vs_drift.py run --seeds 0-19 --n-neurons 50
python notebooks/multi_map_switching_vs_drift.py run --seeds 100-119 --n-neurons 50 --scenarios drift,directional_learning,return
python notebooks/multi_map_switching_vs_drift.py summarize --n-neurons 50 --calibration-seeds 100-119
```

All recordings were produced at commit `9619dfc` with a clean tree.

An earlier run searched only 8 s initialization windows. At 50 neurons those
windows sometimes left two-map EM in a worse local optimum than the true
partition. The wider search changed no conclusion here: every detection rate
moved by at most one seed (0.05), and none of the effect sizes changed
materially.
