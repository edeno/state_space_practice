# CA1 smoke with a provisional rate screen

The original smoke kept the 16 highest training-rate units, with means of
16.7–48.2 Hz. That choice biased the sample toward interneurons and did not
provide an appropriate place-field map validation panel. The user specified
a replacement **0.1–10 Hz training-rate screen**. The numeric export contains
no waveform/cell-type annotations, so the selected cells remain explicitly
**unclassified**. This rate screen is a provisional selection rule, not
pyramidal-cell or place-cell identification.

The current script uniformly samples a capped panel without replacement using
a fixed, independent unit-selection seed. Unit IDs then retain source order;
neurons are not ranked by firing rate. The historical
[completion smoke](../phase-1-completion/README.md) and its original numeric
artifacts are preserved. This correction changes unit selection and diagnostics,
while retaining the model, penalty, time interval, split and fitting budget.

```bash
uv run --no-sync python notebooks/multi_map_ca1_smoke.py \
  --input /path/to/statespacecheck-paper/data/j1620210710_02_r1_figure04_inputs.npz \
  --duration 600 --max-units 16 --min-rate 0.1 --max-rate 10 \
  --unit-selection-seed 0 --seeds 0 1 2 --max-iter 50
```

The original file in `statespacecheck-paper` is read only. Its SHA-256 is checked
before and after the run; the paper repository's existing working changes remain
untouched. Outputs use a separate directory so the historical smoke is not
overwritten. The runner defaults to this screen and uniform cap; the recorded
comparison explicitly uses 16 units to match the previous smoke's unit count.

## Selected population and fixed settings

There are 203 exported units. Training rates exclude 101 below 0.1 Hz and 19
above 10 Hz, leaving **83 eligible units**. Unit-selection seed 0 samples these
16 IDs uniformly: 1, 9, 14, 33, 48, 51, 79, 86, 94, 111, 113, 132, 138, 140,
165, 184. Their actual training mean rates span **0.102–3.752 Hz**. Exact rates,
IDs, exclusions and the seed are recorded in `real_data_smoke.json`.

As before, the recording interval is the first contiguous 600 seconds, at 20 ms
bins: **21,000 training / 9,000 held-out bins**. All tracking samples are finite
and no interval is concatenated across gaps. The 81-column cubic spline design
uses training-only knots and the recorded geometry frame, with the unchanged
`0.1*I + 0.5*second_difference_tensor_penalty`. K=1/2/3 each use three starts,
selected solely by training objective. Held-out segments restart from their
fitted initial prior. **The transition pseudocount remains zero**; persistence
was not increased to make the switching look slower.

## Results

| K | Nominal BIC | Held-out log likelihood, total nats | Chosen start converged | History length |
| ---: | ---: | ---: | --- | ---: |
| 1 | 75,589.327 | −14,894.273 | Yes | 3 |
| 2 | 85,530.287 | −13,919.108 | Yes | 15 |
| 3 | 97,768.068 | −13,790.351 | Yes | 24 |

**BIC selects K=1; held-out prediction selects K=3.** Scores compare K within
this new panel. Absolute likelihoods from the high-rate panel describe different
neural observations and are not directly comparable. The BIC/prediction
disagreement and fixed K≤3 search do not establish the biological map count.

The report now includes learned transition matrices, posterior expected switch
counts, most-likely-path (Viterbi) switch counts, and path dwell summaries for
every K. They distinguish a probabilistic edge-switch plot from path changes:

| K | Posterior expected switches/s | Viterbi switches/s | Median interior path dwell | Interior runs ≤100 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | Undefined | Undefined |
| 2 | 0.834 | 0.438 | 1.26 s | 8.74% |
| 3 | 0.761 | 0.495 | 1.10 s | 11.11% |

First/last runs are censored and excluded from dwell summaries. K=1 has no
observed switch or interior run; its absorbing-chain dwell is unbounded, recorded
as a flagged JSON null rather than a fabricated finite duration.
For K=2, learned diagonal probabilities are 0.988 and 0.973, with geometric
mean dwells of 1.65/0.74 seconds. K=3 diagonals are 0.992, 0.975 and 0.962,
with geometric means of 2.63/0.80/0.52 seconds. These chain expectations differ
from empirical Viterbi run medians.

The original high-rate panel had **11.55/16.23 Viterbi switches per second**
for K=2/3, with median interior dwells of **60/40 ms**. The new panel produces
substantially slower fitted switching at the same model settings. Changing
unit identities and spike information changes the inference; this is evidence
of selection sensitivity, not proof that cell type alone explains the difference.
Short runs remain, and no field-change/gain/direction competitor was fitted here.

The final nine-fit grid takes approximately **96.85 s**, with **1,217.5 MiB**
peak host RSS including compilation. CPU float64, one recording, 16 sampled
units; no chronic/GPU qualification is implied. Rate/switch plots live under
gitignored `output/multi-map-place-fields/rate-screened-smoke/`. The rate-map
panels show six source unit IDs from the sampled panel.

## Verification and interpretation

The focused smoke/API suite passes **19 tests in 8.94 s**, including actual
small fitting cases. New tests exclude the high-rate units, demonstrate that
the cap does not merely keep the largest qualifying rates, preserve seeded
selection/source ordering, and verify no selection leakage from future spikes.
A known-parameter HMM checks posterior switch counts, path changes, censored
run handling and implied dwell against independent expected values. Ruff,
formatting, provenance and whitespace checks are recorded in `checks.json`.
Library inference code was unchanged; the earlier broad suite remains the
historical Phase-1 regression evidence.

This is a descriptive API smoke, with K selected and evaluated on the same
held-out segment. It has no map-state truth, cell-type labels, independently
identified place cells, or calibrated field posterior. Direction, speed,
population gain, continuous drift and local changes remain plausible alternatives
to reusable-map switching. The [plan](../../../plans/multi-map-place-fields/PLAN.md)
keeps their comparison and biological interpretation as open work.
