# Static single-session API completion

This is the historical implementation/smoke snapshot from commit `6187935`.
Its real-data cap selected the highest-rate units (16.7–48.2 Hz training means),
biasing the panel toward interneurons. It supplies API execution evidence and
**does not validate pyramidal/place-field map switching**. The source export
contains no cell-type labels. The corrected
[rate-screened smoke report](../rate-screened-smoke/README.md) uses the user-specified
0.1–10 Hz provisional training-rate screen with a uniform seeded cap, and labels
the resulting units as unclassified. Use the recorded historical source to
reproduce the original numbers below; the current runner uses the corrected
selection and a separate report directory.

Phase 1 now provides EM and SGD on the same exact penalized Poisson/HMM
objective, nominal BIC/AIC, training-selected multiple-start K grids, a tensor
spline difference penalty, behavior-alignment helpers, a simple population
simulator, and a read-only CA1 smoke script. The
[user guide](../../../multi-map-place-fields.md) documents shapes, examples,
segment priors and interpretation limits. The
[plan status](../../../plans/multi-map-place-fields/PLAN.md) distinguishes this
implementation from the open directional, chronic, mechanism-comparison and
unknown-repertoire phases.

The [original reference](../README.md) and
[inspection follow-up](../inspection-followup/README.md) remain historical
snapshots. Their numerical and simulation artifacts are preserved.

## Fitting and numerical checks

SGD uses the shared `SGDFittableMixin` and differentiates full-sequence marginal
HMM evidence. Its field penalty and diagonal transition prior match EM, and
final inference refreshes every state posterior. Cold starts share training-only
window clustering and EM's first weighted GLM solve. Warm starts preserve exact
zeros in probability support. An unsuccessful cold initialization restores the
previous state; an unusable optimized result clears fitted outputs.

The default optimizer on a four-neuron, 60-second fixture reaches EM's objective
within **0.1%** after 300 steps, with a strict first-to-last improvement check.
Small steps from the EM solution preserve its objective to **1e-6 relative**.
Tests compare a likelihood gradient with centered finite differences and verify
exact zero support, equal EM/SGD prior semantics, final score/evidence agreement,
and invalid-refit handling. Before adding the shared weighted initialization,
the default 300-step cold start missed the acceptance tolerance; that case is
now a permanent regression test rather than a tuned optimizer-only example.

An identified independent population fixture chooses K=2 by both BIC and
held-out prediction from K=1/2/3. Altering only held-out spikes leaves training
fields and initialization objectives unchanged. Near-tied synthetic score tables
exercise the smallest-K rule and rejection of invalid scores. BIC/AIC use
unpenalized evidence and nominal parameter counts, not the penalized history.

Behavior checks pin the source/destination-bin edge convention, correlation lag
sign, a circular-shift null on independent noise, weighted map moments, and
undefined constant-series/unoccupied-map outputs. Penalty tests independently
check affine null fields, nonzero curvature cost, coordinate-transpose symmetry
and PSD. Window clustering separates known population patterns with the declared
soft floor; intercept initialization matches responsibility-weighted mean counts.

The original moving-field simulator was captured before its trajectory helper
was extracted. The fixture call and the complete defaults both retain
**byte-identical position, spikes and true centers**. A permanent seeded guard
pins the fixture's first/last position and total spikes (155). Population
simulation checks independent Gaussian rates, identical maps, the empirical
Markov stay probability, covariate-dependent hazards and K=1's no-switch case.
Truth never enters ordinary fit initialization or model selection.

The focused numerical/simulation/package suite passes **85 tests in 21.51 s**,
including the new fitting tests and existing exact HMM, independent GLM,
invariance, graph-basis and negative-control checks. Final broad-suite results,
commands and source hashes are recorded in `checks.json`: **2,647 passed, one skip,
1,049 slow tests deselected in 396.07 s**. Mypy (52 source
modules), ruff and formatting checks pass. The historical one-minute CPU fast
suite target remains unmet; this implementation makes no speed claim from that
target. The full slow suite is outside the validation scope; the affected slow
fitting tests are included in the focused suite.

## J16 recording smoke run

Read `j1620210710_02_r1_figure04_inputs.npz` from the existing
`statespacecheck-paper` data directory. Its format-1 numeric array schema was
inspected using the paper's reader as a reference; the new script neither imports
paper code nor writes its repository. Input SHA-256 is checked before and after
the run. The paper repository's pre-existing working changes remain untouched.

```bash
uv run --no-sync python notebooks/multi_map_ca1_smoke.py \
  --input /path/to/statespacecheck-paper/data/j1620210710_02_r1_figure04_inputs.npz \
  --duration 600 --max-units 16 --seeds 0 1 2 --max-iter 50
```

The input contains 203 HPC units and 709,321 tracking samples over approximately
1,418.64 seconds. Tracking has no invalid rows or gaps above the declared 20 ms
threshold. The script takes the first **600 contiguous seconds**, bins at 20 ms,
and splits chronologically into **21,000 training / 9,000 held-out bins**.
Training rates select 50 units in [1,100] Hz; the explicit smoke cap keeps the
16 highest training-rate units. Unit identities and exclusions are saved.
Nothing is joined across tracking gaps, and unit selection sees no future spikes.
The script cannot recover invalid-tracking flags removed before the input export.

Cubic splines use six interior knots per coordinate and 81 columns. Knots come
from training positions; the common frame uses recorded track geometry plus a
30 cm margin, expanded only by training observations. The penalty is
`0.1*I + 0.5*second_difference_tensor_penalty`. Each K uses three training-only
starts; the best training objective supplies that K's model. Every held-out
segment restarts from its fitted training initial prior.

| K | Nominal BIC | Held-out log likelihood (total nats) | Selected fit converged | Recorded history length |
| ---: | ---: | ---: | --- | ---: |
| 1 | 664,034.277 | −135,414.372 | Yes | 5 |
| 2 | 638,452.606 | −126,883.804 | Yes | 14 |
| 3 | 646,092.171 | −125,590.072 | No | 51 |

**BIC selects K=2; held-out prediction selects K=3.** The selected K=3 fit reaches
its 50-iteration EM budget and remains explicitly flagged as unconverged. The
history can include one final synchronized E-step, hence 51 entries. These
differences are useful smoke diagnostics, not ground truth for the biological
map count. All returned scores are finite; no failed or inconvenient K is removed.

The final-source nine-fit grid takes approximately **206 s**, with approximately
**1,202 MiB** process peak host RSS, including compilation. Compilation is not
separated in this end-to-end measurement; other CPU validation work can affect
the timing. Device is CPU with float64. This is a 16-unit single-recording check,
not a chronic-population or GPU qualification.

`real_data_smoke.json` records exact results, convergence, occupancy, runtime,
input/source hashes, all settings, exclusions and destination-aligned speed
summaries. The script saves these plots in gitignored
`output/multi-map-place-fields/phase-1-completion/`:

- `multi_map_ca1_switch_vs_speed.png`: conditional edge-switch probability and
  head speed over the first five training minutes.
- `multi_map_ca1_rate_maps.png`: plug-in fields per selected map for the six
  highest training-rate units.

The plots and behavior summaries are descriptive. State smoothing uses future
training observations; the held-out score is sequential. Selecting K and reporting
its score on the same held-out portion supplies no unbiased final test.
Unvisited spline locations have no calibrated field posterior. Rapid state usage
can reflect omitted directionality, drift, local changes or nuisance variables.
The four-scenario reference's unresolved mechanism distinction still stands.
