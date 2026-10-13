# Stationary fields and restricted J16 route pilot

**2026-10-13:** stationary position coding remains in the spatial likelihood.
`MovementConditionDesign` extends the bidirectional adapter with an explicit
stationary spatial contrast, without modifying the static-map solver or the existing
two-direction API. See the [guide](../../../multi-map-place-fields.md#retaining-stationary-position-coding),
[runner](../../../../notebooks/multi_map_stationary_ca1_smoke.py),
[numeric report](real_data.json) and [check evidence](checks.json).
The implementation/numerical-test checkpoint is `5f3baff` on
`feature/multi-map-place-fields-reference`.

The observation model is `[Z,dZ,I_stationary Z]`, with weights `[a,u,v]`:
moving rates are `exp(Z@(a-u))` and `exp(Z@(a+u))`; stationary rates are
`exp(Z@(a+v))`. Each contrast can change spatial shape as well as amplitude and
has its own proper Gaussian penalty. Stationarity is an observed condition 0;
unknown tracking remains invalid. Setting `v=0` pools its field toward the shared
log-rate midpoint while retaining stationary counts. The spatial-only comparison
also includes every stationary observation.

## Recording and shared observations

The numeric J16 Figure-4 export in `statespacecheck-paper` is read without importing
paper code. Input SHA256 is
`60383b394b597e2900545548ecac7c53a8601038ace9dbeb42d7f9a5fe1c93b3`.
The runner checks the input hash, paper working-tree status and Git index hash
before/after; status uses `--no-optional-locks`. The paper's preexisting changes
remain untouched. All outputs belong to this repository.

The geometry-declared simple route is **4→8→5**, edges 4/5, length **111.90 cm**.
The longest continuous occupancy interval, chosen from tracking alone, begins
1064.72 seconds into the export and lasts **353.92 seconds**. No separate visits
are concatenated. A route-wide analysis can include repeated travel and pauses;
the earlier moving-only interval screen unnecessarily broke that sequence at stops.
This restricted route pilot does not require Phase 2 multi-sequence integration.

Each current head position is projected onto the oriented route edge. Terminal
head offsets are retained for motion estimates; the spline frame uses a declared
30 cm geometric head-tracking margin. At 20 ms bins, position is sampled from the
latest available export timestamp, without interpolation from a future sample.
Current/previous route-coordinate differences define observed movement: absolute
route speed below **2 cm/s** is stationary; other bins have travel sign±1. One startup
bin establishes the previous sample and is excluded identically in all arms.

The export's LED positions were smoothed and upsampled upstream, and NaN tracking
rows were removed before export. These transforms are recorded in the paper loader.
Our classification is causal relative to supplied timestamps, but raw-tracking
prospective availability and removed quality flags cannot be established from this
NPZ. This is a **retrospective conditional pilot**. Low route progress is the
declared condition; it is not head direction or a claim of complete bodily immobility.

There are **17,695 bins** and **16 uniformly sampled units**. The provisional
**0.1–10 Hz** screen uses only the half-open training interval: a spike at the first
validation edge never enters training rates or unit selection. Seed0 selects
IDs **0,1,15,25,43,48,72,86,87,102,103,119,138,156,179,194** from 58 eligible units;
training rates span **0.118–5.595Hz**. Units remain unclassified without waveform or
cell-type annotations. This route/interval/panel differs from the historical 600 s
smoke; its absolute scores and switching rates are not directly comparable.

| Split | Bins | Toward4 | Toward5 | Stationary |
| --- | ---: | ---: | ---: | ---: |
| Training | 10,617 | 3,188 | 3,124 | 4,305 |
| Validation | 3,539 | 987 | 1,088 | 1,464 |
| Untouched test | 3,539 | 1,230 | 1,248 | 1,061 |

All **6,830 stationary bins (136.6 s, 38.6% of observations)** retain their spikes,
spatial fields and within-sequence transitions.

## Fixed comparison and outcomes

All arms share observations, neuron order, geometry frame, chronological 60/20/20
boundaries and an eight-column constant-spanning cubic spline. Knots follow recorded
geometry rather than future positions. The spatial penalty is
`0.1*I+0.5*D2.T@D2`; directional and stationary blocks are each four times it.
These reference penalties are declared before this pilot; test scores did not tune
them. This is not a full regularization search.

Three emission competitors are fitted at K=1/2/3:

- **Spatial:** one spatial field per map, including stationary bins (8 columns).
- **Directional/shared-stationary:** directional fields, with stationary rates
  constrained to the shared log-rate field (`v=0`, 16 columns). Zero is explicitly
  known stationarity here, never an unknown direction or marginalized rate average.
- **Directional/stationary:** separate partially pooled stationary spatial contrast
  (24 columns). Each condition shares the same K population maps.

K=1 has one deterministic fit; K=2/3 use seeds 0,1,2, selected solely by training
MAP objective. Each fit has a 50-iteration budget, tolerance 1e-6 and 200-bin
initialization windows. The transition pseudocount stays **zero**. Previous filtered
probabilities propagate through the learned transition at both split boundaries.
K uses validation evidence with a 1 nat smallest-K tolerance; the test segment never
selects a start or K. Conditional count scores are proper HMM predictive mixtures,
not Poisson scores evaluated at an averaged rate.

All arms select **K=3**, the upper boundary of the tested grid. This does not
identify three biological maps. The following are their selected-model results:

| Arm | Validation log likelihood(nats) | Test nats/entry | Training Viterbi switches/s | Median interior dwell(s) |
| --- | ---: | ---: | ---: | ---: |
| Spatial | −6453.110 | **−0.151029** | 1.135 | 0.41 |
| Directional/shared-stationary | −6440.324 | −0.151240 | 0.885 | 0.60 |
| Directional/stationary | **−6412.073** | −0.152093 | 0.852 | 0.65 |

**The explicit stationary contrast improves validation but does not improve the
selected model's untouched test prediction.** Switching slows modestly, and additional
states remain. These outcomes are retained; persistence and model settings were not
changed to make switching look slower. Nominal BIC favors K=3 in the spatial arm,
K=2 in the restricted directional arm and K=1 in the full stationary arm. Its
parameter count ignores shrinkage and does not establish map-count uncertainty.

At fixed K=1, allowing `v` improves the stationary-only conditional test score from
−0.122948 to −0.120422 nats/entry, but overall score is slightly worse (−0.162286 to
−0.162313) because moving predictions change too. Every K/condition score is retained
in the numeric report. Conditional scores select contributions from the continuous
forward sequence; stationary bins are not concatenated into a new HMM sequence.

All 21 initialization attempts remain recorded. One restricted-directional K=3 start
hits the iteration limit; every selected fit converges. The final nine-model grid
including generation/scoring/saved artifacts takes about **41 s** on CPU float64,
with approximately **1.44 GiB** process peak RSS including compilation. Full timing,
dimensions, failures, convergence, transitions and fitted artifacts are in the report.

## Support and interpretation

Support uses training data only, separately for each position×condition×neuron×map.
Qualification requires ≥1 confident second and ≥2 observed behavioral visits at
map probability≥0.8. The visit rule uses endpoint bands at 15%/85% of route length:
an ID advances only after departure from a newly reached opposite endpoint. Stops,
brief sign jitter and reentries at the same endpoint do not produce new visits.
Initial/final epochs may be partial; IDs describe observed epochs rather than map
changes or supplied independent HMM sequences.

K=1 directly qualifies seven stationary grid points, with moving coverage at 20/21
points, out of 41 grid points spanning the full physical frame. Stationary observations
cannot qualify a moving direction, and moving visits cannot qualify stationarity.
Every fit saves weighted/confident seconds, observed visit counts, support, fitted
condition-specific rates and log contrasts. Exact-exclusive and practical
condition-confounding (≥95% confident exposure in one condition) are reported.
Lack of that flag does not establish map identity or field identifiability.

For the selected full K=3 model, the mean test posterior mass on training-unsupported
position/condition/map combinations is **39.9% toward4, 48.6% toward5 and 17.5%
stationary**. This descriptive diagnostic conditions on fitted fields and smoothed
test state probabilities; it supplies no calibrated field uncertainty. Unsupported
finite rate predictions remain prior- and basis-dependent. Changes in gain, drift,
head direction, field flexibility and model misspecification remain possible reasons
for additional states and require the later scientific comparison.

![Stationary observations retained, fitted state confidence and condition-specific fields with unsupported points](stationary-j16-pilot.svg)

The plotted K=1 unit is source ID0. Crosses mark unsupported training conditions;
the rate panel shows the observed training coordinate range. Full-frame rates,
including unvisited margins where this example predicts more than 200 Hz, remain
in the saved artifact. The proper prior does not calibrate such extrapolation.
The state panel is conditional training probability, not a switch count or field
posterior. A PNG preview and large numeric NPZ files stay in gitignored output/.
The report records paths, hashes and sizes for observed inputs and every fitted model.

## Verification and reproduction

The affected suite passes **121 tests in 36.81 s**, including slow fitting cases.
The repository-wide fast suite passes **2,668 tests**, with one skip and 1,064 slow
tests deselected, in **190.90 s**. Mypy checks 54 source modules; lint and formatting
checks pass (187 formatted files). Repository-wide speed is tracked separately under
the prior user-approved acceptance rule. The original static/bidirectional model
source is byte-identical to the preceding completed feature-branch checkpoint.

Focused checks include explicit three-condition algebra, separate penalties, full
spatial parity with zero contrasts, moving-only bidirectional parity, direction
relabelling, genuine stationary likelihood contributions, pause/quality/gap validity,
condition-specific support, an independent SciPy penalized GLM and matched-model
stationary field recovery. Route preprocessing checks preserve physical orientation,
head offsets, actual gaps and behavioral visit separation. Exact validation-edge
spikes cannot alter the training-rate screen. An independent likelihood-mixture
control verifies per-bin predictive scores sum to the sequence evidence.

```bash
UV_CACHE_DIR=/private/tmp/ssp-uv-cache LOKY_MAX_CPU_COUNT=8 \
MPLCONFIGDIR=/private/tmp/ssp-mpl \
uv run --no-sync python notebooks/multi_map_stationary_ca1_smoke.py \
  --input /path/to/statespacecheck-paper/data/j1620210710_02_r1_figure04_inputs.npz

uv run --no-sync pytest src/state_space_practice/tests/test_movement_condition.py \
  src/state_space_practice/tests/test_stationary_ca1_smoke.py
```

The [plan](../../../plans/multi-map-place-fields/PLAN.md) records this stationary
follow-up to Phase 1a. The original bidirectional/static-model definitions remain
unchanged. Multiple disjoint visits, neuron masks and streamed chronic execution
remain Phase 2; unrestricted heading, drift/gain competitors and field uncertainty
remain Phase 3. The real-data result is a smoke/pilot, not a biological recurrence claim.
