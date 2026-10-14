# Full Phase 3 protocol, version 3

This replaces no historical study. The v2 bounded report and all development
failures remain retained. The code, configuration manifests and source inventories
are frozen separately for the scale and small-reference stages before evaluation.

## Information and targets

Measured geometry, registered IDs/quality, known behavior, counts, masks and real
visit boundaries are supplied to fitters. Generator fields/states/choice
probabilities are evaluator-only. Training transformations and local field
supports/groups use early visits. Ordinary mechanisms use visits 0–3 for training,
4 for validation and 5–6 for final prediction. Full barrier cycles use 0–5, 6–7 and
8–11. Behavioral trials renew cell-specific patterns without resetting the context
chain. Missing position contexts cannot create an observed field or Gamma birth.

Every core arm predicts the same registered B entries conditional on all observed
A entries. The domain is frozen from the selected training K=2 reference: exact
physical bin × travel/stationary condition × geometry × measured route × phase ×
speed × cell, with at least one second and two independent visits in every map,
using confidence ≥0.8. B masks restrict targets only. Both complementary neuron
folds are reported. Pooled first-visit/scale diagnostics are labelled separately.
A selected K=3 scientific interpretation additionally needs support/separation
for all three maps. Zero overlap is an abstention, not a reweighted comparison.

## Model and numerical budgets

The static grid is K=1,2,3 × precision multipliers .5,2 × starts 0,1, with at most
60 EM iterations. Initialization windows contain at least B+2 rows. The static
validation winner supplies a common warm start/field precision to the associated
analysis references. Final scores never choose a replacement winner.

Comparators include static nondirectional/directional, visit-fixed and visit-initial
regression, independent/group/history multi-fields learned from training, K=1
trial-pattern null and separately K=2 pattern augmentation, exact Gamma local and
discounted local processes, proper-prior static fields, and map-specific spatial,
directional and gain drift at K=1,2,3. Drift Q=.02,.2 uses elapsed and observed
experience clocks; explicitly supplied within-visit blocks preserve the neural
chain. Joint/reference optimization has 150 iterations and a 768-coordinate cap.
Proper geometry-epoch priors and behavior-estimated gradual directional means
with constant Q are additional necessary barrier competitors.
The directional static null also fits H=2 at both penalties and starts; this
declared sensitivity control uses the same observed headings and target masks.

Native shared OU gain is refit jointly with point fields, using tau=3,10 seconds,
sigma=.3,.6 and 64 gain-grid cells. Its normalized native-bin law is independently
checked against continuous OU quadrature and path enumeration. Each validation and
final score has its own 64→128 grid convergence check ≤.001 nat/target entry;
final numerical eligibility cannot affect validation selection. Separate uncertain
OU-gain controls use two/eight-second blocks on a seconds clock.

Integrated fields use 512 importance draws, all K! label-permutation proposal
starts, exact training likelihood/prior correction and a defensive proper-prior
proposal. Both integral ESS must be ≥16 and score Monte Carlo SE/entry ≤.001.
Count-score effects retain raw and conservative numerical-lower gains,
subtracting two times the sum of the paired Monte Carlo errors. The practical
margin is .002 nat/entry. A validation-only largest-feasible K=3 joint audit varies
512/2048/8192 draws and two sampling seeds, preserving any instability/failure as
an unmet program-qualification gate. Scores outside its qualification are
exploratory even when individual ESS/error heuristics pass. No final data retunes
these budgets. An optional exact parallel log-semiring path is independently
verified; the final reference uses sequential density after the development GPU
parallel run was slower. Runtime array inputs reuse compiled MAP objectives.

## Decisions and summaries

A per-recording recurrence candidate needs every required competitor, both fold
gains above the conservative margin, ≥80% common and selected-model support,
physical log-rate separation ≥.25, connected early cell-overlap anchors, and two
converged matching-penalty starts with training assignment agreement ≥.9. A return
requires a confident, supported earlier training template, an observed intervening
different state and final re-expression; persistence alone is not recurrence.
Calendar gaps have no inferred switch timestamp. Switch matching prioritizes valid
one-to-one event cardinality within one second before minimizing timing error.

A scientific positive additionally needs paired recording-level lower intervals
above the margin and the numerical/calibration/program gates. Missing, capped,
nonconverged or unresolved necessary comparators force abstention. Selecting K>1
never establishes biological map count, attractors, retrieval or novelty.

Daily summaries use a frozen equal-context/equal-qualified-cell training reference,
not newly available cells or a changing query distribution. Occupancy, sampling,
position/occupancy interaction and matched residuals are reported separately,
including directional trajectories and event/adjacent-visit contrasts. Future
choice prediction uses A-only filtered bins strictly before the choice, a flexible
past behavior/route/speed/task/calendar control, restricted and reversed-neural
controls, and an evaluator-only generator oracle. Latent proficiency provides a
noncausal positive stress; deterministic learning provides a behavioral null.

## Ensembles and resources

Development seeds are 2000–2001; validation 2100–2101. Final cases use fresh
2200–2205, held-out parameter regimes 2300–2305. Broad mechanism/barrier/surface
cells have two seeds; powered controls and held-out regimes six. Same-seed
conditions are paired; bins/cells/visits are diagnostics, not independent
replicates. Publish exact binomial intervals on calls/abstention and recording-level
paired bootstrap intervals (4,096 resamples). These budgets do not qualify rare
error rates. Count, field, amplitude/shape, state/coassignment/event and uncertainty
failures stay in their denominators.

First visits are separately scored before adaptation, with saved Gamma and
correlated Gaussian count/field distributions at connected unvisited positions,
new conditions at old positions, disconnected prior space and dormant/revisited
fields. Gaussian forecasts use 4,096 draws; state calibration separates MAP,
integrated A-only uncertainty and plug-in transitions. Integrated state numerical
qualification uses A ESS≥256, label ambiguity≤.05 and both base/field convergence,
independently of target count-score eligibility. Deliberately degraded forecasts
check metric sensitivity. Future count and trajectory mutations must preserve the
first forecast and may change later adapted forecasts.

The physical resolution ladder crosses G=100/1,000/10,000, field widths=6/14/28 cm
and ranks=4/8/16/32 with a validated exact local alternative. Fields are generated
in physical/geodesic coordinates independent of fitted rank. Scale stages include
1,000×one continuous hour, 3,000×six hours, K=2/4/8 and B=64/256, 30 six-hour visits
with 3,000 available cells in a changing 3,750-cell union, 5,000-unit stress and
10/20 ms bins. Each family is a separate monitored fit: four hours, 64 GiB group
RSS, and the manifest's 24/80 GiB GPU allocation budget. Reference fits enforce
four hours per journaled arm and restore completed core models on resume. Failed
GPU queries are bounded and fail closed. Resource peaks are sampled, group RSS
may double-count shared pages, and host jobs are concurrent. Compile, initialization,
count generation, scoring, disk and I/O scope are reported separately.

Actual dense-reference API capability caps are distinct from measured hardware
failure. Exact Gamma is a different count process, not a Gaussian drift
approximation. An infeasible larger uncertainty/joint comparator remains an unmet
scientific gate. The physical 24 GB-device and chronic biological-data gates remain
open by the user's explicit choices; J16 is a read-only single-session smoke.
