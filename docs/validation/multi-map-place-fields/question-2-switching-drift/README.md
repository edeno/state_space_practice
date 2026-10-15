# Question 2: switching, continuous change and their coexistence

The user chose this question next, leaving Question 1's limitations recorded:
**Can we distinguish switching from continuous change—and recognize when both
occur?** The comparison uses static K=1, switching K=2, continuous K=1 and joint
K=2 references on identical observations, physical covariates and target entries.

**The bounded study is delivered, but Question 2 remains scientifically
unresolved.** All four untouched confirmation cases finished, yet none has a
qualified four-family comparison: some K=2 predictive integrals fail curvature
or importance-sampling checks. Failed competitors cannot establish that the
remaining model explains the mechanism. No confirmation outcome was used to
retune, retry or expand the experiment.

| Confirmation truth, paired seed 4300 | Qualified predictive contrast, nats per target entry | Missing qualified competitors | Full comparison |
| --- | --- | --- | --- |
| Pure switching / return | Static K=2 minus static K=1: **+0.13296**; drift K=1 minus static K=1: −0.00727 | Joint K=2 | Unresolved |
| Continuous spatial drift | Drift K=1 minus static K=1: **+0.03608** | Static K=2 and joint K=2 | Unresolved |
| Developing directionality | Drift K=1 minus static K=1: **+0.00859** | Static K=2 and joint K=2 | Unresolved |
| Switching plus drift | Drift K=1 minus static K=1: **+0.01800** | Static K=2 and joint K=2 | Unresolved |

The surviving contrasts respond to the planted changes, but they do not resolve
switching versus drift when the relevant alternative fails. The mixed validation
recording (4201) qualifies all four families and prefers the joint model; it is
not independent confirmation. The four confirmation truths share one seed and
physical behavior: **one attempted and completed independent seed block, zero
comparison-qualified blocks**. They are not four independent replicates. Empty
false-preference or missed-return lists in the [machine-readable report](report/summary.json)
do not certify specificity or sensitivity: all confirmation recurrence labels
are unqualified by training-template, support or integration criteria.

![Qualified predictive scores and failed competitors](report/model-score-matrix.svg)

Scores are relative to the best **available** qualified family in each row, not
a declared mechanism winner. Grey cells retain failed or incomplete competitors.
Displayed ±MC values bound the Monte Carlo error of each family's absolute score;
they are not error bars for its difference from the best available family or
uncertainty across recordings. Full precision, source bindings and descriptive template
diagnostics are in the report. The report checks the frozen sources and protocol,
reconstructs identical physical behavior and measured train/query data without refitting, and
recomputes the pooled scores from raw normalizers.

This is a small local reference study. The continuous family consists of shared
spatial and directional deformations within each map, with separate amplitudes
for different maps. It does not cover arbitrary cellwise or local field changes;
those belong to Question 3. Field/trajectory uncertainty is integrated using
`FieldDriftReference`; transition parameters and the training-derived deformation
basis are treated as fixed. The earlier large-reference numerical gate and
biological interpretation gates remain open.

## Comparison design and limits

Each recording has four neurons and eight four-minute visits. Physical Gaussian
fields, continuous movement, reversals and stationary periods are generated
independently of the fitted spline basis. The final experiment trains on visits
0–3, reserves visits 4–5 unused and predicts visits 6–7. Its four families use
K=1 or K=2 with q=0 or q=0.2, the same proper field precision, two training-only
warm starts, and integrated field/trajectory uncertainty for every family.
This is one fixed precision and drift-scale point, not hyperparameter selection
or model evidence integrated over transitions and deformation directions.

Even/odd neuron panels exchange conditioning and target roles. Each score uses
512 draws with each of two independent Monte Carlo seeds; both repeats and both
folds must qualify. Common measured position, heading, speed and cell-availability
support selects identical positive target entries independently of truth labels
or candidate model. Confirmation coverage is 98.25% and 92.5% on the two query
visits, but the pooled percentage hides unequal support: moving targets have
100% coverage, while only **29.75% of stationary targets** qualify (188 of 632
entries across both complementary folds and query visits; validation: 19.46%).
Stationary spikes remain in training and conditioning. These scores primarily
assess movement; they do not establish a distinct stationary mechanism or return.

Qualification requires finite matching normalizers, effective sample size at
least 16 for both integrals, score error at most 0.001 nats per entry and repeat
agreement. The report pools each normalizer by log-mean-exp before subtracting;
it does not average conditional log scores. All four families must qualify for
a full comparison, and a winner requires separation exceeding 0.002 nats per
entry plus three conservative Monte Carlo error bounds. Missing numerical
comparisons remain unresolved rather than becoming successful negative controls.
Interpretation as a return additionally requires supported, distinguishable
early templates and training-fixed labels; successful prediction alone does not
satisfy that requirement.

No observation corruption is added in this initial reference. Four neurons,
one paired seed, coordinated drift and fixed q cannot establish error rates,
population coherence, arbitrary local remapping or biological recurrence.
Question 3 and Question 4 have not started; the broad Phase 3 ensemble remains
deferred.

## Numerical admission and retained failures

The first development canary is a physical switching-plus-drift simulation with
four neurons, four spatial basis functions, eight visits of 1,200 200 ms bins,
movement reversals and stationary periods. It trains on visits 0–3, predicts
held-out neurons on validation visits 4–5, and leaves visits 6–7 untouched. The
joint reference has 148 training and 156 predictive coordinates. No recording
corruption is added in this initial reference.

The [original canary](development-4100-canary.json) completed in 14.19 seconds of
process wall time. Both static warm starts qualified, and the joint training fit
converged in 4.27 seconds. The predictive A-only normalizer failed because the
second proposal start hit 300 iterations. This is a failed numerical admission,
not a scientific model-comparison result. The fitted checkpoint and failure are
retained without overwriting them.

A [checkpoint replay](development-4100-proposal-diagnosis.json), with no refitting,
took 7.25 seconds. It confirmed a second-start gradient maximum of 0.310,
covariance condition number of approximately 2.93×10⁷, Newton step maximum 30.95
and squared Newton decrement 2.58. These are not roundoff residuals. The first
start passed the existing optimizer criteria; accepting the failed second start
would weaken numerical qualification.

A bounded damped Newton refinement now solves failed proposal starts under the
same objective and unchanged stationarity requirements. It rejects unsupported
curvature, failed line searches and unqualified residuals. The original failure
remains bound to the original source. Independent analytic Gaussian, Poisson
quadrature and rejection controls pass; the affected numerical suite has 22
passing tests.

The [repaired development canary](development-4100-repaired-canary.json) passed in
21.78 seconds of process wall time. A and AB normalizers have effective sample
sizes 316.6 and 319.4 out of 512, with estimated conditional-score Monte Carlo
error of 1.08×10⁻⁵ nats per target entry. Both failed second starts converge after
two Newton steps; their original `success=False` status is preserved in the
[optimizer trace](development-4100-repaired-optimizers.json). This qualifies one
development calculation, not the four-family scientific comparison.

The first [complete-cost validation attempt](validation-4200-mixed.json) hit its
180-second cap. Static K=1 and K=2 families completed in 62.0 and 54.2 seconds;
each independent prediction took 12–14 seconds because identical expressions
were compiled repeatedly. The partial recording is preserved, is not a numerical
acceptance pass, and was not used to admit confirmation. Active-run spending is
223.30 seconds at this checkpoint, including every failed and capped attempt.

The reviewed performance revision reuses compiled predictive kernels with all
recording, mask and reference arrays supplied dynamically. It changes no model,
likelihood, prior, target, draw count or tolerance. Analytic, quadrature and
dynamic-array regression checks cover objective values, gradients, Hessians,
conditioning masks, reference parameters and session continuation. The affected
numerical suite now has 40 passing tests. Historical numerical source and runner
snapshots are retained under `frozen-source/`; the original pre-refinement source
is also available at commit `2617361`.

The fresh [complete validation recording](validation-4201-mixed.json) passed all
four families and all 16 prediction repeats in **63.34 seconds** of cold-process
wall time, compared with the earlier 180-second cap. Its minimum effective sample
size was 302.5, maximum estimated score error 1.14×10⁻⁵ nats per entry, and maximum
independent-repeat difference 2.68×10⁻⁵. Source and fitted-parameter digests remained
unchanged during scoring. Only this current-source recording admitted confirmation;
the failed 4100/4200 attempts remain historical diagnostics, excluded from the
qualified score matrix.

## Budget and scientific admission

The [initial stage protocol](numerical-stage-protocol.json) caps one canary at
180 seconds and the initial active-run campaign at 900 seconds, local CPU only,
with one recording process at a time and no breeze dispatch. Design, review,
tests and report construction are outside the active-run budget. Failed probes
and diagnostic replays count toward active-run spending.

After numerical admission, a complete validation recording must measure fitting,
all four families, both complementary neuron folds and independent integration
repeats. Fresh confirmation recordings are admitted only when their complete
cost forecast, with a 50% buffer, fits the remaining budget. Cases within a seed
share physical behavior and are paired; folds and integration seeds are numerical
checks, not independent scientific recordings. Incomplete families or unresolved
numerical differences cannot establish a mechanism ranking.

The planned physical cases are pure switching, pure drift, developing
directionality and switching plus drift. Common prediction targets are selected
from measured training coverage, independent of model or generator state. Any
switch/return interpretation additionally needs map-specific support and
training-fixed labels. Stationary spikes remain in the fit and conditioning;
stationary support is reported separately.

The [preconfirmation freeze](confirmation-frozen.json) admitted **4300 only**
before any confirmation fit. Four cold recordings had a **380.05-second forecast**
including a 50% buffer, within the 613.35 seconds then remaining. A second paired
seed block did not fit that admission forecast; reserved seed 4301 was not run.
The four admitted cases took **247.82 seconds**. Each was run once, with no
scientific-outcome-dependent retry or change to settings.

The [resource summary](resource-summary.json) includes all nine active processes,
including the original failed canary, diagnostic replay, repaired canary and
capped validation: **534.47 seconds (8m54s) of the 900-second budget**, about
22.92 CPU-minutes and a **4.49 GiB observed child RSS high-water mark**. There was
one cap hit and **zero Breeze dispatches**. Runs used one recording process at a
time with BLAS/OpenMP threads set to one; this was not hard CPU affinity. Design,
tests, review and report construction are outside the active-run wall budget.
The unused 365.53 seconds are not an invitation to dispatch more cases after
seeing confirmation failures. The campaign has stopped with the unresolved
results retained.

Independent source, numerical, admission and final evidence reviews are retained
under [review/](review/). The final affected-check run and final review receipt
record validation of the committed implementation and report. Phase 3 and its
larger numerical and mechanism-qualification gates remain open.

## Authorized follow-up: numerical failure diagnosis

The user subsequently approved a bounded diagnosis using the saved fits. The
[diagnostic report](failure-diagnosis/README.md) reproduces the two selected
failures exactly in **27.57 seconds**, with no training refit or production change.
The curvature failure is an unfinished second A-only optimizer start; the low-ESS
case concentrates 89–97% of represented joint-integral weight on one draw. These
identify distinct solver/proposal problems, not a physical-map explanation.

Combined active-run spending is now **562.03 seconds (9m22s)**, with **337.97
seconds** of the original 900 remaining and zero Breeze dispatches. Ten diagnostic
checks and independent source/result review pass. At that checkpoint the report
proposed a capped solver/proposal repair pilot and separately gated development
validation; neither had been launched. Fresh four-case confirmation did not fit the remaining budget
at the measured buffered service cost. The original scientific evidence and its
review remain preserved at `cf93412`, and all four scientific comparisons remain
unresolved.

## Authorized follow-up: bounded repair pilot

The user then approved the [fixed repair candidate](repair-pilot/README.md).
It adds opt-in strict proposal-mode refinement, a bounded exact trust-region
fallback and one normalized Gaussian/Student-t/defensive mixture. All 61 controls
and regression checks pass, and all 12 requested optimizer endpoints in the saved
cases now qualify. The former curvature failure executes both normalizers.

The sampling candidate nevertheless fails: all three predictions have an
integral with ESS below 16. Pure-switching A ESS is 5.80; pure-drift AB ESS is
1.06/2.50. The complete four-family development record is therefore not admitted.
No candidate retuning or fresh scientific recording was dispatched. The original
default remains available; this candidate is retained as opt-in experimental
code, not a qualified integration method for Question 2.

Pilot active runs cost **36.43 seconds**, for **598.46 seconds (9m58s)** combined
spending and **301.54 seconds (5m02s)** remaining from the original 900. Source,
raw mixture/weight arithmetic, optimizer histories, resources and the decision
to stop are independently reviewed. Zero Breeze work was dispatched. The
scientific question remains unresolved, with sampling rather than the observed
optimizer failure now the immediate numerical blocker.
