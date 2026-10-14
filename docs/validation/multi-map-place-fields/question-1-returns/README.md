# Question 1: does an earlier population template return?

This experiment tests whether templates learned on early visits can recognize a
later return and predict held-out neurons after an observed intervening different
template. It is a small synthetic test of frozen-template reuse, conditional on
fitted field parameters. It does not complete the Phase 3 mechanism comparison.

## Results

The bounded experiment is executed. Frozen early templates detect all four true
returns and distinguish all four persistence cases. **Specificity is not
qualified:** one cell-mixture control is called a return, and two stable controls
lack a converged comparison. These outcomes remain failures or unresolved results;
confirmation data were not used to revise the method, thresholds or simulator.

| Untouched confirmation arm | Result across four independent recordings |
| --- | --- |
| True return, query B then A | 4/4 observed returns, with both neuron panels agreeing |
| Persistence, query B then B | 4/4 correctly identified persistence |
| Cellwise A/B mixture | 3/4 abstentions; seed 3301 is incorrectly called a coherent return |
| Stable single map | 2/4 supported results with no evidence for distinct templates; seeds 3301 and 3303 unresolved because no K=2 candidate passes convergence and support requirements |
| Unseen geometry label | 4/4 support-triggered abstentions; pipeline check only |

Only two of four confirmation recordings meet every matched expectation. The
[bound numerical report](report/summary.json) retains all outcomes and exact
recording-level intervals; even 4/4 successes has a 95% interval of approximately
0.40–1.00. Folds and matched arms do not increase the independent denominator.
The [per-fold CSV](report/recording-arm-folds.csv) exposes scores, gates and support.

![Frozen early templates identify a late return versus persistence. This is confirmation seed 3300, the first declared seed. Across the full cohort one mixture is incorrectly called a return and two stable comparisons are unresolved.](report/question1-template-return.svg)

Endpoint held-out scores favor A over B in all true-return folds
(+0.637 to +1.964 nats per target neuron-bin), and favor B in all persistence folds
(−2.170 to −0.658). Moving target coverage is 99.1–99.4%; stationary coverage is
0–21.0%, below the 80% gate. Stationary-specific recurrence remains unresolved.

The independent [post-confirmation mixture diagnosis](review/confirmation-3301-mixture-diagnosis.json)
explains the failed control without another fit: six of its eight B-assigned cells
have identical A/B fields, and a seventh has little distinguishing information on
this visit. Both target panels therefore favor A even under the true physical
templates. Half the cell labels does not mean half the informative evidence. This
is a limitation of the fixture and of using pooled likelihood as evidence for
population coherence, not an optimization error. The failure is retained; a
future coherence test needs a predefined informative-cell criterion and fresh
development and confirmation data. This experiment does not resolve local-change
alternatives.

Stable-control failures are also retained. At seeds 3301 and 3303, both K=2 starts
at penalty 0.5 hit the 60-iteration EM limit. At penalty 2, the second map lacks
supported converged field fits. Across all seven development, validation and
confirmation recordings, 94 of 112 candidates qualify for selection. All 18
ineligible candidates and their diagnostics remain in the compressed journals.
Every selected comparison preserves its fitted parameters during query evaluation.

Total active-run wall time was **270.89 seconds (4m31s)** against the 900-second
budget; cumulative child CPU time was 529.35 seconds. Peak observed child RSS was
1.46 GiB. Seven recordings ran sequentially on the local CPU, with zero time caps,
zero process errors and **zero breeze jobs**. See the
[resource receipt](resource-summary.json), [source/protocol freeze](protocol-frozen.json)
and [compressed-result bindings](report-bindings.json). Report rendering, tests,
design and review time are outside this active-fit budget.

The runner and report pass 34 focused tests, lint and formatting checks. Independent
reviews cover the [runner](review/runner-review.md), report implementation and final
evidence. The study is delivered; a general population-recurrence qualification
gate remains open, as do the remaining Phase 3 questions.

## Design and decision

Each recording contains eight 480-second visits and 16 registered neurons, sampled
in 200 ms bins. Physical Gaussian place fields have directional modulation;
trajectories include reversals and pauses. The fitted spatial basis has rank 8
and differs from the physical field generator. Neuron counts are conditionally
Poisson, cell registration is known, and visits share measured spatial coordinates.
This is a deliberately tractable reference, not a complete model of real spiking.

The early four visits express A, B, A, B. Two whole validation visits express A,
B. The two untouched query visits express either B, A (return) or B, B
(persistence). The matched cases share bit-identical early observations and
behavior, and reuse the same fitted templates. A separate stable-map recording
expresses A throughout and receives its own early fit. Its random trajectories
vary between visits; it is not a strong systematic coverage-shift stress test.

For each training family, K=1 and K=2 models use two penalties and two starts.
Validation selects among converged candidates; query evaluation cannot change
parameters, training labels or hyperparameters. One neuron panel supplies state
evidence and the complementary panel supplies target spikes; the roles are then
swapped. These folds are paired diagnostics, not independent recordings.

A return requires all of the following in both folds:

- Training-derived common position, direction, movement and geometry support
  covers at least 80% of target entries in each query visit.
- Early templates are separated. At least 80% of all training bins are confidently
  classified by both starts, whose aligned labels agree on at least 90% of that
  intersection.
- The early anchor, intervening different template and returning template each
  have at least 80% confident expression and a contiguous observed run of at
  least three seconds. Overnight gaps are not assigned transition times.
- K=2 improves held-out conditional prediction over K=1 on validation and query
  data by at least 0.002 nats per target entry. Endpoint target spikes favor the
  frozen earlier template over the intervening template; persistence must favor
  the opposite template. Neither target spikes nor generator labels assign the
  conditioning state.

The exact conditional score is log p(A,B) minus log p(A), at frozen fitted field
and transition parameters, with identical target masks. All conditioning spikes
remain available, including during pauses. Field-parameter uncertainty is not
integrated, so posterior confidence is conditional on those fitted parameters.

Two additional arms check pipeline behavior: an incoherent cellwise mixture
should trigger abstention, and a deliberately unseen geometry label should fail
the support gate. The latter checks registry plumbing; it does not simulate a
physical new location or barrier. The mixture does not qualify the later Phase 3
comparison against local field changes.

## Budget and provenance

All fits run sequentially on the local CPU. This experiment dispatches nothing to
breeze. The first complete development recording has a 180-second cap; the
campaign has a 900-second active-run wall budget. Complete-record measured time,
with a 50% buffer, determines whether confirmation is affordable. Capped and
failed attempts are retained without automatic retries.

Development seeds are 3100 and 3101; validation seed is 3200. Confirmation seeds
3300–3303 are held until the protocol and numerical source are frozen. An unused
validation seed, 3201, remains reserved by the runner but is not scheduled.
Independent review checks the runner and report. Raw completed journals retain
every candidate, posterior, parameter hash and convergence outcome, with compressed
artifact checksums in the report bindings.

## Interpretation limits

Four confirmation recordings can demonstrate behavior in this specified fixture;
they cannot establish a low false-positive rate or biological recurrence.
Stationary spikes remain in the model, but insufficient repeated stationary
support prevents a stationary-specific return conclusion. Drift, local changes,
registration errors, broader behavior shifts, parameter uncertainty and chronic
biological validation remain separate questions. The earlier integrated-prediction
qualification failure remains open.
