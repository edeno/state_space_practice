# Independent field-objective, information and reporting follow-up

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Date: 2026-10-14. This review edits evidence only; it does not change numerical
implementation, choose final models, or rerun final selection.

**Disposition: the reviewed numerical changes can proceed to the separately
frozen execution. This is not whole-plan completion or scientific qualification.**
The retained largest-joint validation failure withholds the program's scientific
positive gate. Final numerical/resource artifacts and the complete gap checklist
still need independent completion review. The auxiliary qualification report's
defects and passing remediation are documented below, separately from the frozen
numerical code.

The reference freeze receipt declares archive SHA-256
`7c7faec816358e47bf8709cf2b04b9019fef158f10d76930f218e1bfe8885ef7`,
208 reference jobs and 20 qualification jobs. The manifest contains 208 unique
case/seed pairs, comprising 172 final and 36 held-out-regime records. Within-case
seeds are recording replicates; same-seed cases remain paired. These are launched
execution denominators, not 228 successful fits or completed analyses.

## Numerical objective and state information

[cached_objective_review.py](cached_objective_review.py) and its
[source-bound results](cached_objective_review.json) independently compare the
generic cached objective with explicit Poisson/state-path/OU enumeration. Changing
counts, transitions, initial probabilities and exposure changes the objective from
17.0933711658 to 32.6675345559 while reusing the same compiled cache. Maximum
gradient/Hessian discrepancy is below 8e-16 for both sequential and exact parallel
paths. The actual pre-refactor and current fits give identical posterior means,
covariances and a 128-draw conditional score; objective difference is 7.1e-15.
The tested field source SHA is
`e8001866a9f599e2c63bebfbaa902b560b9855a90e566246375d18bc2e11aee9`.

The same probe checks that a fully masked unknown context (-1) creates no dense
Gamma field birth, while an observed zero contributes .2 seconds. A balanced
trial fixture with zero overall residual learns a contrast of 1.35495 and gains
18.3413 normalized count nats. These are numerical/semantic controls, not ensemble
recovery claims. Exact parallel density has separate
[path, gradient, Hessian and boundary evidence](parallel_density_review.json);
the final runner uses sequential density after the parent's development GPU timing
found the parallel candidate slower. No GPU speedup is inferred from exactness.

The proper-field state control generates weights from the declared proper Gaussian
field prior and fits the count model from early observations. Training truth is
used only for an evaluator label permutation. Later state probabilities condition
on A, and the numerical state gate requires base-transition and field convergence,
A ESS >=256 and ambiguous-label mass <=.05
(`notebooks/multi_map_phase3_prediction.py:295`). Target-score eligibility is
recorded separately. The posterior is retrospective within the query's A data;
future-choice features instead use filtered past bins. Transition/initial-law
uncertainty remains plug-in, and credible-set size accompanies coverage. The
source inspection establishes the intended information boundary; empirical
calibration remains an execution result, not a source-level pass.

## Actual resume and observed returns

[prefreeze_boundary_followup.py](prefreeze_boundary_followup.py) and
[results](prefreeze_boundary_followup.json) test current runner SHA
`6044a845a10bbc2a45ea03869e079d96bdca3c1b006788aaa489bfaa723acb57`.
An actual development recording (seed 2000, four neurons, 240 bins/visit,
spatial rank two) is fitted at K=1/2/3. Replay with `.fit` patched to raise restores
parameters, training gamma, objectives, validation, convergence and support
exactly, without refitting. This probe uses an explicitly reduced development
penalty/start budget; it never evaluates or tunes a final recording.

The actual source journal guards reject runtime-config changes with unchanged
features, changed expression clocks and a changed density algorithm. Earlier
[mask/drift checks](cached_resume_review.json) cover .9→.98 confidence exclusion
(884 changed entries) and drift-block/clock changes. Final roles reject core-only
execution, arm subsets, changed draw budgets and single starts before simulation.
The latest source compares the full runtime digest at
`notebooks/multi_map_phase3_extended.py:609`.

The original persistent-presence error remains retained in
[return_presence_review.json](return_presence_review.json): a final persistent B
state was counted as a return without observed re-entry. The corrected actual
runner branch is exercised with real known-parameter Poisson/HMM observations in
[return_remediation_review.py](return_remediation_review.py) and
[results](return_remediation_review.json). Persistence, an unsupported intervening
context and an ambiguous intervening observation yield zero returns; an observed
supported re-entry yields one in both folds. No overnight switch is timestamped.
This is a known-parameter semantics control, not a fitted power result. The current
branch reconstructs A-only paths across visits and requires shared support and a
final segment spanning at least one second
(`notebooks/multi_map_phase3_extended.py:1518`).

## Corrected reference report

The original three false-positive reporting cases and source remain preserved in
[full_report_prefreeze_faults.json](full_report_prefreeze_faults.json) and
[retained-full-report-source.json](retained-full-report-source.json). Their scores
are arbitrary reporting fixtures, not scientific data.

[full_report_remediation_review.py](full_report_remediation_review.py) passes
[21 follow-up fixtures](full_report_remediation_review.json), bound to report SHA
`2d32142adce7ba3e8004ccb639f689c3c525fd92ac089fbe591f1481027fe8aa`:
the correctly bound positive fixture can qualify; failed/missing/unbound program
gates withhold support; foreign role/seed/case/runtime/protocol/x64 and result
checksums fail closed; planted-null positives remain false calls. Failed resources,
missing/running records, missing comparators, negative conservative gains and
singleton intervals withhold scientific support. Accepted incomplete records
retain the manifest denominator. Incompatible foreign artifacts reject the report
instead of producing an apparently valid aggregate. Source did not change during
the check; Ruff formatting/checks pass.

## Auxiliary report findings, retained before remediation

The initial auxiliary source SHA
`3605a3624984ba5564a3e81ef9ed369a29e26fe819f17640be480b449636a1db`
is retained with the reporting-only
[fault probe](auxiliary_report_prefreeze_faults.py),
[results](auxiliary_report_prefreeze_faults.json) and
[source snapshot](retained-aux-evidence-report-source.json).
These defects are independent of fitted scientific outcomes and can be fixed by
reporting-only changes.

1. **P1 — Missing calibration strata can qualify.**
   `notebooks/multi_map_phase3_evidence_report.py:192` in the retained snapshot
   tests only groups present in the payload. Removing the Gamma new-direction
   stratum from every recording changes the raw denominator 30→24 but leaves
   `count_field_calibration=True`; removing Gaussian disconnected-prior strata
   changes 60→48 with the same result. Require every expected
   mechanism/visit/context/fold identity, preserve expected versus available
   counts, and reject duplicates and missing groups before qualification.

2. **P1 — A foreign audit can replace required validation evidence.**
   At retained `:180`, any external `qualified=True` payload can satisfy the
   pre-freeze half of the largest-audit gate. A fixture with seed2200, foreign
   source and K=1 qualifies. The recorded seed2101 failure must bind its original
   result hash, job identity/source and declared audit shape; it cannot be replaced
   by an unrelated success. `qualified=False` itself already correctly withholds
   the gate.

3. **P2 — Vacuous/partial first-forecast controls can qualify.**
   At retained `:231`, Gamma `first_unchanged=True` with zero forecasts and a
   Gaussian control with only one first forecast both qualify. Require the exact
   expected first registry and denominator for every control, and retain the
   control receipts. Explicit nested `first_unchanged=False` already correctly
   fails. The frozen Gamma control does not save its first denominator; any
   supplement must be separately bound and must not alter the frozen result.

4. **P2 — Top-level auxiliary identity is unchecked.**
   Retained `:44` checks nested row seeds only. Correct outer receipts and hashes
   admit information/numerical payloads with top-level seed999 and draw budget1.
   Validate the actual payload schema, available top-level seed/draw budget and
   complete expected nested rows against the frozen job. Numerical audit outputs
   that lack a top-level seed need their exact recorded command/receipt binding.

## Indexed Gamma information scope

[indexed_context_information_review.py](indexed_context_information_review.py)
and [results](indexed_context_information_review.json) demonstrate a real
information-law distinction. Complete indexed rows mark a context seen even when
its neural exposure is zero (`multi_map_indexed_gamma.py:70`). In a one-cell
tracking-gap fixture, indexed and dense **known-context** predictions agree
exactly at -0.7069153 log probability; dense **unknown-context** prediction is
-1.1989476. The difference is caused by when the discounted context prior enters
the process, not by a summation error.

Frozen physical scale readers expose complete trajectory indices through tracking
gaps. Preserve their outcomes as complete/known-context count and resource
diagnostics. They cannot qualify the protocol's missing-position scientific
comparison, even though neural emissions are masked. A scientific comparison with
unavailable contexts needs a separately frozen corrected reader/execution; changing
the interpretation of these resource-only runs needs no numerical rerun. Their
missing-position limitation is additional to the existing empty return-domain
mask of separately run Gamma stages without a static support receipt.

## Auxiliary reporting remediation

[auxiliary_report_remediation_review.py](auxiliary_report_remediation_review.py)
and [results](auxiliary_report_remediation_review.json) pass 17 controls at stable
auxiliary source SHA
`661686596c5bf1694393d01deb13cbbb943496b58cf802762416dd8d64bef42c`.
A complete six-recording fixture contains 198 Gamma, 396 Gaussian and 240 state
diagnostic rows and can qualify the intended gates. Dropped strata, duplicate
rows, missing state folds, empty/partial first forecasts and a nested false
control withhold the corresponding gate. Foreign seeds, wrong draw budgets,
wrong result hashes and a substituted retained-audit checksum reject. Running or
failed-resource records remain unqualified. These are arbitrary reporting
fixtures, not empirical coverage or integration evidence; the synthetic positive
audit wrapper is never a replacement for the retained real failure.

Read-only native inspection independently confirms the bound seed2101 result hash
`47f11a69bd96465a7b182293f3db2403cd6e113115db0b70b392d1eaf05607cc`
and source/command identity. The
[native snapshot](retained-largest-audit-independent-snapshot.json) records K=3,
six neurons, rank eight, 9,600 training bins, map-specific drift Q=.02 and a failed
field mode with maximum gradient .0446973. Process completion/exit zero did not
make this a numerical success. The corrected reporting adapter binds this exact
negative artifact and withholds the largest gate even if the other audit passes.

The frozen Gamma information runner omitted its first-forecast count, so the parent
added a separately bound denominator supplement rather than rewriting the frozen
result. An independent replay from the frozen Gamma module
`20f19d2a22380cddd190d8ed5a9ef690829eb51fa40f568efaecc06f31d8b786`
reproduces that supplement exactly. The three first contexts are (0,1), (2,0) and
(4,0); all first forecast hashes remain unchanged by a +100 future-count mutation,
and all eight later adapted forecasts change. See
[gamma_information_denominator_review.json](gamma_information_denominator_review.json).
This tests the forecast information boundary without selecting or tuning a model.

## Outstanding disposition

The numerical freeze and reviewed resume/state/return semantics are acceptable
within their stated finite reference scope. The largest joint audit's actual
nonconvergence (reported maximum gradient .0447) remains an unmet gate, and
calibration/information outcomes must be evaluated after execution without final
retuning. The reviewed reference and auxiliary reporting fixes pass their bounded
fault probes. Complete final artifact review is still required. The earlier
[whole-plan checklist](full-plan-gap-audit.md) remains the task-by-task baseline;
a launched primary matrix does not execute omitted event, uncertainty, prediction,
geometry or scale analyses. Biological chronic data and the physical 24-GB-device
gate remain unavailable by the user's explicit choice.
