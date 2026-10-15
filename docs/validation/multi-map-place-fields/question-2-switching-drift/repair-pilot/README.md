# One bounded predictive-integration repair candidate

The user approved the solver/proposal repair proposed in the
[failure diagnosis](../failure-diagnosis/README.md). This stage tests one fixed
candidate on the two saved failures as development cases. The original
scientific comparisons remain preserved and unresolved; this is not a new
confirmation experiment.

**The optimizer repair succeeds on the tested starts, but the sampling candidate
fails qualification.** All three fixed predictions have at least one integral
with ESS below 16. The stage has stopped after the declared candidate; the
complete four-family development run is **not admitted**. No proposal tuning or
additional scientific recording was launched.

## Candidate and unchanged targets

The new calculation is opt-in through `proposal_strategy="robust"`; the default
`"laplace"` calculation remains available. The candidate keeps the exact
predictive objective, fitted training references, observations, masks, proposal
starts and 512-draw count. It makes two numerical changes:

1. Require positive curvature and strict covariance-scaled gradient residuals
   even when SciPy reports function-tolerance success. A failed or indefinite
   optimizer endpoint gets at most 50 exact-Hessian trust-region iterations,
   followed by bounded unregularized Newton refinement. Original endpoints,
   failures and unexecuted starts remain recorded.
2. Use one fixed normalized proposal: 70% Gaussian mode components, 20%
   Student-t mode components with eight degrees of freedom, and 10% of the
   existing defensive prior. Each Student-t scale is 0.75 times its corresponding
   Gaussian covariance, giving equal covariance and different tail shape. Every
   draw is weighted by the exact full-mixture density.

No scale/weight search or outcome-driven retuning is part of this stage.
Qualification retains ESS at least 16 for both integrals, score error at most
0.001 nats per entry and the original independent-repeat agreement rule. Every
declared optimizer start must qualify. These checks do not prove global mode
coverage.

## Scope, source proof and admission

The [protocol](stage-protocol.json) declares pure-switching 4300, joint K=2,
fold 0, prediction seed 71; and pure-drift 4300, joint K=2, fold 0, prediction
seeds 71 and 1071. AB internally uses prediction seed + 1. The first case has
one fixed repeat, so a successful pilot alone would not supply a complete
two-repeat scientific comparison.

The runner verifies the original committed journal bytes and historical source
inventory from `bab4af0`, alongside a separate freeze of the repaired runtime.
All historical runtime sources except the declared numerical module must still
match; regenerated measured data, target masks and saved reference parameters
must match exactly. The original diagnostic helper remains immutable and is
included in the new runtime freeze. No training refit is performed.

The pilot has an **180-second active-process wall ceiling**, local CPU only.
Two cold cases have 75-second caps with at most three seconds of termination
grace each, keeping the total below 180 seconds. Both declared cases are run
once; numerical failures are retained. Integrity failure or a cap stops the
stage. No retries, Breeze work or new scientific confirmation is dispatched.

Before this stage, combined active spending is **562.03 of 900 seconds**, leaving
337.97 seconds. A separately frozen complete four-family development recording
may be admitted only if all pilot numerical gates pass, small reference controls
pass, and measured repaired costs give an affordable forecast with a 50% buffer;
its process cap is 120 seconds. A fresh four-case confirmation block is outside
the remaining allowance at the earlier measured service cost.

## Observed results

The [candidate freeze](candidate-freeze.json), independent source review and all
61 checks preceded both cold-process replays. The source, historical journal,
measured-data, target-mask and fitted-parameter guards pass. Changed predictions
are development results; the old confirmation is not retrospectively regraded.

### Optimizer failure repaired on the saved examples

All six normalizer calculations complete and all 12 requested mode-start
executions pass final positive curvature and strict covariance-scaled residuals.
These are repeated numerical executions, not 12 independent scientific problems.
Eight use trust-region fallback, taking two to nine iterations, below the
declared 50-iteration bound. Original 300-iteration failures remain in the traces.

In the formerly failing [pure-switching case](curvature.json), the second A start
moves from gradient maximum 20.919 and negative curvature to gradient maximum
2.79×10⁻⁷ after nine trust-region iterations. Its final maximum Newton step is
9.46×10⁻⁷ and squared Newton decrement is 2.64×10⁻¹⁴, within the unchanged strict
criteria. AB is now executed; its second start needs eight fallback iterations.
This demonstrates repair of the observed optimizer endpoints, not globally
reliable integration.

### Sampling remains below the gate

| Saved development case / prediction seed | Original A ESS | Repaired A ESS | Original AB ESS | Repaired AB ESS | Qualified prediction |
| --- | --- | --- | --- | --- | --- |
| Pure switching / 71 | Curvature failure | **5.80** | Unexecuted | 170.69 | No |
| Pure drift / 71 | 10.35 | **9.34** | 1.06 | **1.06** | No |
| Pure drift / 1071 | 21.79 | 17.55 | 1.26 | **2.50** | No |

Every integral uses 512 draws. The required ESS is **16 for both A and AB**.
The new mixture produces finite estimates but does not resolve the joint
sampling failure. For [pure drift](low-ess.json), the largest AB draw still
carries 97.32% and 62.36% of represented weight. Student-t draws contribute
approximately 0.096% and 64.48% of represented AB weight across the repeats.
This does not establish stable coverage, a missing mode or a physical cause.
Adding the Student-t component was an unsuccessful fixed candidate, not a
validated integration repair.

The two-repeat record remains unresolved, and all three predictions have
`numerical_resolved=False`. The per-integral `converged` flag and qualified mode
records indicate optimizer completion; they do not certify Monte Carlo
integration. Failed-ESS scores are retained only as diagnostic output and must
not enter mechanism rankings. No map-count, recurrence or switching-versus-drift
claim follows from these cases.

The [development decision](development-admission.json) records zero qualified
predictions out of three. Consequently the full four-family development record
and fresh confirmation remain undispatched, even though wall allowance remains.
The tested code is retained as an explicitly opt-in experimental strategy, with
the original default available and no automatic promotion or proposal search.
Sampling needs a separately designed method investigation; this pilot supplies
no validated replacement proposal or justification for more scientific jobs.

## Cost and verification

The [resource receipt](resource-summary.json) records:

- Pure-switching saved fit: **14.92 seconds**.
- Two-repeat pure-drift saved fit: **21.51 seconds**.
- Total: **36.43 seconds** of the 180-second pilot ceiling, with zero caps,
  training refits or Breeze dispatches.

Combined active-run spending is now **598.46 seconds (9m58s)** of the original
900 seconds, leaving **301.54 seconds (5m02s)**. Pilot CPU time is 81.57 seconds
and observed child RSS high-water is 1.49 GiB; the earlier campaign's 4.49 GiB
remains the combined high-water. Tests, implementation, review and reporting are
outside the experimental active-process budget. No complete-record timing probe
was launched after the numerical prerequisite failed.

[The check receipt](checks-receipt.json) records **61 passing checks**: 40 existing
numerical regressions, 13 independent robust-proposal controls, four pilot guards
and four real dummy-process watchdog checks. The regression/control run took
71.16 seconds; the pilot guards took 1.02 seconds. Ruff passes for all six changed
runtime/test Python files and the numerical module passes mypy. Gaussian,
independent Poisson quadrature and curved known-normalizer controls verify the
candidate's arithmetic on small problems; they do not establish adequate
coverage in this 156-dimensional reference.

The [independent review](review/) verifies the source/history/data/parameter
bindings, optimizer records, six raw NPZ snapshots, exact Gaussian/Student-t
mixture arithmetic, ESS and resource sums. No reviewer training fit, replay or
objective evaluation was performed. The original scientific evidence remains
preserved; Question 2 is still unresolved.
