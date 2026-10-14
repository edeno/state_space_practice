# Independent review of native gain and expanded references

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Date: 2026-10-14. Base commit: `7db987d3dc712be74dc8a2102060efe47347a5fb`.
This reviews the unfrozen development references and the separately frozen scale
queue. No implementation was edited, no final candidate was selected again and
no numerical GPU job was launched by the reviewer.

**Disposition: the confirmed correctness findings in this follow-up are fixed
and independently verified; the reviewed numerical/queue changes can proceed to
a separately documented freeze.** This is not full Phase 3 completion or final
artifact approval. The
[task-by-task gap audit](full-plan-gap-audit.md) remains authoritative. The older
[runner review](full-runners-development-review.md) retains its original failures;
this follow-up records subsequent changes rather than overwriting those failures.

## Findings and remediation

1. **P1, fixed and independently verified: final counts affected validation
   eligibility through the native gain grid check.** The first implementation
   computed the maximum 64-to-128 grid difference across validation and final
   queries, then applied that maximum to both phases' `resolved` flags. Family
   selection uses the validation flag, so a final-only numerical failure could
   remove the otherwise preferred validation candidate. The revised
   `attempt` branch in `notebooks/multi_map_phase3_extended.py` gates each phase
   separately. A bounded control executes that actual AST branch: changing only
   the final grid score by .2 nats on 100 entries leaves validation eligible and
   marks final unresolved. The selected validation model must remain selected
   when its final estimate abstains.

2. **P1, fixed and independently verified: the decision used raw importance gains
   without its conservative numerical margin.** SE/entry at most .001 for each
   score does not justify a raw .003-nat/entry gain over a .002 threshold: the
   declared twice-summed SE allowance can be .004. `recording_decision` now keeps
   raw fold effects separately and uses `numerical_lower_folds` for procedure
   flags. Preserve both quantities in the aggregate report. Passing ESS and an
   SE threshold still cannot establish dimensional accuracy or find a missing
   posterior mode. The native grid doubling diagnostic is a discretization
   comparison at fixed fitted weights, not a formal continuous-grid error bound.

3. **P2, fixed and independently verified: seed stability qualified the wrong repertoire.** The
   initial decision could select K=3 while its agreement gate used only K=2
   starts, including unrelated penalties. The new
   `selected_repertoire_seed_agreement` uses the selected K and penalty, retains
   nonconverged start statuses, and requires all declared starts to converge.
   Agreement with the reference fit itself is not independent stability evidence
   if the other start fails. Final target counts must not select which starts
   enter this gate.

4. **P2, fixed and independently verified: the frozen daily reference included
   unsupported cells.** Screening a context by `any` target observation and then
   averaging all target-cell templates allowed missing cells' prior-only rates
   into a purported training-qualified reference. A K=1 fixture with one observed
   target at 1 Hz and a permanently masked target template at 1,000 Hz gives the
   old arithmetic reference 500.5 Hz, although its actual supported query
   reference is 1 Hz. `daily_decomposition` now builds physical templates for
   qualified context-cell pairs first. The independent control reports a frozen
   reference of 1 Hz and sampling effect zero. This is an equal-context reference
   over qualified registered targets, not a pooled exposure average.

5. **P2, fixed and independently verified: GPU sampling and cleanup could lose
   budget/failure receipts.**
   `scripts/phase3_resource_monitor.py` calls `nvidia-smi` through a blocking
   `subprocess.run` originally lacked a timeout. The revised monitor bounds the
   query at ten seconds and records `resource_sampling_failed`. An independent
   fault probe verifies that result. However, if the child exits during that
   query, `os.killpg` raises `ProcessLookupError` before the receipt is written,
   leaving its attempt `running`. The retained
   [resource_resume_review.json](resource_resume_review.json) reproduces this
   failure against monitor SHA `c64902b8...`. Handle already-exited groups during
   TERM/KILL and write the sampling-failure receipt even if the child exited zero.
   This subsequent correction is independently verified by
   [resource-resume-remediation.json](resource-resume-remediation.json): the exited
   child still gets a sampling-failure receipt, journal failure status and monitor
   exit 1; queue disposition is `failed_or_capped` despite child exit 0. Both
   failed and capped core fits skip resume. No source changed during that probe.
   The nominal
   two-second sampling period,
   process-group ownership and shared-RSS double-counting scope are otherwise
   explicit. Interrupted reference fits also need individual attempt/runtime
   receipts. The first resumed core loop failed to skip capped fits without
   parameters and could restart them up to 128 times. The revised core terminal
   guard and helper both skip caps/failures. An independent actual-AST probe
   verifies that fresh fits enter while failed/capped fits do not; the mocked
   monitor marks a .001-hour fit as capped at 4.1 seconds. These are fault tests,
   not native hardware qualification. The per-fit mode gives each journaled fit
   its own timer and uses completed core parameters on resume.

Inspected remediation references (development snapshots are identified by the
source-bound probe receipts, rather than by the older scale archive):

| Concern | Source location |
| --- | --- |
| Separate validation/final grid gates | `notebooks/multi_map_phase3_extended.py:779` |
| Conservative numerical effects | `notebooks/multi_map_phase3_extended.py:1391` |
| Selected K/penalty/start stability | `notebooks/multi_map_phase3_extended.py:1418` |
| Context-cell training reference | `notebooks/multi_map_phase3_extended.py:298` |
| Capped core resume guard | `notebooks/multi_map_phase3_extended.py:565` |
| Bounded GPU query | `scripts/phase3_resource_monitor.py:66` |
| Per-fit journal timer | `scripts/phase3_resource_monitor.py:95` |
| Sampling-failure cleanup | `scripts/phase3_resource_monitor.py:124` |

The required null families now include the integrated OU gain arm and, for
barrier records, the behavior-driven gradual mean and geometry-epoch alternatives.
A winning or numerically unresolved necessary alternative must force abstention;
executing it and then omitting it from the procedure gate would not test that
explanation. Descriptive K=2 chronology is separate from a selected K=3 mechanism
claim. The procedure flag's own scope correctly leaves qualified returns and
recording-level paired evidence as additional scientific requirements.

## Independent controls

The runnable [new_reference_controls.py](new_reference_controls.py), initial
[five-group results](new_reference_controls.json) and final stable
[seven-group results](new-reference-controls-stable-development.json) bind their
source snapshots. Neither stable run observed source changes. An intervening
run that did observe a source change is also retained in
`new-reference-controls-final-development.json` and is not the stable approval
receipt. Final probes verify raw gain .003 versus conservative numerical gain
-.001 (abstention), matching K=3/penalty starts, and abstention with only one
converged start.

- New trial-block patterns renew their independent cell-specific priors at trial
  boundaries while preserving the context transition. Independent enumeration of
  two contexts, two cells, two trial blocks and four bins gives log probability
  **-8.359158216953332**, versus **-8.359158216953330** from the adapter. Incorrectly
  resetting the context prior gives **-8.258671556856633**. The control includes a
  masked target count. This checks likelihood semantics; it does not qualify the
  six-cell exact pattern enumerator for large populations or restore the original
  fluorescence model's autoregression.
- A supplied physical constant coefficient direction on the six-mode graph basis
  produces uniform gain to **5.55e-16**. The old all-ones coefficient direction had
  physical SD **.7071**. `lstsq(grid_design, ones)` therefore corrects the actual
  basis geometry; the native gain-grid adapter separately adds gain directly to
  each cell's log rate.
- `balanced_return` preserves seven existing visits, physical trajectories,
  physical rates, counts and latent states when neurons increase 4→6, visits
  increase 7→8 and fitted rank increases 4→6. Its maximum clean displacement is
  **3.4951 cm/bin**, within the 35 cm/s × .1 s speed bound. The planted shared
  dwell process is independent of movement and is nongeometric; it is a controlled
  positive mechanism, not an empirical chronic dwell distribution.
- `latent_learning` preserves twelve existing visits and all existing neurons'
  counts/rates when neurons increase 4→6 and visits 12→13. Evaluator-only choice
  probabilities also preserve their prefix. Persistent unobserved proficiency
  affects preceding activity and subsequent choices; neural prediction here is
  an information control, not a causal effect. The flexible baseline includes
  completed outcomes and past measured behavior. The time-reversed neural arm
  deliberately uses unavailable information and must remain a negative control.
- Unsupported-reference and final-only eligibility mutations pass as described
  above. These two original source defects were corrected before the bounded
  follow-up executed; their earlier failure logic remains recorded here.

The independently run gain/trial/barrier test subset passed **18 tests in 10.58 s**:

```sh
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python -c \
'import jax; jax.config.update("jax_enable_x64", True); jax.config.update("jax_default_matmul_precision", "highest"); import pytest; raise SystemExit(pytest.main(["-q", "src/state_space_practice/tests/test_multi_map_gain_grid.py", "src/state_space_practice/tests/test_multi_map_extended_references.py", "src/state_space_practice/tests/test_barrier_cycle.py"]))'
```

The native gain tests include continuous OU quadrature, independent joint-state
path enumeration/smoothing and an actual fitted count model with target-mutation
invariance. The new runner doubles its gain grid on actual validation and final
queries at the same fitted weights. This is stronger than a tiny integral test
alone, while retaining the point-field and fixed warm-start context-transition
scope of `GainGridReference`.

## Exact parallel field density follow-up

The optional parallel field calculation changes the summation algorithm, not the
likelihood. Its log-semiring product keeps the first-bin prior, structural zeros,
independent real-visit boundaries and normalization scales. The default library
path remains sequential. The independent runnable
[parallel_density_review.py](parallel_density_review.py) and
[results](parallel_density_review.json) cover K=1–3 with identity/cyclic structural
zeros, zero initial probabilities, ragged lengths 1/17/129, an all-masked visit
with invalid stored design/count values, and within-visit drift blocks. Compared
with a separate SciPy/Poisson forward implementation, maximum density error is
3.13e-13; sequential/parallel gradient error is 4.33e-14, Hessian error 1.14e-13
and terminal probability error 1.18e-14. Reviewed field/utils source did not change.

A bounded CPU timing of 32 draws × 2,048 bins × K=3 agrees in density to 1.02e-10.
Warm medians were **4.81 ms sequential and 7.18 ms parallel**; compilation plus
first evaluation was **.119 s and .762 s** respectively. This supports numerical
equivalence and records this CPU tradeoff. It is not an A100 speed or memory
qualification; any GPU performance claim needs the native receipt. The probe's
Ruff checks/formatting pass.

## Scale queue provenance and honest scope

The [native read-only snapshot](scale-freeze1-independent-snapshot.json), captured
at 2026-10-14 13:18:32 UTC, covers the 21-job **scale-freeze-1** queue. Its source
archive SHA-256 is `5731c9affb1c0ef43516242d674f008c247219d7da5c2ae81b09363564a907c6`;
the manifest SHA is `0381ee349619f5a07896501714e7a3a37372eecc4c9c13185c2c959a26dc6d03`;
and source-inventory SHA is
`620183505aecdfcba2670e3a61bcef9cc77635b04ce8b65e0ebc3606d26a2abd`.
The remote archive matches the local receipt, all source files match the execution
receipt, and the manifest matches it. Seven jobs had completed and two had failed;
the snapshot is progress evidence, not the final denominator.

Each static/Gamma family runs in a separate monitored process. The one-hour/six-hour
population stages retain one continuous real visit. Chronic setup records thirty
six-hour visits, 180 hours and 3,750 registered cells for approximately 3,000
available cells. Actual Gamma jobs retain fit, score and resource timings. Their
dimension-cap rejections are real API calls, not hardware OOM measurements.

The frozen manifest Gamma jobs do not supply a static `support-dir`, so their
return-domain mask is explicitly empty. Their pooled predictions are useful count
and resource diagnostics, not shared-support recurrence comparisons. A successful
chronic static fit can supply a bound support receipt for a separately recorded
qualified scoring follow-up. One-visit stages correctly cannot satisfy the
two-independent-visit gate.

K=8 static initialization failures from the undersized window remain retained.
The parent identified B=256 versus a 100-bin initialization window and is creating
a separately frozen correction using a window at least B+2. Do not mutate the old
archive, label those failures nonconvergence, or substitute the new results for
the old attempts. Some 24-GiB allocation stages and some explicitly declared
80-GiB A100 stages occur in the manifest; the latter cannot qualify the physical
24-GB device gate. All stages declare four hours and 64 GiB RSS.

The scale freeze predates native gain, trial-block and reference-selection changes.
Its receipts therefore qualify that scale source only. A forthcoming full
reference freeze needs its own source/protocol/seed receipt, completed alternatives,
paired recording-level summaries, return and false-call controls, first-visit
calibration strata, geometry/resolution results and final independent artifact
review. Chronic biological recurrence and a physical 24-GB device remain open by
the user's stated data/hardware choices.
