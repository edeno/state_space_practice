# Independent development review of Phase 3

Reviewer: Codex independent reviewer, agent
`/root/phase2_independent_review`; review ID
`phase3-development-review-20261014`. This reviews the Phase 3 working tree after
the Phase 2 merge at `74b55af`, rather than reusing the implementer's reasoning.
Implementation and existing reports were not edited by this reviewer.

**Disposition: the corrected bounded field-integration adapters pass the independent
checks below. Scientific completion and final-evaluation approval remain open.**
The return diagnostic and numerical budget are still being developed. This review
does not approve a final frozen ensemble, claim calibrated field uncertainty, or
claim biological recurrence. The parent owns status integration and commits.
The [reviewed source manifest](reviewed-source-sha256.json) records this working-tree
snapshot; subsequent development needs its own qualification.

## Findings retained from the development review

The original failures are retained here even though the implementer corrected them
during review. References describe the corrected code locations.

1. **P1 — Gaussian training-posterior bias could exceed the declared decision margin
   while ESS and Monte Carlo error falsely appeared reassuring. Resolved.**
   The original `FieldDriftReference.predict` integrated future likelihood against
   the training Laplace Gaussian as if it were the actual training posterior.
   Conditional-density integration error did not include this approximation bias.
   For two supported one-second zero-count training visits, precision `0.5`,
   `dt=0.1`, and twenty future B bins containing one count each, independent scalar
   quadrature gives `-34.9653723766`; the old estimate was `-27.7752688561`.
   This is `0.3595051760` nats per target entry, against the declared `0.002` margin.
   Its reported ESS was `3522.73`, estimated error `0.00034413` nats per entry,
   and `resolved=True`. A zero-count future panel also exceeded the margin:
   exact `-0.5633334656`, old estimate `-0.6617060556`, or `-0.0049186295`
   nats per entry. In a weaker single-field fixture, precision `0.1`, two zero
   training bins at `dt=1`, and a future count of four, exact prediction was
   `-6.8368123677` versus old estimate `-4.6762901112`.

   The corrected density uses exact training likelihood and the standard-normal
   field/innovation prior, divided by the affine Gaussian reference density, with
   its Jacobian retained in both integrals. The common training normalizer cancels
   in `log Z_AB - log Z_A`. The Laplace approximation is now a proposal coordinate.
   See `multi_map_field_uncertainty.py:556` and the weak-prior end-to-end quadrature
   regression in `test_multi_map_field_uncertainty.py:361`.

2. **P2 — Masked extreme rates had finite likelihood but NaN derivatives. Resolved.**
   A one-bin, two-neuron K=1 input with weights `[0,1000]`, counts zero, mask
   `[True,False]`, and `dt=0.1` gave likelihood `-0.1` and gradient `[-0.1,NaN]`.
   Masking after exponentiation left an overflowing hidden value in autodiff.
   The implementation now replaces masked `eta` before exponentiation at
   `multi_map_field_uncertainty.py:86`. Independent recheck gives gradient
   `[-0.1,0]` and Hessian diagonal `[-0.1,0]`. Structural-zero HMM paths also have
   reachable-state-safe reductions at line 97; an identity-transition model with
   initial probability `[1,0]` retains finite derivatives and zero derivatives for
   its unreachable state.

3. **P2 — Fixed-visit EM accepted missing NaN design rows but reused them in the
   pooled M-step. Resolved.** A fully missing row may legally contain NaN design
   values. The original M-step passed those values into the GLM optimizer and
   raised a nonfinite-weight error. `multi_map_comparison.py:425` now sanitizes
   whole missing design rows before concatenation; independent recheck and the
   regression pass.

4. **P2 — Strict identity support counted excluded training cells. Resolved.**
   Four twenty-bin training visits with confidence `0.94`, two final visits with
   confidence `0.995`, and strict threshold `0.98` previously retained twenty
   target entries per final visit and claimed eight seconds/four training visits,
   although strict training exposure was zero. Thresholding now precedes exposure
   accumulation at `multi_map_mechanism_validation.py:153`. Scoring a previously
   fitted model after excluding query identities is explicitly labeled
   `strict_query_exclusion_prediction`; it is not called a strict-training refit.
   The CLI can separately run a full analysis at the strict threshold.

5. **P2 — Visit subsetting left drift-block metadata on the old visit axis.
   Resolved.** Selecting the second visit from block sequences `[0,1]` and `[2,3]`
   with clocks `[0,1,2,3]` originally failed `field_clocks` validation.
   `multi_map_comparison.py:111` now selects block vectors and slices/reindexes
   clocks together, preserving elapsed intermediate blocks. The regression checks
   the selected clocks `[2,3]` and block indices `[0,1,1]`.

6. **P2 — Decision separation was based on arbitrary coefficient scale, and pooled
   support did not establish neuron/map support. Addressed for the pilot.**
   Rescaling a basis and inversely rescaling coefficients preserves all predicted
   rates while changing coefficient RMS and its decision threshold. Separation is
   now computed from physical-grid log rates across registered headings.
   `map_support_fraction` at `multi_map_mechanism_validation.py:182` separately
   requires exposure and independent training visits for each
   map × position × condition × target neuron, using A-only assignments and the
   actual primary target masks. These checks narrow the supported contrast;
   they do not establish global label identifiability for arbitrary disconnected
   cell-overlap graphs.

7. **P2 — The measured-data adapter hardcoded `dt=0.1`. Resolved.**
   `MechanismConfig(dt=0.2)` generated counts and support exposure at `0.2` but the
   adapter used likelihood bins of `0.1`. The adapter now uses measured metadata
   at `multi_map_mechanism_validation.py:125`. Default development runs happened
   to match the old constant.

## Independent checks

The initial three Phase 3 test modules passed independently: **43 tests in 21.12 s**,
including scalar end-to-end proper-prior integration, the weak-training regression,
normalized two-mode proposal, mask derivatives, zero-transition derivatives,
field/prior rotations, independent visit resets, target-to-A invariance, prefix
stability, physical heading and geometry controls. A follow-up adding
`test_mechanism_analysis.py` passed **46 tests in 18.81 s**, including non-default
bin width, strict training identity support, missing map/target exposure and binwise
presence counted by independent visits rather than time bins. The snapshot continues
to evolve. After the most-recent-return correction, the same four modules passed
again: **46 tests in 19.02 s**. The field-calibration runner and J16 provenance
follow-ups were checked by the separate probes and inspection described below.

The runnable [independent integral reproduction](independent_integrals.py) uses
separate NumPy/SciPy prior quadrature rather than the fitter's Laplace construction:

| Independent check | Refined quadrature | Importance estimate | Reported MC error |
| --- | ---: | ---: | ---: |
| Two supported weak-training visits, twenty zero-count future B bins | -0.5633334656 | -0.5728701864 | 0.0074404237 |
| Two supported weak-training visits, twenty count-one future B bins | -34.9653723766 | -34.9665844535 | 0.0073571994 |
| K=1, shared gain, Q=0.15, two query visits at elapsed clocks 1 and 3 | -3.2814503136 | -3.2796026533 | 0.0041013848 |
| K=2, one continuous train/query chain, draw-specific terminal filtering | -3.7951250615 | -3.7963460336 | 0.0037028834 |

For the drift case, 24- and 32-node quadrature differs by `3.27e-8`; conditioning
and joint ESS are `7762.27` and `7568.21` out of 8192. For the continuous K=2 case,
20- and 28-node quadrature differs by `2.30e-7`; ESS is `15612.00` and `13941.65`
out of 16384. Both estimates agree with independent quadrature inside the reported
finite-sampling errors. The latter validates using the draw-specific final training
filter, followed by one real transition into the next bin. It does not reset the
discrete chain at artificial behavioral traversals or drift blocks.

```sh
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/independent_integrals.py

UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python -c 'import jax; jax.config.update("jax_enable_x64", True); import pytest; raise SystemExit(pytest.main(["-q", "src/state_space_practice/tests/test_multi_map_comparison.py", "src/state_space_practice/tests/test_multi_map_field_uncertainty.py", "src/state_space_practice/tests/test_recurrence_mechanisms.py", "src/state_space_practice/tests/test_mechanism_analysis.py"]))'
```

The reproduction passes Ruff check and format. No GPU rerun, final simulation
ensemble, biological validation, or sibling-repository mutation was performed by
this reviewer.
It also reconstructs the original incorrect Gaussian-training target with the current
numerical routines and reproduces both historical scores exactly. This deliberate
failure control is separate from the corrected `FieldDriftReference.predict` target.

The revised binwise diagnostic receives independent-visit map presence and observed
A/B query rows. This avoids treating a whole visit's mixed-state mean as evidence
that no confident states occurred, or treating an empty A panel as measured state
information. Its index is explicitly an index into observed rows, rather than a
timestamp for a switch inside a missing gap. The initial search after the first
historical occurrence could label query B after training A–B–A–B when the last
observed training state was already B. This is corrected to search after the most
recent confident occurrence. Independently, query B–B now remains unresolved with
no qualified return, while query B–A reports the new A return at query index 1.

The new field-calibration script was independently run at **development seed 1000**,
without using final seeds. The matched proper prior had ESS `3848.49`, supported
field coverage `7/8` and mean log-rate interval width `0.4860`; the unobserved
location had coverage `8/8` and width `3.1983`. The physical-prior mismatch had ESS
`3842.36`, supported coverage `8/8`, and first-location coverage `0/8` despite width
`3.2030`. This exposes unsupported-space extrapolation error even when importance
ESS is high. One seed is a development check, not a calibration ensemble.

Failure injection into the calibration runner independently retained one failed,
one low-ESS unresolved and ten resolved entries, with `attempted_records=12`.
The artificial zero-width MAP interval result was removed. The J16 report now
retains imported source hashes, software/precision and source-change invalidation;
its approximation metadata correctly describes Laplace as a proposal with exact
training-density correction.

## Pre-freeze follow-up

The later OU, shared/independent deformation, integrated-state and common-prior
additions were reviewed independently before final evaluation.
The [pre-freeze source manifest](pre-freeze-source-sha256.json) records the corrected
later snapshot separately from the original review manifest.

Two new issues were reported promptly:

- **P1 — All runner validation attempts failed through an unbound `family` variable.
  Corrected in the working tree.** The new `collect_states` argument had been added
  inside `attempt`, although `family` is assigned only in the later selected-model
  loop. A preserved source copy at `/private/tmp/ssp-phase3-pre-freeze-dispatch.py`
  reproduces 24 attempted fits, zero calls to a score spy and 24 errors:
  `NameError: cannot access free variable 'family' where it is not associated with a value in enclosing scope`.
  The reproduction uses a converged fit stub only to isolate dispatch; it is not
  scientific recovery evidence. The 48 then-current focused tests passed despite
  this failure. State collection is now requested in the final selected-family
  scoring call, where `family` is defined, and validation scoring uses the ordinary
  density-only path. An actual independent toy run with seed 1000, N=2, rank=1,
  30 bins and `continuous=False` completed in 5.20 seconds: all 24 fits reached
  validation scoring and all remained unresolved on tiny shared support, with no
  free-variable errors. A new actual-runner regression also exercises this dispatch;
  a scores-adapter test alone would not have established it.
- **P2 — The numerical gain margin assumed independent Monte Carlo errors while
  selected arms reused the same integration seeds. Corrected.**
  `2*hypot(map_SE, max_competitor_SE)` omits covariance; negative covariance can make
  it underestimate error in the difference. Use independent deterministic per-arm
  integration seeds, estimate covariance from paired reruns, or conservatively use
  `2*(map_SE + max_competitor_SE)`. The implementation now uses this conservative
  sum bound. An independent 10,000-repeat common-seed Gaussian-tilt control produced
  error correlation `-0.18065`: empirical difference SD `0.0115304` exceeded the
  zero-covariance SE `0.0106071`, while the sum SE was `0.0149647`.
  This concerns numerical integration error rather than recording-level sampling
  uncertainty.

The exact OU kernel agrees with independent whole-trajectory prior quadrature,
including a nonzero training innovation, two future visits and irregular elapsed
intervals. The refined 32-node result is `-4.5624868357` (24-node result
`-4.5624886518`); importance integration gives `-4.5588844374`, MC error
`0.0025436479`, ESS `7976.03/7985.03` out of 8192. A separate 50,000-path check
matches the analytic mean and covariance over elapsed increments `[0.1,2,10]`.
See [independent_ou.py](independent_ou.py).

A-only integrated state probabilities, canonicalized on frozen training predictions,
also agree with independent prior quadrature under a continuous K=2 boundary:

```text
refined quadrature: [[0.41884152, 0.58115848], [0.45998523, 0.54001477]]
importance result: [[0.41770357, 0.58229643], [0.45859388, 0.54140612]]
ambiguous-label mass: quadrature 0.0112318322; importance 0.0114164444
conditioning ESS: 15612 / 16384
```

The [state reproduction](independent_states.py) splits the discontinuous label-swap
and ambiguity boundaries before quadrature. Plain tensor Hermite quadrature can put
spurious mass exactly on these boundaries and should not serve as an oracle for that
quantity. The probabilities average draw-specific query HMM smoothing under the
A-only posterior, retain independent real-visit resets, and pass target-B invariance
tests. Canonical labels use training observations and frozen physical predictions,
rather than query-B activity.

The final focused suite passed **51 tests in 26.81 seconds**, including the added
actual runner, state collection and OU checks. All four standalone review scripts
passed execution, Ruff check and formatting. A toy stationarity control independently
accepts a `1.579e-6` roundoff residual under verified positive curvature, and rejects
nonstationary, nonfinite and saddle controls. The actual runner and negative numerical
covariance controls are preserved in [independent_numerics.py](independent_numerics.py).

```sh
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/independent_ou.py

UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/independent_states.py

UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/independent_numerics.py
```

The shared-deformation modes preserve one population amplitude while the independent
version permits neuron-specific amplitudes. The 2-second gain blocks use elapsed
seconds and exact OU increments, including overnight decay without a discrete HMM
edge. These are explicit bounded references; a blockwise gain process does not
reproduce all binwise Gamma-Poisson/shared-noise features. The shared precision is
selected once using K=1 validation and then applied to the primary arms; held-out
final scores do not select its value.
In the default joint modes, each amplitude still drives all of its neuron's map
deformations: the shared/independent toggle controls neuron coupling, not independent
drift of different maps. This matches the mixed fixture's common physical shift.
The broader independently drifting-map gate remains open.

The implementer reports a clean development Markov control with positive gain and
all old competitors resolved, and a corrupted control unresolved on support. These
were not reproduced by this reviewer and predate the final additions. Rerun them
under the corrected runner/new competitor set before freezing; preserve unresolved
support rather than reinterpreting it as a resolved negative.

**Pre-freeze code-review disposition: no remaining blocking implementation defect
found in the corrected snapshot.** The independent review of these additions is
complete. The development-control reruns, final dimensional numerical qualification
and scientific evaluation/approval gates remain open.

## Scientific acceptance still open

- **A real assembled positive control.** Injected occupancy/gain unit tests cannot
  establish pipeline power. A visit-level A–B–A may tie local paired templates on
  this conditional target. Test genuine coordinated within-visit switching as a
  separate control, with all necessary competitors resolved. Retain ties, low
  power and unresolved outcomes rather than declaring all missing calls successful
  negatives. Review the developing binwise diagnostic for independent boundaries,
  observed A information, map-specific B support, and true reappearance semantics.
- **Freeze after development, then run the disjoint recording ensemble.** Record
  power, false-call rate, comparable K, failures and unresolved fractions with a
  denominator of independent recording seeds. Use recording-level uncertainty;
  neither bins nor complementary neuron folds are additional replicates. Six
  recordings are a pilot and cannot tightly bound rare false calls.
- **Validate uncertainty beyond the oracle state decoder.** The calibration script
  gives the decoder true fields and transitions; it isolates observation-model
  misspecification. It does not establish fitted-field posterior coverage or
  first-visit/new-space predictive calibration. The newly added two-location script
  provides a useful proper-prior field-interval control and a physical-prior mismatch
  case, with failures/unresolved records retained. Field-interval coverage is
  distinct from future-count predictive
  coverage; keep that difference explicit and retain unmet gates.
- **Qualify integration at the chosen dimension.** Scalar/tiny integrals validate
  density bookkeeping. ESS alone cannot rule out omitted modes or systematic
  integration bias in the final dimensionality. Keep normalized multiple proposals,
  independent seed/budget sensitivity and errors in the report. The bounded prototype
  and missing full-scale comparators remain separate resource/scientific gates.
- **Keep J16 and chronic claims separate.** J16 is a single-session conditional
  smoke test with unclassified units. Cross-day recurrence, chronic biological
  validation, the physical 24 GB gate and full chronic/comparator ladder remain open.
  Retain imported-source hashes and software/precision settings in the J16 evidence,
  with source-change invalidation, as in the mechanism runner.

No final scientific completion or recurrence approval follows from this development
review. Negative or inconclusive final analysis is a valid result when its missing
evidence and denominators are explicit.

## Corrected-v2 follow-up

The earlier development/proposal snapshots and frozen v1 `9905b49` are historical.
The [proper-prior remediation review](proper-prior-remediation-review.md) records
the fix for the demonstrated importance-weight tail defect, with 55 independent
tests and separate dimensional/affine controls. The corrected numerical freeze is
`f32b71a`, using fresh validation seeds 1300–1305 and final seeds 1400–1405.

The [native stability review](native-stability-review.md) independently verifies
the selected K=2 and within-visit OU gain audits at 272 and 315 latent dimensions.
Both fixed-model six-estimate score ranges are below 0.002 nats/entry; these are
numerical repetitions of two recording inputs, not additional recording replicates.
It also records the corrected reporting provenance/denominator guards. The
[final artifact review](final-report-review.md) adds 33 passing fault checks,
including full runtime/precision binding, valid strict masks and singleton gain
uncertainty. Original failed/partial v1 evidence remains retained.

The complete 126 CPU/two GPU artifacts and final report have now been independently
reviewed. The review gate is satisfied for the authorized bounded synthetic/J16
delivery: primary outcomes are one positive and 107 unresolved, with two positives
and four unresolved in the clean control. Reliable mechanism discrimination and
the broader scientific exit gates remain unqualified.
The 80% both-map support gate retains pooled scores; integrated uncertainty is
limited to K<=2, and default joint drift couples a neuron's map templates. General
calibration, rare false-call bounds, independent per-map drift, chronic biology,
and physical 24 GB qualification remain open.
