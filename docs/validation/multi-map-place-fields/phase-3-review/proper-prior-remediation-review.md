# Independent review of the proper-prior proposal remediation

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Review ID: `phase3-proper-prior-remediation-20261014`.
This reviews the correction after frozen v1 `9905b49` and support correction
`1dff8b4`, before the corrected pilot freeze. The
[reviewed source manifest](proper-prior-reviewed-source-sha256.json) records the
working-tree snapshot. The
[historical numerical/support report](dimensional-qualification.md), original
probe JSON, and [tail counterexample](tail-moment-probe.json) remain retained.
Implementation and frozen settings were not edited by this reviewer.

**Disposition: the transformed proper-prior component fixes the demonstrated
infinite-second-moment defect. Independent math, analytic controls, end-to-end
quadrature controls, and 55 targeted tests pass. No numerical implementation
blocker was found for freezing the corrected bounded pilot. Final dimensional
stability, mode coverage, physical calibration, and mechanism interpretation remain
separate gates.** The stopped v1 ensemble cannot receive approval under the old
SE-based qualification. Corrected evaluation uses fresh validation/final seeds.

## Corrected density and sampling

The training reference uses `theta = mu + L*xi`, where the proper original training
latent prior is `theta ~ N(0,I)`. That includes proper-prior field coordinates and
training drift innovations. The exact transformed prior is

`xi ~ N(-L^-1*mu, L^-1*L^-T)`.

The new `affine_prior_proposal` constructs that mean and lower factor `L^-1`.
Future innovation coordinates retain zero mean and identity factor. The generic
integrator transforms only draws from the declared 10% defensive component,
evaluates its normalized Gaussian density with its determinant, and includes it
in the same mixture denominator as the 90% optimized modes. The target still
integrates against reference `phi(xi)`; its exact prior/reference correction and
Jacobian remain present. The proposal changes numerical sampling, not either
target integral or the A-only conditioning contract.

Both `FieldDriftReference.predict` integrals use this component. The direct
field-calibration integral also uses it; omitting that caller would have retained
the formal defect. Raw integrals whose actual prior is already standard normal
preserve their original default component.

For validated integer Poisson counts and normalized HMM probabilities, the full
training/query likelihood is between zero and one. Since the mixture satisfies
`q(xi) >= 0.1*p_original_prior(xi)`, complete unnormalized likelihood importance
weights obey `weight <= 10`. This restores a finite second moment. Incomplete
sufficient-statistic expressions must retain their omitted constants before using
this bound; a constant may cancel in the predictive ratio while still changing
an absolute importance weight. The independent corrected probe includes complete
training `count*log(dt)` terms.

Finite variance does not guarantee high ESS, small error, or coverage of every
field/HMM mode. The proper prior can be diffuse in hundreds of dimensions and
contribute few useful finite draws. Numerical failures and low-ESS attempts must
continue to remain unresolved rather than receiving an interpretation.

## Independent verification

The standalone [corrected probe](proper_prior_probe.py) preserves v1 results and
writes separate [proper-prior-probe.json](proper-prior-probe.json). Its correlated
four-dimensional control derives the proposal independently with a non-diagonal
training transform, mean `[2,-1]`, two training coordinates, and two future
innovations. A Gaussian measurement kernel gives an analytic normalizer:

| Check | Exact log normalizer | Estimate | Reported MC SE | ESS / draws |
| --- | ---: | ---: | ---: | ---: |
| Correlated affine training + future innovations | -0.6836223627 | -0.6824497342 | 0.0016932788 | 8004.02 / 8192 |

The independently derived defensive mean is `[-10,3.125,0,0]`; its training factor
is `[[5,0],[-0.9375,1.25]]`, with an identity future block. The implemented helper
matches both to `1e-14`. The estimate agrees with the independent analytic answer
within reported finite-sampling error. Recovered complete unnormalized weights
obey the bound.

The six Poisson controls from the historical dimensional probe were then repeated
with the proper component, eight independent numerical seeds, and three draw
budgets. All 144 estimates completed; three additional real
`FieldDriftReference.fit/predict` paths also completed. No source changed during
the **31.57-second, 147-record** probe. Every recovered complete unnormalized
Poisson weight passed `<=10`.

| Control | Dimension | Qualified / 8, 256 draws | 1024 draws | 4096 draws | Largest oracle error / entry at 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moderate, N=8 | 136 | 8 | 8 | 8 | 0.000721 |
| Moderate, N=16 | 272 | 4 | 7 | 8 | 0.000544 |
| Weak silence, N=8 | 136 | 0 | 0 | 1 | 0.004241 |
| Mixed precision, N=8 | 136 | 1 | 5 | 8 | 0.001996 |
| Mixed precision, N=16 | 272 | 0 | 0 | 0 | 0.001569 |
| Pilot prior spectrum, N=8 | 136 | 8 | 8 | 8 | 0.001073 |

Qualification uses the unchanged ESS >=16 for both integrals and reported MC error
<=0.001 per target entry. All qualified estimates stayed inside the practical
`0.002` nats/entry independent-oracle error margin. Low-ESS cases remain retained,
including all eight 272-dimensional sparse mixed-prior attempts at 4096 draws.
Restoring a finite second moment does not eliminate dimensional concentration.

The full-data reference and independent sufficient-statistic integrals agree in
score and both ESS values to <`1e-5` using the same draw seed and budget:

| Actual reference, 256 draws | Exact conditional log probability | Actual estimate | A / AB ESS | Qualification |
| --- | ---: | ---: | ---: | --- |
| Moderate N=8, 136 coordinates | -586.7318330395 | -586.8825204575 | 47.808 / 55.522 | Qualified |
| Weak silence N=8, 136 coordinates | -14.3761698960 | -15.0330787807 | 6.019 / 7.044 | Unresolved |
| Mixed N=16, 272 coordinates | -358.1582865276 | -356.8660993950 | 6.937 / 2.097 | Unresolved |

The reviewer independently ran all four Phase 3 targeted modules, including the
new original-prior draw/future-innovation and bounded-tail regressions:
**55 tests passed in 29.84 seconds**. The corrected probe and other new review
scripts pass Ruff check/format. Tests retain weak-training quadrature, Q>0 OU
propagation, label/state conditioning, structural zeros, masks, independent visits,
source/support fingerprints, and the location-partition counterexample.

## Remaining qualification

The practical controls above are factorized K=1 fields; the correlated affine
control tests density normalization and future-coordinate semantics. They do not
by themselves qualify actual K=2 state/field modes or a long OU trajectory.
The next sidecar audit reconstructs **only** the corrected frozen selected
clean-Markov K=2 and shared-noise within-visit OU references, holds fitted parameters
and all hyperparameters fixed, and evaluates offsets `0/10000/20000` at
`256/1024` draws. The predeclared practical criterion is stability within
`0.002` nats per target entry. Failed reconstruction, failed integration, or
unresolved ESS/ambiguity remains recorded. No favorable seed or budget may be
selected as a replacement for a frozen prediction.

Bitwise measured-input fingerprints must match the frozen records. The implementer
observed that cross-platform regeneration can differ at floating-point bits;
the native audit therefore runs on breeze with the same software as the freeze,
without relaxing the fingerprint. This is not a justification to ignore a mismatch.
The [audit script](selected_model_stability.py) verifies input and point-fit replay
before scoring and records the original frozen predictions alongside every attempt.

The default joint deformation remains coupled across a neuron's map templates;
independent per-map drift remains open. Cross-map support and physical separation
must accompany a gain; the 80% pilot gate does not restrict the entire original
gain/separation to the common map domain. Broad physical new-location calibration,
rare false-call bounds, chronic biology, and large-scale comparator qualification
are not approved by these mathematical and numerical checks.

## Reproduction

```sh
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/proper_prior_probe.py \
--output /private/tmp/ssp-phase3-proper-prior-repeat.json

UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python -c 'import jax; jax.config.update("jax_enable_x64", True); import pytest; raise SystemExit(pytest.main(["-q", "src/state_space_practice/tests/test_multi_map_comparison.py", "src/state_space_practice/tests/test_multi_map_field_uncertainty.py", "src/state_space_practice/tests/test_recurrence_mechanisms.py", "src/state_space_practice/tests/test_mechanism_analysis.py"]))'
```

For historical v1 reproduction, use `dimensional_probe.py` with
`PYTHONPATH=/private/tmp/ssp-phase3-freeze-v1/src`, whose extracted immutable archive
provides the old library, and write to a new output path. A current corrected
predictor should not be compared to the old reference-only proposal as if its
draws were still the same. The historical JSON is retained rather than overwritten.
Using the immutable v1 archive, the reviewer separately repeated all six
256-draw controls at seed 27100 and the three actual reference paths; estimates,
both ESS values, and qualifications reproduced the corresponding historical
JSON entries exactly. This verifies that the retained v1 failure evidence remains
reproducible after remediation.
