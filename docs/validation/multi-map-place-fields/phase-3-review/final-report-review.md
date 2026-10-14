# Independent corrected-v2 final artifact review

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Review ID: `phase3-final-report-review-20261014`.
Numerical freeze: `f32b71acfeaa439469d1af400166f03e3f75e2db`.
Reporting source SHA256: `70778755f7088175f8398fe6e3a13c3a55428c88555711c4093c5a52d895c124`.
Final `results.json` SHA256: `efcd620e6e10813567e10af730ee834009e0eee8adfb1790b2f043ce5a4c00a9`.

**Disposition: the independent review gate is satisfied for the authorized bounded
synthetic/J16 implementation and evidence delivery. No remaining blocking defect
was identified in this corrected source/report. The pilot does not establish
reliable mechanism discrimination, general calibration, chronic biological
recurrence, or the broader Phase 3 scientific exit gates.** Those gates remain open.

The reviewer edited review evidence only. No numerical source, frozen setting,
candidate selection, fitted model, or original result was changed. Observations
were regenerated locally only to test strict mask equivalence; no macOS regeneration
is claimed to reproduce a native Linux floating-point input fingerprint.

## Completed independent checks

[final_artifact_checks.py](final_artifact_checks.py) and its
[retained output](final-artifact-checks.json) verify:

- All **126 CPU records** exist and match the exact role-specific configuration,
  full protocol, source commit/inventory, x64/highest precision, and input-artifact
  hashes. Source stability is the Boolean `False` in every recording. This is
  108 primary, six disjoint validation, six strict and six clean-control slots;
  strict refits reuse the corresponding primary measured input.
- The native-result archive hash is
  `280241e40867c1cec853973c8cce31a47df6b792ede1d0de8aa69364235967e4`;
  its recording bytes match the final report. The source archive hash is
  `7cfdb3b33a41aa4c0b7f59746cbc8548cf3cef630c2a6c3b2a19ff3bdc9b2d58`;
  the archived package/runner inventory matches the receipt. The early map-audit
  input's original SHA is preserved inside `results-early-audit`, without adding
  a recording replicate.
- Raw gains reproduce from the frozen selected conditional scores and required
  competitor statuses. Positive calls exceed the practical margin after the
  numerical margin and pass both fold support gates. Final calls reproduce from
  the retained fold diagnostics. Cohort counts, available-gain denominators/means,
  and exact binomial intervals agree with the raw records.
- All **2,268 comparator CSV rows** match their raw family statuses/scores and
  expose record eligibility. The archive retains **7,782 qualified-validation,
  554 failed, 753 unresolved-validation and 43 nonconverged candidate attempts**;
  process completion does not imply every comparator converged.
- Both archived GPU results equal their receipt payloads and match their CPU
  input/configuration counterparts and frozen source/protocol/precision. The
  visit-level return stays unresolved; the clean Markov control is positive.
  Process times are 2,496.53/3,059.00 s, sampled peaks 23,239/23,241 MiB under
  24,576 MiB. The worker retains sampled maxima rather than complete sampling
  vectors. This qualifies the declared sampled allocation budget, with the
  physical 24 GB and full comparator-scale gates still open.
- Archived field/state calibration hashes match the final receipt. J16 and the
  augmented hardware/source receipt are preserved as explicit supplements to
  the native archive; their committed copies match the checked local artifacts.
  The copied final report has the same SHA as the checked report. The reviewed
  figures correctly display unresolved comparisons and descriptive gains.

## Reporting findings resolved during this review

The source/denominator findings and earlier retained failed source-binding probe
are recorded in the [native stability review](native-stability-review.md).
The final [fault probe](reporting_checks.py) now passes **33 checks** in
[reporting-probe.json](reporting-probe.json), including these follow-ups:

1. **Runtime configuration was not fully bound to the freeze.** Source hashes and
   a protocol version alone allowed wrong dimensions, draw budgets, support
   thresholds, decision margin and precision to remain `complete`. The
   [historical reproduction](reporting-probe-before-runtime-binding.json) retains
   seven accepted invalid fixtures against reporting SHA `9535b8d...`. Exact
   protocol/configuration/precision guards at
   `notebooks/multi_map_phase3_report.py:87` now reject them while retaining raw
   values and unresolved denominators. All actual frozen records independently
   pass the exact configuration checks; no numerical rerun was needed.
2. **Strict records were incorrectly rejected by an auxiliary threshold label.**
   `measured_design` applies 0.98 before `support_masks` adds its default 0.9
   screen (`notebooks/multi_map_mechanism_validation.py:117` and `:137`). Thus
   `[confidence >= .98] AND [confidence >= .9]` equals `[confidence >= .98]`.
   For every strict seed 1400–1405, the reviewer independently regenerated
   observations and verified identical masks, exposure arrays, independent-visit
   counts and final support counts at auxiliary .9 versus .98. False-identity
   cells 0/1 remain excluded on final visits. Stored strict support arrays/counts
   also agree. The corrected reporting guard at
   `notebooks/multi_map_phase3_report.py:132` accepts these valid strict records.
3. **A singleton gain produced a zero-width bootstrap interval.** Actual
   Markov/local-independent gain summaries each have only one available record.
   `mean_interval` at `notebooks/multi_map_phase3_report.py:39` now preserves the
   mean and denominator but returns no recording uncertainty interval for fewer
   than two records. The singleton fault check passes. Other small-sample
   bootstrap bounds remain descriptive rather than calibrated population claims.

No reviewer implementation changes were made. These corrections affected reporting
eligibility or presentation only; frozen scores, choices and raw calls are retained.

## Scientific disposition

The primary results contain **one positive and 107 unresolved** recording outcomes,
with no resolved negatives. The corrupted Markov control is 1/6 positive; the clean
control is 2/6 positive and 4/6 unresolved. Their exact 95% positive-procedure-rate
intervals are 0.42–64.12% and 4.33–77.72%. Every other primary cohort and all strict
refits remain unresolved. A zero-of-six upper bound of 45.93% cannot tightly bound
rare false calls, and abstention is not a validated negative result. The final
evidence report states this low-power/inconclusive result correctly.

The 80% both-map support gate still permits pooled-score contributions from entries
without both-map support; physical separation uses the full grid. Stronger map
contrast claims need common-map-restricted scoring/separation. Integrated
uncertainty is limited to K<=2; static K=3 selections are descriptive. Default joint
drift couples each neuron's map templates, with independent per-map drift open.
The selected-model dimensional audits pass for two fixed inputs, not all cases or
unseen modes. The matched field calibration is a six-record latent-field control;
the physical-prior mismatch retains **zero new-location coverage** despite qualified
ESS. Oracle state calibration uses true fields/transitions. J16 is a single-session
smoke with unclassified units and unresolved integrated K=2/joint comparisons.

The final plan and report preserve these limits, original failed v1 evidence,
physical hardware/full chronic comparator gaps, and unmet biological/scientific
gates. No positive biological claim or Phase 4 repertoire-growth approval follows
from this bounded delivery.

## Reproduction

```sh
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/reporting_checks.py \
--input /private/tmp/ssp-phase3-freeze-v2/results \
--strict-record /private/tmp/ssp-phase3-collected-v2/results/strict-registration_error-1400.json \
--output /private/tmp/ssp-phase3-final-report-faults \
--summary /private/tmp/ssp-phase3-final-report-faults.json

UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/final_artifact_checks.py \
--input /private/tmp/ssp-phase3-collected-v2/results \
--report docs/validation/multi-map-place-fields/recurrence-versus-drift/results.json \
--archive /private/tmp/phase3-corrected-v2-results.tar.gz \
--source-archive /private/tmp/ssp-phase3-freeze-v2.tar.gz \
--output /private/tmp/ssp-phase3-final-artifact-checks.json
```

Both probes and the selected-model audit script pass Ruff check/format. The
independent pre-freeze math/tests are documented in the
[proper-prior remediation review](proper-prior-remediation-review.md). Execution
of the native dimensional audits/full CPU/GPU batch was by the implementer; the
reviewer independently checked their retained artifacts and reporting calculations.
